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

"""Unit tests for the weight sync coordinator.

Workers and the transport handler are fakes, so this needs no TPU. Under test
is the round protocol, not byte movement: ordering across workers, concurrency,
metadata collected exactly once, the staging/publish contract, and every
failure branch ending in the state it claims.

The fakes carry a tiny numeric payload (plain lists) end to end: the source
stages a per-round pattern, the fake handler "transfers" it into each
destination's host staging, `weight_sync` copies it to the device staging copy,
and `post_weight_sync` publishes it. Tests then assert on the serving copy,
which is the only observable that matters.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
from typing import Any, Mapping, Optional, Sequence
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
import portpicker
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.infra.orchestrator import fault_tolerance_manager
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import traffic_controller
from tunix.rl.weight_sync import basic_handler
from tunix.tests.rl import otel_testing
from tunix.tests.rl import worker_registry_testing

try:
  from tunix.rl.weight_sync import fs_handler  # pylint: disable=g-import-not-at-top
  from tunix.rl.weight_sync import weight_sync  # pylint: disable=g-import-not-at-top
  from tunix.rl.weight_sync import weight_sync_coordinator  # pylint: disable=g-import-not-at-top
except ImportError:
  raise unittest.SkipTest("tpu_raiden is required")


WorkUnitId = weight_sync.WorkUnitId
RoundState = weight_sync_coordinator.RoundState
WeightSyncError = weight_sync_coordinator.WeightSyncError
PhaseTimeouts = weight_sync_coordinator.PhaseTimeouts

FAST_TIMEOUTS = PhaseTimeouts(
    bind=5, metadata=5, source_prepare=5, pre=5, transfer=5, h2d=5, post=5,
    abort=5, status=5,
)


class Wire:
  """The fake data plane: whatever the source staged last."""

  def __init__(self):
    self.pattern: Optional[list[float]] = None


class FakeSource:
  """Trainer side. Synchronizer state is per round: fresh ports, fresh data."""

  def __init__(
      self,
      worker_id: str,
      wire: Wire,
      log: list[str],
      hosts: int = 1,
      variables: Sequence[weight_sync.TensorMetadata] = (),
      prepare_delay: float = 0.0,
      transport_mode: Optional[str] = None,
  ):
    self._info = datatypes.WorkerInfo(
        worker_id=worker_id, roles=frozenset({datatypes.Role.ACTOR.value})
    )
    self._wire = wire
    self._log = log
    self._hosts = hosts
    self._variables = tuple(variables)
    self._transport_mode = transport_mode
    self.release_gate = None
    self.release_entered = None
    self._prepare_delay = prepare_delay
    self.port = 20000
    self.prepare_calls = 0
    self.release_calls = 0
    self.release_failures_remaining = 0

  def info(self) -> datatypes.WorkerInfo:
    return self._info

  async def prepare_weight_sync(self, sync_request: Any = None, **kwargs):
    del kwargs
    self.prepare_calls += 1
    if self._prepare_delay:
      await asyncio.sleep(self._prepare_delay)
    self.port += 1  # rebind: a snapshot from last round would be stale
    self._wire.pattern = [
        sync_request.policy_version * 1000.0 + i for i in range(4)
    ]
    self._log.append(f"{self._info.worker_id}:prepare")
    return [
        weight_sync.WorkUnitMetadata(
            unit=WorkUnitId(
                job_name=self._info.worker_id, job_replica_id=str(host)
            ),
            shards=(f"10.0.0.1:{self.port + host}",),
            control_plane_rpc_address=f"10.0.0.1:{self.port + host + 500}",
            global_shape=(4,),
            mesh_shape=(1,),
            layout=(0,),
            item_size=4,
            variables=self._variables,
            transport_mode=self._transport_mode,
        )
        for host in range(self._hosts)
    ]

  async def release_weight_sync(self, sync_request: Any = None, **kwargs):
    del sync_request, kwargs
    self._log.append(f"{self._info.worker_id}:release-start")
    if self.release_failures_remaining > 0:
      self.release_failures_remaining -= 1
      raise ConnectionResetError(
          f"{self._info.worker_id}: transient release failure"
      )
    if self.release_gate is not None:
      self.release_entered.set()
      await self.release_gate.wait()
    self.release_calls += 1
    self._log.append(f"{self._info.worker_id}:release")


class FakeDestination:
  """Sampler side, with real staging/serving double-buffer semantics and a
  real `WorkerRoundTracker` behind every phase.

  `fail_on` makes the named phase raise AFTER its partial work, which is the
  dangerous variant: a pre that has already gated admission, an abort that has
  not yet restored serving. `crash_after_publish` raises once between
  publishing and recording -- the crash-consistency window the tracker's
  admit/complete split exists for. `raise_after_complete_once` completes the
  phase fully and then raises -- a lost reply.
  """

  def __init__(
      self,
      worker_id: str,
      log: list[str],
      fail_on: Optional[str] = None,
      variables: Sequence[weight_sync.TensorMetadata] = (),
      global_shape: tuple[int, ...] = (4,),
      item_size: int = 4,
      fail_persistently: bool = False,
      pre_gate: Optional[asyncio.Event] = None,
      pre_await: Optional[asyncio.Event] = None,
      delay_after_phase: Optional[str] = None,
      round_report_override: Optional[Mapping[str, Any]] = None,
      round_report_sequence: Optional[list] = None,
      crash_after_publish: bool = False,
      raise_after_complete_once: Optional[str] = None,
      status_unreachable: bool = False,
      transport_mode: Optional[str] = None,
      auto_h2d: Optional[bool] = None,
  ):
    self._info = datatypes.WorkerInfo(
        worker_id=worker_id, roles=frozenset({datatypes.Role.ROLLOUT.value})
    )
    self._log = log
    self._variables = tuple(variables)
    self._global_shape = global_shape
    self._item_size = item_size
    self._transport_mode = transport_mode
    self._auto_h2d = auto_h2d
    self._fail_on = fail_on
    self._fail_persistently = fail_persistently
    self._failed_once: set[str] = set()
    self._pre_gate = pre_gate
    self._pre_await = pre_await
    self._delay_after_phase = delay_after_phase
    self._round_report_override = round_report_override
    # Consumed one per status query, last entry repeats: models a worker
    # whose answer changes between the coordinator's polls (e.g. a post
    # still running at the first poll, committed by the second).
    self._round_report_sequence = list(round_report_sequence or [])
    self._crash_after_publish = crash_after_publish
    self._crashed_once = False
    self._raise_after_complete_once = raise_after_complete_once
    self._raised_after_complete: set[str] = set()
    self._status_unreachable = status_unreachable

    self.unit = WorkUnitId(job_name=worker_id, job_replica_id="0")
    self.serving: list[float] = [0.0] * 4
    self.staging: Optional[list[float]] = None
    self.host_staging: Optional[list[float]] = None
    self.admitting = True
    self.admitting_at_transfer: Optional[bool] = None
    self.kv_cache = True
    self.bound = False
    self.port = 0
    self.bind_calls = 0
    self.status_calls = 0
    self._port_base = 30000
    self.tracker = weight_sync_coordinator.WorkerRoundTracker()

  def info(self) -> datatypes.WorkerInfo:
    return self._info

  def restart(self) -> None:
    """Simulates a worker restart: ports gone, round state gone."""
    self.bound = False
    self._port_base += 100
    self.host_staging = None
    self.staging = None
    self.tracker = weight_sync_coordinator.WorkerRoundTracker()

  def receive(self, pattern: list[float]) -> None:
    """Called by the fake handler: bytes landing in host staging."""
    self.admitting_at_transfer = self.admitting
    self.host_staging = list(pattern)

  def _maybe_fail(self, phase: str) -> None:
    if self._fail_on == phase:
      if self._fail_persistently or phase not in self._failed_once:
        self._failed_once.add(phase)
        raise RuntimeError(f"{self._info.worker_id} failed at {phase}")

  def _maybe_raise_after_complete(self, phase: str) -> None:
    if (
        self._raise_after_complete_once == phase
        and phase not in self._raised_after_complete
    ):
      self._raised_after_complete.add(phase)
      raise ConnectionResetError(
          f"{self._info.worker_id}: reply lost after {phase}"
      )

  async def _maybe_delay(self, phase: str) -> None:
    if self._delay_after_phase == phase:
      await asyncio.sleep(60)

  async def bind_weight_sync(self):
    if not self.bound:
      self.bind_calls += 1
      self.port = self._port_base + self.bind_calls
      self.bound = True
    self._log.append(f"{self._info.worker_id}:bind")

  async def get_weight_sync_metadata(self):
    self._log.append(f"{self._info.worker_id}:metadata")
    if self._variables:
      return [
          weight_sync.WorkUnitMetadata(
              unit=self.unit,
              shards=(f"10.0.0.2:{self.port}",),
              control_plane_rpc_address=f"10.0.0.2:{self.port + 500}",
              variables=self._variables,
              transport_mode=self._transport_mode,
              auto_h2d=self._auto_h2d,
          )
      ]
    return [
        weight_sync.WorkUnitMetadata(
            unit=self.unit,
            shards=(f"10.0.0.2:{self.port}",),
            control_plane_rpc_address=f"10.0.0.2:{self.port + 500}",
            global_shape=self._global_shape,
            mesh_shape=(1,),
            layout=(0,),
            item_size=self._item_size,
            transport_mode=self._transport_mode,
            auto_h2d=self._auto_h2d,
        )
    ]

  async def pre_weight_sync(self, sync_request: Any = None, **kwargs):
    del kwargs
    self._log.append(f"{self._info.worker_id}:pre")
    if self._pre_gate is not None:
      self._pre_gate.set()
    if not self.tracker.admit(sync_request, "prepared"):
      return  # duplicate delivery of a phase this round already passed
    # Quiesce first, then maybe fail: the dangerous partial state.
    self.admitting = False
    self.kv_cache = False
    self.last_request = sync_request
    self._maybe_fail("pre")
    if self._pre_await is not None:
      await asyncio.wait_for(self._pre_await.wait(), 5)
    self.tracker.complete(sync_request, "prepared")
    await self._maybe_delay("pre")

  async def weight_sync(self, sync_request: Any = None, **kwargs):
    del kwargs
    self._log.append(f"{self._info.worker_id}:sync")
    if not self.tracker.admit(sync_request, "h2d_done"):
      return
    self._maybe_fail("weight_sync")
    assert self.host_staging is not None, "weight_sync before bytes arrived"
    # Staging copy only. The serving copy must survive an abort after this.
    self.staging = list(self.host_staging)
    self.tracker.complete(sync_request, "h2d_done")

  async def post_weight_sync(self, sync_request: Any = None, **kwargs):
    del kwargs
    self._log.append(f"{self._info.worker_id}:post")
    if not self.tracker.admit(sync_request, "committed"):
      return  # already committed this round: duplicate, no-op
    self._maybe_fail("post")
    if self.staging is not None:
      self.serving = self.staging  # atomic publish
      self.staging = None
      self.host_staging = None
    if self._crash_after_publish and not self._crashed_once:
      # Published but crashed before recording: the tracker still says
      # h2d_done, so a retry re-enters here and must converge.
      self._crashed_once = True
      raise RuntimeError(
          f"{self._info.worker_id}: crashed after publish, before recording"
      )
    self.kv_cache = True
    self.admitting = True
    self.tracker.complete(sync_request, "committed")
    self._maybe_raise_after_complete("post")
    await self._maybe_delay("post")

  async def abort_weight_sync(self, sync_request: Any = None, **kwargs):
    del kwargs
    self._log.append(f"{self._info.worker_id}:abort")
    self._maybe_fail("abort")
    if not self.tracker.admit(sync_request, "aborted"):
      return
    self.staging = None
    self.host_staging = None
    self.kv_cache = True
    self.admitting = True
    self.tracker.complete(sync_request, "aborted")

  async def get_weight_sync_status(self):
    self.status_calls += 1
    if self._status_unreachable:
      raise ConnectionResetError(f"{self._info.worker_id}: status unreachable")
    if self._round_report_sequence:
      if len(self._round_report_sequence) > 1:
        return dict(self._round_report_sequence.pop(0))
      return dict(self._round_report_sequence[0])
    if self._round_report_override is not None:
      return dict(self._round_report_override)
    return self.tracker.report()


class FakeHandler(weight_sync.WeightSyncHandler):
  """Records registrations and transfers; moves the wire pattern on transfer."""

  transfers_from_staged_copy = True

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    return weight_sync.WeightSyncMode.IN_MEMORY

  def __init__(self, wire: Wire, log: list[str]):
    self._wire = wire
    self._log = log
    self._destinations: list[FakeDestination] = []
    self.registered: list[weight_sync.WorkUnitMetadata] = []
    self.transfers: list[dict[str, Any]] = []
    self.result_success = True
    self.result_message = ""
    self.raise_on_transfer: Optional[Exception] = None
    self.transfer_delay = 0.0  # blocks the executor thread, like a hung RPC

  def attach(self, *destinations: FakeDestination) -> None:
    self._destinations.extend(destinations)

  def register_work_unit(self, metadata) -> None:
    self.registered.append(metadata)
    self._log.append(f"register:{metadata.unit.job_name}")

  def transfer(
      self, src_units, dst_units, req_id=None, generation=None, **kwargs
  ):
    self._log.append("transfer")
    if self.transfer_delay:
      time.sleep(self.transfer_delay)
    self.transfers.append(
        dict(
            src=list(src_units),
            dst=list(dst_units),
            req_id=req_id,
            generation=generation,
            backend_kwargs=dict(kwargs),
        )
    )
    if self.raise_on_transfer is not None:
      raise self.raise_on_transfer
    if self.result_success:
      assert self._wire.pattern is not None
      for destination in self._destinations:
        if destination.unit in dst_units:
          destination.receive(self._wire.pattern)
    return weight_sync.TransferResult(
        req_id=req_id or "",
        success=self.result_success,
        message=self.result_message,
    )


def expected_pattern(policy_version: int) -> list[float]:
  return [policy_version * 1000.0 + i for i in range(4)]


class CoordinatorTestBase(absltest.TestCase):

  def make(
      self,
      *destinations: FakeDestination,
      sources=None,
      timeouts=None,
      auto_h2d: bool = True,
      first_uuid: int = 1,
      handler: weight_sync.WeightSyncHandler | None = None,
      meter_provider: sdk_metrics.MeterProvider | None = None,
      otel_logger_provider=None,
  ):
    self.log: list[str] = []
    self.wire = Wire()
    if handler is None:
      self.handler = FakeHandler(self.wire, self.log)
      self.handler.attach(*destinations)
    else:
      self.handler = handler
    self.registry = worker_registry.WorkerRegistry()
    if sources is None:
      sources = [FakeSource("trainer", self.wire, self.log)]
    else:
      for s in sources:
        s._wire = self.wire  # pylint: disable=protected-access
        s._log = self.log  # pylint: disable=protected-access
    self.sources = sources
    for source in sources:
      info = self.registry.register(source)
      worker_registry_testing.set_status(
          self.registry, info.worker_id, worker_registry.AdmissionStatus.ACTIVE
      )
    for destination in destinations:
      destination._log = self.log  # pylint: disable=protected-access
      info = self.registry.register(destination)
      worker_registry_testing.set_status(
          self.registry, info.worker_id, worker_registry.AdmissionStatus.ACTIVE
      )
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        controller_id="test-controller",
        first_uuid=first_uuid,
        timeouts=timeouts or FAST_TIMEOUTS,
        auto_h2d=auto_h2d,
        meter_provider=meter_provider,
        otel_logger_provider=otel_logger_provider,
    )
    return self.coordinator

  def sync(self, policy_version=1, **kwargs):
    return asyncio.run(self.coordinator.sync(policy_version, **kwargs))

  def phases(self, worker_id: str) -> list[str]:
    prefix = f"{worker_id}:"
    return [e[len(prefix):] for e in self.log if e.startswith(prefix)]


class SuccessPathTest(CoordinatorTestBase):

  def test_committed_round_delivers_the_bytes(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    result = self.sync(policy_version=3)

    self.assertTrue(result.success)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(dest.serving, expected_pattern(3))
    self.assertTrue(dest.kv_cache)
    self.assertTrue(dest.admitting)

  def test_public_result_exposes_only_neutral_work_unit_ids(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    result = self.sync()

    self.assertIsInstance(result.source_units[0], weight_sync.WorkUnitId)
    self.assertIsInstance(result.destination_units[0], weight_sync.WorkUnitId)
    self.assertNotIn("Raiden", type(result.source_units[0]).__name__)

  def test_coordinator_passes_no_backend_specific_transfer_options(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    self.sync()

    transfer = self.handler.transfers[0]
    self.assertEmpty(transfer["backend_kwargs"])
    self.assertEqual(transfer["generation"], 1)

  def test_phase_order_within_a_round(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    self.sync()

    self.assertEqual(
        self.phases("sampler"),
        ["bind", "metadata", "pre", "sync", "post"],
    )
    # The KV cache must be gone before bytes arrive, the device copy after.
    self.assertLess(self.log.index("sampler:pre"), self.log.index("transfer"))
    self.assertLess(self.log.index("transfer"), self.log.index("sampler:sync"))

  def test_registration_costs_no_downtime(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    self.sync()

    # Both sides register while the destination is still serving.
    register_indices = [
        i for i, e in enumerate(self.log) if e.startswith("register:")
    ]
    self.assertLen(register_indices, 2)
    self.assertLess(max(register_indices), self.log.index("sampler:pre"))

  def test_two_rounds_change_the_weights_twice(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    self.sync(policy_version=1)
    first = list(dest.serving)
    self.sync(policy_version=2)

    self.assertEqual(first, expected_pattern(1))
    self.assertEqual(dest.serving, expected_pattern(2))

  def test_destination_ports_survive_across_rounds(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    self.sync(policy_version=1)
    self.sync(policy_version=2)

    self.assertEqual(dest.bind_calls, 1)
    dst_addrs = {
        m.shards[0] for m in self.handler.registered
        if m.unit.job_name == "sampler"
    }
    self.assertLen(dst_addrs, 1)

  def test_source_metadata_collected_exactly_once_per_round(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    self.sync()

    self.assertEqual(self.sources[0].prepare_calls, 1)
    # The registered endpoints and the ones carried in the request are the
    # same collection, not two snapshots of a rebinding synchronizer.
    registered = [
        m.shards[0] for m in self.handler.registered
        if m.unit.job_name == "trainer"
    ]
    in_request = [
        m.shards[0] for m in dest.last_request.source_metadata
    ]
    self.assertEqual(registered, in_request)

  def test_source_release_runs_on_success(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    self.sync()

    self.assertEqual(self.sources[0].release_calls, 1)

  def test_source_release_retries_on_transient_failure(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.sources[0].release_failures_remaining = 2

    self.sync()

    self.assertEqual(self.sources[0].release_calls, 1)
    self.assertEqual(self.log.count("trainer:release-start"), 3)

  def test_source_release_caps_retries_and_still_commits(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.sources[0].release_failures_remaining = 5

    result = self.sync()

    self.assertTrue(result.success)
    self.assertEqual(self.sources[0].release_calls, 0)
    self.assertEqual(self.log.count("trainer:release-start"), 3)

  def test_source_release_does_not_retry_timeout(self):
    dest = FakeDestination("sampler", [])
    self.make(
        dest,
        timeouts=dataclasses.replace(FAST_TIMEOUTS, release=0.05),
    )

    async def _run():
      self.sources[0].release_gate = asyncio.Event()
      self.sources[0].release_entered = asyncio.Event()
      try:
        return await self.coordinator.sync(policy_version=1)
      finally:
        self.sources[0].release_gate.set()

    result = asyncio.run(_run())

    self.assertTrue(result.success)
    self.assertEqual(self.sources[0].release_calls, 0)
    self.assertEqual(self.log.count("trainer:release-start"), 1)

  def test_fresh_req_id_and_uuid_even_for_the_same_policy_version(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)

    r1 = self.sync(policy_version=5)
    r2 = self.sync(policy_version=5)

    self.assertNotEqual(r1.req_id, r2.req_id)
    self.assertNotEqual(r1.uuid, r2.uuid)
    transfers = self.handler.transfers
    self.assertEqual(
        [t["generation"] for t in transfers], [r1.uuid, r2.uuid]
    )

  def test_destination_phases_run_concurrently(self):
    # Each destination's pre waits for the other's to have started; serial
    # execution deadlocks here, concurrent execution sails through. The
    # events are created inside the running loop (3.9 binds them to one).
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [])
    coordinator = self.make(d1, d2)

    async def scenario():
      started_1, started_2 = asyncio.Event(), asyncio.Event()
      d1._pre_gate, d1._pre_await = started_1, started_2  # pylint: disable=protected-access
      d2._pre_gate, d2._pre_await = started_2, started_1  # pylint: disable=protected-access
      return await coordinator.sync(1)

    result = asyncio.run(scenario())

    self.assertTrue(result.success)


class MultiHostAndVariablesTest(CoordinatorTestBase):

  def test_multi_host_source_registers_one_unit_per_host(self):
    dest = FakeDestination("sampler", [])
    wire = Wire()
    source = FakeSource("trainer", wire, [], hosts=3)
    self.make(dest, sources=[source])

    result = self.sync()

    self.assertLen(result.source_units, 3)
    self.assertEqual(
        sorted(u.job_replica_id for u in result.source_units),
        ["0", "1", "2"],
    )
    self.assertLen(self.handler.transfers[0]["src"], 3)
    trainer_regs = [
        m for m in self.handler.registered if m.unit.job_name == "trainer"
    ]
    self.assertLen(trainer_regs, 3)

  def test_variables_manifest_travels_to_registration(self):
    variables = (
        weight_sync.TensorMetadata(
            name="w", shape=(8, 4), mesh_shape=(1, 1), layout=(1, 0),
            item_size=4, layer_idx=0,
        ),
        weight_sync.TensorMetadata(
            name="b", shape=(4,), mesh_shape=(1,), layout=(0,),
            item_size=2, layer_idx=1,
        ),
    )
    # Both sides carry the SAME manifest: the preflight enforces exactly
    # the symmetry the controller's name pairing depends on.
    dest = FakeDestination("sampler", [], variables=variables)
    wire = Wire()
    source = FakeSource("trainer", wire, [], variables=variables)
    self.make(dest, sources=[source])

    self.sync()

    trainer_reg = next(
        m for m in self.handler.registered if m.unit.job_name == "trainer"
    )
    self.assertEqual(
        [(v.name, v.shape, v.item_size) for v in trainer_reg.variables],
        [("w", (8, 4), 4), ("b", (4,), 2)],
    )


class ManifestPreflightTest(CoordinatorTestBase):
  """The controller pairs variables by exact name and silently skips
  mismatches; the preflight turns that silent loss into a loud, zero-cost
  failure BEFORE any destination is quiesced."""

  def test_name_mismatch_fails_before_any_downtime(self):
    variables = (
        weight_sync.TensorMetadata(
            name="w", shape=(4,), mesh_shape=(1,), layout=(0,), item_size=4
        ),
    )
    dest = FakeDestination("sampler", [], variables=variables)
    self.make(dest)  # source registers single-tensor under its data_name

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertTrue(
        any("preflight" in f for f in ctx.exception.result.failures)
    )
    # No quiesce happened, so nothing to roll back and no poison.
    self.assertNotIn("pre", self.phases("sampler"))
    self.assertNotIn("abort", self.phases("sampler"))
    self.assertIsNone(self.coordinator.poisoned)

  def test_failure_log_shows_both_manifests(self):
    """Verifies failure logs sample both manifests on mismatch.

    WeightSyncError renders only its outer message, and the problem list is
    name-sorted, so a naming-convention mismatch shows one side unless the log
    samples both.
    """

    def var(name):
      return weight_sync.TensorMetadata(
          name=name, shape=(4,), mesh_shape=(1,), layout=(0,), item_size=4
      )

    dest = FakeDestination("sampler", [], variables=(var("rollout_w"),))
    source = FakeSource("trainer", Wire(), [], variables=(var("trainer_w"),))
    self.make(dest, sources=[source])

    with self.assertLogs(level="ERROR") as logs:
      with self.assertRaises(WeightSyncError):
        self.sync()

    blob = "\n".join(logs.output)
    self.assertIn("manifest preflight failed", blob)
    self.assertIn("trainer_w", blob)
    self.assertIn("rollout_w", blob)

  def test_shape_mismatch_fails_before_any_downtime(self):
    dest = FakeDestination("sampler", [], global_shape=(8,))
    self.make(dest)  # source's global shape is (4,)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertTrue(
        any("shape" in f for f in ctx.exception.result.failures)
    )
    self.assertNotIn("pre", self.phases("sampler"))
    # Source staging is still released on this exit path.
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_asymmetric_transport_mode_ffi_to_basic_succeeds(self):
    dest = FakeDestination("sampler", [], transport_mode="basic")
    source = FakeSource("trainer", Wire(), [], transport_mode="ffi")
    self.make(dest, sources=[source])

    result = self.sync()
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(self.sources[0].release_calls, 1)


class FailurePathTest(CoordinatorTestBase):

  def assert_serving_old_weights(self, dest: FakeDestination):
    self.assertEqual(dest.serving, [0.0] * 4)
    self.assertTrue(dest.kv_cache)
    self.assertTrue(dest.admitting)
    self.assertIsNone(dest.staging)

  def test_failed_transfer_aborts_and_restores_serving(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.handler.result_success = False
    self.handler.result_message = "planner produced no chunks"

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertIn("abort", self.phases("sampler"))
    self.assertNotIn("sync", self.phases("sampler"))
    self.assert_serving_old_weights(dest)

  def test_transfer_raising_still_rolls_back(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.handler.raise_on_transfer = RuntimeError("controller unreachable")

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assert_serving_old_weights(dest)

  def test_partial_pre_failure_aborts_every_attempted_destination(self):
    # s2 raises AFTER gating admission: the dangerous partial state. Both
    # destinations were attempted, so both must be rolled back.
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [], fail_on="pre", fail_persistently=True)
    self.make(d1, d2)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertIn("abort", self.phases("s1"))
    self.assertIn("abort", self.phases("s2"))
    self.assertTrue(d2.admitting)  # the abort un-stranded it

  def test_h2d_failure_aborts_all_and_serving_survives(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [])
    self.make(d1, d2)
    self.sync(policy_version=1)  # a committed baseline
    baseline = list(d1.serving)
    d2._fail_on = "weight_sync"  # pylint: disable=protected-access
    d2._fail_persistently = True  # pylint: disable=protected-access

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=2)

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    # d1's H2D succeeded into staging, but staging-only means rollback is
    # still clean: serving never moved.
    self.assertEqual(d1.serving, baseline)
    self.assertEqual(d2.serving, baseline)

  def test_post_partial_failure_is_partially_committed_not_aborted(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [], fail_on="post", fail_persistently=True)
    self.make(d1, d2)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=4)

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.PARTIALLY_COMMITTED)
    # Version consistency: d1 serves the new version, d2 the old one.
    self.assertEqual(d1.serving, expected_pattern(4))
    self.assertEqual(d2.serving, [0.0] * 4)
    # Health is a separate axis and must not be papered over: d2 is not
    # "serving the old version", it is DOWN -- post failed before restoring
    # admission and the KV cache.
    self.assertFalse(d2.admitting)
    self.assertFalse(d2.kv_cache)
    d2_report = next(w for w in result.workers if w.worker_id == "s2")
    self.assertTrue(d2_report.needs_restart)
    # A mixed-version fleet must poison the coordinator: the next round could
    # compound the damage.
    self.assertIsNotNone(self.coordinator.poisoned)
    with self.assertRaisesRegex(RuntimeError, "poisoned"):
      self.sync(policy_version=5)
    self.coordinator.reset_after_recovery()
    self.assertIsNone(self.coordinator.poisoned)

  def test_post_transient_failure_is_retried_to_commit(self):
    dest = FakeDestination("sampler", [], fail_on="post",
                           fail_persistently=False)
    self.make(dest)

    result = self.sync(policy_version=4)

    self.assertTrue(result.success)
    self.assertEqual(dest.serving, expected_pattern(4))

  def test_post_failing_everywhere_rolls_back_uniformly(self):
    d1 = FakeDestination("s1", [], fail_on="post", fail_persistently=True)
    d2 = FakeDestination("s2", [], fail_on="post", fail_persistently=True)
    self.make(d1, d2)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assert_serving_old_weights(d1)
    self.assert_serving_old_weights(d2)

  def test_abort_failure_is_not_reported_as_a_clean_abort(self):
    dest = FakeDestination("sampler", [], fail_on="abort",
                           fail_persistently=True)
    self.make(dest)
    self.handler.result_success = False

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(
        ctx.exception.result.state, RoundState.FAILED_NEEDS_RESTART
    )

  def test_source_release_runs_on_the_failure_path_too(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.handler.result_success = False

    with self.assertRaises(WeightSyncError):
      self.sync()

    self.assertEqual(self.sources[0].release_calls, 1)


class RoundIdentityTest(CoordinatorTestBase):

  def test_policy_version_must_not_regress(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.sync(policy_version=5)

    with self.assertRaisesRegex(ValueError, "regresses"):
      self.sync(policy_version=4)

  def test_retrying_the_same_version_is_allowed(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.sync(policy_version=5)

    result = self.sync(policy_version=5)

    self.assertTrue(result.success)

  def test_rounds_are_single_flight(self):
    dest = FakeDestination("sampler", [])
    coordinator = self.make(dest)

    async def scenario():
      gate = asyncio.Event()
      dest._pre_await = gate  # pylint: disable=protected-access
      task = asyncio.ensure_future(
          coordinator.sync(1)
      )
      for _ in range(50):
        await asyncio.sleep(0)
        if "sampler:pre" in self.log:
          break
      with self.assertRaisesRegex(RuntimeError, "already in flight"):
        await coordinator.sync(2)
      gate.set()
      return await task

    result = asyncio.run(scenario())
    self.assertTrue(result.success)

  def test_worker_restart_gets_fresh_ports_registered(self):
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.sync(policy_version=1)
    old_addr = next(
        m.shards[0] for m in self.handler.registered
        if m.unit.job_name == "sampler"
    )

    dest.restart()
    self.sync(policy_version=2)

    new_addr = [
        m.shards[0] for m in self.handler.registered
        if m.unit.job_name == "sampler"
    ][-1]
    self.assertNotEqual(old_addr, new_addr)
    self.assertEqual(dest.bind_calls, 2)
    self.assertEqual(dest.serving, expected_pattern(2))


class TimeoutReconciliationTest(CoordinatorTestBase):

  def test_lost_reply_with_completed_work_counts_as_success(self):
    # pre records its round state and then never returns; the coordinator's
    # deadline fires, it asks the worker, the worker says "prepared" for this
    # (req_id, uuid), and the round proceeds.
    dest = FakeDestination("sampler", [], delay_after_phase="pre")
    self.make(
        dest,
        timeouts=dataclasses.replace(FAST_TIMEOUTS, pre=0.05),
    )

    result = self.sync()

    self.assertTrue(result.success)

  def test_stale_round_report_does_not_count(self):
    # The worker answers the status query with a different round's identity;
    # that must not be mistaken for this round's completion.
    dest = FakeDestination(
        "sampler",
        [],
        delay_after_phase="pre",
        round_report_override={
            "req_id": "someone-elses-round", "uuid": 999,
            "phase": "prepared", "policy_version": 0,
        },
    )
    self.make(
        dest,
        timeouts=dataclasses.replace(FAST_TIMEOUTS, pre=0.05),
    )

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)


class ProtocolRejectionTest(CoordinatorTestBase):

  def test_source_without_the_protocol_is_rejected(self):
    class Bare:
      def info(self):
        return datatypes.WorkerInfo(
            worker_id="bare", roles=frozenset({datatypes.Role.ACTOR.value})
        )

    dest = FakeDestination("sampler", [])
    registry = worker_registry.WorkerRegistry()
    registry.register(Bare())
    registry.register(dest)
    for wid in registry.worker_ids():
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )
    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry, handler=FakeHandler(Wire(), []),
        timeouts=FAST_TIMEOUTS,
    )

    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(coordinator.sync(1))

    self.assertTrue(
        any("prepare_weight_sync" in f for f in ctx.exception.result.failures)
    )

  def test_destination_missing_the_lifecycle_is_rejected(self):
    class MetadataOnly:
      def info(self):
        return datatypes.WorkerInfo(
            worker_id="half", roles=frozenset({datatypes.Role.ROLLOUT.value})
        )

      async def get_weight_sync_metadata(self):
        return []

    wire = Wire()
    registry = worker_registry.WorkerRegistry()
    registry.register(FakeSource("trainer", wire, []))
    registry.register(MetadataOnly())
    for wid in registry.worker_ids():
      worker_registry_testing.set_status(
          registry, wid, worker_registry.AdmissionStatus.ACTIVE
      )
    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry, handler=FakeHandler(wire, []),
        timeouts=FAST_TIMEOUTS,
    )

    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(coordinator.sync(1))

    self.assertTrue(
        any("bind_weight_sync" in f for f in ctx.exception.result.failures)
    )

  def test_missing_role_is_reported(self):
    wire = Wire()
    registry = worker_registry.WorkerRegistry()
    registry.register(FakeSource("trainer", wire, []))
    worker_registry_testing.set_status(
        registry, "trainer", worker_registry.AdmissionStatus.ACTIVE
    )
    coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=registry, handler=FakeHandler(wire, []),
        timeouts=FAST_TIMEOUTS,
    )

    with self.assertRaisesRegex(ValueError, "no workers registered"):
      asyncio.run(coordinator.sync(1))


def make_request(uuid: int, req_id: str = "r", policy_version: int = 1):
  return datatypes.WeightSyncRequest(
      policy_version=policy_version,
      extra_config={"req_id": req_id, "uuid": uuid},
  )


class WorkerRoundTrackerTest(absltest.TestCase):
  """The worker-side state machine, tested directly."""

  def setUp(self):
    super().setUp()
    self.tracker = weight_sync_coordinator.WorkerRoundTracker()

  def test_duplicate_phase_is_a_no_op(self):
    r = make_request(uuid=1)
    self.assertTrue(self.tracker.admit(r, "prepared"))
    self.tracker.complete(r, "prepared")
    self.assertFalse(self.tracker.admit(r, "prepared"))

  def test_stale_round_is_rejected(self):
    self.tracker.admit(make_request(uuid=2), "prepared")
    with self.assertRaises(weight_sync_coordinator.StaleRoundError):
      self.tracker.admit(make_request(uuid=1), "prepared")

  def test_newer_round_supersedes(self):
    r1, r2 = make_request(uuid=1), make_request(uuid=2)
    self.tracker.admit(r1, "prepared")
    self.tracker.complete(r1, "prepared")
    self.assertTrue(self.tracker.admit(r2, "prepared"))
    self.assertEqual(self.tracker.report()["uuid"], 2)

  def test_future_uuid_arriving_as_h2d_done_is_rejected(self):
    # A stray weight_sync (a duplicate, a late post from a round the
    # coordinator abandoned) must not become this worker's round: it would
    # raise the high-water mark past rounds still legitimately coming.
    r = make_request(uuid=5, req_id="round-5", policy_version=2)
    self.tracker.admit(r, "prepared")
    self.tracker.complete(r, "prepared")
    before = self.tracker.report()

    with self.assertRaisesRegex(
        weight_sync_coordinator.StaleRoundError, "cannot open a round"
    ):
      self.tracker.admit(
          make_request(uuid=9, req_id="stray", policy_version=4), "h2d_done"
      )

    self.assertEqual(self.tracker.report(), before)

  def test_future_uuid_arriving_as_committed_is_rejected(self):
    r = make_request(uuid=5, req_id="round-5", policy_version=2)
    self.tracker.admit(r, "prepared")
    self.tracker.complete(r, "prepared")
    before = self.tracker.report()

    with self.assertRaisesRegex(
        weight_sync_coordinator.StaleRoundError, "cannot open a round"
    ):
      self.tracker.admit(
          make_request(uuid=9, req_id="stray", policy_version=4), "committed"
      )

    self.assertEqual(self.tracker.report(), before)

  def test_smaller_real_round_survives_a_future_uuid_stray(self):
    # The damage the rejection prevents: had the stray been admitted, uuid 6
    # would be stale on this worker forever and no round could reach it again.
    r5 = make_request(uuid=5, req_id="round-5", policy_version=2)
    self.tracker.admit(r5, "prepared")
    self.tracker.complete(r5, "prepared")
    with self.assertRaises(weight_sync_coordinator.StaleRoundError):
      self.tracker.admit(make_request(uuid=9, req_id="stray"), "h2d_done")

    r6 = make_request(uuid=6, req_id="round-6", policy_version=3)
    for phase in ("prepared", "h2d_done", "committed"):
      self.assertTrue(self.tracker.admit(r6, phase))
      self.tracker.complete(r6, phase)

    self.assertEqual(
        self.tracker.report(),
        {
            "req_id": "round-6",
            "uuid": 6,
            "phase": "committed",
            "policy_version": 3,
        },
    )

  def test_new_round_may_open_as_aborted(self):
    # A cancellation can beat pre to the worker; refusing it would strand a
    # round nobody can close.
    r = make_request(uuid=4, req_id="cancelled")
    self.assertTrue(self.tracker.admit(r, "aborted"))
    self.tracker.complete(r, "aborted")
    self.assertEqual(self.tracker.report()["uuid"], 4)
    self.assertEqual(self.tracker.report()["phase"], "aborted")

  def test_sentinel_uuid_cannot_open_a_round_either(self):
    # A fresh tracker sits at uuid -1, and the staleness and key-reuse guards
    # are both conditioned on a round existing, so an incoming uuid of -1
    # would otherwise slip past every check -- publishing whatever is in
    # staging and reporting a committed round with no req_id at all. A
    # proto default or a high-water mark read from an empty checkpoint is
    # all it takes to produce one.
    r = make_request(uuid=-1, req_id="")
    with self.assertRaises(weight_sync_coordinator.StaleRoundError):
      self.tracker.admit(r, "committed")
    report = self.tracker.report()
    self.assertEqual(report["phase"], "idle")
    self.assertIsNone(report["req_id"])
    # And the real round that follows still opens normally.
    real = make_request(uuid=1, req_id="round-1")
    self.assertTrue(self.tracker.admit(real, "prepared"))

  def test_complete_for_a_different_round_is_rejected(self):
    self.tracker.admit(make_request(uuid=3), "prepared")
    with self.assertRaises(weight_sync_coordinator.StaleRoundError):
      self.tracker.complete(make_request(uuid=2), "prepared")

  def test_same_uuid_different_req_id_is_rejected(self):
    # A round key must never be reused: the same uuid arriving under another
    # req_id is a protocol violation, not a duplicate delivery.
    self.tracker.admit(make_request(uuid=7, req_id="round-a"), "prepared")
    with self.assertRaises(weight_sync_coordinator.StaleRoundError):
      self.tracker.admit(make_request(uuid=7, req_id="round-b"), "prepared")

  def test_commit_after_abort_is_refused(self):
    # The staging this round would publish was already discarded; committing
    # it must fail loudly, not no-op into a phantom publish.
    r = make_request(uuid=1)
    self.assertTrue(self.tracker.admit(r, "aborted"))
    self.tracker.complete(r, "aborted")
    with self.assertRaises(weight_sync_coordinator.StaleRoundError):
      self.tracker.admit(r, "committed")

  def test_abort_after_commit_is_a_no_op(self):
    # The publish stands; a late abort must not undo it.
    r = make_request(uuid=1)
    self.tracker.admit(r, "prepared")  # only a pre opens the round
    self.tracker.complete(r, "prepared")
    self.assertTrue(self.tracker.admit(r, "committed"))
    self.tracker.complete(r, "committed")
    self.assertFalse(self.tracker.admit(r, "aborted"))
    self.assertEqual(self.tracker.report()["phase"], "committed")

  def test_crash_window_reports_the_previous_phase(self):
    # admit/complete are split so a crash between work and record is visible:
    # the report still says the previous phase, which is what tells the
    # coordinator to retry.
    r = make_request(uuid=1)
    self.tracker.admit(r, "prepared")
    self.tracker.complete(r, "prepared")
    self.assertTrue(self.tracker.admit(r, "h2d_done"))
    # crash here: no complete
    self.assertEqual(self.tracker.report()["phase"], "prepared")
    self.assertTrue(self.tracker.admit(r, "h2d_done"))  # retry re-enters


class WorkerIdempotencyTest(absltest.TestCase):
  """The fakes carry the tracker, so duplicates and stale RPCs behave."""

  def test_duplicate_post_after_commit_is_a_no_op(self):
    dest = FakeDestination("s", [])
    r = make_request(uuid=1, policy_version=3)

    async def scenario():
      await dest.pre_weight_sync(r)
      dest.receive([3000.0, 3001.0, 3002.0, 3003.0])
      await dest.weight_sync(r)
      await dest.post_weight_sync(r)
      before = list(dest.serving)
      await dest.post_weight_sync(r)  # duplicate delivery
      return before

    before = asyncio.run(scenario())
    self.assertEqual(dest.serving, before)
    self.assertTrue(dest.admitting)

  def test_worker_rejects_a_stale_round_rpc(self):
    dest = FakeDestination("s", [])

    async def scenario():
      await dest.pre_weight_sync(make_request(uuid=5))
      with self.assertRaises(weight_sync_coordinator.StaleRoundError):
        await dest.pre_weight_sync(make_request(uuid=4))

    asyncio.run(scenario())


class PostReconciliationTest(CoordinatorTestBase):
  """A failed post RPC is not a failed publish until the worker says so."""

  def test_post_reply_lost_to_timeout_still_commits(self):
    dest = FakeDestination("sampler", [], delay_after_phase="post")
    self.make(
        dest, timeouts=dataclasses.replace(FAST_TIMEOUTS, post=0.05)
    )

    result = self.sync(policy_version=7)

    self.assertTrue(result.success)
    self.assertEqual(dest.serving, expected_pattern(7))

  def test_post_reply_lost_to_connection_error_still_commits(self):
    # Not a timeout: the RPC layer raised after the work was done. The
    # reconciliation must run for ANY failure, not only TimeoutError.
    dest = FakeDestination("sampler", [], raise_after_complete_once="post")
    self.make(dest)

    result = self.sync(policy_version=7)

    self.assertTrue(result.success)
    self.assertEqual(dest.serving, expected_pattern(7))

  def test_crash_between_publish_and_record_converges_on_retry(self):
    # The worker publishes, crashes before recording, and reports h2d_done.
    # The retry must re-enter an idempotent post and converge to committed
    # without double-applying.
    dest = FakeDestination("sampler", [], crash_after_publish=True)
    self.make(dest)

    result = self.sync(policy_version=9)

    self.assertTrue(result.success)
    self.assertEqual(dest.serving, expected_pattern(9))
    self.assertTrue(dest.admitting)
    self.assertTrue(dest.kv_cache)

  def test_unknown_post_state_is_failed_needs_restart_and_never_aborted(self):
    # s2's post fails AND its status query is unreachable. Nothing can be
    # inferred -- including that it did NOT publish -- so aborting it could
    # roll back a publish that happened. It gets needs_restart, not an abort.
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination(
        "s2", [], fail_on="post", fail_persistently=True,
        status_unreachable=True,
    )
    self.make(d1, d2)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=4)

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.FAILED_NEEDS_RESTART)
    self.assertNotIn("abort", self.phases("s2"))
    d2_report = next(w for w in result.workers if w.worker_id == "s2")
    self.assertTrue(d2_report.needs_restart)
    self.assertEqual(d2_report.phase, "unknown")
    self.assertIsNotNone(self.coordinator.poisoned)

  def test_post_retry_unknown_state_is_needs_restart_not_aborted(self):
    # The worker was POSITIVELY h2d_done before the retry, but its
    # post-retry classification query answers with a different round's
    # identity. Nothing can be inferred anymore -- including that it did not
    # publish in between -- so it must join the unknown bucket
    # (needs_restart, never aborted), not still_failed, whose
    # committed_count==0 path would abort it.
    key = {"req_id": "wsync-v1-r0", "uuid": 1, "policy_version": 1}
    dest = FakeDestination(
        "sampler",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_sequence=[
            dict(key, phase="h2d_done"),  # _call_phase reconcile, 1st post
            dict(key, phase="h2d_done"),  # classification -> retryable
            dict(key, phase="h2d_done"),  # _call_phase reconcile, retry
            {"req_id": "someone-elses-round", "uuid": 999,
             "phase": "prepared", "policy_version": 0},  # retry classify
        ],
    )
    self.make(dest)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.FAILED_NEEDS_RESTART)
    self.assertNotIn("abort", self.phases("sampler"))
    report = next(w for w in result.workers if w.worker_id == "sampler")
    self.assertTrue(report.needs_restart)
    self.assertIsNotNone(self.coordinator.poisoned)


class TransferTimeoutTest(CoordinatorTestBase):

  def test_timed_out_transfer_parks_unknown_and_touches_nothing(self):
    dest = FakeDestination("sampler", [])
    self.make(
        dest,
        timeouts=dataclasses.replace(FAST_TIMEOUTS, transfer=0.05),
    )
    self.handler.transfer_delay = 0.4  # the executor thread outlives the wait

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(
        ctx.exception.result.state, RoundState.UNKNOWN_TRANSFER_STATE
    )
    # The thread may still be writing: aborting would discard buffers in use,
    # releasing source staging would pull memory out from under it.
    self.assertNotIn("abort", self.phases("sampler"))
    self.assertEqual(self.sources[0].release_calls, 0)
    self.assertIsNotNone(self.coordinator.poisoned)

    # Recovery is explicit: reset, then a fresh round works.
    self.handler.transfer_delay = 0.0
    self.coordinator.reset_after_recovery()
    result = self.sync(policy_version=2)
    self.assertTrue(result.success)


class TransferOutcomeUnknownTest(CoordinatorTestBase):

  def test_outcome_unknown_parks_unknown_and_touches_nothing(self):
    # The transport's RPC timed out client-side: the reply is lost and the
    # controller may still be executing the transfer. Same treatment as the
    # coordinator's own transfer deadline -- never the rollback branch.
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.handler.raise_on_transfer = weight_sync.TransferOutcomeUnknownError(
        "coordinate_transfer timed out client-side"
    )

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(
        ctx.exception.result.state, RoundState.UNKNOWN_TRANSFER_STATE
    )
    self.assertNotIn("abort", self.phases("sampler"))
    self.assertEqual(self.sources[0].release_calls, 0)
    self.assertIsNotNone(self.coordinator.poisoned)


class CancellationTest(CoordinatorTestBase):

  def test_cancelled_round_still_rolls_destinations_back(self):
    dest = FakeDestination("sampler", [])
    coordinator = self.make(dest)

    async def scenario():
      started = asyncio.Event()  # set at pre entry
      gate = asyncio.Event()  # never set: pre blocks until cancelled
      dest._pre_gate = started  # pylint: disable=protected-access
      dest._pre_await = gate  # pylint: disable=protected-access
      task = asyncio.ensure_future(
          coordinator.sync(1)
      )
      # Event-driven, not a capped yield loop: registration runs through the
      # executor, and on a slow machine a fixed number of bare yields can
      # expire before pre begins -- cancelling pre-quiesce, where there is
      # nothing to roll back and the abort assertion has no subject.
      await asyncio.wait_for(started.wait(), 10)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(scenario())

    # The quiesced destination must not be stranded: the rollback is shielded
    # from the cancellation and actually runs.
    self.assertIn("abort", self.phases("sampler"))
    self.assertTrue(dest.admitting)
    self.assertTrue(dest.kv_cache)

  def test_cancel_during_release_waits_for_it_to_finish(self):
    # The release is shielded so a cancel cannot kill it -- but shielding
    # alone lets the AWAITING coroutine leave immediately, so the release
    # runs on behind a round the caller already considers over. It would
    # then overlap the next round's prepare, or a close() that frees the
    # staging it is still reading.
    dest = FakeDestination("sampler", [])
    coordinator = self.make(dest)
    source = self.sources[0]
    source.release_gate = None  # set inside the loop below

    async def scenario():
      source.release_gate = asyncio.Event()
      source.release_entered = asyncio.Event()
      task = asyncio.ensure_future(
          coordinator.sync(1)
      )
      await asyncio.wait_for(source.release_entered.wait(), 10)
      task.cancel()
      # The cancellation must NOT come back while the release is still open.
      with self.assertRaises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(task), 0.3)
      source.release_gate.set()
      with self.assertRaises(asyncio.CancelledError):
        await task
      # And it finished before the caller was let go.
      self.assertEqual(source.release_calls, 1)
      self.assertIn("trainer:release", self.log)

    asyncio.run(scenario())

  def test_cancelled_round_with_failed_rollback_poisons(self):
    # The shielded rollback's OUTCOME must not be dropped: an abort failure
    # during a cancelled round leaves a possibly-unserving worker, and the
    # coordinator must poison rather than report poisoned=None.
    dest = FakeDestination(
        "sampler", [], fail_on="abort", fail_persistently=True
    )
    coordinator = self.make(dest)

    async def scenario():
      started = asyncio.Event()
      gate = asyncio.Event()  # never set: pre blocks until cancelled
      dest._pre_gate = started  # pylint: disable=protected-access
      dest._pre_await = gate  # pylint: disable=protected-access
      task = asyncio.ensure_future(
          coordinator.sync(1)
      )
      await asyncio.wait_for(started.wait(), 10)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(scenario())

    self.assertIsNotNone(self.coordinator.poisoned)

  def test_cancel_during_transfer_parks_unknown_and_touches_nothing(self):
    # Cancellation cannot reach the executor thread running the blocking
    # transfer. Treating a mid-transfer cancel like a normal mid-round cancel
    # would abort destinations and release source staging while the thread
    # may still be writing into them; it must get the timeout treatment.
    dest = FakeDestination("sampler", [])
    self.make(dest)
    self.handler.transfer_delay = 2.0

    async def scenario():
      task = asyncio.ensure_future(
          self.coordinator.sync(1)
      )
      while "transfer" not in self.log:
        await asyncio.sleep(0.01)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(scenario())

    self.assertNotIn("abort", self.phases("sampler"))
    self.assertEqual(self.sources[0].release_calls, 0)
    self.assertIsNotNone(self.coordinator.poisoned)

  def test_cancel_during_post_with_split_fleet_poisons_partial(self):
    # Cancel lands while post RPCs are in flight: one worker already
    # committed (its RPC reply is just slow), one did not. The SAME policy
    # as the normal path applies: with a commit present, the h2d_done
    # worker is NOT aborted -- reopening it on the old policy would serve
    # mixed versions next to the committed worker. It stays quiesced
    # (fail closed) and the coordinator poisons.
    dest_a = FakeDestination("sampler-a", [], delay_after_phase="post")
    dest_b = FakeDestination(
        "sampler-b", [], fail_on="post", fail_persistently=True
    )
    self.make(dest_a, dest_b)

    async def scenario():
      task = asyncio.ensure_future(
          self.coordinator.sync(1)
      )
      while not (
          "sampler-a:post" in self.log and "sampler-b:post" in self.log
      ):
        await asyncio.sleep(0.01)
      await asyncio.sleep(0.1)  # let B's failure reconcile; A still hangs
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(scenario())

    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertNotIn("abort", self.phases("sampler-a"))  # publish stands
    self.assertNotIn("abort", self.phases("sampler-b"))  # fail closed: DOWN
    self.assertEqual(dest_a.serving, expected_pattern(1))
    self.assertFalse(dest_b.admitting)  # quiesced, not serving old weights

  def test_cancel_during_post_with_unknown_worker_never_aborts_it(self):
    # Same cancellation window, but one worker's status answers with a
    # different round's identity: unknown. Coarse bucketing would abort
    # everything not reporting committed -- including unknown, which could
    # roll back a publish that actually happened. Unknown is never aborted,
    # on this path like every other.
    dest_a = FakeDestination("sampler-a", [], delay_after_phase="post")
    dest_b = FakeDestination(
        "sampler-b",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_override={
            "req_id": "someone-elses-round", "uuid": 999,
            "phase": "prepared", "policy_version": 0,
        },
    )
    self.make(dest_a, dest_b)

    async def scenario():
      task = asyncio.ensure_future(
          self.coordinator.sync(1)
      )
      while not (
          "sampler-a:post" in self.log and "sampler-b:post" in self.log
      ):
        await asyncio.sleep(0.01)
      await asyncio.sleep(0.1)  # let B's failure reconcile; A still hangs
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(scenario())

    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertNotIn("abort", self.phases("sampler-b"))  # unknown: hands off
    self.assertNotIn("abort", self.phases("sampler-a"))  # publish stands
    self.assertEqual(dest_a.serving, expected_pattern(1))
    # Same precedence as the normal path: an unknown worker outranks the
    # version split, so this is needs-restart and not partially_committed.
    self.assertIn("failed_needs_restart", self.coordinator.poisoned)

  def test_cancel_during_registration_waits_for_all_registrations(self):
    # A cancel cannot stop the registration executor threads, only orphan
    # them -- and an orphaned registration landing AFTER the next round
    # re-registers the same unit would overwrite fresh ports/layout with
    # this round's stale ones. The shield must hold the cancellation until
    # every registration has actually settled.
    dest = FakeDestination("sampler", [])
    self.make(dest)
    entered = threading.Event()
    release = threading.Event()
    settled: list[str] = []
    original = self.handler.register_work_unit

    def slow_register(metadata):
      entered.set()
      release.wait(timeout=10)
      original(metadata)
      settled.append(metadata.unit.job_name)

    self.handler.register_work_unit = slow_register

    async def scenario():
      task = asyncio.ensure_future(
          self.coordinator.sync(1)
      )
      while not entered.is_set():
        await asyncio.sleep(0.01)
      task.cancel()
      # The cancellation must NOT resolve while registration threads run.
      with self.assertRaises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(task), 0.3)
      release.set()
      with self.assertRaises(asyncio.CancelledError):
        await task
      self.assertLen(settled, 2)  # source + destination both settled

    asyncio.run(scenario())

  def test_cancel_recovery_rereads_after_abort_and_records_late_commit(self):
    # Classification sees h2d_done, so the worker is aborted -- but its post
    # completed between the classification query and the abort, so the abort
    # is the tracker's no-op over a committed round and the RPC returns
    # cleanly. Without re-reading the report, the recovery would end with an
    # actually-committed fleet: version unrecorded and nothing poisoned.
    key = {"req_id": "wsync-v1-r0", "uuid": 1, "policy_version": 1}
    dest = FakeDestination(
        "sampler",
        [],
        delay_after_phase="post",  # post body completes; the reply hangs
        round_report_sequence=[
            dict(key, phase="h2d_done"),  # classification: abort candidate
            dict(key, phase="committed"),  # re-read after the clean abort
        ],
    )
    self.make(dest)

    async def scenario():
      task = asyncio.ensure_future(
          self.coordinator.sync(1)
      )
      while "sampler:post" not in self.log:
        await asyncio.sleep(0.01)
      await asyncio.sleep(0.05)  # let the post body complete; reply hangs
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(scenario())

    # The publish survived (the abort no-opped) and the re-read saw it:
    # the committed version must be recorded exactly like the direct
    # all-committed case.
    self.assertEqual(dest.serving, expected_pattern(1))
    self.assertEqual(self.coordinator.last_committed_version, 1)
    self.assertIsNone(self.coordinator.poisoned)

  def test_cancel_during_post_when_all_committed_records_the_version(self):
    # Same window, but every worker committed: the cancel lost the result,
    # not the round. Nothing is aborted, nothing poisons, and the committed
    # version is recorded so the next round's regression guard is truthful.
    dest = FakeDestination("sampler", [], delay_after_phase="post")
    self.make(dest)

    async def scenario():
      task = asyncio.ensure_future(
          self.coordinator.sync(3)
      )
      while "sampler:post" not in self.log:
        await asyncio.sleep(0.01)
      await asyncio.sleep(0.05)  # let the post body complete; reply hangs
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(scenario())

    self.assertIsNone(self.coordinator.poisoned)
    self.assertNotIn("abort", self.phases("sampler"))
    self.assertEqual(dest.serving, expected_pattern(3))
    self.assertEqual(self.coordinator.last_committed_version, 3)


class TerminalReconciliationTest(CoordinatorTestBase):
  """The two terminal phases prove opposite things and must not be conflated.

  Both regressions here pass under a rank-based reconciliation ("committed"
  and "aborted" share the terminal rank) and are exactly why the coordinator
  reconciles against explicit per-call accept sets instead.
  """

  def test_post_failure_with_aborted_report_is_not_success(self):
    # The post RPC fails and the worker reports "aborted" for this round: the
    # publish did NOT happen. Mistaking that for a successful post would
    # declare the round committed while the worker serves the old weights.
    dest = FakeDestination(
        "sampler",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_override={
            "req_id": "wsync-v1-r0", "uuid": 1,
            "phase": "aborted", "policy_version": 0,
        },
    )
    self.make(dest)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.ABORTED)
    report = {w.worker_id: w for w in result.workers}["sampler"]
    self.assertEqual(report.phase, "aborted")
    # Alive and consistent on the old weights: a version outcome, not a
    # health problem.
    self.assertFalse(report.needs_restart)

  def test_abort_failure_with_committed_report_is_not_rollback_success(self):
    # Rollback's abort RPC fails and the worker reports "committed": the
    # publish stands and rollback did NOT happen. Mistaking that for a
    # successful abort would report a clean ABORTED round while one worker
    # serves the new weights.
    dest = FakeDestination(
        "sampler",
        [],
        fail_on="abort",
        fail_persistently=True,
        round_report_override={
            "req_id": "wsync-v1-r0", "uuid": 1,
            "phase": "committed", "policy_version": 1,
        },
    )
    self.make(dest)
    self.handler.result_success = False
    self.handler.result_message = "transfer exploded"

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIs(
        ctx.exception.result.state, RoundState.FAILED_NEEDS_RESTART
    )
    self.assertIsNotNone(self.coordinator.poisoned)

  def test_rollback_over_late_commit_is_partial_not_aborted(self):
    # committed_count==0 -> uniform rollback. One worker's post actually
    # published late: its abort no-ops on the committed round and the RPC
    # returns cleanly. A clean abort RPC is not proof of a rollback -- the
    # re-read report says committed, so the round is PARTIALLY_COMMITTED
    # (mixed versions), never a clean ABORTED.
    key = {"req_id": "wsync-v1-r0", "uuid": 1, "policy_version": 1}
    dest_a = FakeDestination(
        "sampler-a",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_sequence=[
            dict(key, phase="h2d_done"),  # _call_phase reconcile, 1st post
            dict(key, phase="h2d_done"),  # classification -> retryable
            dict(key, phase="h2d_done"),  # _call_phase reconcile, retry
            dict(key, phase="h2d_done"),  # retry classify -> still_failed
            dict(key, phase="committed"),  # rollback confirm: published!
        ],
    )
    dest_b = FakeDestination(
        "sampler-b", [], fail_on="post", fail_persistently=True
    )
    self.make(dest_a, dest_b)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.PARTIALLY_COMMITTED)
    self.assertTrue(any("publish stands" in f for f in result.failures))
    self.assertIsNotNone(self.coordinator.poisoned)

  def test_rollback_unconfirmed_after_clean_abort_is_needs_restart(self):
    # Post-path rollback (a commit was possible): the abort RPC returns
    # cleanly but the re-read cannot confirm "aborted" -- it answers with a
    # different round's identity. A clean abort here can be a no-op over a
    # completed publish, so this must NOT be certified ABORTED. (Contrast
    # test_stale_round_report_does_not_count: same flaky report on the PRE
    # path, where no post ever ran, a commit is impossible, and the clean
    # abort alone certifies the rollback.)
    key = {"req_id": "wsync-v1-r0", "uuid": 1, "policy_version": 1}
    dest_a = FakeDestination(
        "sampler-a",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_sequence=[
            dict(key, phase="h2d_done"),  # _call_phase reconcile, 1st post
            dict(key, phase="h2d_done"),  # classification -> retryable
            dict(key, phase="h2d_done"),  # _call_phase reconcile, retry
            dict(key, phase="h2d_done"),  # retry classify -> still_failed
            {"req_id": "someone-elses-round", "uuid": 999,
             "phase": "prepared", "policy_version": 0},  # rollback re-read
        ],
    )
    dest_b = FakeDestination(
        "sampler-b", [], fail_on="post", fail_persistently=True
    )
    self.make(dest_a, dest_b)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.FAILED_NEEDS_RESTART)
    self.assertTrue(any("unconfirmed" in f for f in result.failures))
    self.assertIsNotNone(self.coordinator.poisoned)

  def test_post_failure_with_late_committed_report_is_success(self):
    # A timed-out post can still be executing at _call_phase's first
    # reconciliation poll (worker says h2d_done) and finish before
    # _resolve_post_failures re-polls (worker says committed). That is a
    # successful publish, not an unknown worker: the round must commit, not
    # end FAILED_NEEDS_RESTART with a poisoned coordinator.
    key = {"req_id": "wsync-v1-r0", "uuid": 1, "policy_version": 1}
    dest = FakeDestination(
        "sampler",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_sequence=[
            dict(key, phase="h2d_done"),
            dict(key, phase="committed"),
        ],
    )
    self.make(dest)

    result = self.sync()

    self.assertTrue(result.success)
    self.assertIsNone(self.coordinator.poisoned)

  def test_aborted_rollback_corrects_worker_reports(self):
    # committed_count==0 -> rollback -> ABORTED. The interim per-worker
    # records (h2d_done, needs_restart=True) must be rewritten once every
    # abort confirmed, or the result contradicts its own state and directs
    # restarts of healthy workers.
    dest_a = FakeDestination(
        "sampler-a",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_override={
            "req_id": "wsync-v1-r0", "uuid": 1,
            "phase": "aborted", "policy_version": 0,
        },
    )
    dest_b = FakeDestination(
        "sampler-b", [], fail_on="post", fail_persistently=True
    )
    self.make(dest_a, dest_b)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.ABORTED)
    self.assertLen(result.workers, 2)
    for report in result.workers:
      self.assertEqual(report.phase, "aborted", report)
      self.assertFalse(report.needs_restart, report)


class SourcePrepareTimeoutTest(CoordinatorTestBase):

  def test_source_prepare_timeout_fails_before_any_downtime(self):
    dest = FakeDestination("sampler", [])
    wire = Wire()
    slow_source = FakeSource("trainer", wire, [], prepare_delay=60)
    self.make(
        dest,
        sources=[slow_source],
        timeouts=dataclasses.replace(FAST_TIMEOUTS, source_prepare=0.05),
    )

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()

    self.assertIn("pre-quiesce", "".join(ctx.exception.result.failures))
    # The destinations were never quiesced, so there is nothing to roll back
    # and the failure is clean: no abort, no poison.
    self.assertNotIn("pre", self.phases("sampler"))
    self.assertNotIn("abort", self.phases("sampler"))
    self.assertIsNone(self.coordinator.poisoned)
    # Release still runs; workers must make it safe against an in-flight
    # prepare for the same round.
    self.assertEqual(slow_source.release_calls, 1)


class SourcePreparedSignalTest(CoordinatorTestBase):

  def test_signal_fires_once_staged_and_before_destinations_are_touched(self):
    dest = FakeDestination("sampler", [])
    coordinator = self.make(dest)

    async def scenario():
      source_prepared = asyncio.Event()
      round_task = asyncio.create_task(
          coordinator.sync(2, source_prepared=source_prepared)
      )
      await asyncio.wait_for(source_prepared.wait(), timeout=5)
      log_at_signal = list(self.log)
      round_open_at_signal = not round_task.done()
      return log_at_signal, round_open_at_signal, await round_task

    log_at_signal, round_open_at_signal, result = asyncio.run(scenario())

    # The source is staged and nothing else has happened: the caller may let
    # the trainer go while the whole destination side is still ahead.
    self.assertEqual(log_at_signal, ["trainer:prepare"])
    self.assertTrue(round_open_at_signal)
    self.assertTrue(result.success)
    self.assertEqual(dest.serving, expected_pattern(2))

  def test_signal_stays_unset_when_source_stages_nothing(self):
    class _EmptySource(FakeSource):

      async def prepare_weight_sync(self, sync_request: Any = None, **kwargs):
        del sync_request, kwargs
        return []

    coordinator = self.make(
        FakeDestination("sampler", []),
        sources=[_EmptySource("trainer", Wire(), [])],
    )
    signal_set_after_round = []

    async def scenario():
      source_prepared = asyncio.Event()
      try:
        await coordinator.sync(1, source_prepared=source_prepared)
      finally:
        signal_set_after_round.append(source_prepared.is_set())

    with self.assertRaises(WeightSyncError):
      asyncio.run(scenario())

    # A source that returned no metadata staged nothing a round can transfer.
    self.assertEqual(signal_set_after_round, [False])

  def test_signal_stays_unset_when_source_prepare_fails(self):
    dest = FakeDestination("sampler", [])
    slow_source = FakeSource("trainer", Wire(), [], prepare_delay=60)
    coordinator = self.make(
        dest,
        sources=[slow_source],
        timeouts=dataclasses.replace(FAST_TIMEOUTS, source_prepare=0.05),
    )
    signal_set_after_round = []

    async def scenario():
      source_prepared = asyncio.Event()
      try:
        await coordinator.sync(1, source_prepared=source_prepared)
      finally:
        signal_set_after_round.append(source_prepared.is_set())

    with self.assertRaises(WeightSyncError):
      asyncio.run(scenario())

    # A caller waiting on the signal must learn of the failure from the round
    # itself, never by being told the source is staged.
    self.assertEqual(signal_set_after_round, [False])
    self.assertEmpty(self.phases("sampler"))
    self.assertEqual(slow_source.release_calls, 1)

  def test_round_is_refused_when_transfer_reads_live_source_weights(self):
    dest = FakeDestination("sampler", [])
    coordinator = self.make(dest)
    self.handler.transfers_from_staged_copy = False

    # The caller may train once the source is staged, which such a transfer
    # cannot tolerate; without the signal the round is an ordinary one.
    with self.assertRaisesRegex(ValueError, "live weights"):
      asyncio.run(coordinator.sync(2, source_prepared=asyncio.Event()))
    self.assertEmpty(self.log)
    self.assertTrue(asyncio.run(coordinator.sync(2)).success)


class PhaseTimeoutsTest(absltest.TestCase):

  def test_defaults_align_with_default_rollout_drain(self):
    t = PhaseTimeouts()
    self.assertEqual(t.bind, 300.0)
    self.assertEqual(t.metadata, 300.0)
    self.assertEqual(t.source_prepare, 900.0)
    self.assertEqual(t.pre, 900.0)
    self.assertEqual(t.transfer, 1800.0)
    self.assertEqual(t.h2d, 1800.0)
    self.assertEqual(t.post, 300.0)
    self.assertEqual(t.abort, 180.0)
    self.assertEqual(t.status, 30.0)
    self.assertEqual(t.release, 120.0)
    self.assertEqual(t.max_rpc_phase_s(), 1800.0)

  def test_for_drain_timeout_scales_pre_and_max_rpc_phase(self):
    t_small = PhaseTimeouts.for_drain_timeout(120.0)
    self.assertEqual(t_small.pre, 900.0)
    self.assertEqual(t_small.max_rpc_phase_s(), 1800.0)

    t_deepswe = PhaseTimeouts.for_drain_timeout(1860.0)
    self.assertEqual(t_deepswe.pre, 2100.0)
    self.assertEqual(t_deepswe.max_rpc_phase_s(), 2100.0)

    with self.assertRaises(ValueError):
      PhaseTimeouts.for_drain_timeout(0.0)


class DestinationStatusFilterTest(CoordinatorTestBase):

  def test_destination_statuses_filters_pending_weight_sync_workers(self):
    d_active = FakeDestination("s-active", [])
    d_pending = FakeDestination("s-pending", [])
    self.make(d_active, d_pending)
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )

    # Default sync only targets ACTIVE destinations.
    result_1 = self.sync(policy_version=1)
    self.assertTrue(result_1.success)
    self.assertEqual(d_active.serving, expected_pattern(1))
    self.assertEqual(d_pending.serving, [0.0] * 4)
    self.assertEqual([w.worker_id for w in result_1.workers], ["s-active"])

    # Passing destination_statuses=(ACTIVE, PENDING_WEIGHT_SYNC) syncs both.
    result_2 = asyncio.run(
        self.coordinator.sync(
            2,
            destination_statuses=(
                worker_registry.AdmissionStatus.ACTIVE,
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        )
    )
    self.assertTrue(result_2.success)
    self.assertEqual(d_active.serving, expected_pattern(2))
    self.assertEqual(d_pending.serving, expected_pattern(2))
    self.assertEqual(
        {w.worker_id: w.phase for w in result_2.workers},
        {"s-active": "committed", "s-pending": "committed"},
    )
    self.assertEqual(
        {w.worker_id: w.handle for w in result_2.workers},
        {
            "s-active": self.registry.handle("s-active"),
            "s-pending": self.registry.handle("s-pending"),
        },
    )

  def test_create_default_handler_returns_basic_handler_for_basic_mode(self):
    for mode in (
        weight_sync.WeightSyncMode.BASIC,
        "basic",
        "BASIC",
    ):
      with self.subTest(mode=mode):
        handler = weight_sync_coordinator.create_default_handler(mode)
        self.assertIsInstance(
            handler,
            basic_handler.BasicWeightSyncHandler,
        )

  def test_create_default_handler_returns_null_handler_for_none_and_rejects_invalid_modes(
      self,
  ):
    for mode in (
        weight_sync.WeightSyncMode.NONE,
        "none",
        "NONE",
        weight_sync.WeightSyncMode.NOOP,
        "noop",
        "NOOP",
    ):
      with self.subTest(mode=mode):
        self.assertIsInstance(
            weight_sync_coordinator.create_default_handler(mode),
            weight_sync_coordinator.NullHandler,
        )
    for mode in (
        weight_sync.WeightSyncMode.FS,
        "fs",
    ):
      with self.subTest(mode=mode):
        self.assertIsInstance(
            weight_sync_coordinator.create_default_handler(mode),
            fs_handler.FSHandler,
        )
    for mode in (
        weight_sync.WeightSyncMode.IN_MEMORY,
        weight_sync.WeightSyncMode.NCCL,
    ):
      with self.subTest(mode=mode.value):
        with self.assertRaisesRegex(NotImplementedError, "not implemented"):
          weight_sync_coordinator.create_default_handler(mode)
    for invalid_mode in ("no-op", "fallback", "invalid"):
      with self.subTest(invalid_mode=invalid_mode):
        with self.assertRaisesRegex(ValueError, "Unknown weight sync mode"):
          weight_sync_coordinator.create_default_handler(invalid_mode)


class DeferredH2dCoordinatorTest(CoordinatorTestBase):
  """Tests for auto_h2d=False (transfer before pre_weight_sync)."""

  def test_init_validates_auto_h2d_and_first_uuid(self):
    dest = FakeDestination("s1", [], auto_h2d=False)
    self.make(dest, auto_h2d=False)
    self.assertFalse(self.coordinator.auto_h2d)

    for bad_flag in (1, 0, "false", None):
      with self.subTest(auto_h2d=bad_flag):
        with self.assertRaisesRegex(TypeError, "auto_h2d must be a bool"):
          weight_sync_coordinator.WeightSyncCoordinator(
              registry=self.registry,
              handler=self.handler,
              auto_h2d=bad_flag,
          )

    for bad_uuid in (0, -1, True, 1.5, "1"):
      with self.subTest(first_uuid=bad_uuid):
        with self.assertRaisesRegex(
            ValueError, "auto_h2d=False requires an integer first_uuid > 0"
        ):
          weight_sync_coordinator.WeightSyncCoordinator(
              registry=self.registry,
              handler=self.handler,
              first_uuid=bad_uuid,
              auto_h2d=False,
          )

  def test_transfer_runs_before_pre_while_destinations_admit_then_commits(self):
    d1 = FakeDestination("s1", [], auto_h2d=False)
    d2 = FakeDestination("s2", [], auto_h2d=False)
    self.make(d1, d2, auto_h2d=False)

    result = self.sync(policy_version=2)

    self.assertTrue(result.success)
    self.assertIs(result.state, RoundState.COMMITTED)
    for d in (d1, d2):
      self.assertEqual(d.serving, expected_pattern(2))
      self.assertTrue(d.admitting)
      self.assertTrue(d.kv_cache)
      self.assertIs(d.admitting_at_transfer, True)

    transfer_idx = self.log.index("transfer")
    for wid in ("s1", "s2"):
      pre_idx = self.log.index(f"{wid}:pre")
      sync_idx = self.log.index(f"{wid}:sync")
      post_idx = self.log.index(f"{wid}:post")
      self.assertLess(transfer_idx, pre_idx)
      self.assertLess(pre_idx, sync_idx)
      self.assertLess(sync_idx, post_idx)

  def test_transfer_failure_before_pre_aborts_without_downtime(self):
    for mode in ("result_false", "exception"):
      with self.subTest(mode=mode):
        d1 = FakeDestination("s1", [], auto_h2d=False)
        d2 = FakeDestination("s2", [], auto_h2d=False)
        self.make(d1, d2, auto_h2d=False)
        if mode == "result_false":
          self.handler.result_success = False
          self.handler.result_message = "link down"
        else:
          self.handler.raise_on_transfer = RuntimeError("transport error")

        with self.assertRaises(WeightSyncError) as ctx:
          self.sync(policy_version=1)

        self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
        self.assertIsNone(self.coordinator.poisoned)
        self.assertEqual(self.sources[0].release_calls, 1)
        self.assertEmpty(ctx.exception.result.workers)
        for d in (d1, d2):
          self.assertTrue(d.admitting)
          self.assertTrue(d.kv_cache)
          self.assertEqual(d.serving, [0.0] * 4)
          self.assertEqual(d.status_calls, 0)
          self.assertNotIn("pre", self.phases(d.info().worker_id))
          self.assertNotIn("abort", self.phases(d.info().worker_id))

  def test_transfer_timeout_and_unknown_outcome_before_pre_poisons(self):
    for mode in ("timeout", "unknown_error"):
      with self.subTest(mode=mode):
        dest = FakeDestination("s1", [], auto_h2d=False)
        timeouts = (
            dataclasses.replace(FAST_TIMEOUTS, transfer=0.05)
            if mode == "timeout"
            else FAST_TIMEOUTS
        )
        self.make(dest, timeouts=timeouts, auto_h2d=False)
        if mode == "timeout":
          self.handler.transfer_delay = 0.2
        else:
          self.handler.raise_on_transfer = (
              weight_sync.TransferOutcomeUnknownError("reply lost")
          )

        with self.assertRaises(WeightSyncError) as ctx:
          self.sync(policy_version=1)

        self.assertIs(
            ctx.exception.result.state, RoundState.UNKNOWN_TRANSFER_STATE
        )
        self.assertIsNotNone(self.coordinator.poisoned)
        self.assertEqual(self.sources[0].release_calls, 0)
        self.assertTrue(dest.admitting)
        self.assertEqual(dest.status_calls, 0)
        self.assertNotIn("pre", self.phases("s1"))
        self.assertNotIn("abort", self.phases("s1"))
        self.assertLen(ctx.exception.result.workers, 1)
        report = ctx.exception.result.workers[0]
        self.assertEqual(report.worker_id, "s1")
        self.assertEqual(report.phase, "unknown")
        self.assertEqual(report.error, "transfer timed out")
        self.assertTrue(report.needs_restart)

  def test_cancellation_during_transfer_before_pre_poisons_and_keeps_source(
      self,
  ):
    dest = FakeDestination("s1", [], auto_h2d=False)
    self.make(dest, auto_h2d=False)
    transfer_entered = threading.Event()
    transfer_release = threading.Event()
    original_transfer = self.handler.transfer

    def _blocking_transfer(*args, **kwargs):
      transfer_entered.set()
      transfer_release.wait(timeout=5.0)
      return original_transfer(*args, **kwargs)

    self.handler.transfer = _blocking_transfer

    async def _run():
      task = asyncio.create_task(self.coordinator.sync(1))
      await asyncio.to_thread(transfer_entered.wait, 5.0)
      task.cancel()
      try:
        with self.assertRaises(asyncio.CancelledError):
          await task
      finally:
        transfer_release.set()

    asyncio.run(_run())
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 0)
    self.assertNotIn("pre", self.phases("s1"))
    self.assertNotIn("abort", self.phases("s1"))

  def test_cancellation_during_pre_after_transfer_aborts_cleanly(self):
    async def _run():
      pre_gate = asyncio.Event()
      pre_await = asyncio.Event()
      d1 = FakeDestination(
          "s1", [], auto_h2d=False, pre_gate=pre_gate, pre_await=pre_await
      )
      d2 = FakeDestination("s2", [], auto_h2d=False)
      self.make(d1, d2, auto_h2d=False)

      task = asyncio.create_task(self.coordinator.sync(1))
      await asyncio.wait_for(pre_gate.wait(), timeout=5.0)
      await asyncio.sleep(0)
      self.assertIn("transfer", self.log)
      self.assertFalse(d1.admitting)

      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task
      return d1, d2

    d1, d2 = asyncio.run(_run())
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)
    for d in (d1, d2):
      self.assertTrue(d.admitting)
      self.assertTrue(d.kv_cache)
      self.assertEqual(d.serving, [0.0] * 4)
      self.assertIn("abort", self.phases(d.info().worker_id))

    # Clear the test-only pause hooks and verify a follow-up round commits.
    d1._pre_gate = None  # pylint: disable=protected-access
    d1._pre_await = None  # pylint: disable=protected-access
    result = self.sync(policy_version=2)
    self.assertTrue(result.success)
    self.assertEqual(d1.serving, expected_pattern(2))
    self.assertEqual(d2.serving, expected_pattern(2))

  def test_pre_failure_after_transfer_rolls_back_and_allows_retry(self):
    d1 = FakeDestination("s1", [], auto_h2d=False, fail_on="pre")
    d2 = FakeDestination("s2", [], auto_h2d=False)
    self.make(d1, d2, auto_h2d=False)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)
    self.assertIn("transfer", self.log)
    for d in (d1, d2):
      self.assertTrue(d.admitting)
      self.assertTrue(d.kv_cache)
      self.assertEqual(d.serving, [0.0] * 4)
      self.assertIn("abort", self.phases(d.info().worker_id))

    result = self.sync(policy_version=2)
    self.assertTrue(result.success)
    self.assertEqual(d1.serving, expected_pattern(2))
    self.assertEqual(d2.serving, expected_pattern(2))

  def test_preflight_rejects_unconfirmed_auto_h2d_before_registration(self):
    cases = (
        ("auto_h2d_true", [FakeDestination("s1", [], auto_h2d=True)]),
        ("auto_h2d_none", [FakeDestination("s1", [], auto_h2d=None)]),
        (
            "mixed_fleet",
            [
                FakeDestination("s1", [], auto_h2d=False),
                FakeDestination("s2", [], auto_h2d=True),
            ],
        ),
    )
    for name, dests in cases:
      with self.subTest(case=name):
        self.make(*dests, auto_h2d=False)
        with self.assertRaises(WeightSyncError) as ctx:
          self.sync(policy_version=1)

        result = ctx.exception.result
        self.assertIs(result.state, RoundState.PREPARING)
        self.assertIsNone(self.coordinator.poisoned)
        self.assertEmpty(self.handler.registered)
        self.assertEmpty(self.handler.transfers)
        self.assertEqual(self.sources[0].release_calls, 1)
        self.assertTrue(any("auto_h2d" in f for f in result.failures))
        for d in dests:
          self.assertTrue(d.admitting)
          self.assertNotIn("pre", self.phases(d.info().worker_id))
          self.assertNotIn("abort", self.phases(d.info().worker_id))


class CoordinatorOtelMetricsTest(CoordinatorTestBase):

  def setUp(self):
    super().setUp()
    self.reader = sdk_metrics_export.InMemoryMetricReader()
    self.provider = sdk_metrics.MeterProvider(metric_readers=[self.reader])
    self.addCleanup(self.provider.shutdown)

  def test_handler_mode_properties(self):
    self.assertIs(
        weight_sync_coordinator.NullHandler().mode,
        weight_sync.WeightSyncMode.NOOP,
    )
    self.assertIs(
        FakeHandler(Wire(), []).mode,
        weight_sync.WeightSyncMode.IN_MEMORY,
    )
    self.assertEqual(
        otel_registry.WEIGHT_SYNC_MODES,
        tuple(mode.value for mode in weight_sync.WeightSyncMode),
    )

    class _MissingModeHandler(weight_sync.WeightSyncHandler):

      def register_work_unit(self, metadata):
        del metadata

      def transfer(self, src_units, dst_units, req_id=None, generation=None):
        del src_units, dst_units, req_id, generation
        return weight_sync.TransferResult(req_id="", success=True)

    with self.assertRaisesRegex(TypeError, "mode"):
      _MissingModeHandler()

  def test_committed_round_emits_all_phases_and_deduplicated_bytes(self):
    variables = (
        weight_sync.TensorMetadata(
            name="layer0.w",
            shape=(4, 8),
            mesh_shape=(1, 1),
            layout=(1, 0),
            item_size=2,
        ),
        weight_sync.TensorMetadata(
            name="layer1.w",
            shape=(16,),
            mesh_shape=(1,),
            layout=(0,),
            item_size=4,
        ),
    )
    expected_bytes = 4 * 8 * 2 + 16 * 4  # 128 bytes across 2 hosts (not 256)
    for auto_h2d in (True, False):
      with self.subTest(auto_h2d=auto_h2d):
        reader = sdk_metrics_export.InMemoryMetricReader()
        provider = sdk_metrics.MeterProvider(metric_readers=[reader])
        self.addCleanup(provider.shutdown)
        src = FakeSource("trainer", Wire(), [], hosts=2, variables=variables)
        dst = FakeDestination(
            "sampler", [], variables=variables, auto_h2d=auto_h2d
        )
        self.make(
            dst, sources=[src], auto_h2d=auto_h2d, meter_provider=provider
        )

        result = self.sync(policy_version=1)
        self.assertTrue(result.success)

        collected = otel_testing.collect_metrics(reader)
        auto_str = "true" if auto_h2d else "false"
        phase_points = collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name]
        recorded_phases = {attrs["phase"] for _, _, attrs in phase_points}
        self.assertEqual(recorded_phases, set(otel_registry.WEIGHT_SYNC_PHASES))
        for val, cnt, attrs in phase_points:
          self.assertEqual(attrs["mode"], "in_memory")
          self.assertEqual(attrs["auto_h2d"], auto_str)
          self.assertEqual(cnt, 1)
          self.assertGreaterEqual(val, 0.0)

        self.assertEqual(
            collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
            [(
                expected_bytes,
                None,
                {"mode": "in_memory", "auto_h2d": auto_str},
            )],
        )

  def test_noop_handlers_record_noop_phases_without_bytes(self):
    variables = (
        weight_sync.TensorMetadata(
            name="layer0.w",
            shape=(8, 8),
            mesh_shape=(1, 1),
            layout=(1, 0),
            item_size=2,
        ),
    )

    class _CustomNoopHandler(weight_sync.WeightSyncHandler):

      @property
      def mode(self) -> weight_sync.WeightSyncMode:
        return weight_sync.WeightSyncMode.NOOP

      def register_work_unit(self, metadata):
        del metadata

      def transfer(self, src_units, dst_units, req_id=None, generation=None):
        del src_units, dst_units, generation
        return weight_sync.TransferResult(req_id=req_id or "", success=True)

    for label, handler_factory in (
        ("null_handler", weight_sync_coordinator.NullHandler),
        ("custom_noop_handler", _CustomNoopHandler),
    ):
      with self.subTest(handler=label):
        reader = sdk_metrics_export.InMemoryMetricReader()
        provider = sdk_metrics.MeterProvider(metric_readers=[reader])
        self.addCleanup(provider.shutdown)
        src = FakeSource("trainer", Wire(), [], variables=variables)
        dst = FakeDestination(
            "sampler", [], variables=variables, auto_h2d=False
        )
        # Noop handlers move no bytes; pre-stage so FakeDestination.weight_sync
        # completes the protocol without failing its staging assertion.
        dst.host_staging = [0.0]
        self.make(
            dst,
            sources=[src],
            auto_h2d=False,
            handler=handler_factory(),
            meter_provider=provider,
        )

        result = self.sync(policy_version=1)
        self.assertTrue(result.success)

        collected = otel_testing.collect_metrics(reader)
        phase_points = collected[otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name]
        self.assertEqual(
            {attrs["phase"] for _, _, attrs in phase_points},
            set(otel_registry.WEIGHT_SYNC_PHASES),
        )
        for _, _, attrs in phase_points:
          self.assertEqual(attrs["mode"], "noop")
          self.assertEqual(attrs["auto_h2d"], "false")
        self.assertNotIn(
            otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name, collected
        )

  def test_failed_transfer_records_transfer_phase_and_omits_bytes(self):
    dst = FakeDestination("sampler", [])
    self.make(dst, meter_provider=self.provider)
    self.handler.result_success = False
    self.handler.result_message = "link down"

    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=1)

    collected = otel_testing.collect_metrics(self.reader)
    phases = {
        attrs["phase"]
        for _, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
        ]
    }
    self.assertEqual(
        phases,
        {"source_prepare", "register", "pre", "transfer", "release", "total"},
    )
    self.assertNotIn(otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name, collected)

  def test_timed_out_transfer_omits_release_and_bytes(self):
    dst = FakeDestination("sampler", [])
    timeouts = dataclasses.replace(FAST_TIMEOUTS, transfer=0.05)
    self.make(dst, timeouts=timeouts, meter_provider=self.provider)
    self.handler.transfer_delay = 0.4

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertIs(ctx.exception.result.state, RoundState.UNKNOWN_TRANSFER_STATE)

    collected = otel_testing.collect_metrics(self.reader)
    phases = {
        attrs["phase"]
        for _, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
        ]
    }
    self.assertEqual(
        phases, {"source_prepare", "register", "pre", "transfer", "total"}
    )
    self.assertNotIn("release", phases)
    self.assertNotIn(otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name, collected)

  def test_source_prepare_failure_skips_register_phase(self):
    dst = FakeDestination("sampler", [])
    self.make(dst, meter_provider=self.provider)

    async def _fail_prepare(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise RuntimeError("d2h failed")

    self.sources[0].prepare_weight_sync = _fail_prepare
    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=1)

    collected = otel_testing.collect_metrics(self.reader)
    phases = {
        attrs["phase"]
        for _, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
        ]
    }
    self.assertEqual(phases, {"source_prepare", "release", "total"})
    self.assertNotIn(otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name, collected)

  def test_preflight_failure_records_register_without_transfer_or_bytes(self):
    src_vars = (
        weight_sync.TensorMetadata(
            name="layer0.w",
            shape=(4, 8),
            mesh_shape=(1, 1),
            layout=(1, 0),
            item_size=2,
        ),
    )
    dst_vars = (
        weight_sync.TensorMetadata(
            name="layer0.w",
            shape=(4, 16),
            mesh_shape=(1, 1),
            layout=(1, 0),
            item_size=2,
        ),
    )
    src = FakeSource("trainer", Wire(), [], variables=src_vars)
    dst = FakeDestination("sampler", [], variables=dst_vars)
    self.make(dst, sources=[src], meter_provider=self.provider)
    phases_at_release: set[str] = set()
    orig_release = src.release_weight_sync

    async def _release_and_snapshot(sync_request=None, **kwargs):
      collected_now = otel_testing.collect_metrics(self.reader)
      phases_at_release.update(
          attrs["phase"]
          for _, _, attrs in collected_now[
              otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
          ]
      )
      return await orig_release(sync_request=sync_request, **kwargs)

    src.release_weight_sync = _release_and_snapshot

    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=1)

    # `register` must close in `finally:` before source release runs so
    # release RPC latency never leaks into the `register` phase histogram.
    self.assertEqual(phases_at_release, {"source_prepare", "register"})
    collected = otel_testing.collect_metrics(self.reader)
    phases = {
        attrs["phase"]
        for _, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
        ]
    }
    self.assertEqual(phases, {"source_prepare", "register", "release", "total"})
    self.assertNotIn(otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name, collected)

  def test_h2d_failure_records_h2d_phase_and_keeps_transfer_bytes(self):
    variables = (
        weight_sync.TensorMetadata(
            name="layer0.w",
            shape=(4, 8),
            mesh_shape=(1, 1),
            layout=(1, 0),
            item_size=2,
        ),
    )
    src = FakeSource("trainer", Wire(), [], variables=variables)
    dst = FakeDestination(
        "sampler", [], variables=variables, fail_on="weight_sync"
    )
    self.make(dst, sources=[src], meter_provider=self.provider)

    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=1)

    collected = otel_testing.collect_metrics(self.reader)
    phases = {
        attrs["phase"]
        for _, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
        ]
    }
    self.assertEqual(
        phases,
        {
            "source_prepare",
            "register",
            "pre",
            "transfer",
            "h2d",
            "release",
            "total",
        },
    )
    self.assertEqual(
        collected[otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name],
        [(64, None, {"mode": "in_memory", "auto_h2d": "true"})],
    )

  def test_deferred_h2d_transfer_failure_omits_pre_and_bytes(self):
    dst = FakeDestination("sampler", [], auto_h2d=False)
    self.make(dst, auto_h2d=False, meter_provider=self.provider)
    self.handler.result_success = False
    self.handler.result_message = "h2h failed"

    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=1)

    collected = otel_testing.collect_metrics(self.reader)
    phases = {
        attrs["phase"]
        for _, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
        ]
    }
    self.assertEqual(
        phases, {"source_prepare", "register", "transfer", "release", "total"}
    )
    self.assertNotIn("pre", phases)
    self.assertNotIn(otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name, collected)

  def test_telemetry_exceptions_during_transfer_and_h2d_do_not_abort_round(
      self,
  ):
    dst = FakeDestination("sampler", [])
    self.make(dst, meter_provider=self.provider)
    otel_emitter = self.coordinator._otel  # pylint: disable=protected-access
    orig_record = otel_emitter._phase_sec.record  # pylint: disable=protected-access

    def _fail_on_h2d(amount, attributes=None, context=None):
      if attributes and attributes.get("phase") == "h2d":
        raise RuntimeError("h2d histogram exporter failed")
      return orig_record(amount, attributes=attributes, context=context)

    with (
        mock.patch.object(
            otel_emitter._bytes_total,  # pylint: disable=protected-access
            "add",
            autospec=True,
            side_effect=RuntimeError("bytes exporter failed"),
        ),
        mock.patch.object(
            otel_emitter._phase_sec,  # pylint: disable=protected-access
            "record",
            autospec=True,
            side_effect=_fail_on_h2d,
        ),
    ):
      with self.assertLogs(level="WARNING") as logs:
        result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertTrue(dst.admitting)
    self.assertEqual(dst.serving, expected_pattern(1))
    self.assertTrue(
        any("Failed to record weight-sync OTel bytes" in m for m in logs.output)
    )
    self.assertTrue(
        any(
            "Failed to record weight-sync OTel phase 'h2d'" in m
            for m in logs.output
        )
    )

  def test_register_phase_closes_before_pre_phase(self):
    dst = FakeDestination("sampler", [])
    self.make(dst, meter_provider=self.provider)
    otel_emitter = self.coordinator._otel  # pylint: disable=protected-access
    orig_record = otel_emitter._phase_sec.record  # pylint: disable=protected-access

    def _log_phase(amount, attributes=None, context=None):
      if attributes and "phase" in attributes:
        self.log.append(f"otel:{attributes['phase']}")
      return orig_record(amount, attributes=attributes, context=context)

    with mock.patch.object(
        otel_emitter._phase_sec,  # pylint: disable=protected-access
        "record",
        autospec=True,
        side_effect=_log_phase,
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertLess(
        self.log.index("otel:source_prepare"),
        self.log.index("otel:register"),
    )
    self.assertLess(
        self.log.index("otel:register"),
        self.log.index("sampler:pre"),
    )
    self.assertLess(
        self.log.index("otel:post"),
        self.log.index("otel:release"),
    )
    self.assertLess(
        self.log.index("otel:release"),
        self.log.index("otel:total"),
    )

  def test_omits_bytes_when_metadata_has_no_shape_or_item_size(self):
    dst = FakeDestination("sampler", [])
    self.make(dst, meter_provider=self.provider)
    src = self.sources[0]

    async def _prepare_without_shape(sync_request=None, **kwargs):
      del kwargs
      self.wire.pattern = expected_pattern(sync_request.policy_version)
      return [weight_sync.WorkUnitMetadata(unit=WorkUnitId("trainer"))]

    async def _dst_meta_without_shape():
      return [weight_sync.WorkUnitMetadata(unit=dst.unit)]

    src.prepare_weight_sync = _prepare_without_shape
    dst.get_weight_sync_metadata = _dst_meta_without_shape

    result = self.sync(policy_version=1)
    self.assertTrue(result.success)
    collected = otel_testing.collect_metrics(self.reader)
    self.assertEqual(
        {
            attrs["phase"]
            for _, _, attrs in collected[
                otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
            ]
        },
        set(otel_registry.WEIGHT_SYNC_PHASES),
    )
    self.assertNotIn(otel_registry.WEIGHT_SYNC_BYTES_TOTAL_SPEC.name, collected)

  def test_rejects_invalid_metadata_dimensions_before_quiesce(self):
    # Exercises `_is_positive_int` metadata validation in this fast hermetic
    # suite (`weight_sync_test` is large/local-only).
    for bad_shape in ((), (0,), (-4,), (True,), (False,), (2.5,), ("4",)):
      with self.subTest(global_shape=bad_shape):
        with self.assertRaisesRegex(ValueError, "global_shape"):
          weight_sync.dict_to_metadata({
              "unit": {"job_name": "trainer"},
              "global_shape": list(bad_shape),
          })
    for bad_item_size in (0, -4, True, False, 2.5, "4"):
      with self.subTest(item_size=bad_item_size):
        with self.assertRaisesRegex(ValueError, "item_size"):
          weight_sync.dict_to_metadata({
              "unit": {"job_name": "trainer"},
              "item_size": bad_item_size,
          })

    dst = FakeDestination("sampler", [])
    self.make(dst, meter_provider=self.provider)

    async def _prepare_bad_meta(sync_request=None, **kwargs):
      del sync_request, kwargs
      return [{"unit": {"job_name": "trainer"}, "item_size": True}]

    self.sources[0].prepare_weight_sync = _prepare_bad_meta
    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=1)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertTrue(dst.admitting)
    self.assertEmpty(self.handler.transfers)


class OtelEventLogsTest(CoordinatorTestBase):

  def _make_provider(self):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    provider = sdk_logs.LoggerProvider()
    provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(provider.shutdown)
    return exporter, provider

  def test_emits_single_clock_round_and_phase_events_for_both_auto_h2d_modes(
      self,
  ):
    for auto_h2d, expected_order in (
        (
            True,
            [
                "round_start",
                "prepare_start",
                "prepare_done",
                "pre_start",
                "pre_done",
                "transfer_start",
                "transfer_done",
                "install_start",
                "install_done",
                "post_start",
                "post_done",
                "release_start",
                "release_done",
                "round_done",
            ],
        ),
        (
            False,
            [
                "round_start",
                "prepare_start",
                "prepare_done",
                "transfer_start",
                "transfer_done",
                "pre_start",
                "pre_done",
                "install_start",
                "install_done",
                "post_start",
                "post_done",
                "release_start",
                "release_done",
                "round_done",
            ],
        ),
    ):
      with self.subTest(auto_h2d=auto_h2d):
        exporter, provider = self._make_provider()
        d1 = FakeDestination("s1", [], auto_h2d=auto_h2d)
        self.make(d1, auto_h2d=auto_h2d, otel_logger_provider=provider)
        result = self.sync(policy_version=3)
        self.assertIs(result.state, RoundState.COMMITTED)

        records = [r.log_record for r in exporter.get_finished_logs()]
        ops = [r.attributes["tunix.operation"] for r in records]
        self.assertEqual(ops, expected_order)
        for rec in records:
          self.assertEqual(rec.attributes["tunix.component"], "weight_sync")
          self.assertEqual(rec.attributes["tunix.auto_h2d"], auto_h2d)
          self.assertEqual(rec.attributes["tunix.policy_version"], 3)
          if str(rec.attributes["tunix.operation"]).endswith("_done"):
            self.assertTrue(rec.attributes["tunix.ok"])
            self.assertGreaterEqual(rec.attributes["tunix.duration_s"], 0.0)
        self.assertEqual(records[-1].attributes["tunix.state"], "committed")
        req_id = records[0].attributes["tunix.req_id"]
        round_track = f"weight_sync:{req_id}"
        self.assertEqual(
            records[0].attributes["tunix.tracking_id"], round_track
        )
        self.assertEqual(
            records[0].attributes["tunix.parent_tracking_ids"], ("weight_sync",)
        )
        self.assertEqual(records[0].attributes["tunix.num_sources"], 1)
        self.assertEqual(records[0].attributes["tunix.num_destinations"], 1)
        pre_done = next(
            r for r in records if r.attributes["tunix.operation"] == "pre_done"
        )
        self.assertEqual(pre_done.attributes["tunix.tracking_id"], "rollout:s1")
        self.assertEqual(
            pre_done.attributes["tunix.parent_tracking_ids"], (round_track,)
        )
        self.assertEqual(pre_done.attributes["tunix.worker_id"], "s1")
        self.assertEqual(pre_done.attributes["tunix.worker_role"], "rollout")

  def test_transfer_failure_emits_transfer_not_ok_abort_and_aborted_round(self):
    exporter, provider = self._make_provider()
    d1 = FakeDestination("s1", [], auto_h2d=True)
    self.make(d1, auto_h2d=True, otel_logger_provider=provider)
    self.handler.result_success = False
    self.handler.result_message = "transport link down"

    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=2)

    records = [r.log_record for r in exporter.get_finished_logs()]
    ops = [r.attributes["tunix.operation"] for r in records]
    self.assertIn("transfer_done", ops)
    self.assertIn("abort_done", ops)
    self.assertLess(ops.index("transfer_done"), ops.index("abort_start"))
    transfer_done = next(
        r for r in records if r.attributes["tunix.operation"] == "transfer_done"
    )
    self.assertFalse(transfer_done.attributes["tunix.ok"])
    self.assertEqual(records[-1].attributes["tunix.operation"], "round_done")
    self.assertEqual(records[-1].attributes["tunix.state"], "aborted")
    self.assertFalse(records[-1].attributes["tunix.ok"])

  def test_call_phase_reconcile_event_ok_flag(self):
    for name, status_reply, expected_ok in (
        ("cancelled", asyncio.CancelledError(), False),
        ("accepted", {"req_id": "req-1", "uuid": 1, "phase": "prepared"}, True),
    ):
      with self.subTest(name=name):
        exporter, provider = self._make_provider()
        self.make(FakeDestination("s1", []), otel_logger_provider=provider)

        class _StubHandle:
          is_closed = False

          def __init__(self, reply):
            self._reply = reply

          async def asubmit(self, method_name, *args):
            del args
            if method_name != "get_weight_sync_status":
              raise RuntimeError("lost reply")
            if isinstance(self._reply, BaseException):
              raise self._reply
            return self._reply

        req = datatypes.WeightSyncRequest(
            policy_version=2,
            extra_config={"req_id": "req-1", "uuid": 1, "round_index": 1},
        )
        coro = self.coordinator._call_phase(  # pylint: disable=protected-access
            ("s1", _StubHandle(status_reply)), "pre_weight_sync", req, 1.0
        )
        if expected_ok:
          self.assertIsNone(asyncio.run(coro))
        else:
          with self.assertRaises(asyncio.CancelledError):
            asyncio.run(coro)
        records = [r.log_record for r in exporter.get_finished_logs()]
        pre_done = next(
            r for r in records if r.attributes["tunix.operation"] == "pre_done"
        )
        self.assertIs(pre_done.attributes["tunix.ok"], expected_ok)

  def test_destination_phase_failure_emits_phase_not_ok(self):
    exporter, provider = self._make_provider()
    d1 = FakeDestination("s1", [], fail_on="pre", fail_persistently=True)
    self.make(d1, otel_logger_provider=provider)

    with self.assertRaises(WeightSyncError):
      self.sync(policy_version=2)

    records = [r.log_record for r in exporter.get_finished_logs()]
    pre_done = next(
        r for r in records if r.attributes["tunix.operation"] == "pre_done"
    )
    self.assertFalse(pre_done.attributes["tunix.ok"])
    self.assertEqual(records[-1].attributes["tunix.operation"], "round_done")
    self.assertFalse(records[-1].attributes["tunix.ok"])

  def test_no_provider_configured_emits_no_events(self):
    self.make(FakeDestination("s1", []))
    self.assertFalse(self.coordinator._events.enabled)  # pylint: disable=protected-access
    with mock.patch.object(
        self.coordinator._events, "span"  # pylint: disable=protected-access
    ) as mock_span:
      result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    mock_span.assert_not_called()


class _AlignableSource(FakeSource):
  """FakeSource with `set_rollout_mesh_shapes` recording calls and ordering."""

  def __init__(
      self,
      worker_id: str,
      wire: Wire,
      log: list[str],
      *,
      configured: bool = True,
      side_effect: Exception | None = None,
      align_delay_s: float = 0.0,
      instance_id: str = "src-inst-0",
  ):
    super().__init__(worker_id, wire, log)
    self._info = datatypes.WorkerInfo(
        worker_id=worker_id,
        roles=frozenset({datatypes.Role.ACTOR.value}),
        instance_id=instance_id,
    )
    self._configured = configured
    self._side_effect = side_effect
    self._align_delay_s = align_delay_s
    self.align_calls: list[dict[str, Any]] = []

  async def set_rollout_mesh_shapes(self, **kwargs: Any) -> datatypes.Response:
    if self._align_delay_s:
      await asyncio.sleep(self._align_delay_s)
    self._log.append(f"{self._info.worker_id}:align")
    if self._side_effect is not None:
      raise self._side_effect
    self.align_calls.append(dict(kwargs))
    return datatypes.Response(
        metadata={"rollout_mesh_shapes_configured": self._configured}
    )


class _MeshShapesDestination(FakeDestination):
  """FakeDestination exposing `get_weight_mesh_shapes`."""

  def __init__(
      self,
      worker_id: str,
      log: list[str],
      *,
      mesh_shapes: Mapping[str, list[int]] | None = None,
      side_effect: Exception | None = None,
      delay_s: float = 0.0,
  ):
    super().__init__(worker_id, log)
    self._mesh_shapes = mesh_shapes
    self._side_effect = side_effect
    self._delay_s = delay_s
    self.mesh_shape_calls = 0

  async def get_weight_mesh_shapes(self) -> Mapping[str, list[int]] | None:
    if self._delay_s:
      await asyncio.sleep(self._delay_s)
    self.mesh_shape_calls += 1
    self._log.append(f"{self._info.worker_id}:mesh_shapes")
    if self._side_effect is not None:
      raise self._side_effect
    return self._mesh_shapes


class RolloutMeshShapesAlignmentTest(CoordinatorTestBase):
  """Tests trainer-to-rollout ICI sharding alignment in WeightSyncCoordinator."""

  def _make_aligned(
      self,
      *destinations: FakeDestination,
      sources: Sequence[FakeSource],
      align: bool = True,
      replicate_max_bytes: int | None = None,
  ) -> weight_sync_coordinator.WeightSyncCoordinator:
    self.make(*destinations, sources=list(sources))
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        controller_id="test-controller",
        timeouts=FAST_TIMEOUTS,
        align_trainer_sharding_to_rollout=align,
        align_trainer_replicate_max_bytes=replicate_max_bytes,
    )
    return self.coordinator

  def test_disabled_by_default_makes_no_mesh_shape_rpcs(self):
    src = _AlignableSource("trainer", Wire(), [])
    dst = _MeshShapesDestination("s1", [], mesh_shapes={"w": [8, 1]})
    self._make_aligned(dst, sources=[src], align=False)

    self.assertFalse(self.coordinator.align_trainer_sharding_to_rollout)
    self.assertIsNone(self.coordinator.align_trainer_replicate_max_bytes)
    res = self.sync(policy_version=1)
    self.assertIs(res.state, RoundState.COMMITTED)
    self.assertEqual(dst.mesh_shape_calls, 0)
    self.assertEmpty(src.align_calls)

  def test_aligns_all_sources_once_before_prepare_and_realigns_on_restart(self):
    shapes = {"decoder.layers.0.moe.routed_experts.wo_scale": [8, 1, 1]}
    src0 = _AlignableSource("trainer-0", Wire(), [], instance_id="t0-a")
    src1 = _AlignableSource("trainer-1", Wire(), [], instance_id="t1-a")
    dst0 = _MeshShapesDestination("s0", [], mesh_shapes=shapes)
    dst1 = _MeshShapesDestination("s1", [], mesh_shapes=shapes)
    self._make_aligned(dst0, dst1, sources=[src0, src1], align=True)

    # Round 0: queries all destinations, pushes to all sources (omitting
    # replicate_max_bytes when None) before prepare_weight_sync.
    self.assertIs(self.sync(policy_version=1).state, RoundState.COMMITTED)
    self.assertEqual(dst0.mesh_shape_calls, 1)
    self.assertEqual(dst1.mesh_shape_calls, 1)
    self.assertEqual(src0.align_calls, [{"mesh_shapes": shapes}])
    self.assertEqual(src1.align_calls, [{"mesh_shapes": shapes}])
    self.assertLess(
        self.log.index("trainer-0:align"), self.log.index("trainer-0:prepare")
    )
    self.assertLess(
        self.log.index("s0:mesh_shapes"), self.log.index("trainer-0:align")
    )

    # Round 1: already aligned -> no extra RPCs.
    self.assertIs(self.sync(policy_version=2).state, RoundState.COMMITTED)
    self.assertEqual(dst0.mesh_shape_calls, 1)
    self.assertEqual(dst1.mesh_shape_calls, 1)
    self.assertLen(src0.align_calls, 1)

    # Replacing trainer-0 with a new incarnation re-aligns only trainer-0.
    src0_new = _AlignableSource(
        "trainer-0", self.wire, self.log, instance_id="t0-b"
    )
    self.registry.unregister("trainer-0")
    self.registry.register(src0_new)
    worker_registry_testing.set_status(
        self.registry, "trainer-0", worker_registry.AdmissionStatus.ACTIVE
    )
    self.assertIs(self.sync(policy_version=3).state, RoundState.COMMITTED)
    self.assertEqual(dst0.mesh_shape_calls, 2)
    self.assertEqual(src0_new.align_calls, [{"mesh_shapes": shapes}])
    self.assertLen(src1.align_calls, 1)

    # reset_after_recovery() clears alignment cache so all sources re-align.
    self.coordinator.reset_after_recovery()
    self.assertIs(self.sync(policy_version=4).state, RoundState.COMMITTED)
    self.assertLen(src0_new.align_calls, 2)
    self.assertLen(src1.align_calls, 2)

  def test_forwards_explicit_replicate_max_bytes_including_zero(self):
    for threshold in (0, 4 * 1024 * 1024):
      with self.subTest(threshold=threshold):
        src = _AlignableSource("trainer", Wire(), [])
        dst = _MeshShapesDestination("s1", [], mesh_shapes={"w": [4, 2]})
        self._make_aligned(
            dst, sources=[src], align=True, replicate_max_bytes=threshold
        )
        self.assertIs(self.sync(policy_version=1).state, RoundState.COMMITTED)
        self.assertEqual(
            src.align_calls,
            [{"mesh_shapes": {"w": [4, 2]}, "replicate_max_bytes": threshold}],
        )

  def test_conflicting_destination_shapes_fail_before_consuming_round(self):
    for pair in (
        ({"w": [4, 2]}, {"w": [2, 4]}),
        ({"w": [4, 2]}, None),
        (None, {"w": [4, 2]}),
    ):
      with self.subTest(pair=pair):
        src = _AlignableSource("trainer", Wire(), [])
        dst0 = _MeshShapesDestination("s0", [], mesh_shapes=pair[0])
        dst1 = _MeshShapesDestination("s1", [], mesh_shapes=pair[1])
        self._make_aligned(dst0, dst1, sources=[src], align=True)

        with self.assertRaisesRegex(
            RuntimeError, "conflicting weight mesh shapes"
        ):
          self.sync(policy_version=1)
        self.assertEqual(self.coordinator.round_index, 0)
        self.assertEqual(src.prepare_calls, 0)
        self.assertEqual(src.release_calls, 0)
        self.assertEmpty(src.align_calls)

  def test_unsupported_workers_warn_once_and_mark_sources_handled(self):
    # 1. All destinations return None -> warns once, round 2 skips query.
    src_empty = _AlignableSource("trainer", Wire(), [])
    dst_empty = _MeshShapesDestination("s1", [], mesh_shapes=None)
    self._make_aligned(dst_empty, sources=[src_empty], align=True)
    with self.assertLogs(level="WARNING") as logs:
      self.assertIs(self.sync(policy_version=1).state, RoundState.COMMITTED)
    self.assertIn("no weight mesh shapes", "\n".join(logs.output))
    self.assertEmpty(src_empty.align_calls)
    self.assertIs(self.sync(policy_version=2).state, RoundState.COMMITTED)
    self.assertEqual(dst_empty.mesh_shape_calls, 1)

    # 2. Missing rollout RPC (plain FakeDestination without method triggers
    # real RemoteExecutionServer RemoteCallError) warns once and marks handled.
    src_no_dst_rpc = _AlignableSource("trainer", Wire(), [])
    dst_no_rpc = FakeDestination("s1", [])
    self._make_aligned(dst_no_rpc, sources=[src_no_dst_rpc], align=True)
    with self.assertLogs(level="WARNING") as logs:
      self.assertIs(self.sync(policy_version=1).state, RoundState.COMMITTED)
    self.assertIn("get_weight_mesh_shapes", "\n".join(logs.output))
    self.assertEmpty(src_no_dst_rpc.align_calls)
    with self.assertNoLogs(level="WARNING"):
      self.assertIs(self.sync(policy_version=2).state, RoundState.COMMITTED)

    # 3. Missing trainer RPC (plain FakeSource triggers real RemoteCallError)
    # and rollout_mesh_shapes_configured=False warn once and mark handled.
    for src, pattern in (
        (FakeSource("trainer", Wire(), []), "set_rollout_mesh_shapes"),
        (
            _AlignableSource("trainer", Wire(), [], configured=False),
            "does not support rollout mesh shape alignment",
        ),
    ):
      with self.subTest(pattern=pattern, src_type=type(src).__name__):
        dst = _MeshShapesDestination("s1", [], mesh_shapes={"w": [4, 2]})
        self._make_aligned(dst, sources=[src], align=True)
        with self.assertLogs(level="WARNING") as logs:
          self.assertIs(self.sync(policy_version=1).state, RoundState.COMMITTED)
        self.assertIn(pattern, "\n".join(logs.output))
        self.assertEqual(dst.mesh_shape_calls, 1)
        self.assertIs(self.sync(policy_version=2).state, RoundState.COMMITTED)
        self.assertEqual(dst.mesh_shape_calls, 1)

    # 4. Direct AttributeError from a custom handle missing the method also
    # degrades cleanly, while unrelated AttributeError is rejected.
    self.assertTrue(
        weight_sync_coordinator._is_missing_rpc_error(  # pylint: disable=protected-access
            AttributeError(
                "'LegacyWorker' object has no attribute"
                " 'get_weight_mesh_shapes'"
            ),
            "get_weight_mesh_shapes",
        )
    )
    self.assertFalse(
        weight_sync_coordinator._is_missing_rpc_error(  # pylint: disable=protected-access
            AttributeError("'NoneType' object has no attribute 'shape'"),
            "get_weight_mesh_shapes",
        )
    )

  def test_unrelated_attribute_errors_propagate_loudly(self):
    # Internal AttributeError bugs inside worker methods (wrapped by
    # RemoteExecutionServer as RemoteCallError [AttributeError]) must never be
    # masked as missing-method fallbacks.
    bad_errors = (
        AttributeError("'NoneType' object has no attribute 'shape'"),
        AttributeError(
            "'InnerHelper' object has no attribute 'get_weight_mesh_shapes'"
        ),
    )
    for exc in bad_errors:
      with self.subTest(side="destination", exc=str(exc)):
        src = _AlignableSource("trainer", Wire(), [])
        dst = _MeshShapesDestination("s1", [], side_effect=exc)
        self._make_aligned(dst, sources=[src], align=True)
        with self.assertRaisesRegex(Exception, "has no attribute"):
          self.sync(policy_version=1)
        self.assertEqual(self.coordinator.round_index, 0)
        self.assertEqual(src.prepare_calls, 0)

      with self.subTest(side="source", exc=str(exc)):
        src = _AlignableSource("trainer", Wire(), [], side_effect=exc)
        dst = _MeshShapesDestination("s1", [], mesh_shapes={"w": [4, 2]})
        self._make_aligned(dst, sources=[src], align=True)
        with self.assertRaisesRegex(Exception, "has no attribute"):
          self.sync(policy_version=1)
        self.assertEqual(self.coordinator.round_index, 0)
        self.assertEqual(src.prepare_calls, 0)

  def test_mixed_destination_errors_re_raise_real_error_and_reject_mixed_fleet(
      self,
  ):
    # A fast missing-RPC error on s0 must wait for s1 and re-raise s1's real
    # error without marking sources aligned.
    src_err = _AlignableSource("trainer", Wire(), [])
    dst_no_rpc = FakeDestination("s0", [])
    dst_boom = _MeshShapesDestination(
        "s1", [], side_effect=RuntimeError("rpc boom"), delay_s=0.05
    )
    self._make_aligned(dst_no_rpc, dst_boom, sources=[src_err], align=True)
    with self.assertRaisesRegex(Exception, "rpc boom"):
      self.sync(policy_version=1)
    self.assertEqual(dst_boom.mesh_shape_calls, 1)
    self.assertEqual(self.coordinator.round_index, 0)
    self.assertEqual(src_err.prepare_calls, 0)
    self.assertEmpty(self.coordinator._aligned_sources)  # pylint: disable=protected-access

    # Mixed-version fleet (missing-RPC + responding worker) fails loudly.
    for peer_shapes in ({"w": [4, 2]}, None):
      with self.subTest(peer_shapes=peer_shapes):
        src_mix = _AlignableSource("trainer", Wire(), [])
        dst_old = FakeDestination("s0", [])
        dst_new = _MeshShapesDestination(
            "s1", [], mesh_shapes=peer_shapes, delay_s=0.05
        )
        self._make_aligned(dst_old, dst_new, sources=[src_mix], align=True)
        with self.assertRaisesRegex(RuntimeError, "Mixed rollout fleet"):
          self.sync(policy_version=1)
        self.assertEqual(dst_new.mesh_shape_calls, 1)
        self.assertEqual(self.coordinator.round_index, 0)
        self.assertEqual(src_mix.prepare_calls, 0)
        self.assertEmpty(src_mix.align_calls)
        self.assertEmpty(self.coordinator._aligned_sources)  # pylint: disable=protected-access

  def test_multi_source_partial_failure_settles_siblings_before_returning(self):
    shapes = {"w": [4, 2]}
    src_fail = _AlignableSource(
        "trainer-0",
        Wire(),
        [],
        side_effect=RuntimeError("src0 boom"),
        instance_id="t0",
    )
    src_slow = _AlignableSource(
        "trainer-1", Wire(), [], align_delay_s=0.05, instance_id="t1"
    )
    dst = _MeshShapesDestination("s1", [], mesh_shapes=shapes)
    self._make_aligned(dst, sources=[src_fail, src_slow], align=True)

    async def _run():
      with self.assertRaisesRegex(Exception, "src0 boom"):
        await self.coordinator.sync(policy_version=1)
      # Sibling must have settled before sync() returned, so no orphaned task
      # can mutate _aligned_sources after return or reset_after_recovery().
      self.assertEqual(src_slow.align_calls, [{"mesh_shapes": shapes}])
      self.assertEqual(self.coordinator.round_index, 0)
      self.assertEqual(src_fail.prepare_calls, 0)
      self.assertEqual(src_slow.prepare_calls, 0)
      self.assertLen(self.coordinator._aligned_sources, 1)  # pylint: disable=protected-access
      self.coordinator.reset_after_recovery()
      await asyncio.sleep(0.08)
      self.assertEmpty(self.coordinator._aligned_sources)  # pylint: disable=protected-access

    asyncio.run(_run())

  def test_empty_destinations_skips_without_marking_sources_aligned(self):
    src = _AlignableSource("trainer", Wire(), [])
    dst = _MeshShapesDestination("s1", [], mesh_shapes={"w": [4, 2]})
    self._make_aligned(dst, sources=[src], align=True)
    source_targets = self.coordinator._targets(datatypes.Role.ACTOR.value)  # pylint: disable=protected-access
    asyncio.run(
        self.coordinator._maybe_align_sources_to_rollout(source_targets, [])  # pylint: disable=protected-access
    )
    self.assertEmpty(src.align_calls)
    self.assertEmpty(self.coordinator._aligned_sources)  # pylint: disable=protected-access

  def test_validation_rejects_invalid_alignment_options(self):
    registry = worker_registry.WorkerRegistry()
    handler = weight_sync_coordinator.NullHandler()
    bad_align: Any = "true"
    with self.assertRaisesRegex(
        TypeError, "align_trainer_sharding_to_rollout must be a bool"
    ):
      weight_sync_coordinator.WeightSyncCoordinator(
          registry=registry,
          handler=handler,
          align_trainer_sharding_to_rollout=bad_align,
      )
    for bad_bytes in (True, False, -1, 1.5):
      with self.subTest(bad_bytes=bad_bytes):
        with self.assertRaisesRegex(
            ValueError,
            "align_trainer_replicate_max_bytes must be a non-negative int",
        ):
          weight_sync_coordinator.WeightSyncCoordinator(
              registry=registry,
              handler=handler,
              align_trainer_replicate_max_bytes=bad_bytes,
          )


class PreTransferDestinationEvictionTest(
    CoordinatorTestBase, parameterized.TestCase
):
  """Tests in-place pre-transfer eviction and post-transfer fail-closed rules."""

  def _make_evicting(
      self,
      *destinations: FakeDestination,
      pending_ids: set[str] | frozenset[str] = frozenset(),
      ft_enabled: bool = True,
      auto_h2d: bool = True,
      align_trainer_sharding_to_rollout: bool = False,
      handler: weight_sync.WeightSyncHandler | None = None,
      sources=None,
      retry_backoff_s: float | None = 0.0,
  ):
    self.make(
        *destinations, sources=sources, auto_h2d=auto_h2d, handler=handler
    )
    for wid in pending_ids:
      worker_registry_testing.set_status(
          self.registry,
          wid,
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
    self.ftm = fault_tolerance_manager.FaultToleranceManager(
        self.registry,
        config=datatypes.FaultToleranceConfig(enabled=ft_enabled),
    )
    if retry_backoff_s is not None:
      self.enterContext(
          mock.patch.object(
              weight_sync_coordinator,
              "_PRE_TRANSFER_RETRY_BACKOFF_S",
              retry_backoff_s,
          )
      )
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        controller_id="test-controller",
        first_uuid=1,
        timeouts=FAST_TIMEOUTS,
        auto_h2d=auto_h2d,
        align_trainer_sharding_to_rollout=align_trainer_sharding_to_rollout,
        on_destination_failed=self.ftm.on_weight_sync_destination_failed,
    )
    return self.coordinator

  def _inject_transport_error(
      self,
      worker_id: str,
      method_name: str,
      exc: BaseException,
      *,
      fail_times: int | None = None,
  ) -> list[int]:
    """Counts `method_name` calls on `worker_id`, failing the first `fail_times`."""
    handle = self.registry.handle(worker_id)
    orig_asubmit = handle.asubmit
    count = [0]

    async def _failing_asubmit(name, *args, **kwargs):
      if name == method_name:
        count[0] += 1
        if fail_times is None or count[0] <= fail_times:
          raise exc
      return await orig_asubmit(name, *args, **kwargs)

    handle.asubmit = _failing_asubmit
    return count

  @parameterized.named_parameters(
      ("bind_ft_disabled", "bind_weight_sync", False),
      ("bind_ft_enabled", "bind_weight_sync", True),
      ("metadata_ft_disabled", "get_weight_sync_metadata", False),
      ("metadata_ft_enabled", "get_weight_sync_metadata", True),
      ("pre_ft_disabled", "pre_weight_sync", False),
      ("pre_ft_enabled", "pre_weight_sync", True),
  )
  def test_pending_newcomer_evicted_in_place_regardless_of_ft_enabled(
      self, method_name: str, ft_enabled: bool
  ):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-pending", [])

    async def _fail(*args, **kwargs):
      del args, kwargs
      raise ConnectionResetError(f"pending failed in {method_name}")

    setattr(bad, method_name, _fail)
    self._make_evicting(
        good, bad, pending_ids={"s-pending"}, ft_enabled=ft_enabled
    )
    prepared = asyncio.Event()

    result = self.sync(
        policy_version=2,
        destination_statuses=(
            worker_registry.AdmissionStatus.ACTIVE,
            worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
        ),
        source_prepared=prepared,
    )

    self.assertTrue(result.success)
    self.assertTrue(prepared.is_set())
    self.assertEqual(good.serving, expected_pattern(2))
    self.assertEqual(self.sources[0].prepare_calls, 1)
    self.assertEqual(self.sources[0].release_calls, 1)
    self.assertEqual(result.uuid, 1)
    self.assertEqual([w.worker_id for w in result.workers], ["s-good"])
    self.assertEqual([u.job_name for u in result.destination_units], ["s-good"])
    self.assertNotIn("s-pending", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())

  @parameterized.named_parameters(
      ("manifest_mismatch", "manifest", True, "manifest_preflight:"),
      ("auto_h2d_mismatch", "auto_h2d", False, "auto_h2d_preflight:"),
      ("register_failure", "register", True, "register_work_unit:"),
  )
  def test_preflight_and_registration_failures_evict_single_bad_dest(
      self, failure_kind: str, auto_h2d: bool, expected_phase_prefix: str
  ):
    good = FakeDestination("s-good", [], auto_h2d=auto_h2d)
    bad = FakeDestination("s-bad", [], auto_h2d=True)
    self._make_evicting(
        good,
        bad,
        pending_ids={"s-bad"},
        ft_enabled=False,
        auto_h2d=auto_h2d,
    )
    if failure_kind == "manifest":
      orig_meta = bad.get_weight_sync_metadata

      async def _bad_manifest():
        raw = await orig_meta()
        return [dataclasses.replace(raw[0], global_shape=(8,)), *raw[1:]]

      bad.get_weight_sync_metadata = _bad_manifest
    elif failure_kind == "register":
      orig_register = self.handler.register_work_unit

      def _fail_bad_register(meta):
        if meta.unit.job_name == "s-bad":
          raise RuntimeError("controller rejected s-bad")
        orig_register(meta)

      self.handler.register_work_unit = _fail_bad_register

    eviction_calls: list[tuple[str, bool]] = []
    orig_cb = self.coordinator._on_destination_failed  # pylint: disable=protected-access
    assert orig_cb is not None

    def _spy_cb(handle, reason, allow_active=True):
      eviction_calls.append((reason, allow_active))
      return orig_cb(handle, reason, allow_active)

    with mock.patch.object(
        self.coordinator, "_on_destination_failed", side_effect=_spy_cb
    ):
      result = self.sync(
          policy_version=1,
          destination_statuses=(
              worker_registry.AdmissionStatus.ACTIVE,
              worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
          ),
      )

    self.assertTrue(result.success)
    self.assertLen(eviction_calls, 1)
    self.assertStartsWith(eviction_calls[0][0], expected_phase_prefix)
    self.assertFalse(eviction_calls[0][1])
    self.assertEqual(good.serving, expected_pattern(1))
    self.assertNotIn("s-bad", self.registry.worker_ids())
    self.assertEqual([w.worker_id for w in result.workers], ["s-good"])
    self.assertEqual([u.job_name for u in result.destination_units], ["s-good"])

  @parameterized.named_parameters(
      ("cached_status_ft_enabled", "status", True),
      ("cached_status_ft_disabled", "status", False),
      ("pre_weight_sync_ft_enabled", "pre", True),
      ("pre_weight_sync_ft_disabled", "pre", False),
  )
  def test_active_pre_transfer_failure_evicts_only_when_ft_enabled(
      self, phase: str, ft_enabled: bool
  ):
    good = FakeDestination("s-good", [])
    good._info = datatypes.WorkerInfo(  # pylint: disable=protected-access
        worker_id="s-good",
        instance_id="s-good-1",
        roles=frozenset({datatypes.Role.ROLLOUT.value}),
    )
    dying = FakeDestination("s-dying", [])
    dying._info = datatypes.WorkerInfo(  # pylint: disable=protected-access
        worker_id="s-dying",
        instance_id="s-dying-1",
        roles=frozenset({datatypes.Role.ROLLOUT.value}),
    )
    self._make_evicting(good, dying, ft_enabled=ft_enabled, auto_h2d=True)

    # Round 1 warms _ControlPlaneCache for both ACTIVE destinations.
    r1 = self.sync(policy_version=1)
    self.assertTrue(r1.success)

    method = (
        "get_weight_sync_status" if phase == "status" else "pre_weight_sync"
    )
    self._inject_transport_error(
        "s-dying", method, ConnectionResetError(f"s-dying dead in {phase}")
    )

    if ft_enabled:
      r2 = self.sync(policy_version=2)
      self.assertTrue(r2.success)
      self.assertEqual(good.serving, expected_pattern(2))
      self.assertNotIn("s-good:abort", self.log)
      self.assertEqual(self.sources[0].prepare_calls, 2)
      self.assertEqual(self.sources[0].release_calls, 2)
      self.assertNotIn("s-dying", self.registry.worker_ids())
      self.assertNotIn("s-dying", self.coordinator._cache.dst_metadata)  # pylint: disable=protected-access
      self.assertEqual([w.worker_id for w in r2.workers], ["s-good"])
    else:
      with self.assertRaises(weight_sync_coordinator.WeightSyncError):
        self.sync(policy_version=2)
      self.assertIn("s-dying", self.registry.worker_ids())
      self.assertEqual(good.serving, expected_pattern(1))

  def test_mixed_pending_and_active_failure_fails_closed_when_ft_disabled(self):
    good = FakeDestination("s-good", [])
    bad_active = FakeDestination("s-active-bad", [])
    bad_pending = FakeDestination("s-pending-bad", [])
    self._make_evicting(
        good,
        bad_active,
        bad_pending,
        pending_ids={"s-pending-bad"},
        ft_enabled=False,
    )
    self._inject_transport_error(
        "s-active-bad", "bind_weight_sync", ConnectionResetError("bind failed")
    )
    self._inject_transport_error(
        "s-pending-bad", "bind_weight_sync", ConnectionResetError("bind failed")
    )

    with self.assertRaises(weight_sync_coordinator.WeightSyncError):
      self.sync(
          policy_version=1,
          destination_statuses=(
              worker_registry.AdmissionStatus.ACTIVE,
              worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
          ),
      )

    # Un-evictable ACTIVE worker must stay registered and round must not commit.
    self.assertIn("s-active-bad", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())
    self.assertEqual(good.serving, [0.0, 0.0, 0.0, 0.0])

  def test_all_destinations_failing_raises_without_evicting_fleet(self):
    d0 = FakeDestination("s0", [])
    d1 = FakeDestination("s1", [])
    self._make_evicting(d0, d1, ft_enabled=True)
    self._inject_transport_error(
        "s0", "bind_weight_sync", ConnectionResetError("all dead")
    )
    self._inject_transport_error(
        "s1", "bind_weight_sync", ConnectionResetError("all dead")
    )

    with self.assertRaises(weight_sync_coordinator.WeightSyncError):
      self.sync(policy_version=1)

    self.assertIn("s0", self.registry.worker_ids())
    self.assertIn("s1", self.registry.worker_ids())

  @parameterized.named_parameters(
      ("transfer_failed", "transfer_failed", True),
      ("transfer_outcome_unknown", "transfer_unknown", False),
      ("post_transfer_pre_auto_h2d_false", "post_transfer_pre", False),
      ("weight_sync_h2d", "weight_sync", True),
      ("post_weight_sync", "post_weight_sync", True),
  )
  def test_failures_at_or_after_transfer_always_fail_closed(
      self, failure_point: str, auto_h2d: bool
  ):
    good = FakeDestination("s-good", [], auto_h2d=auto_h2d)
    bad = FakeDestination("s-bad", [], auto_h2d=auto_h2d)
    self._make_evicting(good, bad, ft_enabled=True, auto_h2d=auto_h2d)

    if failure_point == "transfer_failed":
      self.handler.transfer = lambda *a, **kw: weight_sync.TransferResult(
          req_id=kw.get("req_id", ""), success=False, message="transport failed"
      )
    elif failure_point == "transfer_unknown":

      def _raise_unknown(*args, **kwargs):
        del args, kwargs
        raise weight_sync.TransferOutcomeUnknownError("STATUS_FAILED")

      self.handler.transfer = _raise_unknown
    elif failure_point == "post_transfer_pre":
      self._inject_transport_error(
          "s-bad",
          "pre_weight_sync",
          ConnectionResetError(f"failed at {failure_point}"),
      )
    elif failure_point == "weight_sync":
      self._inject_transport_error(
          "s-bad",
          "weight_sync",
          ConnectionResetError(f"failed at {failure_point}"),
      )
    elif failure_point == "post_weight_sync":
      self._inject_transport_error(
          "s-bad",
          "post_weight_sync",
          ConnectionResetError(f"failed at {failure_point}"),
      )
      self._inject_transport_error(
          "s-bad",
          "get_weight_sync_status",
          ConnectionResetError(f"failed at {failure_point}"),
      )

    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
      self.sync(policy_version=1)

    self.assertIn("s-bad", self.registry.worker_ids())
    if failure_point == "transfer_unknown":
      self.assertIs(
          ctx.exception.result.state, RoundState.UNKNOWN_TRANSFER_STATE
      )
      self.assertIsNotNone(self.coordinator.poisoned)
      self.assertEqual(self.sources[0].release_calls, 0)
    elif failure_point == "post_weight_sync":
      self.assertIs(ctx.exception.result.state, RoundState.FAILED_NEEDS_RESTART)
      self.assertIsNotNone(self.coordinator.poisoned)

  def test_releases_source_after_transfer_overlap_preserved_with_eviction(self):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])
    release_started = asyncio.Event()
    h2d_entered = asyncio.Event()
    self._make_evicting(good, bad, ft_enabled=True)
    self._inject_transport_error(
        "s-bad", "bind_weight_sync", ConnectionResetError("s-bad bind failed")
    )

    orig_release = self.sources[0].release_weight_sync

    async def _track_release(req):
      release_started.set()
      return await orig_release(req)

    orig_h2d = good.weight_sync

    async def _wait_for_overlap(req):
      h2d_entered.set()
      await asyncio.wait_for(release_started.wait(), timeout=2.0)
      return await orig_h2d(req)

    self.sources[0].release_weight_sync = _track_release
    good.weight_sync = _wait_for_overlap

    with mock.patch.object(
        FakeHandler,
        "releases_source_after_transfer",
        new_callable=mock.PropertyMock,
        return_value=True,
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertTrue(h2d_entered.is_set())
    self.assertTrue(release_started.is_set())
    self.assertNotIn("s-bad", self.registry.worker_ids())

  def test_align_sources_evicts_dead_dest_before_prepare(self):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])

    async def _good_shapes():
      return {"w": [1, 1]}

    good.get_weight_mesh_shapes = _good_shapes
    self._make_evicting(
        good, bad, ft_enabled=True, align_trainer_sharding_to_rollout=True
    )
    self._inject_transport_error(
        "s-bad",
        "get_weight_mesh_shapes",
        ConnectionResetError("s-bad dead during mesh shape query"),
    )

    result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertNotIn("s-bad", self.registry.worker_ids())
    self.assertEqual([w.worker_id for w in result.workers], ["s-good"])

  @parameterized.named_parameters(
      ("pre_quiesce_bind", "bind_weight_sync"),
      ("pre_weight_sync", "pre_weight_sync"),
  )
  def test_transport_cancelled_error_evicts_while_caller_cancel_propagates(
      self, method_name: str
  ):
    good = FakeDestination("s-good", [])
    broken = FakeDestination("s-broken", [])
    self._make_evicting(good, broken, ft_enabled=True)
    broken_handle = self.registry.handle("s-broken")

    async def _transport_cancel(*args, **kwargs):
      del args, kwargs
      raise asyncio.CancelledError("grpc channel closed")

    setattr(broken, method_name, _transport_cancel)
    with mock.patch.object(
        remote_execution,
        "is_transport_error",
        autospec=True,
        side_effect=lambda exc, *, handle=None: handle is broken_handle,
    ):
      result = self.sync(policy_version=1)
    self.assertTrue(result.success)
    self.assertNotIn("s-broken", self.registry.worker_ids())

    # External task cancellation must propagate immediately without eviction.
    good2 = FakeDestination("s-good2", [])
    other = FakeDestination("s-other", [])
    self._make_evicting(good2, other, ft_enabled=True)
    setattr(other, method_name, _transport_cancel)
    with self.assertRaises(asyncio.CancelledError):
      self.sync(policy_version=1)
    self.assertIn("s-other", self.registry.worker_ids())

  @parameterized.named_parameters(
      ("pre_quiesce_bind", "bind_weight_sync", RoundState.PREPARING),
      ("pre_weight_sync", "pre_weight_sync", RoundState.ABORTED),
  )
  def test_transport_cancelled_raises_weight_sync_error_without_callback(
      self, method_name: str, expected_state: RoundState
  ):
    good = FakeDestination("s-good", [])
    broken = FakeDestination("s-broken", [])
    self.make(good, broken)
    broken_handle = self.registry.handle("s-broken")

    async def _transport_cancel(*args, **kwargs):
      del args, kwargs
      raise asyncio.CancelledError("grpc channel closed")

    setattr(broken, method_name, _transport_cancel)
    with mock.patch.object(
        remote_execution,
        "is_transport_error",
        autospec=True,
        side_effect=lambda exc, *, handle=None: handle is broken_handle,
    ):
      with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
        self.sync(policy_version=1)
    self.assertIs(ctx.exception.result.state, expected_state)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertTrue(
        any("ClosedActorError" in f for f in ctx.exception.result.failures),
        ctx.exception.result.failures,
    )
    self.assertIn("s-broken", self.registry.worker_ids())

  def test_mixed_pre_failure_rolls_back_without_aborting_evicted_handle(self):
    good = FakeDestination("s-good", [])
    bad_pending = FakeDestination("s-pending", [])
    bad_active = FakeDestination("s-active", [])

    async def _fail_pending(*args, **kwargs):
      del args, kwargs
      raise ConnectionResetError("pending died in pre")

    async def _closed_abort(*args, **kwargs):
      del args, kwargs
      self.log.append("s-pending:abort")
      raise remote_execution.ClosedActorError("evicted handle closed")

    async def _fail_active(*args, **kwargs):
      del args, kwargs
      raise RuntimeError("active transient error in pre")

    bad_pending.pre_weight_sync = _fail_pending
    bad_pending.abort_weight_sync = _closed_abort
    bad_active.pre_weight_sync = _fail_active
    self._make_evicting(
        good,
        bad_pending,
        bad_active,
        pending_ids={"s-pending"},
        ft_enabled=False,
    )

    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
      self.sync(
          policy_version=1,
          destination_statuses=(
              worker_registry.AdmissionStatus.ACTIVE,
              worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
          ),
      )

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertNotIn("s-pending:abort", self.log)
    self.assertIn("s-good:abort", self.log)
    self.assertNotIn("s-pending", self.registry.worker_ids())
    self.assertNotIn(
        "s-pending",
        [u.job_name for u in ctx.exception.result.destination_units],
    )
    self.assertIn("s-active", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())

  def test_caller_cancel_during_pre_after_earlier_eviction_stays_unpoisoned(
      self,
  ):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])

    async def _closed_abort(*args, **kwargs):
      del args, kwargs
      self.log.append("s-bad:abort")
      raise remote_execution.ClosedActorError("evicted handle closed")

    bad.abort_weight_sync = _closed_abort
    pre_entered = asyncio.Event()
    release_pre = asyncio.Event()
    orig_pre = good.pre_weight_sync

    async def _blocking_pre(sync_request=None):
      pre_entered.set()
      await release_pre.wait()
      return await orig_pre(sync_request)

    good.pre_weight_sync = _blocking_pre
    self._make_evicting(good, bad, ft_enabled=True)
    self._inject_transport_error(
        "s-bad", "bind_weight_sync", ConnectionResetError("s-bad dead in bind")
    )

    async def _run():
      task = asyncio.create_task(self.coordinator.sync(policy_version=1))
      await pre_entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())
    self.assertIsNone(self.coordinator.poisoned)
    self.assertNotIn("s-bad:abort", self.log)
    self.assertIn("s-good:abort", self.log)
    self.assertNotIn("s-bad", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())

  def test_caller_cancel_during_partial_eviction_rollback_skips_evicted(self):
    good = FakeDestination("s-good", [])
    bad_pending = FakeDestination("s-pending", [])
    bad_active = FakeDestination("s-active", [])

    async def _fail_pending(*args, **kwargs):
      del args, kwargs
      raise ConnectionResetError("pending died in pre")

    async def _closed_abort(*args, **kwargs):
      del args, kwargs
      self.log.append("s-pending:abort")
      raise remote_execution.ClosedActorError("evicted handle closed")

    async def _fail_active(*args, **kwargs):
      del args, kwargs
      raise RuntimeError("active transient error in pre")

    abort_entered = asyncio.Event()
    orig_good_abort = good.abort_weight_sync
    first_abort = True

    async def _blocking_first_abort(sync_request=None):
      nonlocal first_abort
      if first_abort:
        first_abort = False
        abort_entered.set()
        await asyncio.Event().wait()
      return await orig_good_abort(sync_request)

    bad_pending.pre_weight_sync = _fail_pending
    bad_pending.abort_weight_sync = _closed_abort
    bad_active.pre_weight_sync = _fail_active
    good.abort_weight_sync = _blocking_first_abort
    self._make_evicting(
        good,
        bad_pending,
        bad_active,
        pending_ids={"s-pending"},
        ft_enabled=False,
    )

    async def _run():
      task = asyncio.create_task(
          self.coordinator.sync(
              policy_version=1,
              destination_statuses=(
                  worker_registry.AdmissionStatus.ACTIVE,
                  worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
              ),
          )
      )
      await abort_entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())
    self.assertIsNone(self.coordinator.poisoned)
    self.assertNotIn("s-pending:abort", self.log)
    self.assertIn("s-good:abort", self.log)
    self.assertNotIn("s-pending", self.registry.worker_ids())

  def test_mixed_source_and_dest_registration_failure_does_not_evict(self):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])
    self._make_evicting(good, bad, pending_ids={"s-bad"}, ft_enabled=True)
    orig_reg = self.handler.register_work_unit

    def _fail_src_and_bad(metadata):
      if metadata.unit.job_name in ("trainer", "s-bad"):
        raise RuntimeError(f"register boom on {metadata.unit.job_name}")
      return orig_reg(metadata)

    self.handler.register_work_unit = _fail_src_and_bad
    with self.assertRaises(weight_sync_coordinator.WeightSyncError):
      self.sync(
          policy_version=1,
          destination_statuses=(
              worker_registry.AdmissionStatus.ACTIVE,
              worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
          ),
      )
    self.assertIn("s-bad", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())

  def test_on_destination_failed_exception_is_treated_as_declined(self):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])

    self.make(good, bad)
    self._inject_transport_error(
        "s-bad", "pre_weight_sync", ConnectionResetError("s-bad dead in pre")
    )

    def _exploding_callback(handle, reason, allow_active=True):
      del handle, reason, allow_active
      raise RuntimeError("callback exploded")

    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        controller_id="test-controller",
        first_uuid=1,
        timeouts=FAST_TIMEOUTS,
        on_destination_failed=_exploding_callback,
    )
    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertIn("s-good:abort", self.log)
    failures_text = " ".join(ctx.exception.result.failures)
    self.assertIn("s-bad dead in pre", failures_text)
    self.assertNotIn("callback exploded", failures_text)
    self.assertIn("s-bad", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())

  def test_worker_phase_transport_cancel_during_reconcile_evicts_cleanly(self):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])

    async def _fail_pre(*args, **kwargs):
      del args, kwargs
      raise ConnectionResetError("s-bad pre failed")

    async def _cancel_status(*args, **kwargs):
      del args, kwargs
      raise asyncio.CancelledError("grpc channel closed during reconcile")

    async def _closed_abort(*args, **kwargs):
      del args, kwargs
      raise remote_execution.ClosedActorError("evicted handle closed")

    bad.pre_weight_sync = _fail_pre
    bad.get_weight_sync_status = _cancel_status
    bad.abort_weight_sync = _closed_abort
    self._make_evicting(good, bad, ft_enabled=True)
    bad_handle = self.registry.handle("s-bad")

    with mock.patch.object(
        remote_execution,
        "is_transport_error",
        autospec=True,
        side_effect=lambda exc, *, handle=None: handle is bad_handle,
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertNotIn("s-bad", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())

    # Genuine (non-transport) cancellation during reconciliation must propagate.
    good2 = FakeDestination("s-good2", [])
    other = FakeDestination("s-other", [])
    other.pre_weight_sync = _fail_pre
    other.get_weight_sync_status = _cancel_status
    self._make_evicting(good2, other, ft_enabled=True)
    with self.assertRaises(asyncio.CancelledError):
      self.sync(policy_version=1)
    self.assertIn("s-other", self.registry.worker_ids())

  @parameterized.named_parameters(
      ("pre_app_error", "pre_app", True),
      ("bind_app_error", "bind_app", True),
      ("manifest_mismatch", "manifest", True),
      ("auto_h2d_mismatch", "auto_h2d", False),
      ("register_failure", "register", True),
  )
  def test_active_non_transport_pre_transfer_failures_fail_closed_even_when_ft_enabled(
      self, failure_kind: str, auto_h2d: bool
  ):
    good = FakeDestination("s-good", [], auto_h2d=auto_h2d)
    bad = FakeDestination("s-bad", [], auto_h2d=True)
    self._make_evicting(good, bad, ft_enabled=True, auto_h2d=auto_h2d)
    if failure_kind == "pre_app":
      async def _pre_app_err(*args, **kwargs):
        del args, kwargs
        raise remote_execution.RemoteCallError("sampler bug in pre")

      bad.pre_weight_sync = _pre_app_err
    elif failure_kind == "bind_app":
      async def _bind_app_err(*args, **kwargs):
        del args, kwargs
        raise remote_execution.RemoteCallError("sampler bug in bind")

      bad.bind_weight_sync = _bind_app_err
    elif failure_kind == "manifest":
      orig_meta = bad.get_weight_sync_metadata

      async def _bad_manifest():
        raw = await orig_meta()
        return [dataclasses.replace(raw[0], global_shape=(8,))]

      bad.get_weight_sync_metadata = _bad_manifest
    elif failure_kind == "register":
      orig_register = self.handler.register_work_unit

      def _fail_bad_register(meta):
        if meta.unit.job_name == "s-bad":
          raise RuntimeError("controller rejected s-bad")
        orig_register(meta)

      self.handler.register_work_unit = _fail_bad_register

    with self.assertRaises(weight_sync_coordinator.WeightSyncError):
      self.sync(policy_version=1)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertIn("s-bad", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())

  def test_manifest_preflight_evicts_empty_metadata_newcomer(self):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])
    self._make_evicting(good, bad, pending_ids={"s-bad"}, ft_enabled=False)

    async def _empty_meta():
      return []

    bad.get_weight_sync_metadata = _empty_meta
    eviction_reasons: list[str] = []
    orig_cb = self.coordinator._on_destination_failed  # pylint: disable=protected-access

    def _spy(handle, reason, allow_active=True):
      eviction_reasons.append(reason)
      return orig_cb(handle, reason, allow_active)

    self.coordinator._on_destination_failed = _spy  # pylint: disable=protected-access
    result = self.sync(
        policy_version=1,
        destination_statuses=(
            worker_registry.AdmissionStatus.ACTIVE,
            worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
        ),
    )
    self.assertTrue(result.success)
    self.assertNotIn("s-bad", self.registry.worker_ids())
    self.assertIn("s-good", self.registry.worker_ids())
    self.assertTrue(
        any(r.startswith("manifest_preflight:") for r in eviction_reasons),
        eviction_reasons,
    )

  @parameterized.named_parameters(
      ("mesh_shapes", "get_weight_mesh_shapes", False, True),
      ("cached_status", "get_weight_sync_status", True, False),
      ("bind", "bind_weight_sync", False, False),
      ("metadata", "get_weight_sync_metadata", False, False),
      ("pre_auto_h2d", "pre_weight_sync", False, False),
  )
  def test_transient_blip_recovers_without_eviction_on_pre_transfer_rpcs(
      self, method_name: str, warm_cache: bool, align_sharding: bool
  ):
    good = FakeDestination("s-good", [])
    flaky = FakeDestination("s-flaky", [])
    if warm_cache:
      good._info = datatypes.WorkerInfo(  # pylint: disable=protected-access
          worker_id="s-good",
          instance_id="s-good-1",
          roles=frozenset({datatypes.Role.ROLLOUT.value}),
      )
      flaky._info = datatypes.WorkerInfo(  # pylint: disable=protected-access
          worker_id="s-flaky",
          instance_id="s-flaky-1",
          roles=frozenset({datatypes.Role.ROLLOUT.value}),
      )
    if align_sharding:

      async def _shapes():
        return {"w": [1, 1]}

      good.get_weight_mesh_shapes = _shapes
      flaky.get_weight_mesh_shapes = _shapes
    self._make_evicting(
        good,
        flaky,
        ft_enabled=True,
        auto_h2d=True,
        align_trainer_sharding_to_rollout=align_sharding,
    )
    if warm_cache:
      self.assertTrue(self.sync(policy_version=1).success)

    flaky_calls = self._inject_transport_error(
        "s-flaky",
        method_name,
        remote_execution.TransientTransportError("UNAVAILABLE blip"),
        fail_times=2,
    )
    good_calls = self._inject_transport_error(
        "s-good", method_name, RuntimeError("unused"), fail_times=0
    )

    result = self.sync(policy_version=2)

    self.assertTrue(result.success)
    self.assertEqual(flaky_calls[0], 3)
    self.assertEqual(good_calls[0], 1)
    self.assertEqual(good.serving, expected_pattern(2))
    self.assertEqual(flaky.serving, expected_pattern(2))
    self.assertIn("s-flaky", self.registry.worker_ids())
    self.assertEqual(self.sources[0].prepare_calls, 2 if warm_cache else 1)

  @parameterized.named_parameters(
      ("bind", "bind_weight_sync"),
      ("pre", "pre_weight_sync"),
  )
  def test_default_retry_backoff_is_exponential_and_evicts_after_exhaustion(
      self, method_name: str
  ):
    good = FakeDestination("s-good", [])
    dead = FakeDestination("s-dead", [])
    self._make_evicting(good, dead, ft_enabled=True, retry_backoff_s=None)
    dead_calls = self._inject_transport_error(
        "s-dead",
        method_name,
        ConnectionResetError("persistent UNAVAILABLE"),
    )
    sleep_delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
      sleep_delays.append(delay)

    with mock.patch.object(
        weight_sync_coordinator.asyncio, "sleep", side_effect=_fake_sleep
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertEqual(dead_calls[0], 3)
    self.assertEqual(sleep_delays, [0.5, 1.0])
    self.assertNotIn("s-dead", self.registry.worker_ids())
    self.assertEqual([w.worker_id for w in result.workers], ["s-good"])

  @parameterized.named_parameters(
      (
          "remote_call_error",
          "bind_weight_sync",
          remote_execution.RemoteCallError("app bug"),
          False,
          True,
          False,
      ),
      (
          "timeout_error",
          "pre_weight_sync",
          TimeoutError("phase deadline"),
          False,
          False,
          True,
      ),
      (
          "grpc_deadline_exceeded",
          "pre_weight_sync",
          None,
          False,
          False,
          True,
      ),
      (
          "closed_actor_error",
          "bind_weight_sync",
          remote_execution.ClosedActorError("closed"),
          False,
          False,
          True,
      ),
      (
          "closed_handle",
          "bind_weight_sync",
          ConnectionResetError("reset"),
          True,
          False,
          True,
      ),
  )
  def test_non_retryable_pre_transfer_errors_are_not_retried(
      self,
      method_name: str,
      exc: BaseException | None,
      close_handle: bool,
      expect_error: bool,
      expect_evicted: bool,
  ):
    if exc is None:
      grpc_lib = remote_execution._grpc_lib  # pylint: disable=protected-access
      grpc_aio = remote_execution._grpc_aio_lib  # pylint: disable=protected-access
      if grpc_lib is None or grpc_aio is None:
        self.skipTest("grpc is not available")
      exc = grpc_aio.AioRpcError(
          grpc_lib.StatusCode.DEADLINE_EXCEEDED,
          initial_metadata=grpc_aio.Metadata(),
          trailing_metadata=grpc_aio.Metadata(),
          details="deadline exceeded",
      )
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])
    self._make_evicting(good, bad, ft_enabled=True)
    bad_handle = self.registry.handle("s-bad")
    bad_calls = self._inject_transport_error(
        "s-bad", method_name, exc, fail_times=1
    )
    if close_handle:
      bad_handle.sync_close()
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(
        weight_sync_coordinator.asyncio, "sleep", sleep_mock
    ):
      if expect_error:
        with self.assertRaises(WeightSyncError):
          self.sync(policy_version=1)
      else:
        self.assertTrue(self.sync(policy_version=1).success)

    self.assertEqual(bad_calls[0], 1)
    sleep_mock.assert_not_called()
    if expect_evicted:
      self.assertNotIn("s-bad", self.registry.worker_ids())
    else:
      self.assertIn("s-bad", self.registry.worker_ids())

  @parameterized.named_parameters(
      ("pre_weight_sync", "pre_weight_sync"),
      ("weight_sync_h2d", "weight_sync"),
  )
  def test_post_transfer_rpc_is_not_retried(self, method_name: str):
    good = FakeDestination("s-good", [], auto_h2d=False)
    bad = FakeDestination(
        "s-bad", [], auto_h2d=False, status_unreachable=True
    )
    self._make_evicting(good, bad, ft_enabled=True, auto_h2d=False)
    bad_calls = self._inject_transport_error(
        "s-bad",
        method_name,
        ConnectionResetError("post-transfer blip"),
        fail_times=1,
    )
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(
        weight_sync_coordinator.asyncio, "sleep", sleep_mock
    ):
      with self.assertRaises(WeightSyncError):
        self.sync(policy_version=1)

    self.assertEqual(bad_calls[0], 1)
    sleep_mock.assert_not_called()
    self.assertIn("s-bad", self.registry.worker_ids())

  def test_caller_cancel_during_retry_backoff_aborts_without_eviction(self):
    good = FakeDestination("s-good", [])
    flaky = FakeDestination("s-flaky", [])
    self._make_evicting(good, flaky, ft_enabled=True, auto_h2d=True)
    self._inject_transport_error(
        "s-flaky", "pre_weight_sync", ConnectionResetError("blip")
    )
    sleeping = asyncio.Event()

    async def _blocking_sleep(delay: float) -> None:
      del delay
      sleeping.set()
      await asyncio.Event().wait()

    async def _run() -> None:
      with mock.patch.object(
          weight_sync_coordinator.asyncio, "sleep", side_effect=_blocking_sleep
      ):
        task = asyncio.create_task(self.coordinator.sync(policy_version=1))
        await sleeping.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await task

    asyncio.run(_run())
    self.assertIsNone(self.coordinator.poisoned)
    self.assertIn("s-good:abort", self.log)
    self.assertIn("s-flaky", self.registry.worker_ids())

  def test_pre_weight_sync_lost_reply_reconciles_without_retry(self):
    good = FakeDestination("s-good", [])
    flaky = FakeDestination("s-flaky", [])
    self._make_evicting(good, flaky, ft_enabled=True, auto_h2d=True)
    handle = self.registry.handle("s-flaky")
    orig_asubmit = handle.asubmit
    calls = 0

    async def _lose_first_reply(name, *args, **kwargs):
      nonlocal calls
      if name == "pre_weight_sync":
        calls += 1
        await orig_asubmit(name, *args, **kwargs)
        raise ConnectionResetError("reply lost after prepared")
      return await orig_asubmit(name, *args, **kwargs)

    handle.asubmit = _lose_first_reply
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(
        weight_sync_coordinator.asyncio, "sleep", sleep_mock
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertEqual(calls, 1)
    sleep_mock.assert_not_called()

  def test_standalone_coordinator_retries_transient_blip_without_callback(self):
    dest = FakeDestination("s-only", [])
    self.make(dest)
    self.enterContext(
        mock.patch.object(
            weight_sync_coordinator, "_PRE_TRANSFER_RETRY_BACKOFF_S", 0.0
        )
    )
    calls = self._inject_transport_error(
        "s-only", "bind_weight_sync", ConnectionResetError("blip"), fail_times=1
    )
    result = self.sync(policy_version=1)
    self.assertTrue(result.success)
    self.assertEqual(calls[0], 2)

  @parameterized.named_parameters(
      ("bind", "bind_weight_sync"),
      ("pre", "pre_weight_sync"),
  )
  def test_slow_transport_failure_exceeding_budget_evicts_without_retry(
      self, method_name: str
  ):
    good = FakeDestination("s-good", [])
    slow = FakeDestination("s-slow", [])
    self._make_evicting(
        good, slow, ft_enabled=True, auto_h2d=True, retry_backoff_s=0.02
    )
    self.enterContext(
        mock.patch.object(
            weight_sync_coordinator, "_PRE_TRANSFER_RETRY_BUDGET_S", 0.07
        )
    )
    handle = self.registry.handle("s-slow")
    orig_asubmit = handle.asubmit
    now = [0.0]
    calls = 0
    sleep_delays: list[float] = []

    async def _slow_fail(name, *args, **kwargs):
      nonlocal calls
      if name == method_name:
        calls += 1
        # Attempt 0: 0.02 + 0.02 <= 0.07 (retries).
        # Attempt 1: elapsed 0.06 + next backoff 0.04 > 0.07 (stops).
        # Catches both resetting started_s per attempt (0.02 + 0.04 <= 0.07)
        # and omitting + delay_s (0.06 <= 0.07).
        now[0] += 0.02
        raise remote_execution.TransientTransportError("keepalive timeout")
      return await orig_asubmit(name, *args, **kwargs)

    async def _fake_sleep(delay: float) -> None:
      sleep_delays.append(delay)
      now[0] += delay

    handle.asubmit = _slow_fail

    async def _run():
      loop = asyncio.get_running_loop()
      with (
          mock.patch.object(loop, "time", side_effect=lambda: now[0]),
          mock.patch.object(
              weight_sync_coordinator.asyncio, "sleep", side_effect=_fake_sleep
          ),
      ):
        return await self.coordinator.sync(policy_version=1)

    result = asyncio.run(_run())

    self.assertTrue(result.success)
    self.assertEqual(calls, 2)
    self.assertEqual(sleep_delays, [0.02])
    self.assertNotIn("s-slow", self.registry.worker_ids())

  def test_handle_closed_during_retry_backoff_stops_without_retrying(self):
    good = FakeDestination("s-good", [])
    bad = FakeDestination("s-bad", [])
    self._make_evicting(good, bad, ft_enabled=True)
    bad_handle = self.registry.handle("s-bad")
    bad_calls = self._inject_transport_error(
        "s-bad", "bind_weight_sync", ConnectionResetError("blip")
    )

    async def _close_during_sleep(delay: float) -> None:
      del delay
      bad_handle.sync_close()

    sleep_mock = mock.AsyncMock(side_effect=_close_during_sleep)
    with mock.patch.object(
        weight_sync_coordinator.asyncio, "sleep", sleep_mock
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertEqual(bad_calls[0], 1)
    sleep_mock.assert_called_once()
    self.assertNotIn("s-bad", self.registry.worker_ids())

  def test_pre_weight_sync_retries_when_worker_reports_idle_after_disconnect(
      self,
  ):
    good = FakeDestination("s-good", [])
    flaky = FakeDestination("s-flaky", [])
    self._make_evicting(good, flaky, ft_enabled=True, auto_h2d=True)
    handle = self.registry.handle("s-flaky")
    orig_asubmit = handle.asubmit
    calls = 0

    async def _admit_then_drop_once(name, *args, **kwargs):
      nonlocal calls
      if name == "pre_weight_sync":
        calls += 1
        if calls == 1:
          # Simulate gRPC server cancelling rpc_task on peer disconnect after
          # worker opened the round (phase "idle"); retry must succeed.
          flaky.tracker.admit(args[0], "prepared")
          raise ConnectionResetError("stream dropped mid-pre")
      return await orig_asubmit(name, *args, **kwargs)

    handle.asubmit = _admit_then_drop_once
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(
        weight_sync_coordinator.asyncio, "sleep", sleep_mock
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertEqual(calls, 2)
    sleep_mock.assert_called_once()
    self.assertIn("s-flaky", self.registry.worker_ids())
    self.assertEqual(flaky.serving, expected_pattern(1))

  def test_pre_weight_sync_does_not_retry_when_worker_reports_aborted(self):
    good = FakeDestination("s-good", [])
    aborted = FakeDestination("s-aborted", [])
    self._make_evicting(good, aborted, ft_enabled=True, auto_h2d=True)
    handle = self.registry.handle("s-aborted")
    orig_asubmit = handle.asubmit
    calls = 0

    async def _abort_then_drop(name, *args, **kwargs):
      nonlocal calls
      if name == "pre_weight_sync":
        calls += 1
        aborted.tracker.admit(args[0], "aborted")
        aborted.tracker.complete(args[0], "aborted")
        raise ConnectionResetError("stream dropped after abort")
      return await orig_asubmit(name, *args, **kwargs)

    handle.asubmit = _abort_then_drop
    sleep_mock = mock.AsyncMock()
    with mock.patch.object(
        weight_sync_coordinator.asyncio, "sleep", sleep_mock
    ):
      result = self.sync(policy_version=1)

    self.assertTrue(result.success)
    self.assertEqual(calls, 1)
    sleep_mock.assert_not_called()
    self.assertNotIn("s-aborted", self.registry.worker_ids())

  def test_grpc_loopback_pre_transfer_recovers_after_brief_server_restart(
      self,
  ):
    if not remote_execution._GRPC_AVAILABLE:  # pylint: disable=protected-access
      self.skipTest("grpc is not available")
    # Widen initial backoff slightly so the second retry (~1.8s) has ample
    # headroom over gRPC's default 1.0s +/- 20% subchannel reconnect backoff.
    self.enterContext(
        mock.patch.object(
            weight_sync_coordinator, "_PRE_TRANSFER_RETRY_BACKOFF_S", 0.6
        )
    )

    async def _run():
      good = FakeDestination("s-good", [])
      grpc_dest = FakeDestination("s-grpc", [])
      self.make(good)
      self.handler.attach(grpc_dest)
      grpc_dest._log = self.log  # pylint: disable=protected-access
      port = portpicker.pick_unused_port()
      server = remote_execution.GrpcRemoteExecutionServer(
          grpc_dest, enable_bulk_transport=False
      )
      await server.start_serving_async(port=port)
      handle = remote_execution.GrpcRemoteActorHandle(
          target_address=f"grpc://127.0.0.1:{port}",
          rpc_timeout_s=5.0,
      )
      restarted_server: remote_execution.GrpcRemoteExecutionServer | None = None
      try:
        self.registry.register_handle(
            "s-grpc", (datatypes.Role.ROLLOUT,), handle
        )
        worker_registry_testing.set_status(
            self.registry, "s-grpc", worker_registry.AdmissionStatus.ACTIVE
        )
        ftm = fault_tolerance_manager.FaultToleranceManager(
            self.registry, config=datatypes.FaultToleranceConfig(enabled=True)
        )
        coordinator = weight_sync_coordinator.WeightSyncCoordinator(
            registry=self.registry,
            handler=self.handler,
            controller_id="test-controller",
            first_uuid=1,
            timeouts=FAST_TIMEOUTS,
            on_destination_failed=ftm.on_weight_sync_destination_failed,
        )

        # Round 1 establishes a live HTTP/2 subchannel to `server`.
        r1 = await coordinator.sync(policy_version=1)
        self.assertTrue(r1.success)
        self.assertEqual(grpc_dest.serving, expected_pattern(1))

        # Stop the server before round 2 so its first pre-transfer RPC fails
        # over real gRPC with UNAVAILABLE, then bring a fresh server back on
        # the same port deterministically inside the first retry backoff.
        await server.stop_serving(grace=0.0)
        server = None
        real_sleep = asyncio.sleep
        retry_sleeps = 0
        orig_asubmit = handle.asubmit
        round2_calls: dict[str, int] = {}

        async def _count_asubmit(name, *args, **kwargs):
          round2_calls[name] = round2_calls.get(name, 0) + 1
          return await orig_asubmit(name, *args, **kwargs)

        async def _restart_on_first_backoff(delay: float) -> None:
          nonlocal restarted_server, retry_sleeps
          retry_sleeps += 1
          if retry_sleeps == 1:
            restarted_server = remote_execution.GrpcRemoteExecutionServer(
                grpc_dest, enable_bulk_transport=False
            )
            await restarted_server.start_serving_async(port=port)
          await real_sleep(delay)

        handle.asubmit = _count_asubmit
        with mock.patch.object(
            weight_sync_coordinator.asyncio,
            "sleep",
            side_effect=_restart_on_first_backoff,
        ):
          r2 = await coordinator.sync(policy_version=2)
        return r2, retry_sleeps, round2_calls, grpc_dest
      finally:
        await handle.close()
        if restarted_server is not None:
          await restarted_server.stop_serving(grace=0.0)
        if server is not None:
          await server.stop_serving(grace=0.0)

    r2, retry_sleeps, round2_calls, grpc_dest = asyncio.run(_run())
    self.assertTrue(r2.success)
    self.assertIn("s-grpc", self.registry.worker_ids())
    self.assertEqual(grpc_dest.serving, expected_pattern(2))
    self.assertGreaterEqual(retry_sleeps, 1)
    self.assertGreaterEqual(max(round2_calls.values()), 2, round2_calls)

  def _make_drainable_dest(
      self, wid: str, *, auto_h2d: bool
  ) -> FakeDestination:
    dest = FakeDestination(wid, [], auto_h2d=auto_h2d)
    dest._info = dataclasses.replace(dest._info, instance_id=f"inst-{wid}")  # pylint: disable=protected-access
    return dest

  def _setup_drainable(
      self, *wids: str, auto_h2d: bool, ft_enabled: bool = False
  ) -> tuple[FakeDestination, ...]:
    dests = tuple(
        self._make_drainable_dest(wid, auto_h2d=auto_h2d) for wid in wids
    )
    self._make_evicting(*dests, auto_h2d=auto_h2d, ft_enabled=ft_enabled)
    return dests

  def _reject_pre_when_draining(
      self,
      dest: FakeDestination,
      *,
      auto_h2d: bool,
      mark_draining: bool = True,
      err: BaseException | None = None,
      fail_abort: bool = False,
      unregister_in_pre: bool = False,
  ) -> list[bool]:
    wid = dest.info().worker_id
    exc = err or traffic_controller.WorkerDrainingError(
        "Invalid transition from DRAINING to SYNCING"
    )
    marked: list[bool] = []
    if fail_abort:
      dest.abort_weight_sync = mock.AsyncMock(
          side_effect=remote_execution.ClosedActorError("draining closed")
      )

    def _mark():
      marked.append(
          self.registry.mark_draining(wid, self.registry.info(wid).instance_id)
      )

    async def _reject_pre(*_args, **_kwargs):
      if auto_h2d and mark_draining:
        _mark()
      if unregister_in_pre:
        self.registry.unregister(wid)
      raise exc

    if auto_h2d:
      dest.pre_weight_sync = _reject_pre
      return marked

    orig_transfer = self.handler.transfer

    def _hook_transfer(*args, **kwargs):
      if mark_draining:
        _mark()
      dest.pre_weight_sync = _reject_pre
      return orig_transfer(*args, **kwargs)

    self.handler.transfer = _hook_transfer
    return marked

  def _assert_aborted_unpoisoned(self, ctx, d1: FakeDestination) -> None:
    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertTrue(
        any("pre_weight_sync:" in f for f in ctx.exception.result.failures),
        ctx.exception.result.failures,
    )
    self.assertEqual(d1.serving, [0.0] * 4)
    self.assertEqual(self.ftm.weight_sync_evictions_total, 0)

  @parameterized.named_parameters(
      ("auto_h2d_true_marked", True, True, False),
      ("auto_h2d_false_marked", False, True, False),
      ("auto_h2d_true_worker_first", True, False, False),
      ("auto_h2d_false_worker_first", False, False, False),
      ("auto_h2d_true_unregistered", True, True, True),
      ("auto_h2d_false_unregistered", False, True, True),
  )
  def test_draining_destination_dropped_cleanly_in_pre(
      self, auto_h2d: bool, mark_draining: bool, unregister_in_pre: bool
  ):
    self.assertEqual(
        remote_execution.WORKER_DRAINING_ERROR_TYPE,
        traffic_controller.WorkerDrainingError.__name__,
    )
    d1, d2 = self._setup_drainable("s1", "s2", auto_h2d=auto_h2d)
    marked = self._reject_pre_when_draining(
        d2,
        auto_h2d=auto_h2d,
        mark_draining=mark_draining,
        fail_abort=True,
        unregister_in_pre=unregister_in_pre,
    )
    result = self.sync(policy_version=1)
    self.assertEqual(marked, [True] if mark_draining else [])
    self.assertTrue(result.success)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual((d1.serving, d2.serving), (expected_pattern(1), [0.0] * 4))
    self.assertNotIn("s2", self.coordinator._cache.dst_metadata)  # pylint: disable=protected-access
    self.assertIsNone(self.coordinator._cache.last_verified_preflight)  # pylint: disable=protected-access
    if unregister_in_pre:
      self.assertNotIn("s2", self.registry.worker_ids())
    else:
      self.assertEqual(
          self.registry.status("s2"), worker_registry.AdmissionStatus.DRAINING
      )
    self.assertEqual(self.ftm.weight_sync_evictions_total, 0)

  @parameterized.named_parameters(
      ("auto_h2d_true", True),
      ("auto_h2d_false", False),
  )
  def test_all_destinations_draining_in_pre_aborts_without_commit(
      self, auto_h2d: bool
  ):
    d1, d2 = self._setup_drainable("s1", "s2", auto_h2d=auto_h2d)
    m1 = self._reject_pre_when_draining(d1, auto_h2d=auto_h2d, fail_abort=True)
    m2 = self._reject_pre_when_draining(d2, auto_h2d=auto_h2d, fail_abort=True)
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual((m1, m2), ([True], [True]))
    self._assert_aborted_unpoisoned(ctx, d1)
    self.assertEqual(d2.serving, [0.0] * 4)
    self.assertEmpty(self.coordinator._cache.dst_metadata)  # pylint: disable=protected-access
    self.assertIsNone(self.coordinator._cache.last_verified_preflight)  # pylint: disable=protected-access
    for wid in ("s1", "s2"):
      self.assertEqual(
          self.registry.status(wid), worker_registry.AdmissionStatus.DRAINING
      )

  def test_auto_h2d_draining_drop_and_transport_eviction_commits_survivor(self):
    d1, d2, _ = self._setup_drainable(
        "s1", "s2", "s3", auto_h2d=True, ft_enabled=True
    )
    marked = self._reject_pre_when_draining(d2, auto_h2d=True, fail_abort=True)
    self._inject_transport_error(
        "s3", "pre_weight_sync", ConnectionError("worker crashed")
    )
    result = self.sync(policy_version=1)
    self.assertEqual(marked, [True])
    self.assertTrue(result.success and result.state is RoundState.COMMITTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual((d1.serving, d2.serving), (expected_pattern(1), [0.0] * 4))
    self.assertEqual(
        self.registry.status("s2"), worker_registry.AdmissionStatus.DRAINING
    )
    self.assertNotIn("s3", self.registry.worker_ids())
    self.assertEqual(self.ftm.weight_sync_evictions_total, 1)

  @parameterized.named_parameters(
      ("auto_h2d_true", True),
      ("auto_h2d_false", False),
  )
  def test_mixed_draining_and_non_evictable_failure_skips_closed_draining_abort(
      self, auto_h2d: bool
  ):
    d1, d2, d3 = self._setup_drainable(
        "s1", "s2", "s3", auto_h2d=auto_h2d, ft_enabled=True
    )
    marked = self._reject_pre_when_draining(
        d2, auto_h2d=auto_h2d, fail_abort=True
    )
    d3.pre_weight_sync = mock.AsyncMock(
        side_effect=RuntimeError("non-evictable pre bug")
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(marked, [True])
    self._assert_aborted_unpoisoned(ctx, d1)
    self.assertIn("s1:abort", self.log)
    self.assertIn("s3:abort", self.log)
    self.assertTrue(d1.admitting and d1.kv_cache)
    self.assertEqual(
        self.registry.status("s2"), worker_registry.AdmissionStatus.DRAINING
    )

  @parameterized.named_parameters(
      ("draining_runtime_error", True, RuntimeError("post-pause bug")),
      (
          "active_stopped_admission_closed",
          False,
          traffic_controller.AdmissionClosedError("rollout worker is stopped"),
      ),
      (
          "draining_stopped_admission_closed",
          True,
          traffic_controller.AdmissionClosedError("rollout worker is stopped"),
      ),
  )
  def test_post_transfer_pre_non_drain_failures_stay_fail_closed(
      self, mark_draining: bool, err: BaseException
  ):
    d1, d2 = self._setup_drainable("s1", "s2", auto_h2d=False)
    marked = self._reject_pre_when_draining(
        d2, auto_h2d=False, mark_draining=mark_draining, err=err
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(marked, [True] if mark_draining else [])
    self._assert_aborted_unpoisoned(ctx, d1)
    expected_status = (
        worker_registry.AdmissionStatus.DRAINING
        if mark_draining
        else worker_registry.AdmissionStatus.ACTIVE
    )
    self.assertEqual(self.registry.status("s2"), expected_status)


class ParallelStatusProbesTest(CoordinatorTestBase):
  """Verifies recovery and reporting status probes run concurrently."""

  def _install_status_barriers(
      self,
      destinations: Sequence[FakeDestination],
      gated_calls: Sequence[int],
  ) -> dict[int, asyncio.Event]:
    """Blocks each listed 1-based status call until all destinations enter."""
    barriers = {idx: asyncio.Event() for idx in gated_calls}
    in_flight = {idx: 0 for idx in gated_calls}
    expected = len(destinations)
    for dest in destinations:
      orig_status = dest.get_weight_sync_status

      async def _gated(target_dest=dest, orig_fn=orig_status):
        call_idx = target_dest.status_calls + 1
        result = await orig_fn()
        if call_idx in barriers:
          in_flight[call_idx] += 1
          try:
            if in_flight[call_idx] == expected:
              barriers[call_idx].set()
            await barriers[call_idx].wait()
          finally:
            in_flight[call_idx] -= 1
        return result

      dest.get_weight_sync_status = _gated
    return barriers

  def test_record_workers_probes_status_concurrently(self):
    dest_a = FakeDestination("sampler-a", [])
    dest_b = FakeDestination("sampler-b", [])
    self.make(
        dest_a,
        dest_b,
        timeouts=dataclasses.replace(FAST_TIMEOUTS, status=0.3),
    )
    self.handler.raise_on_transfer = weight_sync.TransferOutcomeUnknownError(
        "transfer outcome unknown"
    )

    async def scenario():
      barriers = self._install_status_barriers((dest_a, dest_b), (1,))
      with self.assertRaises(WeightSyncError) as ctx:
        await self.coordinator.sync(1)
      return barriers[1].is_set(), ctx.exception.result

    barrier_opened, result = asyncio.run(scenario())
    self.assertTrue(barrier_opened)
    self.assertIs(result.state, RoundState.UNKNOWN_TRANSFER_STATE)
    self.assertEqual(
        {w.worker_id: w.phase for w in result.workers},
        {"sampler-a": "prepared", "sampler-b": "prepared"},
    )

  def test_cancel_during_post_probes_status_concurrently(self):
    dest_a = FakeDestination("sampler-a", [], delay_after_phase="post")
    dest_b = FakeDestination("sampler-b", [], delay_after_phase="post")
    self.make(
        dest_a,
        dest_b,
        timeouts=dataclasses.replace(FAST_TIMEOUTS, status=0.3),
    )

    async def scenario():
      barriers = self._install_status_barriers((dest_a, dest_b), (1,))
      task = asyncio.ensure_future(self.coordinator.sync(1))
      while (
          not ("sampler-a:post" in self.log and "sampler-b:post" in self.log)
          and not task.done()
      ):
        await asyncio.sleep(0.01)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task
      return barriers[1].is_set()

    barrier_opened = asyncio.run(scenario())
    self.assertTrue(barrier_opened)
    self.assertEqual(self.coordinator.last_committed_version, 1)

  def test_resolve_post_failures_probes_status_concurrently(self):
    dest_a = FakeDestination(
        "sampler-a", [], fail_on="post", fail_persistently=True
    )
    dest_b = FakeDestination(
        "sampler-b", [], fail_on="post", fail_persistently=True
    )
    self.make(
        dest_a,
        dest_b,
        timeouts=dataclasses.replace(FAST_TIMEOUTS, status=0.3),
    )

    async def scenario():
      # Call 2 is the initial post-failure classification loop; call 4 is the
      # post-retry classification loop (calls 1 and 3 are _call_phase polls).
      barriers = self._install_status_barriers((dest_a, dest_b), (2, 4))
      with self.assertRaises(WeightSyncError) as ctx:
        await self.coordinator.sync(1)
      return (
          barriers[2].is_set(),
          barriers[4].is_set(),
          ctx.exception.result,
      )

    b2_opened, b4_opened, result = asyncio.run(scenario())
    self.assertTrue(b2_opened)
    self.assertTrue(b4_opened)
    self.assertIs(result.state, RoundState.ABORTED)


if __name__ == "__main__":
  absltest.main()
