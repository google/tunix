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
import numpy as np
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import otel_registry
from tunix.dist_rl.orchestrator import worker_registry
from tunix.dist_rl.testing import otel_testing
from tunix.dist_rl.testing import worker_registry_testing
from tunix.dist_rl.weight_sync import basic_handler

try:
  from tunix.dist_rl.weight_sync import fs_handler  # pylint: disable=g-import-not-at-top
  from tunix.dist_rl.weight_sync import weight_sync  # pylint: disable=g-import-not-at-top
  from tunix.dist_rl.weight_sync import weight_sync_coordinator  # pylint: disable=g-import-not-at-top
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
      fault_tolerance_config: (
          weight_sync_coordinator.WeightSyncFaultToleranceConfig | None
      ) = None,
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
        fault_tolerance_config=fault_tolerance_config,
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
    # The mismatch is attributed to the destination that caused it.
    [report] = ctx.exception.result.workers
    self.assertEqual(report.worker_id, "sampler")
    self.assertEqual(report.phase, "preparing")
    self.assertIn("manifest preflight", report.error)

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
        ("cancelled", "cancel_task", False),
        ("transport_cancelled", "transport_cancel", False),
        ("accepted", {"req_id": "req-1", "uuid": 1, "phase": "prepared"}, True),
    ):
      with self.subTest(name=name):
        exporter, provider = self._make_provider()
        self.make(FakeDestination("s1", []), otel_logger_provider=provider)
        req = datatypes.WeightSyncRequest(
            policy_version=2,
            extra_config={"req_id": "req-1", "uuid": 1, "round_index": 1},
        )

        async def _run(reply, request=req):
          entered = asyncio.Event()

          class _StubHandle:

            async def asubmit(self, method_name, *args):
              del args
              if method_name != "get_weight_sync_status":
                raise RuntimeError("lost reply")
              if reply == "cancel_task":
                entered.set()
                await asyncio.Future()
              if reply == "transport_cancel":
                fut = asyncio.get_running_loop().create_future()
                fut.cancel()
                return await fut
              return reply

          if reply == "cancel_task":
            task = asyncio.create_task(
                self.coordinator._call_phase(  # pylint: disable=protected-access
                    ("s1", _StubHandle()), "pre_weight_sync", request, 1.0
                )
            )
            await entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
              await task
          elif reply == "transport_cancel":
            err = await self.coordinator._call_phase(  # pylint: disable=protected-access
                ("s1", _StubHandle()), "pre_weight_sync", request, 1.0
            )
            self.assertIsInstance(err, RuntimeError)
          else:
            self.assertIsNone(
                await self.coordinator._call_phase(  # pylint: disable=protected-access
                    ("s1", _StubHandle()), "pre_weight_sync", request, 1.0
                )
            )

        asyncio.run(_run(status_reply))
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


class PreQuiesceFaultToleranceTest(CoordinatorTestBase):

  def _make_evict_callback(self, evicted: list[str]):
    def _evict(handle, exc):
      del exc
      worker_id = self.registry.unregister_handle(handle)
      if worker_id is not None:
        evicted.append(worker_id)

    return _evict

  def test_weight_sync_fault_tolerance_config_validation(self):
    for bad in (True, False, 1.5, "1"):
      with self.subTest(bad=bad):
        with self.assertRaisesRegex(TypeError, "max_retries must be an int"):
          weight_sync_coordinator.WeightSyncFaultToleranceConfig(
              max_retries=bad,  # pyrefly: ignore[bad-argument-type]
              on_destination_failed=lambda h, exc: None,
          )
    with self.assertRaisesRegex(ValueError, "max_retries must be >= 0"):
      weight_sync_coordinator.WeightSyncFaultToleranceConfig(
          max_retries=-1,
          on_destination_failed=lambda h, exc: None,
      )
    with self.assertRaisesRegex(
        ValueError, "max_retries > 0 requires on_destination_failed"
    ):
      weight_sync_coordinator.WeightSyncFaultToleranceConfig(max_retries=1)
    for bad_statuses in (
        "active",
        b"active",
        ("pending_weight_sync",),
        (worker_registry.AdmissionStatus.ACTIVE, "pending_weight_sync"),
    ):
      with self.subTest(bad_statuses=bad_statuses):
        with self.assertRaisesRegex(
            TypeError, "evictable_statuses must be a collection"
        ):
          weight_sync_coordinator.WeightSyncFaultToleranceConfig(
              evictable_statuses=bad_statuses  # pyrefly: ignore[bad-argument-type]
          )

  def test_pre_quiesce_bind_failure_attributes_destination(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])

    async def broken_bind():
      raise ConnectionError("s2 unreachable on bind")

    d2.bind_weight_sync = broken_bind
    self.make(d1, d2)
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()
    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(set(reports), {"s2"})
    self.assertEqual(reports["s2"].phase, "preparing")
    self.assertIn("s2 unreachable on bind", reports["s2"].error)
    self.assertFalse(reports["s2"].needs_restart)

  def test_pre_quiesce_metadata_failure_attributes_destination(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])

    async def broken_metadata():
      raise ConnectionError("s2 unreachable on metadata")

    d2.get_weight_sync_metadata = broken_metadata
    self.make(d1, d2)
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()
    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(set(reports), {"s2"})
    self.assertIn("s2 unreachable on metadata", reports["s2"].error)

  def test_pre_quiesce_empty_metadata_attributes_destination(self):
    d1, d3 = FakeDestination("s1", []), FakeDestination("s3", [])

    async def empty_metadata():
      return []

    d3.get_weight_sync_metadata = empty_metadata
    self.make(d1, d3)
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()
    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(set(reports), {"s3"})
    self.assertIn("empty destination metadata", reports["s3"].error)

  def test_pre_quiesce_auto_h2d_mismatch_attributes_destination(self):
    d1 = FakeDestination("s1", [], auto_h2d=False)
    d2 = FakeDestination("s2", [], auto_h2d=True)
    self.make(d1, d2, auto_h2d=False)
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()
    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(set(reports), {"s2"})
    self.assertIn("auto_h2d preflight", reports["s2"].error)

  def test_pre_quiesce_register_work_unit_failure_attributes_destination(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    self.make(d1, d2)
    orig_register = self.handler.register_work_unit

    def fail_on_s2(metadata):
      if metadata.unit.job_name == "s2":
        raise RuntimeError("s2 control plane port unreachable")
      return orig_register(metadata)

    self.handler.register_work_unit = fail_on_s2
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync()
    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(set(reports), {"s2"})
    self.assertIn("s2 control plane port unreachable", reports["s2"].error)

  def test_pre_quiesce_combined_manifest_and_auto_h2d_mismatches_evict_both_in_one_retry(
      self,
  ):
    d_good = FakeDestination("s1", [], auto_h2d=False)
    d_bad_shape = FakeDestination("s2", [], global_shape=(8,), auto_h2d=False)
    d_bad_h2d = FakeDestination("s3", [], auto_h2d=True)
    evicted: list[str] = []
    self.make(
        d_good,
        d_bad_shape,
        d_bad_h2d,
        auto_h2d=False,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertCountEqual(evicted, ["s2", "s3"])
    self.assertEqual(d_good.serving, expected_pattern(1))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_source_manifest_mismatch_leaves_destination_reports_empty(self):
    # Two source shards disagreeing on global_shape must not blame any
    # destination even when only one destination is registered.
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    orig_prepare = self.sources[0].prepare_weight_sync

    async def conflicting_source(sync_request=None, **kwargs):
      metas = await orig_prepare(sync_request=sync_request, **kwargs)
      bad_copy = dataclasses.replace(
          metas[0],
          unit=dataclasses.replace(metas[0].unit, job_replica_id="1"),
          global_shape=(999,),
      )
      return [metas[0], bad_copy]

    self.sources[0].prepare_weight_sync = conflicting_source
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEmpty(ctx.exception.result.workers)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_empty_source_metadata_aborts_before_bind_without_blaming_destinations(
      self,
  ):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    bind_calls: list[str] = []

    async def failing_bind():
      bind_calls.append("s2")
      raise ConnectionError("s2 down")

    d2.bind_weight_sync = failing_bind
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    prepare_calls = 0

    async def empty_source(sync_request=None, **kwargs):
      del sync_request, kwargs
      nonlocal prepare_calls
      prepare_calls += 1
      return []

    self.sources[0].prepare_weight_sync = empty_source
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(prepare_calls, 1)
    self.assertEmpty(bind_calls)
    self.assertEmpty(ctx.exception.result.workers)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_pre_quiesce_retry_reuses_single_staged_source_and_preserves_otel(
      self,
  ):
    reader = sdk_metrics_export.InMemoryMetricReader()
    meter_provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(meter_provider.shutdown)
    log_exporter = sdk_logs_export.InMemoryLogRecordExporter()
    logger_provider = sdk_logs.LoggerProvider()
    logger_provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(log_exporter)
    )
    self.addCleanup(logger_provider.shutdown)

    d1 = FakeDestination("s1", [], auto_h2d=False)
    d2 = FakeDestination("s2", [], auto_h2d=False)

    async def dead_bind():
      raise ConnectionError("s2 scaled in before bind")

    d2.bind_weight_sync = dead_bind

    prepare_calls: list[str] = []
    release_calls: list[str] = []
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        auto_h2d=False,
        meter_provider=meter_provider,
        otel_logger_provider=logger_provider,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    src = self.sources[0]
    orig_prepare = src.prepare_weight_sync
    orig_release = src.release_weight_sync

    async def spy_prepare(sync_request=None, **kwargs):
      prepare_calls.append(sync_request.extra_config["req_id"])
      return await orig_prepare(sync_request=sync_request, **kwargs)

    async def spy_release(sync_request=None, **kwargs):
      release_calls.append(sync_request.extra_config["req_id"])
      return await orig_release(sync_request=sync_request, **kwargs)

    src.prepare_weight_sync = spy_prepare
    src.release_weight_sync = spy_release

    async def _run():
      source_prepared = asyncio.Event()
      res = await self.coordinator.sync(
          3,
          min_retained_policy_version=2,
          source_prepared=source_prepared,
      )
      return res, source_prepared.is_set()

    result, prepared_set = asyncio.run(_run())
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertTrue(prepared_set)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s2"])
    self.assertIn("s1", self.registry)
    self.assertNotIn("s2", self.registry)
    self.assertEqual(d1.serving, expected_pattern(3))
    self.assertEqual(d1.last_request.min_retained_policy_version, 2)
    # Source weights were staged ONCE on attempt 0 and released ONCE after
    # attempt 1 committed using attempt 0's staged req_id.
    self.assertEqual(prepare_calls, ["wsync-v3-r0"])
    self.assertEqual(release_calls, ["wsync-v3-r0"])

    collected = otel_testing.collect_metrics(reader)
    phase_counts = {
        attrs["phase"]: count
        for _, count, attrs in collected[
            otel_registry.WEIGHT_SYNC_PHASE_SEC_SPEC.name
        ]
    }
    self.assertEqual(phase_counts["total"], 1)
    self.assertEqual(phase_counts["source_prepare"], 1)
    self.assertEqual(phase_counts["release"], 1)
    self.assertEqual(phase_counts["register"], 2)
    self.assertEqual(phase_counts["transfer"], 1)
    self.assertEqual(phase_counts["pre"], 1)
    self.assertEqual(phase_counts["h2d"], 1)
    self.assertEqual(phase_counts["post"], 1)

    records = [r.log_record for r in log_exporter.get_finished_logs()]
    round_dones = [
        r for r in records if r.attributes["tunix.operation"] == "round_done"
    ]
    self.assertLen(round_dones, 2)
    self.assertEqual(round_dones[0].attributes["tunix.state"], "preparing")
    self.assertFalse(round_dones[0].attributes["tunix.ok"])
    self.assertEqual(round_dones[1].attributes["tunix.state"], "committed")
    self.assertTrue(round_dones[1].attributes["tunix.ok"])
    self.assertEqual(records[-1].attributes["tunix.operation"], "round_done")

  def test_fs_handler_re_registers_cached_source_on_pre_quiesce_retry(self):
    handler = fs_handler.FSHandler()
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [])

    async def dead_bind():
      raise ConnectionError("s2 gone before bind")

    d2.bind_weight_sync = dead_bind
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        handler=handler,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    src = self.sources[0]
    orig_prepare = src.prepare_weight_sync

    async def prepare_with_artifact(sync_request=None, **kwargs):
      metas = await orig_prepare(sync_request=sync_request, **kwargs)
      return [
          dataclasses.replace(m, artifact_uri="/tmp/fake-ckpt-v1")
          for m in metas
      ]

    seen_artifact_uris: list[str | None] = []
    orig_d1_ws = d1.weight_sync

    async def fs_weight_sync(sync_request=None, **kwargs):
      seen_artifact_uris.append(sync_request.source_metadata[0].artifact_uri)
      d1.host_staging = expected_pattern(sync_request.policy_version)
      return await orig_d1_ws(sync_request=sync_request, **kwargs)

    d1.weight_sync = fs_weight_sync
    src.prepare_weight_sync = prepare_with_artifact
    with mock.patch.object(
        fs_handler, "_check_finalized_artifact", return_value=(True, "")
    ):
      result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(seen_artifact_uris, ["/tmp/fake-ckpt-v1"])
    self.assertEqual(d1.serving, expected_pattern(1))

  def test_basic_handler_reuses_staged_source_on_pre_quiesce_retry(self):
    exporter = basic_handler.BasicSourceExporter(
        job_name="trainer_basic", bind_port=0, advertised_host="127.0.0.1"
    )
    self.addCleanup(exporter.close)
    receiver = basic_handler.BasicReceiverServer(
        bind_port=0, advertised_host="127.0.0.1"
    )
    self.addCleanup(receiver.close)
    handler = basic_handler.BasicWeightSyncHandler()
    self.addCleanup(handler.close)

    payload = np.arange(8, dtype=np.float32).reshape(2, 4)
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [])

    async def dead_bind():
      raise ConnectionError("s2 gone before bind")

    d2.bind_weight_sync = dead_bind
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        handler=handler,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )

    prepare_req_ids: list[str] = []
    release_req_ids: list[str] = []

    async def basic_prepare(sync_request=None, **kwargs):
      del kwargs
      prepare_req_ids.append(sync_request.extra_config["req_id"])
      return exporter.prepare_weight_sync(
          sync_request,
          {
              "w": basic_handler.RawTensorPayload(
                  buffer=payload, shape=(2, 4), dtype="float32"
              )
          },
      )

    async def basic_release(sync_request=None, **kwargs):
      del kwargs
      release_req_ids.append(sync_request.extra_config["req_id"])
      exporter.release_weight_sync(sync_request)

    async def basic_d1_metadata():
      return [
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId(job_name="s1", data_replica_idx=0),
              control_plane_rpc_address=receiver.address,
              variables=(
                  weight_sync.TensorMetadata(
                      name="w",
                      shape=(2, 4),
                      mesh_shape=(1, 1),
                      layout=(1, 0),
                      item_size=4,
                  ),
              ),
              transport_mode="basic",
              use_ffi=False,
              artifact_uri=receiver.auth_uri,
          )
      ]

    received_tensors: list[np.ndarray] = []
    orig_d1_ws = d1.weight_sync

    async def basic_d1_ws(sync_request=None, **kwargs):
      staged = receiver.pop_round(
          sync_request.extra_config["req_id"],
          sync_request.extra_config["uuid"],
      )
      received_tensors.append(staged["w"].buffer.copy())
      d1.host_staging = expected_pattern(sync_request.policy_version)
      return await orig_d1_ws(sync_request=sync_request, **kwargs)

    self.sources[0].prepare_weight_sync = basic_prepare
    self.sources[0].release_weight_sync = basic_release
    d1.get_weight_sync_metadata = basic_d1_metadata
    d1.weight_sync = basic_d1_ws

    result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(result.req_id, "wsync-v1-r1")
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(prepare_req_ids, ["wsync-v1-r0"])
    self.assertEqual(release_req_ids, ["wsync-v1-r0"])
    self.assertLen(received_tensors, 1)
    np.testing.assert_array_equal(received_tensors[0], payload)

  def test_evictable_statuses_evicts_pending_manifest_mismatch_and_commits_survivors(
      self,
  ):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active = FakeDestination("s1", [])
    d_good = FakeDestination("s-good", [])
    d_bad = FakeDestination("s-bad", [], global_shape=(8,))
    evicted: list[str] = []
    self.make(
        d_active,
        d_good,
        d_bad,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    for wid in ("s-good", "s-bad"):
      worker_registry_testing.set_status(
          self.registry,
          wid,
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
    result = asyncio.run(
        self.coordinator.sync(1, destination_statuses=all_statuses)
    )
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s-bad"])
    self.assertCountEqual(
        [w.worker_id for w in result.workers], ["s1", "s-good"]
    )
    self.assertEqual(d_good.serving, expected_pattern(1))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_evictable_statuses_evicts_pending_malformed_metadata_and_commits_survivor(
      self,
  ):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active = FakeDestination("s1", [])
    d_bad = FakeDestination("s-bad", [])

    async def malformed_metadata():
      return ["not-a-dict"]

    d_bad.get_weight_sync_metadata = malformed_metadata
    evicted: list[str] = []
    evict_reasons: list[str] = []
    evict = self._make_evict_callback(evicted)

    def track_evict(handle, exc):
      evict_reasons.append(str(exc))
      evict(handle, exc)

    self.make(
        d_active,
        d_bad,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=track_evict,
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-bad",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    result = asyncio.run(
        self.coordinator.sync(2, destination_statuses=all_statuses)
    )
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(evicted, ["s-bad"])
    self.assertLen(evict_reasons, 1)
    self.assertIn("invalid destination metadata", evict_reasons[0])
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_evictable_statuses_aborts_on_active_failure_without_evicting(self):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active_bad = FakeDestination("s1", [])
    d_pending_ok = FakeDestination("s-pending", [])

    async def broken_active_bind():
      raise ConnectionError("s1 dead")

    d_active_bad.bind_weight_sync = broken_active_bind
    evicted: list[str] = []
    self.make(
        d_active_bad,
        d_pending_ok,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=2,
            on_destination_failed=self._make_evict_callback(evicted),
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(self.coordinator.sync(3, destination_statuses=all_statuses))
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_evictable_statuses_aborts_on_mixed_pending_and_active_failure_without_evicting(
      self,
  ):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active_ok = FakeDestination("s0", [])
    d_active_bad = FakeDestination("s1", [])
    d_pending_bad = FakeDestination("s-pending", [])

    async def broken_bind():
      raise ConnectionError("bind failed")

    d_active_bad.bind_weight_sync = broken_bind
    d_pending_bad.bind_weight_sync = broken_bind
    evicted: list[str] = []
    self.make(
        d_active_ok,
        d_active_bad,
        d_pending_bad,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=2,
            on_destination_failed=self._make_evict_callback(evicted),
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(self.coordinator.sync(1, destination_statuses=all_statuses))
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertIn("s1", self.registry)
    self.assertIn("s-pending", self.registry)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_systemic_all_destination_bind_failure_does_not_evict(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])

    async def fail_bind():
      raise ConnectionError("all down")

    d1.bind_weight_sync = fail_bind
    d2.bind_weight_sync = fail_bind
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_source_prepare_failure_does_not_evict_or_signal_source_prepared(
      self,
  ):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=2,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )

    async def broken_prepare(sync_request=None):
      del sync_request
      raise RuntimeError("trainer prepare failed")

    self.sources[0].prepare_weight_sync = broken_prepare
    signal = asyncio.Event()
    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(self.coordinator.sync(1, source_prepared=signal))
    self.assertFalse(signal.is_set())
    self.assertEmpty(ctx.exception.result.workers)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_source_and_destination_registration_co_failure_does_not_evict(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=2,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    orig_register = self.handler.register_work_unit

    def fail_src_and_dst(metadata):
      if metadata.unit.job_name in (self.sources[0].unit.job_name, "s2"):
        raise RuntimeError(f"controller rejected {metadata.unit.job_name}")
      return orig_register(metadata)

    self.handler.register_work_unit = fail_src_and_dst
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEmpty(ctx.exception.result.workers)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_unremoved_failed_destination_aborts_without_retrying(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])

    async def fail_bind():
      raise ConnectionError("s2 down")

    d2.bind_weight_sync = fail_bind
    calls: list[Any] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=2,
            on_destination_failed=lambda h, exc: calls.append(h),
        ),
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertLen(calls, 1)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_max_retries_zero_evicts_and_raises_without_retrying(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])

    async def fail_bind():
      raise ConnectionError("s2 down")

    d2.bind_weight_sync = fail_bind
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=0,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEqual(evicted, ["s2"])
    self.assertNotIn("s2", self.registry)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_retry_budget_exhaustion_evicts_across_attempts_with_single_stage_and_release(
      self,
  ):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [])
    d3 = FakeDestination("s3", [])

    async def fail_s2():
      raise ConnectionError("s2 down on attempt 0")

    s3_calls = 0

    async def fail_s3_on_retry():
      nonlocal s3_calls
      s3_calls += 1
      if s3_calls >= 2:
        raise ConnectionError("s3 down on attempt 1")

    d2.bind_weight_sync = fail_s2
    d3.bind_weight_sync = fail_s3_on_retry
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        d3,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    prepare_calls = 0
    orig_prepare = self.sources[0].prepare_weight_sync

    async def spy_prepare(sync_request=None, **kwargs):
      nonlocal prepare_calls
      prepare_calls += 1
      return await orig_prepare(sync_request=sync_request, **kwargs)

    self.sources[0].prepare_weight_sync = spy_prepare
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(ctx.exception.result.round_index, 1)
    self.assertEqual(evicted, ["s2", "s3"])
    self.assertIn("s1", self.registry)
    self.assertNotIn("s2", self.registry)
    self.assertNotIn("s3", self.registry)
    self.assertEqual(prepare_calls, 1)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_mid_retry_newcomer_is_excluded_from_retry_attempt(self):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    d_late = FakeDestination("s-late", [])
    late_bind_called = False

    async def broken_late_bind():
      nonlocal late_bind_called
      late_bind_called = True
      raise ConnectionError("broken latecomer")

    d_late.bind_weight_sync = broken_late_bind
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )

    async def s2_fails_and_registers_latecomer():
      self.handler.attach(d_late)
      self.registry.register(d_late)
      worker_registry_testing.set_status(
          self.registry,
          "s-late",
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
      raise ConnectionError("s2 dead")

    d2.bind_weight_sync = s2_fails_and_registers_latecomer
    result = asyncio.run(
        self.coordinator.sync(1, destination_statuses=all_statuses)
    )
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s2"])
    self.assertFalse(late_bind_called)
    self.assertIn("s-late", self.registry)
    self.assertEqual([w.worker_id for w in result.workers], ["s1"])

  def test_transport_initiated_cancelled_bind_attributes_and_recovers(self):
    async def _raise_transport_cancel(*args, **kwargs):
      del args, kwargs
      fut = asyncio.get_running_loop().create_future()
      fut.cancel()
      return await fut

    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    d2.bind_weight_sync = _raise_transport_cancel
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(evicted, ["s2"])
    self.assertIn("s1", self.registry)
    self.assertNotIn("s2", self.registry)
    self.assertEqual(d1.serving, expected_pattern(1))

  def test_caller_cancel_during_pre_quiesce_does_not_evict_and_releases_once(
      self,
  ):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    prepare_calls = 0
    orig_prepare = self.sources[0].prepare_weight_sync

    async def spy_prepare(sync_request=None, **kwargs):
      nonlocal prepare_calls
      prepare_calls += 1
      return await orig_prepare(sync_request=sync_request, **kwargs)

    self.sources[0].prepare_weight_sync = spy_prepare

    async def _run():
      entered = asyncio.Event()

      async def blocked_bind():
        entered.set()
        await asyncio.Future()

      d2.bind_weight_sync = blocked_bind
      task = asyncio.create_task(self.coordinator.sync(1))
      await entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())
    self.assertEmpty(evicted)
    self.assertEqual(prepare_calls, 1)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_caller_cancel_during_retry_attempt_releases_deferred_staged_source_once(
      self,
  ):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )

    async def fail_s2_bind():
      raise ConnectionError("s2 dead on attempt 0")

    d2.bind_weight_sync = fail_s2_bind
    prepare_calls = 0
    orig_prepare = self.sources[0].prepare_weight_sync

    async def spy_prepare(sync_request=None, **kwargs):
      nonlocal prepare_calls
      prepare_calls += 1
      return await orig_prepare(sync_request=sync_request, **kwargs)

    self.sources[0].prepare_weight_sync = spy_prepare

    async def _run():
      retry_entered = asyncio.Event()
      s1_binds = 0

      async def s1_block_on_retry():
        nonlocal s1_binds
        s1_binds += 1
        if s1_binds == 2:
          retry_entered.set()
          await asyncio.Future()

      d1.bind_weight_sync = s1_block_on_retry
      task = asyncio.create_task(self.coordinator.sync(1))
      await retry_entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(prepare_calls, 1)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_caller_cancel_during_source_prepare_propagates_cancelled_error(
      self,
  ):
    # Pins `_call_worker`'s `curr_task.cancelling() > 0` check inside plain
    # `asyncio.gather` (without `return_exceptions=True`): removing the check
    # would convert caller cancellation into `ConnectionError` ->
    # `WeightSyncError`.
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )

    async def _run():
      entered = asyncio.Event()
      source_prepared = asyncio.Event()

      async def blocked_prepare(sync_request=None, **kwargs):
        del sync_request, kwargs
        entered.set()
        await asyncio.Future()

      self.sources[0].prepare_weight_sync = blocked_prepare
      task = asyncio.create_task(
          self.coordinator.sync(1, source_prepared=source_prepared)
      )
      await entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task
      return source_prepared.is_set()

    prepared_set = asyncio.run(_run())
    self.assertFalse(prepared_set)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_colliding_destination_work_unit_id_attributes_failing_worker_only(
      self,
  ):
    d_broken = FakeDestination("s-broken", [])
    d_healthy = FakeDestination("s-healthy", [])
    colliding_unit = d_healthy.unit

    orig_broken_meta = d_broken.get_weight_sync_metadata

    async def colliding_meta():
      metas = await orig_broken_meta()
      return [
          dataclasses.replace(
              m, unit=colliding_unit, control_plane_rpc_address="bad://broken"
          )
          for m in metas
      ]

    d_broken.get_weight_sync_metadata = colliding_meta
    evicted: list[str] = []
    self.make(
        d_broken,
        d_healthy,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    orig_register = self.handler.register_work_unit

    def reject_bad_address(metadata):
      if metadata.control_plane_rpc_address == "bad://broken":
        raise RuntimeError("broken destination endpoint rejected")
      return orig_register(metadata)

    self.handler.register_work_unit = reject_bad_address
    result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s-broken"])
    self.assertIn("s-healthy", self.registry)
    self.assertNotIn("s-broken", self.registry)
    self.assertEqual(d_healthy.serving, expected_pattern(1))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_colliding_source_and_destination_work_unit_id_aborts_on_source_failure(
      self,
  ):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    src_unit = WorkUnitId(
        job_name=self.sources[0].info().worker_id, job_replica_id="0"
    )
    orig_d2_meta = d2.get_weight_sync_metadata

    async def colliding_dst_meta():
      metas = await orig_d2_meta()
      return [
          dataclasses.replace(
              m, unit=src_unit, control_plane_rpc_address="dst://ok"
          )
          for m in metas
      ]

    d2.get_weight_sync_metadata = colliding_dst_meta
    orig_register = self.handler.register_work_unit

    def reject_source_only(metadata):
      if (
          metadata.unit == src_unit
          and metadata.control_plane_rpc_address != "dst://ok"
      ):
        raise RuntimeError("source registration rejected")
      return orig_register(metadata)

    self.handler.register_work_unit = reject_source_only
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEmpty(ctx.exception.result.workers)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_empty_next_participants_after_concurrent_unregister_does_not_retry(
      self,
  ):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])

    async def dead_bind():
      raise ConnectionError("s2 down on bind")

    d2.bind_weight_sync = dead_bind
    evicted: list[str] = []
    evict = self._make_evict_callback(evicted)

    def evict_and_drop_survivor(handle, exc):
      evict(handle, exc)
      self.registry.unregister("s1")

    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=evict_and_drop_survivor,
        ),
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEqual(evicted, ["s2"])
    self.assertIsNone(self.coordinator.last_committed_version)
    self.assertEqual(self.sources[0].release_calls, 1)


class MidRoundFaultToleranceTest(CoordinatorTestBase):
  """Tests for mid-round attribution, rollback certification, and recovery."""

  def _make_evict_callback(self, evicted: list[str]):
    def _evict(handle, exc):
      del exc
      worker_id = self.registry.unregister_handle(handle)
      if worker_id is not None:
        evicted.append(worker_id)

    return _evict

  def test_pre_failure_preserves_per_worker_error_in_report(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [], fail_on="pre", fail_persistently=True)
    self.make(d1, d2)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(reports["s1"].error, "")
    self.assertIn("s2 failed at pre", reports["s2"].error)

  def test_h2d_failure_preserves_per_worker_error_in_report(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination(
        "s2", [], fail_on="weight_sync", fail_persistently=True
    )
    self.make(d1, d2)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(reports["s1"].error, "")
    self.assertIn("s2 failed at weight_sync", reports["s2"].error)

  def test_rollback_over_late_commit_updates_worker_reports(self):
    key = {"req_id": "wsync-v1-r0", "uuid": 1, "policy_version": 1}
    dest_a = FakeDestination(
        "sampler-a",
        [],
        fail_on="post",
        fail_persistently=True,
        round_report_sequence=[
            dict(key, phase="h2d_done"),
            dict(key, phase="h2d_done"),
            dict(key, phase="h2d_done"),
            dict(key, phase="h2d_done"),
            dict(key, phase="committed"),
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
    reports = {w.worker_id: w for w in result.workers}
    self.assertEqual(reports["sampler-a"].phase, "committed")
    self.assertEqual(reports["sampler-a"].error, "")
    self.assertFalse(reports["sampler-a"].needs_restart)
    self.assertEqual(reports["sampler-b"].phase, "aborted")
    self.assertNotEqual(reports["sampler-b"].error, "")
    self.assertFalse(reports["sampler-b"].needs_restart)

  def test_abort_failure_marks_only_failed_worker_needs_restart(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [], fail_on="abort", fail_persistently=True)
    self.make(d1, d2)
    self.handler.result_success = False

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.FAILED_NEEDS_RESTART)
    reports = {w.worker_id: w for w in result.workers}
    self.assertEqual(reports["s1"].phase, "aborted")
    self.assertEqual(reports["s1"].error, "")
    self.assertFalse(reports["s1"].needs_restart)
    self.assertEqual(reports["s2"].phase, "prepared")
    self.assertEqual(reports["s2"].error, "transfer failed")
    self.assertTrue(reports["s2"].needs_restart)

  def test_pre_failure_evicts_and_retries_reusing_single_staged_source(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [], fail_on="pre", fail_persistently=True)
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    prepare_calls = 0
    orig_prepare = self.sources[0].prepare_weight_sync

    async def spy_prepare(sync_request=None, **kwargs):
      nonlocal prepare_calls
      prepare_calls += 1
      return await orig_prepare(sync_request=sync_request, **kwargs)

    self.sources[0].prepare_weight_sync = spy_prepare
    result = self.sync(policy_version=3, min_retained_policy_version=2)

    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(self.coordinator.last_committed_version, 3)
    self.assertEqual(evicted, ["s2"])
    self.assertIn("s1", self.registry)
    self.assertNotIn("s2", self.registry)
    self.assertEqual(d1.serving, expected_pattern(3))
    self.assertEqual(d1.last_request.min_retained_policy_version, 2)
    self.assertEqual(prepare_calls, 1)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_h2d_failure_evicts_and_retries_on_survivor(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination(
        "s2", [], fail_on="weight_sync", fail_persistently=True
    )
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    result = self.sync(policy_version=2)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(d1.serving, expected_pattern(2))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_post_commit_failure_fast_forwards_and_releases_once(self):
    for max_retries in (0, 1):
      with self.subTest(max_retries=max_retries):
        d1 = FakeDestination("s1", [])
        d2 = FakeDestination("s2", [], fail_on="post", fail_persistently=True)
        evicted: list[str] = []
        self.make(
            d1,
            d2,
            fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
                max_retries=max_retries,
                on_destination_failed=self._make_evict_callback(evicted),
            ),
        )
        result = self.sync(policy_version=4, min_retained_policy_version=3)

        self.assertIs(result.state, RoundState.COMMITTED)
        self.assertEqual(self.coordinator.last_committed_version, 4)
        self.assertIsNone(self.coordinator.poisoned)
        self.assertEqual(evicted, ["s2"])
        self.assertEmpty(result.failures)
        self.assertEqual([w.worker_id for w in result.workers], ["s1"])
        self.assertEqual(result.round_index, 0)
        self.assertEqual(d1.serving, expected_pattern(4))
        self.assertEqual(d1.last_request.min_retained_policy_version, 3)
        self.assertEqual(self.sources[0].release_calls, 1)

  def test_fast_forward_ignores_destination_that_turned_pending_mid_round(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination("s2", [], fail_on="post", fail_persistently=True)
    newcomer = FakeDestination("s-new", [])
    evicted: list[str] = []
    evict = self._make_evict_callback(evicted)

    def evict_while_newcomer_turns_pending(handle, exc):
      info = self.registry.register(newcomer)
      worker_registry_testing.set_status(
          self.registry,
          info.worker_id,
          worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
      )
      evict(handle, exc)

    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=0,
            on_destination_failed=evict_while_newcomer_turns_pending,
        ),
    )
    result = asyncio.run(
        self.coordinator.sync(
            4,
            destination_statuses=(
                worker_registry.AdmissionStatus.ACTIVE,
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        )
    )

    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 0)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual([w.worker_id for w in result.workers], ["s1"])
    self.assertIn("s-new", self.registry)
    self.assertEqual(d1.serving, expected_pattern(4))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_evictable_statuses_isolates_pending_mid_round_failures(self):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active = FakeDestination("s1", [])
    d_pending = FakeDestination(
        "s-pending", [], fail_on="pre", fail_persistently=True
    )
    evicted: list[str] = []
    self.make(
        d_active,
        d_pending,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    result = asyncio.run(
        self.coordinator.sync(1, destination_statuses=all_statuses)
    )
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(evicted, ["s-pending"])
    self.assertEqual(d_active.serving, expected_pattern(1))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_evictable_statuses_aborts_and_preserves_poison_on_active_post_failure(
      self,
  ):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active_fail = FakeDestination(
        "s1", [], fail_on="post", fail_persistently=True
    )
    d_pending_ok = FakeDestination("s-pending", [])
    evicted: list[str] = []
    self.make(
        d_active_fail,
        d_pending_ok,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=2,
            on_destination_failed=self._make_evict_callback(evicted),
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(self.coordinator.sync(3, destination_statuses=all_statuses))
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_unknown_transfer_state_never_evicts_retries_or_releases(self):
    d1, d2 = FakeDestination("s1", []), FakeDestination("s2", [])
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=2,
            on_destination_failed=lambda h, exc: evicted.append(repr(h)),
        ),
    )
    self.handler.raise_on_transfer = weight_sync.TransferOutcomeUnknownError(
        "transfer timed out"
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    self.assertIs(ctx.exception.result.state, RoundState.UNKNOWN_TRANSFER_STATE)
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertEmpty(evicted)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEqual(self.sources[0].release_calls, 0)

  def test_hard_crash_with_max_retries_zero_evicts_and_clears_poison(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination(
        "s2", [], fail_on="pre", fail_persistently=True, status_unreachable=True
    )

    async def broken_abort(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise ConnectionError("s2 dead during abort")

    d2.abort_weight_sync = broken_abort
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=0,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    self.assertIs(ctx.exception.result.state, RoundState.FAILED_NEEDS_RESTART)
    self.assertEqual(evicted, ["s2"])
    self.assertIn("s1", self.registry)
    self.assertNotIn("s2", self.registry)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)
    # Subsequent round succeeds without manual reset_after_recovery().
    res_next = self.sync(policy_version=1)
    self.assertIs(res_next.state, RoundState.COMMITTED)

  def test_unblamed_transfer_failure_excludes_pending_and_retries_active(self):
    for auto_h2d in (True, False):
      with self.subTest(auto_h2d=auto_h2d):
        d_active = FakeDestination("s1", [], auto_h2d=auto_h2d)
        d_pending = FakeDestination("s-pending", [], auto_h2d=auto_h2d)
        evicted: list[str] = []
        self.make(
            d_active,
            d_pending,
            auto_h2d=auto_h2d,
            fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
                max_retries=1,
                on_destination_failed=self._make_evict_callback(evicted),
                evictable_statuses=(
                    worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
                ),
            ),
        )
        worker_registry_testing.set_status(
            self.registry,
            "s-pending",
            worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
        )
        transfer = self.handler.transfer

        def transfer_failing_into_pending(
            src_units,
            dst_units,
            orig=transfer,
            pending_unit=d_pending.unit,
            **kwargs,
        ):
          if pending_unit in dst_units:
            raise RuntimeError("newcomer transfer path is down")
          return orig(src_units, dst_units, **kwargs)

        self.handler.transfer = transfer_failing_into_pending
        result = asyncio.run(
            self.coordinator.sync(
                1,
                destination_statuses=(
                    worker_registry.AdmissionStatus.ACTIVE,
                    worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
                ),
            )
        )
        self.assertIs(result.state, RoundState.COMMITTED)
        self.assertEqual(result.round_index, 1)
        self.assertEqual([w.worker_id for w in result.workers], ["s1"])
        self.assertEmpty(evicted)
        self.assertIn("s-pending", self.registry)
        self.assertEqual(d_active.serving, expected_pattern(1))
        self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_false_dead_active_during_transfer_probed_evicted_and_retried(
      self,
  ):
    for failure_mode in ("result_false", "exception"):
      with self.subTest(failure_mode=failure_mode):
        d1 = FakeDestination("s1", [], auto_h2d=False)
        d2 = FakeDestination("s2", [], auto_h2d=False)
        evicted: list[str] = []
        self.make(
            d1,
            d2,
            auto_h2d=False,
            fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
                max_retries=1,
                on_destination_failed=self._make_evict_callback(evicted),
            ),
        )
        prepare_calls = 0
        orig_prepare = self.sources[0].prepare_weight_sync

        async def spy_prepare(sync_request=None, orig=orig_prepare, **kwargs):
          nonlocal prepare_calls
          prepare_calls += 1
          return await orig(sync_request=sync_request, **kwargs)

        self.sources[0].prepare_weight_sync = spy_prepare
        orig_transfer = self.handler.transfer

        def transfer_while_s2_dies(
            src_units,
            dst_units,
            orig=orig_transfer,
            dead=d2,
            mode=failure_mode,
            **kwargs,
        ):
          if dead.unit in dst_units:

            async def dead_status():
              raise ConnectionResetError("s2 dead after transfer")

            dead.get_weight_sync_status = dead_status
            if mode == "exception":
              raise ConnectionError("s2 died mid-H2H transfer")
            return weight_sync.TransferResult(
                req_id=kwargs.get("req_id", ""),
                success=False,
                message="s2 peer reset during H2H transfer",
            )
          return orig(src_units, dst_units, **kwargs)

        self.handler.transfer = transfer_while_s2_dies
        result = self.sync(policy_version=2)

        self.assertIs(result.state, RoundState.COMMITTED)
        self.assertEqual(result.round_index, 1)
        self.assertEqual(evicted, ["s2"])
        self.assertIn("s1", self.registry)
        self.assertNotIn("s2", self.registry)
        self.assertEqual(d1.serving, expected_pattern(2))
        self.assertEqual(prepare_calls, 1)
        self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_false_all_destinations_dead_during_transfer_is_systemic(
      self,
  ):
    d1 = FakeDestination("s1", [], auto_h2d=False)
    d2 = FakeDestination("s2", [], auto_h2d=False)
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        auto_h2d=False,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )

    def transfer_all_dead(src_units, dst_units, **kwargs):
      del src_units, dst_units

      async def dead_status():
        raise ConnectionResetError("destination unreachable")

      d1.get_weight_sync_status = dead_status
      d2.get_weight_sync_status = dead_status
      return weight_sync.TransferResult(
          req_id=kwargs.get("req_id", ""),
          success=False,
          message="all destinations unreachable",
      )

    self.handler.transfer = transfer_all_dead
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_false_caller_cancel_during_liveness_probe_releases_once(
      self,
  ):
    d1 = FakeDestination("s1", [], auto_h2d=False)
    d2 = FakeDestination("s2", [], auto_h2d=False)
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        auto_h2d=False,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    self.handler.result_success = False
    self.handler.result_message = "link down"

    async def _run():
      probe_entered = asyncio.Event()

      async def blocked_status():
        probe_entered.set()
        await asyncio.Future()

      d2.get_weight_sync_status = blocked_status
      task = asyncio.create_task(self.coordinator.sync(1))
      await probe_entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_in_place_h2d_corrupted_sibling_abort_does_not_evict_systemic(self):
    # Models in-place H2D (`RaidenWeightSyncDelegate` / `VllmSampler`): s1
    # fails during `weight_sync` (H2D) while healthy sibling s2 already mutated
    # live HBM in place and rejects `abort_weight_sync` (`_serving_corrupted`).
    # Both destinations become `needs_restart=True`, so the systemic guard
    # refuses eviction and keeps the coordinator poisoned.
    d1 = FakeDestination(
        "s1", [], fail_on="weight_sync", fail_persistently=True, auto_h2d=False
    )
    d2 = FakeDestination(
        "s2", [], fail_on="abort", fail_persistently=True, auto_h2d=False
    )

    abort_called = False

    async def d1_corrupted_abort(sync_request=None, **kwargs):
      nonlocal abort_called
      del sync_request, kwargs
      abort_called = True
      raise RuntimeError("s1 serving weights corrupted during H2D")

    d1.abort_weight_sync = d1_corrupted_abort
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        auto_h2d=False,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    with mock.patch.object(
        type(self.handler),
        "mode",
        new_callable=mock.PropertyMock,
        return_value=weight_sync.WeightSyncMode.RAIDEN,
    ):
      with self.assertRaises(WeightSyncError) as ctx:
        self.sync(policy_version=1)
    self.assertIs(ctx.exception.result.state, RoundState.FAILED_NEEDS_RESTART)
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertTrue(abort_called)
    self.assertIn("s2:abort", self.log)
    self.assertEmpty(evicted)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_true_raiden_transfer_failure_parks_in_unknown_state(self):
    # Under `WeightSyncMode.RAIDEN` with `auto_h2d=True`, chunks stream into
    # live TPU HBM during `transfer()` before destinations latch uncommitted
    # HBM mutation. Refusing rollback parks in `UNKNOWN_TRANSFER_STATE` so
    # healthy destinations never resume serving partially overwritten weights.
    for failure_mode in ("result_false", "exception"):
      with self.subTest(failure_mode=failure_mode):
        d1 = FakeDestination("s1", [], auto_h2d=True)
        d2 = FakeDestination("s2", [], auto_h2d=True)
        evicted: list[str] = []
        self.make(
            d1,
            d2,
            auto_h2d=True,
            fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
                max_retries=1,
                on_destination_failed=self._make_evict_callback(evicted),
            ),
        )
        with mock.patch.object(
            type(self.handler),
            "mode",
            new_callable=mock.PropertyMock,
            return_value=weight_sync.WeightSyncMode.RAIDEN,
        ):
          if failure_mode == "exception":
            self.handler.raise_on_transfer = RuntimeError("stream reset")
          else:
            self.handler.result_success = False
            self.handler.result_message = "stream failed"
          with self.assertRaises(WeightSyncError) as ctx:
            self.sync(policy_version=1)
        self.assertIs(
            ctx.exception.result.state, RoundState.UNKNOWN_TRANSFER_STATE
        )
        self.assertIsNotNone(self.coordinator.poisoned)
        self.assertEmpty(evicted)
        self.assertNotIn("s1:abort", self.log)
        self.assertNotIn("s2:abort", self.log)
        self.assertCountEqual(
            [w.worker_id for w in ctx.exception.result.workers], ["s1", "s2"]
        )
        self.assertTrue(
            all(w.needs_restart for w in ctx.exception.result.workers)
        )
        self.assertEqual(self.sources[0].release_calls, 0)

  def test_auto_h2d_true_raiden_pre_failure_still_rolls_back_and_retries(self):
    d1 = FakeDestination("s1", [], auto_h2d=True)
    d2 = FakeDestination(
        "s2", [], fail_on="pre", fail_persistently=True, auto_h2d=True
    )
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        auto_h2d=True,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    with mock.patch.object(
        type(self.handler),
        "mode",
        new_callable=mock.PropertyMock,
        return_value=weight_sync.WeightSyncMode.RAIDEN,
    ):
      result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(evicted, ["s2"])
    self.assertIn("s1:abort", self.log)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(d1.serving, expected_pattern(1))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_true_raiden_h2d_pre_entry_failure_does_not_abort_and_poisons(
      self,
  ):
    d1 = FakeDestination("s1", [], auto_h2d=True)
    d2 = FakeDestination("s2", [], auto_h2d=True)

    async def fail_h2d_before_entry(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise ConnectionError("s2 weight_sync RPC dropped before worker body")

    d2.weight_sync = fail_h2d_before_entry
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        auto_h2d=True,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    with mock.patch.object(
        type(self.handler),
        "mode",
        new_callable=mock.PropertyMock,
        return_value=weight_sync.WeightSyncMode.RAIDEN,
    ):
      with self.assertRaises(WeightSyncError) as ctx:
        self.sync(policy_version=1)
    self.assertIs(ctx.exception.result.state, RoundState.FAILED_NEEDS_RESTART)
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertEmpty(evicted)
    self.assertNotIn("s1:abort", self.log)
    self.assertNotIn("s2:abort", self.log)
    self.assertCountEqual(
        [w.worker_id for w in ctx.exception.result.workers], ["s1", "s2"]
    )
    self.assertTrue(all(w.needs_restart for w in ctx.exception.result.workers))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_true_raiden_post_transfer_cancel_does_not_abort_and_poisons(
      self,
  ):
    d1 = FakeDestination("s1", [], auto_h2d=True)
    d2 = FakeDestination("s2", [], auto_h2d=True)
    self.make(d1, d2, auto_h2d=True)

    async def _run():
      h2d_entered = asyncio.Event()

      async def block_h2d(sync_request=None, **kwargs):
        del sync_request, kwargs
        h2d_entered.set()
        await asyncio.Future()

      d1.weight_sync = block_h2d
      with mock.patch.object(
          type(self.handler),
          "mode",
          new_callable=mock.PropertyMock,
          return_value=weight_sync.WeightSyncMode.RAIDEN,
      ):
        task = asyncio.create_task(self.coordinator.sync(1))
        await h2d_entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await task

    asyncio.run(_run())
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertNotIn("s1:abort", self.log)
    self.assertNotIn("s2:abort", self.log)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_true_raiden_h2d_failure_cancel_during_record_workers_does_not_abort(
      self,
  ):
    d1 = FakeDestination("s1", [], auto_h2d=True)
    d2 = FakeDestination("s2", [], auto_h2d=True)

    async def fail_h2d(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise ConnectionError("s2 weight_sync RPC dropped")

    d2.weight_sync = fail_h2d
    self.make(d1, d2, auto_h2d=True)

    async def _run():
      status_entered = asyncio.Event()

      async def block_status():
        status_entered.set()
        await asyncio.Future()

      d1.get_weight_sync_status = block_status
      with mock.patch.object(
          type(self.handler),
          "mode",
          new_callable=mock.PropertyMock,
          return_value=weight_sync.WeightSyncMode.RAIDEN,
      ):
        task = asyncio.create_task(self.coordinator.sync(1))
        await status_entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await task

    asyncio.run(_run())
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertNotIn("s1:abort", self.log)
    self.assertNotIn("s2:abort", self.log)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_auto_h2d_false_raiden_h2d_cancel_still_aborts(self):
    d1 = FakeDestination("s1", [], auto_h2d=False)
    d2 = FakeDestination("s2", [], auto_h2d=False)
    self.make(d1, d2, auto_h2d=False)

    async def _run():
      h2d_entered = asyncio.Event()

      async def block_h2d(sync_request=None, **kwargs):
        del sync_request, kwargs
        h2d_entered.set()
        await asyncio.Future()

      d1.weight_sync = block_h2d
      with mock.patch.object(
          type(self.handler),
          "mode",
          new_callable=mock.PropertyMock,
          return_value=weight_sync.WeightSyncMode.RAIDEN,
      ):
        task = asyncio.create_task(self.coordinator.sync(1))
        await h2d_entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await task

    asyncio.run(_run())
    self.assertIn("s1:abort", self.log)
    self.assertIn("s2:abort", self.log)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_transport_cancelled_pre_and_post_recover_via_eviction_and_fast_forward(
      self,
  ):
    async def _raise_transport_cancel(*args, **kwargs):
      del args, kwargs
      fut = asyncio.get_running_loop().create_future()
      fut.cancel()
      return await fut

    # Transport cancel during pre_weight_sync (+ status poll) -> evict + retry.
    d1_pre, d2_pre = FakeDestination("s1", []), FakeDestination("s2", [])
    d2_pre.pre_weight_sync = _raise_transport_cancel
    d2_pre.get_weight_sync_status = _raise_transport_cancel
    evicted: list[str] = []
    self.make(
        d1_pre,
        d2_pre,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    res_pre = self.sync(policy_version=2)
    self.assertIs(res_pre.state, RoundState.COMMITTED)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(d1_pre.serving, expected_pattern(2))

    # Transport cancel during post_weight_sync (+ status poll) -> fast-forward.
    d1_post, d2_post = FakeDestination("s1", []), FakeDestination("s2", [])
    d2_post.post_weight_sync = _raise_transport_cancel
    d2_post.get_weight_sync_status = _raise_transport_cancel
    evicted.clear()
    self.make(
        d1_post,
        d2_post,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    res_post = self.sync(policy_version=3)
    self.assertIs(res_post.state, RoundState.COMMITTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual([w.worker_id for w in res_post.workers], ["s1"])
    self.assertEqual(res_post.round_index, 0)
    self.assertEqual(d1_post.serving, expected_pattern(3))

  def test_partial_abort_failure_does_not_re_poll_cleanly_aborted_peer(self):
    d1 = FakeDestination(
        "s1",
        [],
        round_report_override={
            "req_id": "stale-round",
            "uuid": 0,
            "phase": "committed",
            "policy_version": 0,
        },
    )
    d2 = FakeDestination(
        "s2",
        [],
        fail_on="pre",
        fail_persistently=True,
        status_unreachable=True,
    )

    async def broken_abort(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise ConnectionError("s2 dead during abort")

    d2.abort_weight_sync = broken_abort
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(d1.status_calls, 0)
    self.assertEqual(d1.serving, expected_pattern(1))

  def test_partial_abort_failure_after_transfer_evicts_only_unaborted_peer(
      self,
  ):
    d1 = FakeDestination("s1", [], status_unreachable=True)
    d2 = FakeDestination("s2", [], status_unreachable=True)

    async def broken_abort(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise ConnectionError("s2 dead during abort")

    d2.abort_weight_sync = broken_abort
    evicted: list[str] = []
    evict_reasons: list[str] = []
    evict = self._make_evict_callback(evicted)

    def track_evict(handle, exc):
      evict_reasons.append(str(exc))
      evict(handle, exc)

    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=track_evict,
        ),
    )
    orig_transfer = self.handler.transfer
    calls = 0

    def fail_first_transfer(*args, **kwargs):
      nonlocal calls
      calls += 1
      if calls == 1:
        return weight_sync.TransferResult(
            req_id=kwargs.get("req_id", ""),
            success=False,
            message="transient tx",
        )
      return orig_transfer(*args, **kwargs)

    self.handler.transfer = fail_first_transfer
    result = self.sync(policy_version=2)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(evict_reasons, ["transfer failed"])
    self.assertEqual(d1.serving, expected_pattern(2))

  def test_aborted_peer_with_lost_abort_reply_is_not_blamed(self):
    s1 = FakeDestination(
        "s1", [], fail_on="weight_sync", fail_persistently=True
    )
    s2 = FakeDestination("s2", [])
    orig_abort = s2.abort_weight_sync
    orig_status = s2.get_weight_sync_status
    status_attempts = 0

    async def abort_with_lost_reply(sync_request=None, **kwargs):
      await orig_abort(sync_request=sync_request, **kwargs)
      raise ConnectionResetError("abort reply lost")

    async def status_flaking_once():
      nonlocal status_attempts
      status_attempts += 1
      if status_attempts == 1:
        raise ConnectionResetError("reconcile status blip")
      return await orig_status()

    s2.abort_weight_sync = abort_with_lost_reply
    s2.get_weight_sync_status = status_flaking_once
    evicted: list[str] = []
    self.make(
        s1,
        s2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s1"])
    self.assertEqual(s2.serving, expected_pattern(1))
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)

  def _assert_unattributed_all_active_not_retried(self, *, auto_h2d: bool):
    d1 = FakeDestination("s1", [], auto_h2d=auto_h2d)
    d2 = FakeDestination("s2", [], auto_h2d=auto_h2d)
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        auto_h2d=auto_h2d,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    self.handler.result_success = False
    self.handler.result_message = "unattributed link error"
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)
    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)
    self.assertLen(self.handler.transfers, 1)

  def test_unattributed_all_active_transfer_failure_auto_h2d_true_not_retried(
      self,
  ):
    self._assert_unattributed_all_active_not_retried(auto_h2d=True)

  def test_unattributed_all_active_transfer_failure_auto_h2d_false_not_retried(
      self,
  ):
    self._assert_unattributed_all_active_not_retried(auto_h2d=False)

  def test_auto_h2d_false_dead_active_not_evicted_when_only_pending_evictable(
      self,
  ):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d1 = FakeDestination("s1", [], auto_h2d=False)
    d2 = FakeDestination("s2", [], auto_h2d=False)
    d_pending = FakeDestination("s-pending", [], auto_h2d=False)
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        d_pending,
        auto_h2d=False,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )

    def transfer_while_active_s2_dies(src_units, dst_units, **kwargs):
      del src_units, dst_units

      async def dead_status():
        raise ConnectionResetError("active s2 dead after transfer")

      d2.get_weight_sync_status = dead_status
      return weight_sync.TransferResult(
          req_id=kwargs.get("req_id", ""),
          success=False,
          message="active s2 unreachable",
      )

    self.handler.transfer = transfer_while_active_s2_dies
    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(self.coordinator.sync(1, destination_statuses=all_statuses))

    result = ctx.exception.result
    self.assertIs(result.state, RoundState.ABORTED)
    self.assertEqual(result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)
    reports = {w.worker_id: w for w in result.workers}
    self.assertIn("post-transfer liveness probe", reports["s2"].error)

  def test_auto_h2d_false_dead_pending_evicted_when_only_pending_evictable(
      self,
  ):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active = FakeDestination("s1", [], auto_h2d=False)
    d_pending = FakeDestination("s-pending", [], auto_h2d=False)
    evicted: list[str] = []
    self.make(
        d_active,
        d_pending,
        auto_h2d=False,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
            evictable_statuses=(
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    orig_transfer = self.handler.transfer

    def transfer_while_pending_dies(src_units, dst_units, **kwargs):
      if d_pending.unit in dst_units:

        async def dead_status():
          raise ConnectionResetError("pending worker dead after transfer")

        d_pending.get_weight_sync_status = dead_status
        return weight_sync.TransferResult(
            req_id=kwargs.get("req_id", ""),
            success=False,
            message="pending worker unreachable",
        )
      return orig_transfer(src_units, dst_units, **kwargs)

    self.handler.transfer = transfer_while_pending_dies
    result = asyncio.run(
        self.coordinator.sync(2, destination_statuses=all_statuses)
    )
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(result.round_index, 1)
    self.assertEqual(evicted, ["s-pending"])
    self.assertIn("s1", self.registry)
    self.assertNotIn("s-pending", self.registry)
    self.assertEqual(d_active.serving, expected_pattern(2))
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_unattributed_transfer_lost_abort_reply_downgrades_to_aborted(self):
    s1 = FakeDestination("s1", [])
    s2 = FakeDestination("s2", [])
    orig_abort = s2.abort_weight_sync
    orig_status = s2.get_weight_sync_status
    status_attempts = 0

    async def abort_with_lost_reply(sync_request=None, **kwargs):
      await orig_abort(sync_request=sync_request, **kwargs)
      raise ConnectionResetError("abort reply lost")

    async def status_flaking_once():
      nonlocal status_attempts
      status_attempts += 1
      if status_attempts == 1:
        raise ConnectionResetError("reconcile status blip")
      return await orig_status()

    s2.abort_weight_sync = abort_with_lost_reply
    s2.get_weight_sync_status = status_flaking_once
    self.make(s1, s2)
    self.handler.result_success = False
    self.handler.result_message = "transient tx failure"

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    self.assertIs(ctx.exception.result.state, RoundState.ABORTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_post_rollback_does_not_re_poll_workers_serially(self):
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
            dict(key, phase="committed"),  # _rollback concurrent poll
            {"req_id": "stale", "uuid": 0, "phase": "prepared"},  # if re-polled
        ],
    )
    dest_b = FakeDestination(
        "sampler-b", [], fail_on="post", fail_persistently=True
    )
    self.make(dest_a, dest_b)

    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    self.assertIs(ctx.exception.result.state, RoundState.PARTIALLY_COMMITTED)
    reports = {w.worker_id: w for w in ctx.exception.result.workers}
    self.assertEqual(reports["sampler-a"].phase, "committed")
    self.assertEqual(reports["sampler-a"].error, "")
    self.assertFalse(reports["sampler-a"].needs_restart)
    self.assertEqual(dest_a.status_calls, 5)
    self.assertEqual(reports["sampler-b"].phase, "aborted")
    self.assertNotEqual(reports["sampler-b"].error, "")

  def test_source_preparing_failure_does_not_exclude_pending_and_retry(self):
    all_statuses = (
        worker_registry.AdmissionStatus.ACTIVE,
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    d_active = FakeDestination("s1", [])
    d_pending = FakeDestination("s-pending", [])
    evicted: list[str] = []
    self.make(
        d_active,
        d_pending,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    worker_registry_testing.set_status(
        self.registry,
        "s-pending",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )

    async def broken_prepare(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise RuntimeError("trainer prepare broken")

    self.sources[0].prepare_weight_sync = broken_prepare
    with self.assertRaises(WeightSyncError) as ctx:
      asyncio.run(self.coordinator.sync(1, destination_statuses=all_statuses))

    self.assertIs(ctx.exception.result.state, RoundState.PREPARING)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertEmpty(evicted)
    self.assertIn("s-pending", self.registry)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_unremoved_poisoned_mid_round_destination_preserves_poison(self):
    d1 = FakeDestination("s1", [])
    d2 = FakeDestination(
        "s2", [], fail_on="pre", fail_persistently=True, status_unreachable=True
    )

    async def broken_abort(sync_request=None, **kwargs):
      del sync_request, kwargs
      raise ConnectionError("s2 dead during abort")

    d2.abort_weight_sync = broken_abort
    callback_calls: list[Any] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=lambda h, exc: callback_calls.append(h),
        ),
    )
    with self.assertRaises(WeightSyncError) as ctx:
      self.sync(policy_version=1)

    self.assertIs(ctx.exception.result.state, RoundState.FAILED_NEEDS_RESTART)
    self.assertEqual(ctx.exception.result.round_index, 0)
    self.assertLen(callback_calls, 1)
    self.assertIn("s2", self.registry)
    self.assertIsNotNone(self.coordinator.poisoned)
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_cancelled_round_with_retries_releases_source_before_round_done(self):
    log_exporter = sdk_logs_export.InMemoryLogRecordExporter()
    logger_provider = sdk_logs.LoggerProvider()
    logger_provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(log_exporter)
    )
    self.addCleanup(logger_provider.shutdown)

    d1 = FakeDestination("s1", [])
    evicted: list[str] = []
    self.make(
        d1,
        otel_logger_provider=logger_provider,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=1,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )

    async def _run():
      pre_entered = asyncio.Event()

      async def block_pre(sync_request=None, **kwargs):
        del sync_request, kwargs
        pre_entered.set()
        await asyncio.Future()

      d1.pre_weight_sync = block_pre
      task = asyncio.create_task(self.coordinator.sync(1))
      await pre_entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    asyncio.run(_run())
    ops = [
        r.log_record.attributes["tunix.operation"]
        for r in log_exporter.get_finished_logs()
    ]
    self.assertIn("release_done", ops)
    self.assertEqual(ops[-1], "round_done")
    self.assertEqual(self.sources[0].release_calls, 1)

  def test_post_failure_committed_survivor_not_re_polled_for_status(self):
    d1 = FakeDestination("s1", [], status_unreachable=True)
    d2 = FakeDestination(
        "s2",
        [],
        fail_on="post",
        fail_persistently=True,
        status_unreachable=True,
    )
    evicted: list[str] = []
    self.make(
        d1,
        d2,
        fault_tolerance_config=weight_sync_coordinator.WeightSyncFaultToleranceConfig(
            max_retries=0,
            on_destination_failed=self._make_evict_callback(evicted),
        ),
    )
    result = self.sync(policy_version=1)
    self.assertIs(result.state, RoundState.COMMITTED)
    self.assertEqual(evicted, ["s2"])
    self.assertEqual(d1.status_calls, 0)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual(d1.serving, expected_pattern(1))


if __name__ == "__main__":
  absltest.main()
