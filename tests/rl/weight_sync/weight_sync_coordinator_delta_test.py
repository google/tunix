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

"""Tests for delta weight sync rounds driven by `WeightSyncCoordinator`.

The fakes model only what delta weight sync depends on: which generation of
the weights each worker's host copy holds. A source refuses to diff against a
generation it does not hold, and a replica refuses a patch whose base it does
not hold, as the real transport does.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import Any, Optional
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from opentelemetry.sdk import _logs as sdk_logs
from opentelemetry.sdk import metrics as sdk_metrics
from opentelemetry.sdk._logs import export as sdk_logs_export
from opentelemetry.sdk.metrics import export as sdk_metrics_export
from tunix.rl.common import datatypes
from tunix.rl.common import otel_registry
from tunix.rl.infra.orchestrator import worker_registry
from tunix.rl.weight_sync import delta_round_policy
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests.rl import otel_testing
from tunix.tests.rl import worker_registry_testing

_FULL = delta_round_policy.RoundKind.FULL
_DELTA = delta_round_policy.RoundKind.DELTA
_Reason = delta_round_policy.FullReason
_RoundState = weight_sync_coordinator.RoundState

_TIMEOUTS = weight_sync_coordinator.PhaseTimeouts(
    bind=5,
    metadata=5,
    source_prepare=5,
    pre=5,
    transfer=5,
    h2d=5,
    post=5,
    abort=5,
    status=5,
)

_PATCH = weight_sync.PATCH_NAME_SUFFIX
_WEIGHT_NAMES = ["moe/wi", "embedding"]
_DELTA_NAMES = ["embedding", "moe/wi" + _PATCH]
_SUPERSET_NAMES = ["moe/wi", "embedding", "moe/wi" + _PATCH]
# Logical bytes: moe/wi = 8*64*1 = 512; embedding = 16*2 = 32;
# patch = 2*4*40*4 = 1280.
_FULL_BYTES = 512 + 32
_DELTA_BYTES = 32 + 1280


def _variables(
    mesh_shape: tuple[int, ...],
    with_patch: bool = True,
    *,
    patch_capacity: Optional[int] = None,
    source_mesh_shape: tuple[int, ...] = (2, 4),
) -> tuple[weight_sync.TensorMetadata, ...]:
  """A delta-encoded weight, a weight sent whole, and the patch variable."""
  wi = weight_sync.TensorMetadata(
      name="moe/wi",
      shape=(8, 64),
      mesh_shape=mesh_shape,
      layout=(1, 0),
      item_size=1,
      layer_idx=0,
  )
  embedding = weight_sync.TensorMetadata(
      name="embedding",
      shape=(16,),
      mesh_shape=(1,),
      layout=(0,),
      item_size=2,
      layer_idx=1,
  )
  if not with_patch:
    return (wi, embedding)
  patch = weight_sync.TensorMetadata(
      name="moe/wi" + _PATCH,
      shape=(*source_mesh_shape, 40),
      mesh_shape=(*mesh_shape, 1),
      layout=(2, 1, 0),
      item_size=4,
      layer_idx=2,
      patch_capacity=patch_capacity,
  )
  return (wi, embedding, patch)


def _read_bytes_total(reader: sdk_metrics_export.InMemoryMetricReader) -> int:
  data = reader.get_metrics_data()
  if data is None:
    return 0
  total = 0
  for rm in data.resource_metrics:
    for sm in rm.scope_metrics:
      for metric in sm.metrics:
        if metric.name == "tunix.perf.weight_sync.bytes_total":
          for pt in metric.data.data_points:
            if isinstance(pt, sdk_metrics_export.NumberDataPoint):
              total += int(pt.value)
  return total


class _Source:
  """A trainer that delta-encodes against the generation it staged last."""

  def __init__(
      self,
      worker_id: str = "trainer",
      devices: int = 2,
      with_patch: bool = True,
      custom_units: Optional[list[weight_sync.WorkUnitMetadata]] = None,
      d2h_s: Optional[float] = None,
  ):
    self._worker_id = worker_id
    self._incarnation = 1
    self._devices = devices
    self._with_patch = with_patch
    self._custom_units = custom_units
    self.d2h_s = d2h_s
    self.staged_generation: Optional[int] = None
    self.overflow_next_round = False
    self.report_statuses = True
    self.inconsistent_sibling_statuses = False
    self.base_generations: list[Optional[int]] = []
    self.requests: list[datatypes.WeightSyncRequest] = []

  def info(self) -> datatypes.WorkerInfo:
    return datatypes.WorkerInfo(
        worker_id=self._worker_id,
        instance_id=f"{self._worker_id}-{self._incarnation}",
        roles=frozenset({datatypes.Role.ACTOR.value}),
    )

  def restart(self) -> None:
    """Simulates a trainer restart (new incarnation)."""
    self._incarnation += 1

  async def prepare_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> list[weight_sync.WorkUnitMetadata]:
    del kwargs
    self.requests.append(sync_request)
    if self._custom_units is not None:
      return list(self._custom_units)
    config = sync_request.extra_config
    statuses: tuple[str, ...] = ()
    if weight_sync.BASE_GENERATION_KEY in config:
      base = config[weight_sync.BASE_GENERATION_KEY]
      self.base_generations.append(base)
      if base is None or base != self.staged_generation:
        status = "no_base"
      elif self.overflow_next_round:
        status = "overflow"
      else:
        status = "ok"
      self.overflow_next_round = False
      if self.report_statuses:
        statuses = (status,) * self._devices
    self.staged_generation = config["uuid"]
    variables = _variables(
        (2, 4),
        self._with_patch,
        patch_capacity=23 if self._with_patch else None,
    )
    if self.inconsistent_sibling_statuses:
      return [
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId(
                  job_name=self._worker_id, job_replica_id="0"
              ),
              shards=("10.0.0.1:2000",),
              control_plane_rpc_address="10.0.0.1:2500",
              variables=variables,
              delta_device_statuses=statuses,
          ),
          weight_sync.WorkUnitMetadata(
              unit=weight_sync.WorkUnitId(
                  job_name=self._worker_id, job_replica_id="1"
              ),
              shards=("10.0.0.2:2000",),
              control_plane_rpc_address="10.0.0.2:2500",
              variables=variables,
              delta_device_statuses=(),
          ),
      ]
    return [
        weight_sync.WorkUnitMetadata(
            unit=weight_sync.WorkUnitId(job_name=self._worker_id),
            shards=("10.0.0.1:2000",),
            control_plane_rpc_address="10.0.0.1:2500",
            variables=variables,
            delta_device_statuses=statuses,
            d2h_s=self.d2h_s,
        )
    ]

  async def release_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> None:
    del sync_request, kwargs


class _Replica:
  """A rollout replica that keeps a host copy of one generation."""

  def __init__(
      self,
      worker_id: str,
      with_patch: bool = True,
      *,
      auto_h2d: Optional[bool] = None,
      custom_variables: Optional[tuple[weight_sync.TensorMetadata, ...]] = None,
      weight_sync_metrics: Optional[dict[str, Any]] = None,
  ):
    self.worker_id = worker_id
    self._with_patch = with_patch
    self._auto_h2d = auto_h2d
    self._custom_variables = custom_variables
    self.weight_sync_metrics = weight_sync_metrics
    self.lose_next_h2d_reply = False
    self._incarnation = 1
    self.unit = weight_sync.WorkUnitId(job_name=worker_id)
    self.tracker = weight_sync_coordinator.WorkerRoundTracker()
    self.held_generation: Optional[int] = None
    self.serving_generation: Optional[int] = None
    self.fail_next_apply = False
    self.delivered: tuple[list[str], Optional[int], Optional[int]] = (
        [],
        None,
        None,
    )
    self.last_request: Optional[datatypes.WeightSyncRequest] = None
    self.bind_kwargs: list[dict[str, Any]] = []
    self.pre_calls = 0
    self.abort_calls = 0

  def info(self) -> datatypes.WorkerInfo:
    return datatypes.WorkerInfo(
        worker_id=self.worker_id,
        instance_id=f"{self.worker_id}-{self._incarnation}",
        roles=frozenset({datatypes.Role.ROLLOUT.value}),
    )

  def restart(self) -> None:
    """Simulates a process restart: the host copy and round state are gone."""
    self._incarnation += 1
    self.held_generation = None
    self.serving_generation = None
    self.tracker = weight_sync_coordinator.WorkerRoundTracker()

  async def bind_weight_sync(self, **kwargs: Any):
    self.bind_kwargs.append(kwargs)

  async def get_weight_sync_metadata(self):
    variables = (
        self._custom_variables
        if self._custom_variables is not None
        else _variables((2, 1), self._with_patch, patch_capacity=None)
    )
    return [
        weight_sync.WorkUnitMetadata(
            unit=self.unit,
            shards=("10.0.0.2:3000",),
            control_plane_rpc_address="10.0.0.2:3500",
            # Destinations never carry source-side patch_capacity.
            variables=variables,
            auto_h2d=self._auto_h2d,
        )
    ]

  async def pre_weight_sync(self, sync_request=None, **kwargs):
    del kwargs
    self.pre_calls += 1
    self.last_request = sync_request
    if self.tracker.admit(sync_request, "prepared"):
      self.tracker.complete(sync_request, "prepared")

  async def weight_sync(self, sync_request=None, **kwargs):
    del kwargs
    if not self.tracker.admit(sync_request, "h2d_done"):
      return
    names, base, generation = self.delivered
    # Receiving clears what the host copy is known to hold.
    held, self.held_generation = self.held_generation, None
    if self.fail_next_apply:
      self.fail_next_apply = False
      raise RuntimeError(f"{self.worker_id}: apply failed")
    if any(name.endswith(_PATCH) for name in names) and base != held:
      raise RuntimeError(
          f"{self.worker_id}: patch is against generation {base}, host copy"
          f" holds {held}"
      )
    self.held_generation = generation
    self.tracker.complete(sync_request, "h2d_done")
    if self.lose_next_h2d_reply:
      self.lose_next_h2d_reply = False
      raise ConnectionResetError(f"{self.worker_id}: reply lost after h2d")
    policy_version = (
        sync_request.policy_version if sync_request is not None else 0
    )
    if self.weight_sync_metrics is not None:
      return {
          "policy_version": policy_version,
          "weight_sync_metrics": dict(self.weight_sync_metrics),
      }
    return policy_version

  async def post_weight_sync(self, sync_request=None, **kwargs):
    del kwargs
    if self.tracker.admit(sync_request, "committed"):
      self.serving_generation = self.held_generation
      self.tracker.complete(sync_request, "committed")

  async def abort_weight_sync(self, sync_request=None, **kwargs):
    del kwargs
    self.abort_calls += 1
    if self.tracker.admit(sync_request, "aborted"):
      self.tracker.complete(sync_request, "aborted")

  async def get_weight_sync_status(self):
    return self.tracker.report()


class _Handler(weight_sync.WeightSyncHandler):
  """Records what each round registers and hands it to the replicas."""

  transfers_from_staged_copy = True

  def __init__(
      self,
      source: _Source,
      replicas: list[_Replica],
      *,
      accepts_superset: bool = False,
      mode: weight_sync.WeightSyncMode = weight_sync.WeightSyncMode.RAIDEN,
  ):
    self._source = source
    self._replicas = replicas
    self._accepts_superset = accepts_superset
    self._mode = mode
    self.fail_next_transfer = False
    self._registered: dict[weight_sync.WorkUnitId, list[tuple[int, str]]] = {}
    self.rounds: list[dict[str, list[tuple[int, str]]]] = []

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    return self._mode

  @property
  def accepts_destination_superset(self) -> bool:
    return self._accepts_superset

  def register_work_unit(self, metadata: weight_sync.WorkUnitMetadata) -> None:
    self._registered[metadata.unit] = [
        (v.layer_idx, v.name) for v in metadata.variables
    ]

  def transfer(
      self,
      src_units,
      dst_units,
      req_id=None,
      generation: Optional[int] = None,
      **kwargs,
  ) -> weight_sync.TransferResult:
    del kwargs
    self.rounds.append({
        unit.job_name: self._registered[unit]
        for unit in (*src_units, *dst_units)
    })
    if self.fail_next_transfer:
      self.fail_next_transfer = False
      return weight_sync.TransferResult(
          req_id=req_id or "", success=False, message="injected failure"
      )
    source_names = [name for _, name in self._registered[src_units[0]]]
    bases = self._source.base_generations
    base = bases[-1] if bases else None
    for replica in self._replicas:
      if replica.unit in dst_units:
        replica.delivered = (source_names, base, generation)
    return weight_sync.TransferResult(req_id=req_id or "", success=True)


class DeltaCoordinatorTest(parameterized.TestCase):

  def make(
      self,
      *,
      interval: Optional[int] = 100,
      source: Optional[_Source] = None,
      replicas: Optional[list[_Replica]] = None,
      accepts_superset: bool = False,
      auto_h2d: bool = True,
      first_uuid: int = 1,
      meter_provider: Optional[sdk_metrics.MeterProvider] = None,
      otel_logger_provider: Optional[sdk_logs.LoggerProvider] = None,
      handler_mode: weight_sync.WeightSyncMode = (
          weight_sync.WeightSyncMode.RAIDEN
      ),
  ) -> None:
    self.source = source or _Source()
    self.replicas = replicas or [
        _Replica("replica-a", auto_h2d=None if auto_h2d else False),
        _Replica("replica-b", auto_h2d=None if auto_h2d else False),
    ]
    self.handler = _Handler(
        self.source,
        self.replicas,
        accepts_superset=accepts_superset,
        mode=handler_mode,
    )
    self.registry = worker_registry.WorkerRegistry()
    for worker in (self.source, *self.replicas):
      self._register(worker)
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        timeouts=_TIMEOUTS,
        auto_h2d=auto_h2d,
        first_uuid=first_uuid,
        meter_provider=meter_provider,
        otel_logger_provider=otel_logger_provider,
        delta_full_round_interval=interval,
    )

  def _register(self, worker: Any, override: bool = False) -> None:
    info = self.registry.register(worker, override=override)
    worker_registry_testing.set_status(
        self.registry, info.worker_id, worker_registry.AdmissionStatus.ACTIVE
    )

  def sync(
      self, policy_version: int = 1
  ) -> weight_sync_coordinator.WeightSyncResult:
    return asyncio.run(self.coordinator.sync(policy_version))

  def sync_failure(
      self, policy_version: int = 1
  ) -> weight_sync_coordinator.WeightSyncResult:
    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as caught:
      self.sync(policy_version)
    return caught.exception.result

  def names(self, round_index: int, job_name: str) -> list[str]:
    return [name for _, name in self.handler.rounds[round_index][job_name]]

  def _assert_opt_almost_equal(
      self, actual: Optional[float], expected: float
  ) -> None:
    self.assertIsNotNone(actual)
    assert actual is not None
    self.assertAlmostEqual(actual, expected)

  @parameterized.named_parameters(
      dict(testcase_name="auto_h2d_true", auto_h2d=True),
      dict(testcase_name="auto_h2d_false", auto_h2d=False),
  )
  def test_off_by_default_sends_no_base_and_filters_nothing(
      self, auto_h2d: bool
  ):
    self.make(
        interval=None,
        auto_h2d=auto_h2d,
        source=_Source(with_patch=False),
        replicas=[
            _Replica(
                "replica-a",
                with_patch=False,
                auto_h2d=None if auto_h2d else False,
            )
        ],
    )

    result = self.sync()

    self.assertIsNone(result.delta_decision)
    self.assertNotIn(
        weight_sync.BASE_GENERATION_KEY,
        self.source.requests[0].extra_config,
    )
    self.assertEqual(self.names(0, "trainer"), _WEIGHT_NAMES)
    self.assertEqual(self.names(0, "replica-a"), _WEIGHT_NAMES)
    self.assertEqual(self.replicas[0].bind_kwargs, [{}])

  def test_first_round_is_full_and_the_second_is_delta(self):
    self.make()

    first = self.sync(1)
    second = self.sync(2)

    self.assertEqual(self.source.base_generations, [None, first.uuid])
    self.assertIsNotNone(first.delta_decision)
    self.assertIsNotNone(second.delta_decision)
    self.assertEqual(first.delta_decision.kind, _FULL)
    self.assertEqual(
        first.delta_decision.full_reason, _Reason.NO_CONFIRMED_BASE
    )
    self.assertEqual(second.delta_decision.kind, _DELTA)
    for unit in ("trainer", "replica-a", "replica-b"):
      self.assertEqual(self.names(0, unit), _WEIGHT_NAMES)
      self.assertEqual(self.names(1, unit), _DELTA_NAMES)
    expected_spec = {"moe/wi": {"capacity": 23, "trainer_shards": [2, 4]}}
    for replica in self.replicas:
      self.assertEqual(replica.serving_generation, second.uuid)
      self.assertEqual(
          replica.bind_kwargs,
          [{"delta_layers": expected_spec}, {"delta_layers": expected_spec}],
      )
      self.assertIsNotNone(replica.last_request)
      self.assertEqual(
          replica.last_request.extra_config[weight_sync.BASE_GENERATION_KEY],
          first.uuid,
      )

  def test_published_layers_keep_their_indices(self):
    self.make()
    self.sync(1)
    self.sync(2)

    for unit in ("trainer", "replica-a"):
      self.assertEqual(
          self.handler.rounds[0][unit], [(0, "moe/wi"), (1, "embedding")]
      )
      self.assertEqual(
          self.handler.rounds[1][unit],
          [(1, "embedding"), (2, "moe/wi" + _PATCH)],
      )

  def test_destinations_are_told_which_source_layers_the_round_sends(self):
    self.make()
    self.sync(1)
    self.sync(2)

    last_request = self.replicas[0].last_request
    self.assertIsNotNone(last_request)
    (source_unit,) = last_request.source_metadata
    self.assertEqual([v.name for v in source_unit.variables], _DELTA_NAMES)

  def test_accepts_destination_superset_keeps_full_destination_variables(self):
    self.make(accepts_superset=True)
    self.sync(1)
    self.sync(2)

    self.assertEqual(self.names(0, "trainer"), _WEIGHT_NAMES)
    self.assertEqual(self.names(1, "trainer"), _DELTA_NAMES)
    for replica_name in ("replica-a", "replica-b"):
      self.assertEqual(self.names(0, replica_name), _SUPERSET_NAMES)
      self.assertEqual(self.names(1, replica_name), _SUPERSET_NAMES)

  def test_accepts_destination_superset_rejects_malformed_destination_manifest(
      self,
  ):
    wi, embedding, patch = _variables((2, 1), True, patch_capacity=None)
    # Matches source variable names/shapes so manifest preflight passes, but
    # violates contiguous `layer_idx` invariant checked by
    # `delta_round_policy.validate_round_variables`.
    malformed_vars = (wi, embedding, dataclasses.replace(patch, layer_idx=5))
    self.make(
        accepts_superset=True,
        replicas=[_Replica("replica-a", custom_variables=malformed_vars)],
    )

    failed = self.sync_failure(1)

    self.assertEqual(failed.state, _RoundState.PREPARING)
    self.assertRegex(failed.failures[0], "layer_idx values must be contiguous")
    self.assertEmpty(self.handler.rounds)

  def test_overflow_makes_the_round_full_and_delta_resumes(self):
    self.make()
    first = self.sync(1)
    self.source.overflow_next_round = True

    overflow = self.sync(2)
    self.assertIsNotNone(self.replicas[0].last_request)
    self.assertIsNone(
        self.replicas[0].last_request.extra_config[
            weight_sync.BASE_GENERATION_KEY
        ]
    )
    after = self.sync(3)

    self.assertIsNotNone(overflow.delta_decision)
    self.assertIsNotNone(after.delta_decision)
    self.assertEqual(overflow.delta_decision.kind, _FULL)
    self.assertEqual(
        overflow.delta_decision.full_reason, _Reason.SENDER_OVERFLOW
    )
    self.assertEqual(self.names(1, "replica-a"), _WEIGHT_NAMES)
    self.assertEqual(after.delta_decision.kind, _DELTA)
    self.assertEqual(
        self.source.base_generations, [None, first.uuid, overflow.uuid]
    )
    self.assertEqual(
        self.replicas[0].last_request.extra_config[
            weight_sync.BASE_GENERATION_KEY
        ],
        overflow.uuid,
    )

  def test_replica_that_fails_to_apply_forces_the_next_round_full(self):
    self.make()
    self.sync(1)
    self.replicas[1].fail_next_apply = True

    failed = self.sync_failure(2)
    recovered = self.sync(2)

    self.assertIsNotNone(failed.delta_decision)
    self.assertIsNotNone(recovered.delta_decision)
    self.assertEqual(failed.delta_decision.kind, _DELTA)
    self.assertEqual(failed.state, _RoundState.ABORTED)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertIsNone(self.source.base_generations[-1])
    self.assertEqual(recovered.delta_decision.kind, _FULL)
    self.assertEqual(
        recovered.delta_decision.full_reason, _Reason.NO_CONFIRMED_BASE
    )
    for replica in self.replicas:
      self.assertEqual(replica.serving_generation, recovered.uuid)
    third = self.sync(3)
    self.assertIsNotNone(third.delta_decision)
    self.assertEqual(third.delta_decision.kind, _DELTA)

  def test_replica_restart_forces_a_full_round(self):
    self.make()
    self.sync(1)
    self.replicas[0].restart()
    self._register(self.replicas[0], override=True)

    restarted = self.sync(2)

    self.assertIsNone(self.source.base_generations[1])
    self.assertIsNotNone(restarted.delta_decision)
    self.assertEqual(restarted.delta_decision.kind, _FULL)
    self.assertEqual(
        restarted.delta_decision.full_reason, _Reason.REPLICA_NOT_ON_BASE
    )
    self.assertEqual(self.replicas[0].serving_generation, restarted.uuid)
    third = self.sync(3)
    self.assertIsNotNone(third.delta_decision)
    self.assertEqual(third.delta_decision.kind, _DELTA)

  def test_source_restart_forces_a_full_round(self):
    self.make()
    self.sync(1)
    # Keep `staged_generation` intact so only the sender incarnation change
    # drives the fallback (proving SENDER_CHANGED rather than SENDER_NO_BASE).
    self.source.restart()
    self._register(self.source, override=True)

    restarted = self.sync(2)

    self.assertIsNone(self.source.base_generations[1])
    self.assertIsNotNone(restarted.delta_decision)
    self.assertEqual(restarted.delta_decision.kind, _FULL)
    self.assertEqual(
        restarted.delta_decision.full_reason, _Reason.SENDER_CHANGED
    )
    self.assertEqual(self.names(1, "replica-a"), _WEIGHT_NAMES)
    third = self.sync(3)
    self.assertIsNotNone(third.delta_decision)
    self.assertEqual(third.delta_decision.kind, _DELTA)

  def test_source_that_lost_its_copy_reports_no_base(self):
    self.make()
    self.sync(1)
    self.source.staged_generation = None

    result = self.sync(2)

    self.assertIsNotNone(result.delta_decision)
    self.assertEqual(result.delta_decision.kind, _FULL)
    self.assertEqual(result.delta_decision.full_reason, _Reason.SENDER_NO_BASE)
    self.assertEqual(self.names(1, "replica-a"), _WEIGHT_NAMES)
    self.assertIsNotNone(self.replicas[0].last_request)
    self.assertIsNone(
        self.replicas[0].last_request.extra_config[
            weight_sync.BASE_GENERATION_KEY
        ]
    )

  def test_periodic_full_round(self):
    self.make(interval=2)

    decisions = [self.sync(v).delta_decision for v in (1, 2, 3, 4)]
    kinds = [d.kind for d in decisions if d is not None]

    self.assertEqual(kinds, [_FULL, _DELTA, _FULL, _DELTA])

  def test_source_that_reports_no_status_fails_the_round_before_downtime(self):
    self.make()
    self.source.report_statuses = False

    failed = self.sync_failure(1)
    self.source.report_statuses = True
    recovered = self.sync(1)

    self.assertIsNone(failed.delta_decision)
    self.assertEqual(failed.state, _RoundState.PREPARING)
    self.assertIn("reported no device status", failed.failures[0])
    self.assertEqual(self.names(0, "trainer"), _WEIGHT_NAMES)
    self.assertIsNotNone(recovered.delta_decision)
    self.assertEqual(recovered.delta_decision.kind, _FULL)

  def test_inconsistent_sibling_unit_statuses_fail_before_downtime(self):
    self.make()
    self.source.inconsistent_sibling_statuses = True

    failed = self.sync_failure(1)

    self.assertIsNone(failed.delta_decision)
    self.assertEqual(failed.state, _RoundState.PREPARING)
    self.assertIn("inconsistent delta_device_statuses", failed.failures[0])
    self.assertEmpty(self.handler.rounds)

  def test_destination_without_patch_layers_fails_the_preflight(self):
    self.make(replicas=[_Replica("replica-a", with_patch=False)])

    failed = self.sync_failure(1)

    self.assertEqual(failed.state, _RoundState.PREPARING)
    self.assertTrue(
        any("moe/wi" + _PATCH in failure for failure in failed.failures),
        failed.failures,
    )
    self.assertEmpty(self.handler.rounds)

  def test_otel_payload_bytes_reflects_post_for_round_source_metadata(self):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.make(meter_provider=provider)

    self.sync(1)  # FULL: weights only (544 B), not weights + patch (1824 B).
    self.assertEqual(_read_bytes_total(reader), _FULL_BYTES)

    self.sync(2)  # DELTA: unpatched weight + patch (1312 B).
    self.assertEqual(_read_bytes_total(reader), _FULL_BYTES + _DELTA_BYTES)

  def test_auto_h2d_false_delta_sync_and_pre_quiesce_transfer_failure(self):
    self.make(auto_h2d=False)
    r0 = self.sync(1)
    r1 = self.sync(2)
    self.assertIsNotNone(r0.delta_decision)
    self.assertIsNotNone(r1.delta_decision)
    self.assertEqual(r0.delta_decision.kind, _FULL)
    self.assertEqual(r1.delta_decision.kind, _DELTA)

    pre_before = [r.pre_calls for r in self.replicas]
    self.handler.fail_next_transfer = True
    failed = self.sync_failure(3)
    self.assertEqual(failed.state, _RoundState.ABORTED)
    self.assertIsNone(self.coordinator.poisoned)
    # Transfer failed before quiesce: zero extra pre or abort calls.
    self.assertEqual([r.pre_calls for r in self.replicas], pre_before)
    self.assertEqual([r.abort_calls for r in self.replicas], [0, 0])

    recovered = self.sync(3)
    self.assertIsNotNone(recovered.delta_decision)
    self.assertEqual(recovered.delta_decision.kind, _FULL)
    self.assertEqual(
        recovered.delta_decision.full_reason, _Reason.NO_CONFIRMED_BASE
    )
    r_next = self.sync(4)
    self.assertIsNotNone(r_next.delta_decision)
    self.assertEqual(r_next.delta_decision.kind, _DELTA)

  @parameterized.named_parameters(
      dict(testcase_name="zero", bad_uuid=0),
      dict(testcase_name="negative", bad_uuid=-1),
      dict(testcase_name="bool_true", bad_uuid=True),
      dict(testcase_name="bool_false", bad_uuid=False),
      dict(testcase_name="overflow_int64", bad_uuid=1 << 63),
      dict(testcase_name="string", bad_uuid="1"),
      dict(testcase_name="float", bad_uuid=1.5),
  )
  def test_rejects_invalid_first_uuid_when_delta_enabled(self, bad_uuid: Any):
    with self.assertRaisesRegex(ValueError, "first_uuid"):
      self.make(interval=10, first_uuid=bad_uuid)

  def test_accepts_int64_max_first_uuid_and_zero_when_delta_disabled(self):
    self.make(interval=10, first_uuid=(1 << 63) - 1)
    first = self.sync(1)
    self.assertEqual(first.uuid, (1 << 63) - 1)

    self.make(
        interval=None,
        first_uuid=0,
        source=_Source(with_patch=False),
        replicas=[_Replica("replica-a", with_patch=False)],
    )
    self.assertEqual(self.sync(1).uuid, 0)

  def test_delta_enabled_with_no_patch_variables_omits_delta_layers(self):
    self.make(
        interval=10,
        source=_Source(with_patch=False),
        replicas=[_Replica("replica-a", with_patch=False)],
    )
    r0 = self.sync(1)
    self.assertIsNotNone(r0.delta_decision)
    self.assertEqual(r0.delta_decision.kind, _FULL)
    self.assertEqual(self.replicas[0].bind_kwargs, [{}])

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_patch_capacity",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(job_name="trainer"),
                  shards=("10.0.0.1:2000",),
                  variables=_variables((2, 4), True, patch_capacity=None),
                  delta_device_statuses=("ok",),
              )
          ],
          pattern="missing patch_capacity",
      ),
      dict(
          testcase_name="orphan_patch",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(job_name="trainer"),
                  shards=("10.0.0.1:2000",),
                  variables=(
                      weight_sync.TensorMetadata(
                          name="ghost" + _PATCH,
                          shape=(2, 4, 40),
                          mesh_shape=(2, 4, 1),
                          layout=(2, 1, 0),
                          item_size=4,
                          layer_idx=0,
                          patch_capacity=23,
                      ),
                  ),
                  delta_device_statuses=("ok",),
              )
          ],
          pattern="has no weight variable",
      ),
      dict(
          testcase_name="patch_of_patch",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(job_name="trainer"),
                  shards=("10.0.0.1:2000",),
                  variables=(
                      *_variables((2, 4), True, patch_capacity=23),
                      weight_sync.TensorMetadata(
                          name="moe/wi" + _PATCH + _PATCH,
                          shape=(2, 4, 1, 40),
                          mesh_shape=(2, 4, 1, 1),
                          layout=(3, 2, 1, 0),
                          item_size=4,
                          layer_idx=3,
                          patch_capacity=23,
                      ),
                  ),
                  delta_device_statuses=("ok",),
              )
          ],
          pattern="patches another patch",
      ),
      dict(
          testcase_name="shape_mesh_mismatch",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(job_name="trainer"),
                  shards=("10.0.0.1:2000",),
                  variables=_variables(
                      (2, 4),
                      True,
                      patch_capacity=23,
                      source_mesh_shape=(4, 2),
                  ),
                  delta_device_statuses=("ok",),
              )
          ],
          pattern="does not match weight mesh_shape",
      ),
      dict(
          testcase_name="patch_mesh_mismatch",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(job_name="trainer"),
                  shards=("10.0.0.1:2000",),
                  variables=(
                      _variables((2, 4), False)[0],
                      weight_sync.TensorMetadata(
                          name="moe/wi" + _PATCH,
                          shape=(2, 4, 40),
                          mesh_shape=(2, 4, 2),
                          layout=(2, 1, 0),
                          item_size=4,
                          layer_idx=1,
                          patch_capacity=23,
                      ),
                  ),
                  delta_device_statuses=("ok",),
              )
          ],
          pattern="does not match weight mesh_shape",
      ),
      dict(
          testcase_name="patch_item_size_not_4",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(job_name="trainer"),
                  shards=("10.0.0.1:2000",),
                  variables=(
                      _variables((2, 4), False)[0],
                      weight_sync.TensorMetadata(
                          name="moe/wi" + _PATCH,
                          shape=(2, 4, 40),
                          mesh_shape=(2, 4, 1),
                          layout=(2, 1, 0),
                          item_size=2,
                          layer_idx=1,
                          patch_capacity=23,
                      ),
                  ),
                  delta_device_statuses=("ok",),
              )
          ],
          pattern="does not match weight mesh_shape",
      ),
      dict(
          testcase_name="duplicate_patch_variable",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(job_name="trainer"),
                  shards=("10.0.0.1:2000",),
                  variables=(
                      *_variables((2, 4), True, patch_capacity=23),
                      weight_sync.TensorMetadata(
                          name="moe/wi" + _PATCH,
                          shape=(2, 4, 40),
                          mesh_shape=(2, 4, 1),
                          layout=(2, 1, 0),
                          item_size=4,
                          layer_idx=3,
                          patch_capacity=23,
                      ),
                  ),
                  delta_device_statuses=("ok",),
              )
          ],
          pattern="duplicate variable name",
      ),
      dict(
          testcase_name="cross_unit_capacity_disagreement",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(
                      job_name="trainer", job_replica_id="0"
                  ),
                  shards=("10.0.0.1:2000",),
                  variables=_variables((2, 4), True, patch_capacity=23),
                  delta_device_statuses=("ok",),
              ),
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(
                      job_name="trainer", job_replica_id="1"
                  ),
                  shards=("10.0.0.2:2000",),
                  variables=_variables((2, 4), True, patch_capacity=30),
                  delta_device_statuses=("ok",),
              ),
          ],
          pattern="disagree on delta spec",
      ),
      dict(
          testcase_name="cross_unit_missing_patch",
          make_units=lambda: [
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(
                      job_name="trainer", job_replica_id="0"
                  ),
                  shards=("10.0.0.1:2000",),
                  variables=_variables((2, 4), True, patch_capacity=23),
                  delta_device_statuses=("ok",),
              ),
              weight_sync.WorkUnitMetadata(
                  unit=weight_sync.WorkUnitId(
                      job_name="trainer", job_replica_id="1"
                  ),
                  shards=("10.0.0.2:2000",),
                  variables=_variables((2, 4), False),
                  delta_device_statuses=("ok",),
              ),
          ],
          pattern="disagree on delta spec",
      ),
  )
  def test_rejects_malformed_or_conflicting_source_delta_specs(
      self, make_units, pattern: str
  ):
    self.make(source=_Source(custom_units=make_units()))
    failed = self.sync_failure(1)
    self.assertEqual(failed.state, _RoundState.PREPARING)
    self.assertRegex(failed.failures[0], pattern)
    self.assertEmpty(self.handler.rounds)

  def test_round_metrics_aggregates_full_and_delta_rounds(self):
    r0_metrics = {
        "h2h_recv_span_ms": 100.0,
        "h2d_active_ms": 200.0,
        "h2d_span_ms": 220.0,
        "h2d_work_ms": 300.0,
        "h2d_tail_ms": 20.0,
        "delta_validate_ms": 0.0,
        "delta_apply_ms": 0.0,
        "delta_h2d_ms": 0.0,
    }
    r1_metrics = {
        "h2h_recv_span_ms": 140.0,
        "h2d_active_ms": 260.0,
        "h2d_span_ms": 280.0,
        "h2d_work_ms": 360.0,
        "h2d_tail_ms": 40.0,
        "delta_validate_ms": 0.0,
        "delta_apply_ms": 0.0,
        "delta_h2d_ms": 0.0,
    }
    r2_metrics = {
        "h2h_recv_span_ms": 300.0,
        "h2d_active_ms": 500.0,
        "h2d_span_ms": 520.0,
        "h2d_work_ms": 700.0,
        "h2d_tail_ms": 80.0,
        "delta_validate_ms": 0.0,
        "delta_apply_ms": 0.0,
        "delta_h2d_ms": 0.0,
    }
    replicas = [
        _Replica("replica-0", weight_sync_metrics=r0_metrics),
        _Replica("replica-1", weight_sync_metrics=r1_metrics),
        _Replica("replica-2", weight_sync_metrics=r2_metrics),
    ]
    reader = sdk_metrics_export.InMemoryMetricReader()
    meter_provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(meter_provider.shutdown)
    log_exporter = sdk_logs_export.InMemoryLogRecordExporter()
    logger_provider = sdk_logs.LoggerProvider()
    logger_provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(log_exporter)
    )
    self.addCleanup(logger_provider.shutdown)
    self.make(
        source=_Source(d2h_s=0.45),
        replicas=replicas,
        meter_provider=meter_provider,
        otel_logger_provider=logger_provider,
    )

    with self.assertLogs(level="INFO") as logs:
      full_res = self.sync(1)

    m_full = full_res.metrics
    self.assertIsNotNone(m_full)
    assert m_full is not None
    self.assertEqual(m_full.round_index, 0)
    self.assertEqual(m_full.mode, "FULL")
    self.assertGreaterEqual(m_full.wall_s, 0.0)
    self._assert_opt_almost_equal(m_full.d2h_s, 0.45)
    self.assertIsNotNone(m_full.transfer_s)
    self._assert_opt_almost_equal(m_full.h2h_recv_span_s_p50, 0.14)
    self._assert_opt_almost_equal(m_full.h2h_recv_span_s_max, 0.30)
    self._assert_opt_almost_equal(m_full.h2d_active_s_p50, 0.26)
    self._assert_opt_almost_equal(m_full.h2d_active_s_max, 0.50)
    self._assert_opt_almost_equal(m_full.h2d_span_s_p50, 0.28)
    self._assert_opt_almost_equal(m_full.h2d_span_s_max, 0.52)
    self._assert_opt_almost_equal(m_full.h2d_work_s_p50, 0.36)
    self._assert_opt_almost_equal(m_full.h2d_work_s_max, 0.70)
    self._assert_opt_almost_equal(m_full.h2d_tail_s_p50, 0.04)
    self._assert_opt_almost_equal(m_full.h2d_tail_s_max, 0.08)
    self.assertEqual(m_full.reported_replicas, 3)
    self.assertEqual(m_full.total_replicas, 3)
    breakdown_full = m_full.to_otel_breakdown()
    self.assertCountEqual(
        breakdown_full.keys(),
        otel_registry.WEIGHT_SYNC_BREAKDOWN_STAGES,
    )
    self.assertAlmostEqual(breakdown_full["d2h"], 0.45)
    self.assertAlmostEqual(breakdown_full["h2h_recv_span"], 0.30)
    self.assertAlmostEqual(breakdown_full["h2d_active"], 0.50)
    self.assertAlmostEqual(breakdown_full["h2d_tail"], 0.08)
    self.assertTrue(
        any(
            "WEIGHT_SYNC_METRICS R0 mode=FULL" in line
            and "h2d_tail_s(p50/max)=0.040/0.080" in line
            and "reported=3/3" in line
            for line in logs.output
        ),
        logs.output,
    )

    # Round 1: DELTA with 2/3 replicas reporting (replica-2 simulates legacy).
    self.source.d2h_s = 0.0  # Staged reuse reports explicit 0.0.
    replicas[0].weight_sync_metrics = {
        "h2h_recv_span_ms": 20.0,
        "h2d_active_ms": 30.0,
        "h2d_span_ms": 35.0,
        "h2d_work_ms": 40.0,
        "h2d_tail_ms": 5.0,
        "delta_validate_ms": 4.0,
        "delta_apply_ms": 12.0,
        "delta_h2d_ms": 18.0,
    }
    replicas[1].weight_sync_metrics = {
        "h2h_recv_span_ms": 60.0,
        "h2d_active_ms": 90.0,
        "h2d_span_ms": 95.0,
        "h2d_work_ms": 100.0,
        "h2d_tail_ms": 15.0,
        "delta_validate_ms": 8.0,
        "delta_apply_ms": 24.0,
        "delta_h2d_ms": 38.0,
    }
    replicas[2].weight_sync_metrics = None

    delta_res = self.sync(2)
    m_delta = delta_res.metrics
    self.assertIsNotNone(m_delta)
    assert m_delta is not None
    self.assertEqual(m_delta.round_index, 1)
    self.assertEqual(m_delta.mode, "DELTA")
    self.assertEqual(m_delta.d2h_s, 0.0)
    self._assert_opt_almost_equal(m_delta.h2h_recv_span_s_p50, 0.04)
    self._assert_opt_almost_equal(m_delta.h2h_recv_span_s_max, 0.06)
    self._assert_opt_almost_equal(m_delta.delta_validate_s_p50, 0.006)
    self._assert_opt_almost_equal(m_delta.delta_validate_s_max, 0.008)
    self._assert_opt_almost_equal(m_delta.delta_apply_s_p50, 0.018)
    self._assert_opt_almost_equal(m_delta.delta_apply_s_max, 0.024)
    self._assert_opt_almost_equal(m_delta.delta_h2d_s_p50, 0.028)
    self._assert_opt_almost_equal(m_delta.delta_h2d_s_max, 0.038)
    self.assertEqual(m_delta.reported_replicas, 2)
    self.assertEqual(m_delta.total_replicas, 3)
    self.assertIn("reported=2/3", m_delta.format_log_line())

    # Verify OTel breakdown histogram + OTel event log `round_done` attributes.
    collected = otel_testing.collect_metrics(reader)
    breakdown_by_key = {
        (attrs["round_mode"], attrs["subphase"]): val
        for val, _, attrs in collected[
            otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC.name
        ]
    }
    self.assertAlmostEqual(breakdown_by_key[("full", "d2h")], 0.45)
    self.assertAlmostEqual(breakdown_by_key[("full", "h2d_active")], 0.50)
    self.assertAlmostEqual(breakdown_by_key[("full", "h2d_tail")], 0.08)
    self.assertAlmostEqual(breakdown_by_key[("delta", "d2h")], 0.0)
    self.assertAlmostEqual(breakdown_by_key[("delta", "delta_apply")], 0.024)
    self.assertAlmostEqual(breakdown_by_key[("delta", "delta_h2d")], 0.038)

    round_dones: list[dict[str, Any]] = [
        dict(r.log_record.attributes)
        for r in log_exporter.get_finished_logs()
        if r.log_record.attributes is not None
        and r.log_record.attributes.get("tunix.operation") == "round_done"
    ]
    self.assertLen(round_dones, 2)
    self.assertEqual(round_dones[0]["tunix.round_mode"], "full")
    self.assertEqual(round_dones[0]["tunix.reported_replicas"], 3)
    self.assertAlmostEqual(float(round_dones[0]["tunix.d2h_s"]), 0.45)
    self.assertAlmostEqual(float(round_dones[0]["tunix.h2d_tail_s"]), 0.08)
    self.assertEqual(round_dones[1]["tunix.round_mode"], "delta")
    self.assertEqual(round_dones[1]["tunix.reported_replicas"], 2)
    self.assertAlmostEqual(float(round_dones[1]["tunix.delta_apply_s"]), 0.024)
    self.assertAlmostEqual(float(round_dones[1]["tunix.delta_h2d_s"]), 0.038)

  @parameterized.named_parameters(
      dict(
          testcase_name="raiden_delta_off",
          interval=None,
          auto_h2d=True,
          handler_mode=weight_sync.WeightSyncMode.RAIDEN,
      ),
      dict(
          testcase_name="fs_mode",
          interval=None,
          auto_h2d=True,
          handler_mode=weight_sync.WeightSyncMode.FS,
      ),
      dict(
          testcase_name="auto_h2d_false_no_worker_metrics",
          interval=100,
          auto_h2d=False,
          handler_mode=weight_sync.WeightSyncMode.RAIDEN,
      ),
  )
  def test_round_metrics_omits_unreported_worker_fields_without_fake_zeros(
      self,
      interval: Optional[int],
      auto_h2d: bool,
      handler_mode: weight_sync.WeightSyncMode,
  ):
    with_patch = interval is not None
    reader = sdk_metrics_export.InMemoryMetricReader()
    meter_provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(meter_provider.shutdown)
    self.make(
        interval=interval,
        auto_h2d=auto_h2d,
        handler_mode=handler_mode,
        meter_provider=meter_provider,
        source=_Source(with_patch=with_patch, d2h_s=None),
        replicas=[
            _Replica(
                "replica-a",
                with_patch=with_patch,
                auto_h2d=None if auto_h2d else False,
                weight_sync_metrics=None,
            ),
            _Replica(
                "replica-b",
                with_patch=with_patch,
                auto_h2d=None if auto_h2d else False,
                weight_sync_metrics=None,
            ),
        ],
    )
    res = self.sync(1)
    m = res.metrics
    self.assertIsNotNone(m)
    assert m is not None
    self.assertEqual(m.mode, "FULL")
    self.assertIsNone(m.d2h_s)
    self.assertIsNone(m.h2h_recv_span_s_p50)
    self.assertIsNone(m.h2h_recv_span_s_max)
    self.assertIsNone(m.h2d_active_s_max)
    self.assertIsNone(m.delta_validate_s_max)
    self.assertIsNone(m.delta_apply_s_max)
    self.assertIsNone(m.delta_h2d_s_max)
    self.assertEqual(m.reported_replicas, 0)
    self.assertEqual(m.total_replicas, 2)
    self.assertEqual(m.to_otel_breakdown(), {})
    self.assertNotIn(
        otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC.name,
        otel_testing.collect_metrics(reader),
    )
    line = m.format_log_line()
    self.assertIn("d2h_s=n/a", line)
    self.assertIn("h2h_recv_span_s(p50/max)=n/a", line)
    self.assertIn("reported=0/2", line)

  def test_round_metrics_auto_h2d_false_captures_transfer_and_rollout_metrics(
      self,
  ):
    replicas = [
        _Replica(
            "replica-a",
            auto_h2d=False,
            weight_sync_metrics={
                "h2h_recv_span_ms": 80.0,
                "h2d_active_ms": 120.0,
            },
        ),
        _Replica(
            "replica-b",
            auto_h2d=False,
            weight_sync_metrics={
                "h2h_recv_span_ms": 100.0,
                "h2d_active_ms": 160.0,
            },
        ),
    ]
    self.make(auto_h2d=False, source=_Source(d2h_s=0.3), replicas=replicas)
    res = self.sync(1)
    m = res.metrics
    self.assertIsNotNone(m)
    assert m is not None
    self.assertEqual(m.mode, "FULL")
    self._assert_opt_almost_equal(m.d2h_s, 0.3)
    self.assertIsNotNone(m.transfer_s)
    self._assert_opt_almost_equal(m.h2h_recv_span_s_max, 0.1)
    self._assert_opt_almost_equal(m.h2d_active_s_max, 0.16)
    self.assertEqual(m.reported_replicas, 2)
    self.assertEqual(m.total_replicas, 2)

  def test_round_metrics_handles_reconciled_lost_h2d_reply_and_bad_values(self):
    reconciled_replica = _Replica(
        "replica-lost",
        weight_sync_metrics={"h2h_recv_span_ms": 50.0},
    )
    reconciled_replica.lose_next_h2d_reply = True
    malformed_replica = _Replica(
        "replica-bad",
        weight_sync_metrics={
            "h2h_recv_span_ms": True,
            "h2d_active_ms": float("nan"),
            "h2d_span_ms": float("inf"),
            "h2d_work_ms": -5.0,
            "h2d_tail_ms": "not_a_number",
            "delta_apply_ms": 10**400,
            "delta_validate_ms": 10.0,
        },
    )
    self.make(
        source=_Source(
            custom_units=[
                weight_sync.WorkUnitMetadata(
                    unit=weight_sync.WorkUnitId(
                        job_name="trainer", job_replica_id="0"
                    ),
                    shards=("10.0.0.1:2000",),
                    variables=_variables((2, 4), True, patch_capacity=23),
                    delta_device_statuses=("no_base",),
                    d2h_s=0.2,
                ),
                weight_sync.WorkUnitMetadata(
                    unit=weight_sync.WorkUnitId(
                        job_name="trainer", job_replica_id="1"
                    ),
                    shards=("10.0.0.2:2000",),
                    variables=_variables((2, 4), True, patch_capacity=23),
                    delta_device_statuses=("no_base",),
                    d2h_s=0.6,
                ),
            ]
        ),
        replicas=[reconciled_replica, malformed_replica],
    )
    res = self.sync(1)
    m = res.metrics
    self.assertIsNotNone(m)
    assert m is not None
    self._assert_opt_almost_equal(m.d2h_s, 0.6)
    self.assertEqual(m.reported_replicas, 1)
    self.assertEqual(m.total_replicas, 2)
    self.assertIsNone(m.h2h_recv_span_s_max)
    self.assertIsNone(m.h2d_active_s_max)
    self.assertIsNone(m.h2d_span_s_max)
    self.assertIsNone(m.h2d_work_s_max)
    self.assertIsNone(m.h2d_tail_s_max)
    self.assertIsNone(m.delta_apply_s_max)
    self._assert_opt_almost_equal(m.delta_validate_s_max, 0.01)

  def test_failed_round_leaves_metrics_none(self):
    reader = sdk_metrics_export.InMemoryMetricReader()
    meter_provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self.addCleanup(meter_provider.shutdown)
    self.make(source=_Source(d2h_s=0.5), meter_provider=meter_provider)
    self.handler.fail_next_transfer = True
    failed = self.sync_failure(1)
    self.assertIsNone(failed.metrics)
    self.assertNotIn(
        otel_registry.WEIGHT_SYNC_BREAKDOWN_SEC_SPEC.name,
        otel_testing.collect_metrics(reader),
    )

  def test_round_metrics_edge_cases_and_exact_timings(self):
    # `d2h_s` is normalized to float and excluded from equality/hashing.
    u_int = weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId(job_name="trainer"), d2h_s=0
    )
    u_float = weight_sync.WorkUnitMetadata(
        unit=weight_sync.WorkUnitId(job_name="trainer"), d2h_s=1.25
    )
    self.assertIsInstance(u_int.d2h_s, float)
    self.assertEqual(u_int.d2h_s, 0.0)
    self.assertEqual(u_int, u_float)
    self.assertEqual(hash(u_int), hash(u_float))

    # Partial p50/max pairs render as "n/a", and non-mapping weight_sync_metrics
    # is ignored without breaking summary aggregation.
    partial_line = weight_sync_coordinator.WeightSyncRoundMetrics(
        round_index=0,
        mode="FULL",
        wall_s=1.0,
        h2d_active_s_p50=0.1,
        h2d_active_s_max=None,
    ).format_log_line()
    self.assertIn("h2d_active_s(p50/max)=n/a", partial_line)

    tail_only_replica = _Replica(
        "replica-tail", weight_sync_metrics={"h2d_tail_ms": 25.0}
    )

    class _NonMappingMetricsReplica(_Replica):

      async def weight_sync(self, sync_request=None, **kwargs):
        await super().weight_sync(sync_request, **kwargs)
        return {"policy_version": 1, "weight_sync_metrics": "not_a_mapping"}

    bad_metrics_replica = _NonMappingMetricsReplica("replica-non-map")
    self.make(
        source=_Source(d2h_s=0.2),
        replicas=[tail_only_replica, bad_metrics_replica],
    )
    ticks = (10.0, 11.25, 11.5, 12.0, 12.05)
    tick_idx = 0

    class _FakeTime:

      def monotonic(self) -> float:
        nonlocal tick_idx
        val = ticks[min(tick_idx, len(ticks) - 1)]
        tick_idx += 1
        return val

      def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    with mock.patch.object(weight_sync_coordinator, "time", _FakeTime()):
      res = self.sync(1)

    m = res.metrics
    self.assertIsNotNone(m)
    assert m is not None
    self.assertAlmostEqual(m.wall_s, 2.0)
    self._assert_opt_almost_equal(m.transfer_s, 0.25)
    self._assert_opt_almost_equal(m.h2d_tail_s_p50, 0.025)
    self._assert_opt_almost_equal(m.h2d_tail_s_max, 0.025)
    self.assertEqual(m.reported_replicas, 1)
    self.assertEqual(m.total_replicas, 2)
    self.assertIn("h2d_tail_s(p50/max)=0.025/0.025", m.format_log_line())

  def test_metrics_emission_failure_never_fails_committed_round(self):
    self.make(source=_Source(d2h_s=0.25))
    with (
        mock.patch.object(
            weight_sync_coordinator,
            "_summarize_round_metrics",
            side_effect=RuntimeError("telemetry boom"),
        ),
        self.assertLogs(level="WARNING") as logs,
    ):
      res = self.sync(1)
    self.assertTrue(res.success)
    self.assertIs(res.state, _RoundState.COMMITTED)
    self.assertIsNone(res.metrics)
    self.assertTrue(
        any(
            "Failed to summarize or emit weight-sync" in line
            for line in logs.output
        ),
        logs.output,
    )


if __name__ == "__main__":
  absltest.main()
