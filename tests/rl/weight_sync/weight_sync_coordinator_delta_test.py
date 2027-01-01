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
import pathlib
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
from tunix.rl.infra.orchestrator import fault_tolerance_manager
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


def _read_phase_histogram(
    reader: sdk_metrics_export.InMemoryMetricReader, phase: str
) -> tuple[int, float]:
  """Returns `(count, sum_s)` for `tunix.perf.weight_sync.phase_sec`."""
  data = reader.get_metrics_data()
  if data is None:
    return 0, 0.0
  count = 0
  total = 0.0
  for rm in data.resource_metrics:
    for sm in rm.scope_metrics:
      for metric in sm.metrics:
        if metric.name == "tunix.perf.weight_sync.phase_sec":
          for pt in metric.data.data_points:
            attrs = pt.attributes or {}
            if (
                isinstance(pt, sdk_metrics_export.HistogramDataPoint)
                and attrs.get("phase") == phase
            ):
              count += int(pt.count)
              total += float(pt.sum)
  return count, total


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
      # Steady-state round 2 reuses the cached bind/metadata from round 1.
      self.assertEqual(replica.bind_kwargs, [{"delta_layers": expected_spec}])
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

  @parameterized.named_parameters(
      ("auto_h2d_true", True),
      ("auto_h2d_false", False),
  )
  def test_delta_pre_transfer_eviction_commits_delta_then_rebases_cleanly(
      self, auto_h2d: bool
  ):
    self.make(interval=100, accepts_superset=True, auto_h2d=auto_h2d)
    ftm = fault_tolerance_manager.FaultToleranceManager(
        self.registry,
        config=datatypes.FaultToleranceConfig(enabled=True),
    )
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        timeouts=_TIMEOUTS,
        auto_h2d=auto_h2d,
        first_uuid=1,
        delta_full_round_interval=100,
        on_destination_failed=ftm.on_weight_sync_destination_failed,
    )
    rep_a, _ = self.replicas

    # Round 1: FULL establishes confirmed delta base on [replica-a, replica-b].
    r1 = self.sync(policy_version=1)
    assert r1.delta_decision is not None
    self.assertEqual(r1.delta_decision.kind, delta_round_policy.RoundKind.FULL)

    # Round 2: replica-b passes cached status probe, then fails pre_weight_sync
    # with a transport error (before handler.transfer under auto_h2d=True, or
    # after handler.transfer and before H2D under auto_h2d=False). Coordinator
    # evicts replica-b in-place and completes the DELTA round on replica-a in
    # the same (req_id, uuid) without rolling back replica-a or re-preparing
    # source.
    rep_b_handle = self.registry.handle("replica-b")
    orig_asubmit = rep_b_handle.asubmit

    async def _dead_pre_asubmit(name, *args, **kwargs):
      if name == "pre_weight_sync":
        raise ConnectionResetError("replica-b died in pre")
      return await orig_asubmit(name, *args, **kwargs)

    rep_b_handle.asubmit = _dead_pre_asubmit

    r2 = self.sync(policy_version=2)
    self.assertTrue(r2.success)
    assert r2.delta_decision is not None
    self.assertEqual(r2.delta_decision.kind, delta_round_policy.RoundKind.DELTA)
    self.assertEqual([w.worker_id for w in r2.workers], ["replica-a"])
    self.assertNotIn("replica-b", self.registry.worker_ids())
    self.assertLen(self.source.requests, 2)
    self.assertEqual(rep_a.serving_generation, r2.uuid)

    # Evicted replica-b never confirmed round 2, so round 3 sends FULL to
    # re-anchor DeltaRoundPolicy on [replica-a], and round 4 resumes DELTA.
    r3 = self.sync(policy_version=3)
    self.assertTrue(r3.success)
    assert r3.delta_decision is not None
    self.assertEqual(r3.delta_decision.kind, delta_round_policy.RoundKind.FULL)
    self.assertEqual([w.worker_id for w in r3.workers], ["replica-a"])

    r4 = self.sync(policy_version=4)
    self.assertTrue(r4.success)
    assert r4.delta_decision is not None
    self.assertEqual(r4.delta_decision.kind, delta_round_policy.RoundKind.DELTA)

  def test_delta_stale_cached_destination_evicted_in_place(self):
    self.make(interval=100, accepts_superset=True, auto_h2d=False)
    ftm = fault_tolerance_manager.FaultToleranceManager(
        self.registry,
        config=datatypes.FaultToleranceConfig(enabled=True),
    )
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        timeouts=_TIMEOUTS,
        auto_h2d=False,
        first_uuid=1,
        delta_full_round_interval=100,
        on_destination_failed=ftm.on_weight_sync_destination_failed,
    )
    rep_a, rep_b = self.replicas

    r1 = self.sync(policy_version=1)
    assert r1.delta_decision is not None
    self.assertEqual(r1.delta_decision.kind, delta_round_policy.RoundKind.FULL)

    # Simulate silent in-place reset on replica-b before a DELTA round.
    async def _stale_status():
      return {"req_id": None, "uuid": -1, "phase": "idle", "policy_version": -1}

    rep_b.get_weight_sync_status = _stale_status

    r2 = self.sync(policy_version=2)
    self.assertTrue(r2.success)
    assert r2.delta_decision is not None
    self.assertEqual(r2.delta_decision.kind, delta_round_policy.RoundKind.DELTA)
    self.assertNotIn("replica-b", self.registry.worker_ids())
    self.assertEqual([w.worker_id for w in r2.workers], ["replica-a"])
    self.assertEqual(rep_a.serving_generation, r2.uuid)

  def test_delta_validation_failure_evicts_pending_and_fails_closed_on_active(
      self,
  ):
    valid_vars = _variables((2, 4), with_patch=True)
    # Same names/shapes so manifest preflight passes, but non-contiguous
    # layer_idx triggers ValueError in delta_validation only on replica-b.
    bad_vars = tuple(
        dataclasses.replace(v, layer_idx=99 if i == 0 else v.layer_idx)
        for i, v in enumerate(valid_vars)
    )
    rep_a = _Replica("replica-a", with_patch=True)
    rep_b = _Replica("replica-b", with_patch=True, custom_variables=bad_vars)
    self.make(
        replicas=[rep_a, rep_b],
        interval=100,
        accepts_superset=True,
        auto_h2d=True,
    )
    ftm = fault_tolerance_manager.FaultToleranceManager(
        self.registry,
        config=datatypes.FaultToleranceConfig(enabled=True),
    )
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        timeouts=_TIMEOUTS,
        auto_h2d=True,
        first_uuid=1,
        delta_full_round_interval=100,
        on_destination_failed=ftm.on_weight_sync_destination_failed,
    )

    # Local delta_validation error on an ACTIVE replica fails closed even when
    # FT is enabled.
    with self.assertRaises(weight_sync_coordinator.WeightSyncError):
      self.sync(policy_version=1)
    self.assertIn("replica-b", self.registry.worker_ids())

    # Demoting replica-b to PENDING_WEIGHT_SYNC isolates the bad newcomer in
    # place so surviving ACTIVE replica-a commits cleanly.
    worker_registry_testing.set_status(
        self.registry,
        "replica-b",
        worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
    )
    r1 = asyncio.run(
        self.coordinator.sync(
            policy_version=1,
            destination_statuses=(
                worker_registry.AdmissionStatus.ACTIVE,
                worker_registry.AdmissionStatus.PENDING_WEIGHT_SYNC,
            ),
        )
    )
    self.assertTrue(r1.success)
    self.assertNotIn("replica-b", self.registry.worker_ids())
    self.assertEqual([w.worker_id for w in r1.workers], ["replica-a"])
    self.assertEqual([u.job_name for u in r1.destination_units], ["replica-a"])
    self.assertEqual(rep_a.serving_generation, r1.uuid)


class _TrackingHandler(_Handler):
  """Handler with configurable capabilities and registration call log."""

  def __init__(
      self,
      source: _Source,
      replicas: list[_Replica],
      *,
      accepts_superset: bool = True,
      releases_after_transfer: bool = True,
      mode: weight_sync.WeightSyncMode = weight_sync.WeightSyncMode.RAIDEN,
  ):
    super().__init__(source, replicas, accepts_superset=accepts_superset)
    self._releases_after_transfer = releases_after_transfer
    self._mode = mode
    self.register_calls: list[str] = []
    self.registered_shards: dict[str, tuple[str, ...]] = {}

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    return self._mode

  @property
  def releases_source_after_transfer(self) -> bool:
    return self._releases_after_transfer

  def register_work_unit(self, metadata: weight_sync.WorkUnitMetadata) -> None:
    self.register_calls.append(metadata.unit.job_name)
    self.registered_shards[metadata.unit.job_name] = metadata.shards
    super().register_work_unit(metadata)


class _SlimmingSource(_Source):
  """Source with configurable metadata fields and release synchronization."""

  def __init__(
      self,
      worker_id: str = "trainer",
      *,
      with_patch: bool = True,
      instance_id_override: Optional[str] = None,
      patch_capacity: int = 23,
      artifact_uri: Optional[str] = None,
      timeline: Optional[list[str]] = None,
  ):
    super().__init__(worker_id=worker_id, with_patch=with_patch)
    self._instance_id_override = instance_id_override
    self.patch_capacity = patch_capacity
    self.artifact_uri = artifact_uri
    self.timeline = timeline
    self.release_entered: Optional[asyncio.Event] = None
    self.release_wait_for: Optional[asyncio.Event] = None
    self.release_done_event: Optional[asyncio.Event] = None
    self.release_delay_s: float = 0.0
    self.release_calls = 0

  def info(self) -> datatypes.WorkerInfo:
    instance_id = (
        self._instance_id_override
        if self._instance_id_override is not None
        else f"{self._worker_id}-{self._incarnation}"
    )
    return datatypes.WorkerInfo(
        worker_id=self._worker_id,
        instance_id=instance_id,
        roles=frozenset({datatypes.Role.ACTOR.value}),
    )

  async def prepare_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> list[weight_sync.WorkUnitMetadata]:
    units = await super().prepare_weight_sync(sync_request, **kwargs)
    variables = _variables(
        (2, 4),
        self._with_patch,
        patch_capacity=self.patch_capacity if self._with_patch else None,
    )
    return [
        weight_sync.WorkUnitMetadata(
            unit=u.unit,
            shards=u.shards,
            control_plane_rpc_address=u.control_plane_rpc_address,
            variables=variables,
            delta_device_statuses=u.delta_device_statuses,
            artifact_uri=self.artifact_uri,
        )
        for u in units
    ]

  async def release_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> None:
    del sync_request, kwargs
    if self.timeline is not None:
      self.timeline.append("release_start")
    if self.release_entered is not None:
      self.release_entered.set()
    if self.release_delay_s > 0:
      await asyncio.sleep(self.release_delay_s)
    if self.release_wait_for is not None:
      await self.release_wait_for.wait()
    self.release_calls += 1
    if self.timeline is not None:
      self.timeline.append("release_done")
    if self.release_done_event is not None:
      self.release_done_event.set()


class _CountingReplica(_Replica):
  """Replica that counts metadata RPCs and supports phase synchronization."""

  def __init__(
      self,
      worker_id: str,
      *,
      with_patch: bool = True,
      auto_h2d: Optional[bool] = None,
      instance_id_override: Optional[str] = None,
      timeline: Optional[list[str]] = None,
  ):
    super().__init__(worker_id, with_patch=with_patch, auto_h2d=auto_h2d)
    self._instance_id_override = instance_id_override
    self.timeline = timeline
    self.metadata_calls = 0
    self.status_calls = 0
    self.shard_port = 3000
    self.fail_next_pre = False
    self.fail_next_status = False
    self.empty_next_status = False
    self.h2d_entered: Optional[asyncio.Event] = None
    self.h2d_wait_for: Optional[asyncio.Event] = None
    self.post_entered: Optional[asyncio.Event] = None
    self.post_wait_for: Optional[asyncio.Event] = None

  def silent_restart_in_place(self, *, bump_port: bool = True) -> None:
    """Simulates a same-port restart before registry re-registration."""
    self.held_generation = None
    self.serving_generation = None
    self.tracker = weight_sync_coordinator.WorkerRoundTracker()
    if bump_port:
      self.shard_port += 1

  def info(self) -> datatypes.WorkerInfo:
    instance_id = (
        self._instance_id_override
        if self._instance_id_override is not None
        else f"{self.worker_id}-{self._incarnation}"
    )
    return datatypes.WorkerInfo(
        worker_id=self.worker_id,
        instance_id=instance_id,
        roles=frozenset({datatypes.Role.ROLLOUT.value}),
    )

  async def get_weight_sync_metadata(self):
    self.metadata_calls += 1
    return [
        weight_sync.WorkUnitMetadata(
            unit=self.unit,
            shards=(f"10.0.0.2:{self.shard_port}",),
            control_plane_rpc_address="10.0.0.2:3500",
            variables=_variables((2, 1), self._with_patch, patch_capacity=None),
            auto_h2d=self._auto_h2d,
        )
    ]

  async def get_weight_sync_status(self):
    self.status_calls += 1
    if self.fail_next_status:
      self.fail_next_status = False
      raise ConnectionError(f"{self.worker_id}: unreachable")
    if self.empty_next_status:
      self.empty_next_status = False
      return {}
    return await super().get_weight_sync_status()

  async def pre_weight_sync(self, sync_request=None, **kwargs):
    if self.fail_next_pre:
      self.fail_next_pre = False
      raise RuntimeError(f"{self.worker_id}: pre failed")
    await super().pre_weight_sync(sync_request, **kwargs)

  async def weight_sync(self, sync_request=None, **kwargs):
    if self.timeline is not None:
      self.timeline.append(f"{self.worker_id}:h2d_start")
    if self.h2d_entered is not None:
      self.h2d_entered.set()
    if self.h2d_wait_for is not None:
      await self.h2d_wait_for.wait()
    await super().weight_sync(sync_request, **kwargs)
    if self.timeline is not None:
      self.timeline.append(f"{self.worker_id}:h2d_done")

  async def post_weight_sync(self, sync_request=None, **kwargs):
    if self.timeline is not None:
      self.timeline.append(f"{self.worker_id}:post_start")
    if self.post_entered is not None:
      self.post_entered.set()
    if self.post_wait_for is not None:
      await self.post_wait_for.wait()
    await super().post_weight_sync(sync_request, **kwargs)
    if self.timeline is not None:
      self.timeline.append(f"{self.worker_id}:post_done")


class ControlPlaneSlimmingTest(parameterized.TestCase):
  """Tests steady-state caches, invalidation, pruning, and overlapped release."""

  def _setup(
      self,
      *,
      interval: Optional[int] = 3,
      num_replicas: int = 2,
      with_patch: bool = True,
      accepts_superset: bool = True,
      releases_after_transfer: bool = True,
      auto_h2d: bool = True,
      mode: weight_sync.WeightSyncMode = weight_sync.WeightSyncMode.RAIDEN,
      source: Optional[_SlimmingSource] = None,
      replicas: Optional[list[_CountingReplica]] = None,
      handler: Optional[weight_sync.WeightSyncHandler] = None,
      meter_provider: Optional[sdk_metrics.MeterProvider] = None,
      otel_logger_provider: Optional[sdk_logs.LoggerProvider] = None,
  ) -> None:
    self.source = source or _SlimmingSource(with_patch=with_patch)
    if replicas is not None:
      self.replicas = replicas
    else:
      self.replicas = [
          _CountingReplica(
              f"replica-{chr(ord('a') + i)}",
              with_patch=with_patch,
              auto_h2d=None if auto_h2d else False,
          )
          for i in range(num_replicas)
      ]
    if handler is not None:
      self.handler: weight_sync.WeightSyncHandler = handler
      self.tracking_handler: Optional[_TrackingHandler] = None
    else:
      self.tracking_handler = _TrackingHandler(
          self.source,
          list(self.replicas),
          accepts_superset=accepts_superset,
          releases_after_transfer=releases_after_transfer,
          mode=mode,
      )
      self.handler = self.tracking_handler
    self.registry = worker_registry.WorkerRegistry()
    for worker in (self.source, *self.replicas):
      self._register(worker)
    self.coordinator = weight_sync_coordinator.WeightSyncCoordinator(
        registry=self.registry,
        handler=self.handler,
        timeouts=_TIMEOUTS,
        auto_h2d=auto_h2d,
        meter_provider=meter_provider,
        otel_logger_provider=otel_logger_provider,
        delta_full_round_interval=interval,
    )

  def _register(self, worker: Any, override: bool = False) -> None:
    info = self.registry.register(worker, override=override)
    worker_registry_testing.set_status(
        self.registry, info.worker_id, worker_registry.AdmissionStatus.ACTIVE
    )

  def test_full_lifecycle_caching_superset_restart_and_rollback(self):
    # interval=3: R0=FULL, R1=DELTA, R2=DELTA, R3=FULL, R4=DELTA.
    self._setup(interval=3)
    handler = self.tracking_handler
    assert handler is not None

    # R0 (FULL): binds, fetches metadata, and registers trainer + dst supersets.
    r0 = asyncio.run(self.coordinator.sync(1))
    self.assertIsNotNone(r0.delta_decision)
    self.assertEqual(r0.delta_decision.kind, _FULL)
    self.assertEqual(
        sorted(handler.register_calls),
        ["replica-a", "replica-b", "trainer"],
    )
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [1, 1])
    self.assertEqual([r.metadata_calls for r in self.replicas], [1, 1])
    self.assertEqual(
        [name for _, name in handler.rounds[0]["trainer"]], _WEIGHT_NAMES
    )
    self.assertEqual(
        [name for _, name in handler.rounds[0]["replica-a"]], _SUPERSET_NAMES
    )

    # R1 (DELTA): 0 binds, 0 metadata RPCs, only trainer re-registers.
    handler.register_calls.clear()
    r1 = asyncio.run(self.coordinator.sync(2))
    self.assertIsNotNone(r1.delta_decision)
    self.assertEqual(r1.delta_decision.kind, _DELTA)
    self.assertEqual(handler.register_calls, ["trainer"])
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [1, 1])
    self.assertEqual([r.metadata_calls for r in self.replicas], [1, 1])

    # R2 (warm DELTA): 0 binds, 0 metadata RPCs, 0 destination registrations
    # (sources always pass through to the handler, which deduplicates them).
    handler.register_calls.clear()
    r2 = asyncio.run(self.coordinator.sync(3))
    self.assertIsNotNone(r2.delta_decision)
    self.assertEqual(r2.delta_decision.kind, _DELTA)
    self.assertEqual(handler.register_calls, ["trainer"])
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [1, 1])
    self.assertEqual([r.metadata_calls for r in self.replicas], [1, 1])

    # R3 (periodic FULL): 0 binds, 0 metadata RPCs, only trainer re-registers.
    handler.register_calls.clear()
    r3 = asyncio.run(self.coordinator.sync(4))
    self.assertIsNotNone(r3.delta_decision)
    self.assertEqual(r3.delta_decision.kind, _FULL)
    self.assertEqual(handler.register_calls, ["trainer"])
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [1, 1])

    # R4 (DELTA): only trainer re-registers.
    handler.register_calls.clear()
    r4 = asyncio.run(self.coordinator.sync(5))
    self.assertIsNotNone(r4.delta_decision)
    self.assertEqual(r4.delta_decision.kind, _DELTA)
    self.assertEqual(handler.register_calls, ["trainer"])

    # Restart only replica-a (reusing the same shards/ports): only replica-a
    # re-binds, re-fetches metadata, and re-registers alongside trainer.
    handler.register_calls.clear()
    self.replicas[0].restart()
    self._register(self.replicas[0], override=True)
    r5 = asyncio.run(self.coordinator.sync(6))
    self.assertIsNotNone(r5.delta_decision)
    self.assertEqual(r5.delta_decision.kind, _FULL)
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [2, 1])
    self.assertEqual([r.metadata_calls for r in self.replicas], [2, 1])
    self.assertEqual(sorted(handler.register_calls), ["replica-a", "trainer"])

    # Rollback failure clears every cache so the recovery round re-binds,
    # re-fetches, and re-registers every worker.
    self.replicas[1].fail_next_apply = True
    with self.assertRaises(weight_sync_coordinator.WeightSyncError):
      asyncio.run(self.coordinator.sync(7))
    self.assertEmpty(self.coordinator._cache.dst_metadata)
    self.assertIsNone(self.coordinator._cache.last_verified_preflight)

    handler.register_calls.clear()
    r7 = asyncio.run(self.coordinator.sync(7))
    self.assertIsNotNone(r7.delta_decision)
    self.assertEqual(r7.delta_decision.kind, _FULL)
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [3, 2])
    self.assertEqual([r.metadata_calls for r in self.replicas], [3, 2])
    self.assertEqual(
        sorted(handler.register_calls),
        ["replica-a", "replica-b", "trainer"],
    )

  @parameterized.named_parameters(
      dict(testcase_name="auto_h2d_true", auto_h2d=True),
      dict(testcase_name="auto_h2d_false", auto_h2d=False),
  )
  def test_release_overlaps_destination_phases_and_emits_events_in_round(
      self, auto_h2d: bool
  ):
    exporter = sdk_logs_export.InMemoryLogRecordExporter()
    logger_provider = sdk_logs.LoggerProvider()
    logger_provider.add_log_record_processor(
        sdk_logs_export.SimpleLogRecordProcessor(exporter)
    )
    self.addCleanup(logger_provider.shutdown)

    self._setup(
        interval=3,
        num_replicas=1,
        auto_h2d=auto_h2d,
        releases_after_transfer=True,
        otel_logger_provider=logger_provider,
    )

    async def _run() -> weight_sync_coordinator.WeightSyncResult:
      # Rendezvous: release waits for post to enter, and post waits for release
      # to enter. Serial execution would deadlock until timeout.
      release_entered = asyncio.Event()
      post_entered = asyncio.Event()
      self.source.release_entered = release_entered
      self.source.release_wait_for = post_entered
      self.replicas[0].post_entered = post_entered
      self.replicas[0].post_wait_for = release_entered
      return await asyncio.wait_for(self.coordinator.sync(1), timeout=2.0)

    result = asyncio.run(_run())
    self.assertEqual(result.state, _RoundState.COMMITTED)
    self.assertEqual(self.source.release_calls, 1)

    ops = [
        r.log_record.attributes["tunix.operation"]
        for r in exporter.get_finished_logs()
        if r.log_record.attributes is not None
    ]
    self.assertIn("release_start", ops)
    self.assertIn("release_done", ops)
    self.assertEqual(ops[-1], "round_done")
    self.assertLess(ops.index("transfer_done"), ops.index("release_start"))
    self.assertLess(ops.index("release_done"), ops.index("round_done"))

  def test_overlapped_release_records_truthful_otel_phase_duration(self):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self._setup(
        interval=None,
        num_replicas=1,
        with_patch=False,
        releases_after_transfer=True,
        meter_provider=provider,
    )

    async def _run() -> weight_sync_coordinator.WeightSyncResult:
      release_done = asyncio.Event()
      self.source.release_delay_s = 0.05
      self.source.release_done_event = release_done
      # Hold `post_weight_sync` until `release_weight_sync` has already
      # completed so the `finally:` await sees an already-finished task.
      self.replicas[0].post_wait_for = release_done
      return await self.coordinator.sync(1)

    result = asyncio.run(_run())
    self.assertEqual(result.state, _RoundState.COMMITTED)
    count, total_s = _read_phase_histogram(reader, "release")
    self.assertEqual(count, 1)
    self.assertGreaterEqual(total_s, 0.04)

  def test_cancel_during_h2d_still_awaits_overlapped_release_and_clears_cache(
      self,
  ):
    self._setup(
        interval=3,
        num_replicas=1,
        releases_after_transfer=True,
    )
    # Warm caches in round 0.
    asyncio.run(self.coordinator.sync(1))
    self.assertNotEmpty(self.coordinator._cache.dst_metadata)

    async def _run() -> None:
      release_entered = asyncio.Event()
      release_gate = asyncio.Event()
      h2d_entered = asyncio.Event()
      h2d_gate = asyncio.Event()
      self.source.release_entered = release_entered
      self.source.release_wait_for = release_gate
      self.replicas[0].h2d_entered = h2d_entered
      self.replicas[0].h2d_wait_for = h2d_gate

      task = asyncio.create_task(self.coordinator.sync(2))
      await asyncio.wait_for(h2d_entered.wait(), timeout=2.0)
      await asyncio.wait_for(release_entered.wait(), timeout=2.0)

      task.cancel()
      await asyncio.sleep(0.02)
      # Sync must not finish cancellation while overlapped release is blocked.
      self.assertFalse(task.done())
      self.assertEqual(self.source.release_calls, 1)

      release_gate.set()
      with self.assertRaises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(_run())
    self.assertEqual(self.source.release_calls, 2)
    self.assertEqual(self.replicas[0].abort_calls, 1)
    self.assertEmpty(self.coordinator._cache.dst_metadata)
    self.assertIsNone(self.coordinator._cache.last_verified_preflight)

  def test_fs_mode_gates_early_release_off_and_reregisters_sources(self):
    fs = weight_sync_coordinator.create_default_handler("fs")
    noop = weight_sync_coordinator.create_default_handler("noop")
    basic = weight_sync_coordinator.create_default_handler("basic")
    self.assertFalse(fs.releases_source_after_transfer)
    self.assertFalse(noop.releases_source_after_transfer)
    self.assertTrue(basic.releases_source_after_transfer)

    ckpt_dir = pathlib.Path(self.create_tempdir().full_path) / "step_1"
    ckpt_dir.mkdir()
    (ckpt_dir / "model.safetensors").write_bytes(b"weights")

    timeline: list[str] = []
    source = _SlimmingSource(
        with_patch=False,
        artifact_uri=str(ckpt_dir),
        timeline=timeline,
    )
    replica = _CountingReplica(
        "replica-a",
        with_patch=False,
        timeline=timeline,
    )
    self._setup(
        interval=None,
        with_patch=False,
        source=source,
        replicas=[replica],
        handler=fs,
    )

    # Two consecutive rounds reusing the exact same `artifact_uri`: FS sources
    # must always re-register so `FSHandler._fresh_sources` stays fresh, while
    # `release_weight_sync` must NEVER start before H2D and post complete.
    for version in (1, 2):
      timeline.clear()
      result = asyncio.run(self.coordinator.sync(version))
      self.assertEqual(result.state, _RoundState.COMMITTED)
      self.assertEqual(
          timeline,
          [
              "replica-a:h2d_start",
              "replica-a:h2d_done",
              "replica-a:post_start",
              "replica-a:post_done",
              "release_start",
              "release_done",
          ],
      )
    # Destination bind/metadata stay cached across rounds in FS mode too.
    self.assertLen(replica.bind_kwargs, 1)
    self.assertEqual(replica.metadata_calls, 1)

  def test_auto_h2d_false_caching_and_pre_failure_clears_caches_and_releases(
      self,
  ):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self._setup(
        interval=None,
        with_patch=False,
        auto_h2d=False,
        releases_after_transfer=True,
        meter_provider=provider,
    )
    handler = self.tracking_handler
    assert handler is not None

    # R0 and R1 warm: cached destination metadata/registrations and OTel bytes.
    asyncio.run(self.coordinator.sync(1))
    handler.register_calls.clear()
    asyncio.run(self.coordinator.sync(2))
    self.assertEqual(handler.register_calls, ["trainer"])
    self.assertEqual([r.metadata_calls for r in self.replicas], [1, 1])
    self.assertEqual(_read_bytes_total(reader), 2 * _FULL_BYTES)
    self.assertEqual(self.source.release_calls, 2)

    # R2: transfer succeeds (spawning overlapped release), then pre fails.
    # Release must still complete exactly once and all caches must clear.
    self.replicas[1].fail_next_pre = True
    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as caught:
      asyncio.run(self.coordinator.sync(3))
    self.assertEqual(caught.exception.result.state, _RoundState.ABORTED)
    self.assertEqual(self.source.release_calls, 3)
    self.assertEmpty(self.coordinator._cache.dst_metadata)
    self.assertIsNone(self.coordinator._cache.last_verified_preflight)

    # R3: replica-b now misreports auto_h2d=True. Because caches cleared, the
    # coordinator re-fetches metadata and rejects the round in preflight.
    self.replicas[1]._auto_h2d = True
    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as caught:
      asyncio.run(self.coordinator.sync(3))
    self.assertEqual(caught.exception.result.state, _RoundState.PREPARING)
    self.assertIn("auto_h2d=False", caught.exception.result.failures[0])
    self.assertEqual([r.metadata_calls for r in self.replicas], [2, 2])

  @parameterized.named_parameters(
      dict(testcase_name="auto_h2d_true", auto_h2d=True),
      dict(testcase_name="auto_h2d_false", auto_h2d=False),
  )
  def test_preflight_cache_hit_preserves_otel_payload_bytes(
      self, auto_h2d: bool
  ):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self._setup(
        interval=None,
        with_patch=False,
        auto_h2d=auto_h2d,
        meter_provider=provider,
    )

    with mock.patch.object(
        weight_sync_coordinator,
        "_manifest_mismatches",
        wraps=weight_sync_coordinator._manifest_mismatches,
    ) as preflight_spy:
      for version in (1, 2, 3):
        asyncio.run(self.coordinator.sync(version))

    # Round 1 validates each replica individually (2 replicas); rounds 2 and 3
    # hit the verified preflight cache, yet payload bytes are recorded on every
    # round.
    self.assertEqual(preflight_spy.call_count, 2)
    self.assertEqual(_read_bytes_total(reader), 3 * _FULL_BYTES)

  def test_delta_preflight_cache_hit_records_post_for_round_bytes(self):
    reader = sdk_metrics_export.InMemoryMetricReader()
    provider = sdk_metrics.MeterProvider(metric_readers=[reader])
    self._setup(interval=10, meter_provider=provider)

    with mock.patch.object(
        weight_sync_coordinator,
        "_manifest_mismatches",
        wraps=weight_sync_coordinator._manifest_mismatches,
    ) as preflight_spy:
      asyncio.run(self.coordinator.sync(1))  # FULL
      asyncio.run(self.coordinator.sync(2))  # DELTA (preflight cache hit)
      asyncio.run(self.coordinator.sync(3))  # DELTA (preflight cache hit)

    # Round 1 checks each replica individually (2 replicas); rounds 2 and 3 hit.
    self.assertEqual(preflight_spy.call_count, 2)
    self.assertEqual(_read_bytes_total(reader), _FULL_BYTES + 2 * _DELTA_BYTES)

  @parameterized.named_parameters(
      dict(testcase_name="filtered_destinations", accepts_superset=False),
      dict(testcase_name="superset_destinations", accepts_superset=True),
  )
  def test_worker_churn_keeps_caches_bounded_and_caches_superset_validation(
      self, accepts_superset: bool
  ):
    self._setup(
        interval=3,
        num_replicas=2,
        accepts_superset=accepts_superset,
    )
    handler = self.tracking_handler
    assert handler is not None

    with mock.patch.object(
        delta_round_policy,
        "validate_round_variables",
        wraps=delta_round_policy.validate_round_variables,
    ) as validate_spy:
      asyncio.run(self.coordinator.sync(1))  # R0 FULL (src + 2 dsts)
      if accepts_superset:
        validated_units = [
            c.args[0].unit.job_name for c in validate_spy.call_args_list
        ]
        self.assertEqual(validated_units.count("replica-a"), 1)
        self.assertEqual(validated_units.count("replica-b"), 1)
      validate_spy.reset_mock()
      handler.register_calls.clear()
      asyncio.run(self.coordinator.sync(2))  # R1 DELTA
      if accepts_superset:
        # Warm superset destinations skip `validate_round_variables`.
        validated_units = [
            c.args[0].unit.job_name for c in validate_spy.call_args_list
        ]
        self.assertNotIn("replica-a", validated_units)
        self.assertNotIn("replica-b", validated_units)
        self.assertEqual(handler.register_calls, ["trainer"])
      else:
        # Filtered destinations re-register on FULL -> DELTA switch.
        self.assertEqual(
            sorted(handler.register_calls),
            ["replica-a", "replica-b", "trainer"],
        )

      validate_spy.reset_mock()
      handler.register_calls.clear()
      asyncio.run(self.coordinator.sync(3))  # R2 DELTA (steady state)
      if accepts_superset:
        validated_units = [
            c.args[0].unit.job_name for c in validate_spy.call_args_list
        ]
        self.assertNotIn("replica-a", validated_units)
        self.assertNotIn("replica-b", validated_units)
      # Consecutive DELTA skips destination re-registration in both modes.
      self.assertEqual(handler.register_calls, ["trainer"])

    # Churn workers across 12 rounds: replace one replica every round and
    # verify `dst_metadata` remains strictly bounded to active workers.
    for step in range(4, 16):
      departing = self.replicas.pop(0)
      self.registry.unregister(departing.worker_id)
      joining = _CountingReplica(f"churn-{step}")
      self.replicas.append(joining)
      handler._replicas = list(self.replicas)
      self._register(joining)

      result = asyncio.run(self.coordinator.sync(step))
      self.assertEqual(result.state, _RoundState.COMMITTED)
      self.assertEqual(
          set(self.coordinator._cache.dst_metadata),
          {r.worker_id for r in self.replicas},
      )

  def test_delta_patch_capacity_change_invalidates_destination_cache(self):
    # Delta ON: changing `TensorMetadata.patch_capacity` between steady-state
    # DELTA rounds invalidates destination `delta_layers_sig` (re-binding,
    # re-fetching metadata, and re-registering destinations).
    self._setup(interval=10, num_replicas=1, with_patch=True)
    delta_handler = self.tracking_handler
    assert delta_handler is not None
    asyncio.run(self.coordinator.sync(1))  # R0 FULL
    asyncio.run(self.coordinator.sync(2))  # R1 DELTA (patch_capacity=23)
    delta_handler.register_calls.clear()
    asyncio.run(self.coordinator.sync(3))  # R2 warm DELTA (dst skipped)
    self.assertEqual(delta_handler.register_calls, ["trainer"])
    self.assertEqual(
        self.replicas[0].bind_kwargs,
        [
            {
                "delta_layers": {
                    "moe/wi": {"capacity": 23, "trainer_shards": [2, 4]}
                }
            }
        ],
    )

    self.source.patch_capacity = 31
    delta_handler.register_calls.clear()
    asyncio.run(self.coordinator.sync(4))  # R3 DELTA (patch_capacity=31)
    self.assertEqual(
        self.replicas[0].bind_kwargs,
        [
            {
                "delta_layers": {
                    "moe/wi": {"capacity": 23, "trainer_shards": [2, 4]}
                }
            },
            {
                "delta_layers": {
                    "moe/wi": {"capacity": 31, "trainer_shards": [2, 4]}
                }
            },
        ],
    )
    self.assertEqual(self.replicas[0].metadata_calls, 2)
    self.assertEqual(
        sorted(delta_handler.register_calls), ["replica-a", "trainer"]
    )

  def test_empty_instance_id_never_caches_and_reset_after_recovery_clears(self):
    # Empty instance_id workers always re-bind, re-fetch, re-check, re-register.
    source = _SlimmingSource(with_patch=False, instance_id_override="")
    replica = _CountingReplica(
        "replica-a", with_patch=False, instance_id_override=""
    )
    self._setup(
        interval=None,
        with_patch=False,
        source=source,
        replicas=[replica],
    )
    handler = self.tracking_handler
    assert handler is not None

    with mock.patch.object(
        weight_sync_coordinator,
        "_manifest_mismatches",
        wraps=weight_sync_coordinator._manifest_mismatches,
    ) as preflight_spy:
      asyncio.run(self.coordinator.sync(1))
      handler.register_calls.clear()
      asyncio.run(self.coordinator.sync(2))

    self.assertEqual(preflight_spy.call_count, 2)
    self.assertLen(replica.bind_kwargs, 2)
    self.assertEqual(replica.metadata_calls, 2)
    self.assertEqual(sorted(handler.register_calls), ["replica-a", "trainer"])
    self.assertEmpty(self.coordinator._cache.dst_metadata)
    self.assertIsNone(self.coordinator._cache.last_verified_preflight)

    # Non-empty instance_id populates caches, and `reset_after_recovery()`
    # clears all of them.
    self._setup(interval=None, num_replicas=1, with_patch=False)
    handler2 = self.tracking_handler
    assert handler2 is not None
    asyncio.run(self.coordinator.sync(1))
    self.assertNotEmpty(self.coordinator._cache.dst_metadata)
    self.assertIsNotNone(self.coordinator._cache.last_verified_preflight)

    self.coordinator.reset_after_recovery()
    self.assertEmpty(self.coordinator._cache.dst_metadata)
    self.assertIsNone(self.coordinator._cache.last_verified_preflight)

    handler2.register_calls.clear()
    asyncio.run(self.coordinator.sync(2))
    self.assertLen(self.replicas[0].bind_kwargs, 2)
    self.assertEqual(self.replicas[0].metadata_calls, 2)
    self.assertEqual(sorted(handler2.register_calls), ["replica-a", "trainer"])

  @parameterized.named_parameters(
      dict(testcase_name="auto_h2d_true", auto_h2d=True),
      dict(testcase_name="auto_h2d_false", auto_h2d=False),
  )
  def test_unreachable_cached_destination_fails_pre_quiesce_unpoisoned(
      self, auto_h2d: bool
  ):
    self._setup(interval=None, with_patch=False, auto_h2d=auto_h2d)
    handler = self.tracking_handler
    assert handler is not None

    r0 = asyncio.run(self.coordinator.sync(1))
    self.assertEqual(r0.state, _RoundState.COMMITTED)
    self.assertLen(self.coordinator._cache.dst_metadata, 2)

    # Simulate a dead cached destination whose registry entry has not yet been
    # evicted: pre-quiesce status probe must fail before any pre_weight_sync
    # or transfer, leaving healthy replicas unquiesced and coordinator clean.
    self.replicas[1].fail_next_status = True
    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as caught:
      asyncio.run(self.coordinator.sync(2))

    self.assertEqual(caught.exception.result.state, _RoundState.PREPARING)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual([r.pre_calls for r in self.replicas], [1, 1])
    self.assertEqual([r.abort_calls for r in self.replicas], [0, 0])
    self.assertLen(handler.rounds, 1)
    self.assertEmpty(self.coordinator._cache.dst_metadata)
    self.assertIsNone(self.coordinator._cache.last_committed_round)

  def test_silent_in_place_restart_detected_via_status_probe(self):
    # Delta OFF (auto_h2d=False): replica-b restarts in place on the same
    # actor port without re-registering (unchanged instance_id and handle),
    # getting a fresh WorkerRoundTracker and a new data-plane shard port.
    self._setup(interval=None, with_patch=False, auto_h2d=False)
    handler = self.tracking_handler
    assert handler is not None

    asyncio.run(self.coordinator.sync(1))
    self.assertEqual(
        handler.registered_shards["replica-b"], ("10.0.0.2:3000",)
    )

    self.replicas[1].silent_restart_in_place()
    handler.register_calls.clear()
    r1 = asyncio.run(self.coordinator.sync(2))
    self.assertEqual(r1.state, _RoundState.COMMITTED)
    # Only replica-b re-bound, re-fetched, and re-registered with its new port;
    # healthy replica-a remained cached throughout.
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [1, 2])
    self.assertEqual([r.metadata_calls for r in self.replicas], [1, 2])
    self.assertEqual(sorted(handler.register_calls), ["replica-b", "trainer"])
    self.assertEqual(
        handler.registered_shards["replica-b"], ("10.0.0.2:3001",)
    )

    # Same-port silent restart (identical WorkUnitMetadata) must still evict
    # `dst_metadata` (resetting `registered_metadata`) and re-register.
    self.replicas[1].silent_restart_in_place(bump_port=False)
    handler.register_calls.clear()
    r_same_port = asyncio.run(self.coordinator.sync(3))
    self.assertEqual(r_same_port.state, _RoundState.COMMITTED)
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [1, 3])
    self.assertEqual([r.metadata_calls for r in self.replicas], [1, 3])
    self.assertEqual(sorted(handler.register_calls), ["replica-b", "trainer"])

    # Empty status report `{}` (e.g. unbound DestinationWeightSyncMixin) must
    # evict and re-bind cleanly rather than failing with KeyError.
    self.replicas[1].empty_next_status = True
    handler.register_calls.clear()
    r_empty = asyncio.run(self.coordinator.sync(4))
    self.assertEqual(r_empty.state, _RoundState.COMMITTED)
    self.assertEqual([len(r.bind_kwargs) for r in self.replicas], [1, 4])
    self.assertEqual([r.metadata_calls for r in self.replicas], [1, 4])
    self.assertEqual(sorted(handler.register_calls), ["replica-b", "trainer"])

    # Delta ON: a silent in-place restart (or empty status report) before a
    # delta round loses the replica's host copy. Status verification rejects
    # the round pre-quiesce (zero downtime, unpoisoned), and the next round
    # recovers with FULL.
    self._setup(interval=10, with_patch=True)
    delta_handler = self.tracking_handler
    assert delta_handler is not None
    asyncio.run(self.coordinator.sync(1))  # R0 FULL

    self.replicas[1].silent_restart_in_place()
    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as caught:
      asyncio.run(self.coordinator.sync(2))
    self.assertEqual(caught.exception.result.state, _RoundState.PREPARING)
    self.assertIsNone(self.coordinator.poisoned)
    self.assertEqual([r.pre_calls for r in self.replicas], [1, 1])
    self.assertLen(delta_handler.rounds, 1)

    recovered = asyncio.run(self.coordinator.sync(2))
    self.assertEqual(recovered.state, _RoundState.COMMITTED)
    self.assertIsNotNone(recovered.delta_decision)
    self.assertEqual(recovered.delta_decision.kind, _FULL)
    self.assertEqual(
        recovered.delta_decision.full_reason, _Reason.NO_CONFIRMED_BASE
    )

    # Empty status report under active delta base raises the structured
    # stale-status error (not KeyError) before quiesce.
    self.replicas[1].empty_next_status = True
    with self.assertRaises(weight_sync_coordinator.WeightSyncError) as caught:
      asyncio.run(self.coordinator.sync(3))
    self.assertEqual(caught.exception.result.state, _RoundState.PREPARING)
    self.assertIn("stale round status", caught.exception.result.failures[0])
    self.assertIsNone(self.coordinator.poisoned)

  def test_same_instance_id_handle_override_invalidates_caches(self):
    # Overriding a worker in the registry with a new handle carrying the same
    # `instance_id` and identical metadata must invalidate `dst_metadata` on
    # `partition_destinations` (zero pre-quiesce status probe on replacement)
    # and re-register the destination.
    self._setup(interval=None, with_patch=False, num_replicas=2)
    handler = self.tracking_handler
    assert handler is not None

    asyncio.run(self.coordinator.sync(1))
    same_id = self.replicas[0].info().instance_id
    replacement = _CountingReplica(
        "replica-a", with_patch=False, instance_id_override=same_id
    )
    self.replicas[0] = replacement
    handler._replicas = list(self.replicas)
    self._register(replacement, override=True)

    handler.register_calls.clear()
    r1 = asyncio.run(self.coordinator.sync(2))
    self.assertEqual(r1.state, _RoundState.COMMITTED)
    self.assertEqual(replacement.status_calls, 0)
    self.assertLen(replacement.bind_kwargs, 1)
    self.assertEqual(replacement.metadata_calls, 1)
    self.assertEqual(self.replicas[1].metadata_calls, 1)
    self.assertEqual(sorted(handler.register_calls), ["replica-a", "trainer"])

  def test_partition_destinations_miss_branch_and_lookup_preflight_invalidation(
      self,
  ):
    self._setup(interval=None, with_patch=False, num_replicas=2)
    handle_a = self.registry.handle("replica-a")
    handle_b = self.registry.handle("replica-b")
    info_a = datatypes.WorkerInfo(
        worker_id="replica-a",
        instance_id="replica-a-1",
        roles=frozenset({datatypes.Role.ROLLOUT.value}),
    )
    info_b = datatypes.WorkerInfo(
        worker_id="replica-b",
        instance_id="replica-b-1",
        roles=frozenset({datatypes.Role.ROLLOUT.value}),
    )
    meta_a = (
        weight_sync.WorkUnitMetadata(
            unit=weight_sync.WorkUnitId(job_name="replica-a"),
            shards=("10.0.0.2:3000",),
            variables=_variables((2, 1), False),
        ),
    )
    meta_b = (
        weight_sync.WorkUnitMetadata(
            unit=weight_sync.WorkUnitId(job_name="replica-b"),
            shards=("10.0.0.3:3000",),
            variables=_variables((2, 1), False),
        ),
    )
    src_v1 = (
        weight_sync.WorkUnitMetadata(
            unit=weight_sync.WorkUnitId(job_name="trainer"),
            shards=("10.0.0.1:2000",),
            variables=_variables((2, 4), False),
        ),
    )

    # 1. Direct `partition_destinations` miss-branch checks: changing either
    # `instance_id` (same handle) or `handle` (same `instance_id`) must miss
    # AND pop the stale entry from `dst_metadata`.
    for scenario, target_info, target_handle in (
        (
            "changed_instance_id_same_handle",
            datatypes.WorkerInfo(
                worker_id="replica-a",
                instance_id="replica-a-2",
                roles=frozenset({datatypes.Role.ROLLOUT.value}),
            ),
            handle_a,
        ),
        ("same_instance_id_changed_handle", info_a, handle_b),
    ):
      with self.subTest(scenario=scenario):
        cache = weight_sync_coordinator._ControlPlaneCache()
        pair = [(info_a, handle_a), (info_b, handle_b)]
        pair_meta = [meta_a, meta_b]
        src_sig, cached_bytes = cache.lookup_preflight(src_v1, pair, pair_meta)
        self.assertIsNone(cached_bytes)
        cache.record_verified_destinations(
            pair, pair_meta, None, src_sig, _FULL_BYTES
        )
        self.assertIn("replica-a", cache.dst_metadata)
        self.assertIn("replica-b", cache.dst_metadata)

        partial_targets = [(target_info, target_handle), (info_b, handle_b)]
        cached, uncached, _ = cache.partition_destinations(
            partial_targets, None
        )
        self.assertEqual(cached, [(info_b, handle_b)])
        self.assertEqual(uncached, [(target_info, target_handle)])
        self.assertNotIn("replica-a", cache.dst_metadata)
        self.assertIn("replica-b", cache.dst_metadata)
        _, miss_bytes = cache.lookup_preflight(
            src_v1, partial_targets, pair_meta
        )
        self.assertIsNone(miss_bytes)

    # 2. Direct `lookup_preflight` checks while every destination stays cached:
    # changing source variable name, shape, item_size, or shrinking the fleet
    # must miss instead of skipping `_manifest_mismatches`.
    cache = weight_sync_coordinator._ControlPlaneCache()
    targets = [(info_a, handle_a), (info_b, handle_b)]
    by_dest = [meta_a, meta_b]
    src_sig, cached_bytes = cache.lookup_preflight(src_v1, targets, by_dest)
    self.assertIsNone(cached_bytes)
    cache.record_verified_destinations(
        targets, by_dest, None, src_sig, _FULL_BYTES
    )

    # Warm hit with unchanged source and fleet returns cached payload_bytes.
    _, hit_bytes = cache.lookup_preflight(src_v1, targets, by_dest)
    self.assertEqual(hit_bytes, _FULL_BYTES)

    w0, w1 = src_v1[0].variables
    for label, mutated_vars in (
        ("changed_name", (dataclasses.replace(w0, name="moe/wo"), w1)),
        ("changed_shape", (dataclasses.replace(w0, shape=(32, 64)), w1)),
        ("changed_item_size", (dataclasses.replace(w0, item_size=2), w1)),
    ):
      with self.subTest(preflight_mutation=label):
        mutated_src = (dataclasses.replace(src_v1[0], variables=mutated_vars),)
        _, miss_bytes = cache.lookup_preflight(mutated_src, targets, by_dest)
        self.assertIsNone(miss_bytes)

    # Fleet shrinkage (`[replica-a, replica-b]` -> `[replica-a]`) misses via
    # `dst_sig` even when `replica-a` stays cached.
    _, shrunk_bytes = cache.lookup_preflight(
        src_v1, [(info_a, handle_a)], [meta_a]
    )
    self.assertIsNone(shrunk_bytes)

    # 3. `validate_destination_superset` validates cached destinations once and
    # always re-validates uncached/incarnation-less destinations.
    uncached_info = datatypes.WorkerInfo(
        worker_id="uncached",
        instance_id="",
        roles=frozenset({datatypes.Role.ROLLOUT.value}),
    )
    with mock.patch.object(
        delta_round_policy,
        "validate_round_variables",
        wraps=delta_round_policy.validate_round_variables,
    ) as validate_spy:
      cache.validate_destination_superset(
          [(info_a, handle_a), (uncached_info, handle_b)], [meta_a, meta_b]
      )
      self.assertEqual(validate_spy.call_count, 2)
      cache.validate_destination_superset(
          [(info_a, handle_a), (uncached_info, handle_b)], [meta_a, meta_b]
      )
      self.assertEqual(validate_spy.call_count, 3)


if __name__ == "__main__":
  absltest.main()
