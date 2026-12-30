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

"""Unit tests for in-process ICI weight sync (`in_memory_synchronizer`)."""

import asyncio
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.rollout import raiden_weight_sync_mixin
from tunix.rl.weight_sync import in_memory_synchronizer
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.tests import multiprocess_test_utils
from tunix.utils import mesh as mesh_lib
from tunix.utils import reshard

import multiprocessing


def _run_mcjax_worker(process_id: int) -> dict[str, Any]:
  """Runs one McJAX host: global FSDP trainer -> host-local TP rollout."""
  del process_id
  global_mesh = jax.sharding.Mesh(np.array(jax.devices()), ("fsdp",))
  local_mesh = mesh_lib.create_host_local_mesh((1, 2), ("fsdp", "tp"))

  global_w = np.arange(32, dtype=np.float32).reshape(4, 8)
  src_sharding = jax.sharding.NamedSharding(
      global_mesh, jax.sharding.PartitionSpec("fsdp", None)
  )
  src_arr = jax.make_array_from_callback(
      global_w.shape, src_sharding, lambda idx: global_w[idx]
  )
  dst_sharding = jax.sharding.NamedSharding(
      local_mesh, jax.sharding.PartitionSpec(None, "tp")
  )

  class _ReshardingSampler:

    def __init__(self) -> None:
      self.weights: dict[str, Any] | None = None

    def update_params(
        self,
        updated_weights: Any,
        *,
        filter_types: tuple[type[Any], ...] | None = None,
    ) -> None:
      del filter_types
      self.weights = reshard.reshard_pytree(
          updated_weights, {"w": dst_sharding}
      )

  sampler = _ReshardingSampler()
  source = in_memory_synchronizer.InMemorySourceSynchronizer()
  delegate = in_memory_synchronizer.InMemoryDestinationDelegate(sampler=sampler)
  req = datatypes.WeightSyncRequest(policy_version=5)
  source.bind({"w": src_arr})
  source.d2h(sync_request=req)
  version = asyncio.run(delegate.weight_sync(req))
  source.release(sync_request=req)

  assert sampler.weights is not None
  got = np.asarray(jax.device_get(sampler.weights["w"]))
  return {
      "version": version,
      "values_match": bool(np.array_equal(got, global_w)),
      "devices_match": {str(d) for d in sampler.weights["w"].devices()}
      == {str(d) for d in local_mesh.devices.flat},
  }


class _FakeSampler:

  def __init__(self, *, error: Exception | None = None) -> None:
    self.received: list[Any] = []
    self._error = error

  def update_params(
      self,
      updated_weights: Any,
      *,
      filter_types: tuple[type[Any], ...] | None = None,
  ) -> None:
    del filter_types
    if self._error is not None:
      raise self._error
    self.received.append(updated_weights)


def _round_req(
    policy_version: int, req_id: str, uuid: int
) -> datatypes.WeightSyncRequest:
  return datatypes.WeightSyncRequest(
      policy_version=policy_version,
      extra_config={"req_id": req_id, "uuid": uuid},
  )


class InMemorySynchronizerTest(absltest.TestCase):

  def tearDown(self):
    in_memory_synchronizer.InMemorySourceSynchronizer().release()
    super().tearDown()

  def test_delegate_satisfies_protocol(self):
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=_FakeSampler()
    )
    self.assertIsInstance(
        delegate, raiden_weight_sync_mixin.DestinationWeightSyncDelegate
    )

  def test_round_trip_transfers_device_arrays_zero_copy(self):
    source = in_memory_synchronizer.InMemorySourceSynchronizer()
    sampler = _FakeSampler()
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=sampler
    )

    async def _run():
      self.assertTrue(await delegate.bind_weight_sync(sampler=sampler))
      self.assertTrue(delegate.is_bounded())

      req = _round_req(policy_version=3, req_id="r3", uuid=1)
      weights = {"layer0": jnp.asarray([1.0, 2.0, 3.0])}
      self.assertTrue(source.stages_native_weights)
      source.bind(weights)
      source.d2h(sync_request=req)
      source.unbind()

      self.assertTrue(await delegate.pre_weight_sync(req))
      version = await delegate.weight_sync(req)
      self.assertEqual(version, 3)
      self.assertTrue(delegate.has_uncommitted_mutation)
      self.assertTrue(await delegate.post_weight_sync(req))
      self.assertFalse(delegate.has_uncommitted_mutation)
      source.release(sync_request=req)

      self.assertLen(sampler.received, 1)
      # Same JAX array object — zero host copy.
      self.assertIs(sampler.received[0]["layer0"], weights["layer0"])
      status = delegate.get_weight_sync_status()
      self.assertEqual(status["last_committed_version"], 3)
      self.assertEqual(
          status["transport"], weight_sync.WeightSyncMode.IN_MEMORY.value
      )
      self.assertEqual(status["req_id"], "r3")
      self.assertEqual(status["uuid"], 1)
      self.assertEqual(status["phase"], "committed")

    asyncio.run(_run())

  def test_pre_weight_sync_fails_when_closed_or_unstaged(self):
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=_FakeSampler()
    )
    req = _round_req(policy_version=1, req_id="r1", uuid=1)

    with self.assertRaises(ValueError):
      asyncio.run(delegate.pre_weight_sync(req))

    delegate.close()
    with self.assertRaises(RuntimeError):
      asyncio.run(delegate.pre_weight_sync(req))

  def test_pre_mutation_abort_does_not_corrupt_or_clear_source_staging(self):
    source = in_memory_synchronizer.InMemorySourceSynchronizer()
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=_FakeSampler()
    )

    async def _run():
      req1 = _round_req(policy_version=1, req_id="r1", uuid=1)
      source.bind({"w": jnp.asarray([1.0])})
      source.d2h(sync_request=req1)
      self.assertTrue(await delegate.pre_weight_sync(req1))
      self.assertTrue(await delegate.abort_weight_sync(req1))
      self.assertFalse(delegate.serving_corrupted)
      self.assertEqual(delegate.get_weight_sync_status()["phase"], "aborted")

      # Source still owns staging until release() is called.
      req2 = _round_req(policy_version=2, req_id="r2", uuid=2)
      self.assertTrue(await delegate.pre_weight_sync(req2))
      source.release(sync_request=req1)
      with self.assertRaises(ValueError):
        await delegate.weight_sync(req2)

    asyncio.run(_run())

  def test_update_params_failure_latches_serving_corrupted(self):
    source = in_memory_synchronizer.InMemorySourceSynchronizer()
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=_FakeSampler(error=RuntimeError("boom"))
    )

    async def _run():
      req = _round_req(policy_version=1, req_id="r1", uuid=1)
      source.bind({"w": jnp.asarray([1.0])})
      source.d2h(sync_request=req)
      self.assertTrue(await delegate.pre_weight_sync(req))
      with self.assertRaisesRegex(RuntimeError, "boom"):
        await delegate.weight_sync(req)

      self.assertTrue(delegate.serving_corrupted)
      self.assertTrue(delegate.get_weight_sync_status()["serving_corrupted"])

      next_req = _round_req(policy_version=2, req_id="r2", uuid=2)
      for method in (
          delegate.pre_weight_sync,
          delegate.weight_sync,
          delegate.post_weight_sync,
          delegate.abort_weight_sync,
      ):
        with self.assertRaisesRegex(RuntimeError, "corrupted"):
          await method(next_req)

    asyncio.run(_run())

  def test_abort_after_weight_sync_latches_serving_corrupted(self):
    source = in_memory_synchronizer.InMemorySourceSynchronizer()
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=_FakeSampler()
    )

    async def _run():
      req = _round_req(policy_version=1, req_id="r1", uuid=1)
      source.bind({"w": jnp.asarray([1.0])})
      source.d2h(sync_request=req)
      await delegate.pre_weight_sync(req)
      await delegate.weight_sync(req)
      self.assertTrue(delegate.has_uncommitted_mutation)

      with self.assertRaisesRegex(RuntimeError, "Cannot roll back"):
        await delegate.abort_weight_sync(req)
      self.assertTrue(delegate.serving_corrupted)
      self.assertTrue(delegate.has_uncommitted_mutation)

      with self.assertRaisesRegex(RuntimeError, "corrupted"):
        await delegate.pre_weight_sync(
            _round_req(policy_version=2, req_id="r2", uuid=2)
        )

    asyncio.run(_run())

  def test_round_tracker_idempotency_and_staleness(self):
    source = in_memory_synchronizer.InMemorySourceSynchronizer()
    sampler = _FakeSampler()
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=sampler
    )

    async def _run():
      req1 = _round_req(policy_version=1, req_id="r1", uuid=1)
      source.bind({"w": jnp.asarray([1.0])})
      source.d2h(sync_request=req1)

      self.assertTrue(await delegate.pre_weight_sync(req1))
      self.assertTrue(await delegate.pre_weight_sync(req1))
      self.assertEqual(await delegate.weight_sync(req1), 1)
      # Retried weight_sync must be idempotent and not re-run update_params.
      self.assertEqual(await delegate.weight_sync(req1), 1)
      self.assertLen(sampler.received, 1)

      self.assertTrue(await delegate.post_weight_sync(req1))
      self.assertTrue(await delegate.post_weight_sync(req1))
      # Late abort after commit is a no-op returning False.
      self.assertFalse(await delegate.abort_weight_sync(req1))
      self.assertFalse(delegate.serving_corrupted)

      req2 = _round_req(policy_version=2, req_id="r2", uuid=2)
      self.assertTrue(await delegate.pre_weight_sync(req2))
      # Stale round from uuid=1 is rejected.
      with self.assertRaises(weight_sync_coordinator.StaleRoundError):
        await delegate.weight_sync(req1)

    asyncio.run(_run())

  def test_cancelled_weight_sync_serializes_with_abort(self):
    entered = threading.Event()
    release = threading.Event()
    self.addCleanup(release.set)

    class _BlockingSampler:

      def update_params(
          self,
          updated_weights: Any,
          *,
          filter_types: tuple[type[Any], ...] | None = None,
      ) -> None:
        del updated_weights, filter_types
        entered.set()
        release.wait(timeout=5.0)

    source = in_memory_synchronizer.InMemorySourceSynchronizer()
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=_BlockingSampler()
    )

    async def _run():
      req = _round_req(policy_version=1, req_id="r1", uuid=1)
      source.bind({"w": jnp.asarray([1.0])})
      source.d2h(sync_request=req)
      await delegate.pre_weight_sync(req)

      sync_task = asyncio.create_task(delegate.weight_sync(req))
      self.assertTrue(await asyncio.to_thread(entered.wait, 5.0))
      sync_task.cancel()

      # Abort must wait on _sync_lock until update_params finishes.
      abort_task = asyncio.create_task(delegate.abort_weight_sync(req))
      await asyncio.sleep(0.05)
      self.assertFalse(sync_task.done())
      self.assertFalse(abort_task.done())

      release.set()
      with self.assertRaises(asyncio.CancelledError):
        await sync_task
      with self.assertRaisesRegex(RuntimeError, "corrupted"):
        await abort_task
      self.assertTrue(delegate.serving_corrupted)

    asyncio.run(_run())

  def test_metadata_includes_process_index(self):
    source = in_memory_synchronizer.InMemorySourceSynchronizer(
        worker_id="trainer"
    )
    delegate = in_memory_synchronizer.InMemoryDestinationDelegate(
        sampler=_FakeSampler(), server_id="rollout"
    )
    with mock.patch.object(jax, "process_index", autospec=True, return_value=2):
      src_meta = source.work_unit_metadata()
      dst_metas = asyncio.run(delegate.get_weight_sync_metadata())
    self.assertEqual(src_meta.unit.job_replica_id, "2")
    self.assertEqual(
        src_meta.transport_mode, weight_sync.WeightSyncMode.IN_MEMORY.value
    )
    self.assertLen(dst_metas, 1)
    self.assertEqual(dst_metas[0].unit.job_replica_id, "2")
    self.assertEqual(
        dst_metas[0].transport_mode, weight_sync.WeightSyncMode.IN_MEMORY.value
    )

  @absltest.skipIf(
      not multiprocess_test_utils.forkserver_available(),
      "the 2-process job requires the forkserver start method",
  )
  def test_multihost_mcjax_global_to_host_local_reshard(self):
    results = multiprocess_test_utils.run_jax_processes(
        _run_mcjax_worker, num_processes=2, num_cpu_devices=2, timeout_s=90.0
    )
    self.assertLen(results, 2)
    for pid, res in enumerate(results):
      with self.subTest(process_id=pid):
        self.assertEqual(res["version"], 5)
        self.assertTrue(res["values_match"])
        self.assertTrue(res["devices_match"])


if __name__ == "__main__":
  absltest.main()
