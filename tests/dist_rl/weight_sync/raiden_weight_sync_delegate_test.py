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

"""Tests verifying destination-side Raiden weight sync delegation."""

import asyncio
import threading
import unittest
from unittest import mock

from absl.testing import absltest
from tunix.common import configs
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.weight_sync import raiden_weight_sync_delegate


class _FakeWorker:

  def __init__(
      self,
      job_name,
      worker_index=0,
      *,
      h2d_mutates_in_place=True,
      **kwargs,
  ):
    self.job_name = job_name
    self.worker_index = worker_index
    self.h2d_mutates_in_place = h2d_mutates_in_place
    self.kwargs = kwargs
    self.bound = False
    self.active = False
    self.bound_state = None
    self.arrays = []
    self.h2d_calls = 0
    self.h2d_uuids = []
    self.bind_calls = 0

  def bind(self, state):
    self.bound = True
    self.active = True
    self.bind_calls += 1
    self.bound_state = state
    self.arrays = list(state.values()) if isinstance(state, dict) else [state]

  def work_unit_metadata(self):
    return {"unit": self.job_name}

  def h2d(self, sync_request=None, *, uuid=None):
    self.h2d_calls += 1
    self.h2d_uuids.append(uuid)
    self.last_h2d_request = sync_request

  def apply_to_sampler(self, sampler):
    self.applied_to = sampler

  def abort(self, sync_request=None):
    self.aborted = sync_request

  def metrics(self):
    return {}

  def checksums(self):
    return {}

  def close(self):
    pass


def _request(policy_version=0, req_id=None, uuid=None):
  extra_config = {}
  if req_id is not None:
    extra_config["req_id"] = req_id
  if uuid is not None:
    extra_config["uuid"] = uuid
  return datatypes.WeightSyncRequest(
      policy_version=policy_version,
      extra_config=extra_config,
  )


def _sampler(**config_kwargs):
  sampler = mock.MagicMock(
      spec=(
          "config",
          "delete_cache",
          "reset_prefix_cache",
          "reinitialize_cache",
          "refresh_state_leaves",
      )
  )
  sampler.config = configs.RolloutConfig(**config_kwargs)
  return sampler


class RaidenWeightSyncDelegateTest(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    super().setUp()
    patcher = mock.patch.object(
        raiden_weight_sync_delegate.raiden_synchronizer,
        "RaidenSynchronizer",
        _FakeWorker,
    )
    patcher.start()
    self.addCleanup(patcher.stop)

  def _delegate(self):
    return raiden_weight_sync_delegate.RaidenWeightSyncDelegate()

  async def test_bind_binds_state(self):
    delegate = self._delegate()
    fake_state = {"w": 1}
    await delegate.bind_weight_sync(state=fake_state)
    worker = delegate._synchronizers[0]
    self.assertIs(worker.bound_state, fake_state)

  async def test_worker_uses_the_validated_config(self):
    delegate = self._delegate()
    self.assertIs(delegate._synchronizers[0].kwargs["auto_h2d"], True)
    self.assertEqual(
        delegate._synchronizers[0].kwargs,
        {"auto_h2d": True, "is_destination": True},
    )

  async def test_auto_h2d_true_passes_none_uuid_to_h2d(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    req = _request(policy_version=2, req_id="r1", uuid=9)
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)
    self.assertEqual(delegate._synchronizers[0].h2d_uuids, [None])

  async def test_auto_h2d_false_constructs_deferred_destination_and_passes_uuid(
      self,
  ):
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        auto_h2d=False
    )
    worker = delegate._synchronizers[0]
    self.assertEqual(
        worker.kwargs, {"auto_h2d": False, "is_destination": True}
    )

    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    req = _request(policy_version=3, req_id="r1", uuid=42)
    await delegate.pre_weight_sync(sync_request=req)
    version = await delegate.weight_sync(sync_request=req)
    self.assertEqual(version, 3)
    self.assertEqual(worker.h2d_uuids, [42])

    # A round without a positive uuid fails loudly even when admitted by pre.
    delegate_missing_uuid = (
        raiden_weight_sync_delegate.RaidenWeightSyncDelegate(auto_h2d=False)
    )
    await delegate_missing_uuid.bind_weight_sync(
        state={"w": 1}, sampler=_sampler()
    )
    missing_uuid_req = _request(policy_version=4, req_id="r2")
    await delegate_missing_uuid.pre_weight_sync(sync_request=missing_uuid_req)
    with self.assertRaisesRegex(ValueError, "transfer uuid"):
      await delegate_missing_uuid.weight_sync(sync_request=missing_uuid_req)

  def test_rejects_non_bool_auto_h2d(self):
    for bad in (0, 1, "false", None):
      with self.subTest(auto_h2d=bad):
        with self.assertRaisesRegex(TypeError, "auto_h2d must be a bool"):
          raiden_weight_sync_delegate.RaidenWeightSyncDelegate(auto_h2d=bad)

  async def test_repeat_phases_bind_exactly_once(self):
    delegate = self._delegate()
    fake_state = {"w": 1}
    await delegate.bind_weight_sync(state=fake_state, sampler=_sampler())
    await delegate.get_weight_sync_metadata()
    await delegate.pre_weight_sync(_request())
    await delegate.weight_sync(_request())
    self.assertEqual(delegate._synchronizers[0].bind_calls, 1)

  async def test_metadata_returns_one_entry_per_worker(self):
    delegate = self._delegate()
    md = await delegate.get_weight_sync_metadata()
    self.assertEqual(md, [{"unit": "rollout"}])

  async def test_weight_sync_installs_and_tracks_version(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1})
    version = await delegate.weight_sync(_request(policy_version=5))
    self.assertEqual(version, 5)
    self.assertEqual(delegate._synchronizers[0].h2d_calls, 1)

  async def test_weight_sync_with_zero_version_preserves_zero(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1})
    self.assertEqual(await delegate.weight_sync(_request(policy_version=0)), 0)

  async def test_weight_sync_before_bind_raises(self):
    delegate = self._delegate()
    with self.assertRaisesRegex(RuntimeError, "bind_weight_sync"):
      await delegate.weight_sync(_request())

  def test_default_server_id_is_rollout(self):
    delegate = self._delegate()
    worker = delegate._synchronizers[0]
    self.assertEqual(worker.job_name, "rollout")
    self.assertEqual(worker.worker_index, 0)

  def test_custom_server_id_and_worker_index_propagated(self):
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        server_id="replica_worker_1", worker_index=3
    )
    worker = delegate._synchronizers[0]
    self.assertEqual(worker.job_name, "replica_worker_1")
    self.assertEqual(worker.worker_index, 3)

  def test_server_id_in_kwargs_propagated(self):
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        **{"server_id": "custom_server_id"}
    )
    worker = delegate._synchronizers[0]
    self.assertEqual(worker.job_name, "custom_server_id")

  async def test_is_bounded_lifecycle(self):
    delegate = self._delegate()
    self.assertFalse(delegate.is_bounded())
    await delegate.bind_weight_sync(state={"w": 1})
    self.assertTrue(delegate.is_bounded())

  async def test_post_weight_sync_returns_true(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    self.assertTrue(await delegate.post_weight_sync(_request()))

  async def test_pre_weight_sync_without_sampler_raises(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1})
    with self.assertRaisesRegex(RuntimeError, "Sampler is not available"):
      await delegate.pre_weight_sync(_request())

  async def test_pre_weight_sync_clears_prefix_and_kv_cache(self):
    sampler = _sampler()
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate()
    await delegate.bind_weight_sync(sampler=sampler, state={"w": 1})
    req = _request(policy_version=1, req_id="req-1")
    await delegate.pre_weight_sync(sync_request=req)
    sampler.delete_cache.assert_called_once()

  async def test_post_weight_sync_reinitializes_kv_cache(self):
    sampler = _sampler()
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate()
    await delegate.bind_weight_sync(sampler=sampler, state={"w": 1})
    req = _request(policy_version=1, req_id="req-1")
    # Only a pre (or an abort) may open a round on the tracker, so the commit
    # phase has to follow one that carries the same round key.
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.post_weight_sync(sync_request=req)
    sampler.reinitialize_cache.assert_called_once()

  async def test_weight_sync_keeps_kv_cache_when_sampler_opts_out(self):
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=False)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate()
    await delegate.bind_weight_sync(sampler=sampler, state={"w": 1})
    req = _request(policy_version=1, req_id="req-1")
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.post_weight_sync(sync_request=req)
    sampler.delete_cache.assert_not_called()
    sampler.reinitialize_cache.assert_not_called()
    sampler.reset_prefix_cache.assert_called_once()
    sampler.refresh_state_leaves.assert_called_once()

  async def test_partial_rollout_preserves_kv_and_prefix_cache(self):
    sampler = _sampler(
        rollout_vllm_free_kv_cache_during_weight_sync=True,
        partial_rollout=True,
    )
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate()
    await delegate.bind_weight_sync(sampler=sampler, state={"w": 1})
    req = _request(policy_version=1, req_id="req-1")
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.post_weight_sync(sync_request=req)
    sampler.delete_cache.assert_not_called()
    sampler.reinitialize_cache.assert_not_called()
    sampler.reset_prefix_cache.assert_not_called()
    sampler.refresh_state_leaves.assert_called_once()

  async def test_round_tracker_lifecycle_and_status(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    req = _request(policy_version=1, req_id="req-1")
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)
    await delegate.post_weight_sync(sync_request=req)
    report = delegate.get_weight_sync_status()
    self.assertIsNotNone(report)

  async def test_abort_weight_sync_marks_aborted(self):
    delegate = self._delegate()
    req = _request(policy_version=1, req_id="req-1")
    res = await delegate.abort_weight_sync(sync_request=req)
    self.assertTrue(res)
    self.assertIs(delegate._synchronizers[0].aborted, req)

  async def test_injected_synchronizer_runs_full_destination_contract(self):
    sync = _FakeWorker("gcs_rollout", h2d_mutates_in_place=False)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=sync
    )
    self.assertEqual(delegate._synchronizers, [sync])
    self.assertFalse(delegate.is_bounded())
    with self.assertRaisesRegex(RuntimeError, "bind_weight_sync must run"):
      await delegate.weight_sync(_request(policy_version=3))
    sampler = _sampler()
    req = _request(policy_version=3, req_id="req-3")
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    self.assertTrue(delegate.is_bounded())
    self.assertEqual(
        await delegate.get_weight_sync_metadata(), [{"unit": "gcs_rollout"}]
    )
    await delegate.pre_weight_sync(sync_request=req)
    self.assertEqual(await delegate.weight_sync(sync_request=req), 3)
    self.assertTrue(await delegate.post_weight_sync(sync_request=req))
    self.assertEqual(delegate._synchronizers, [sync])
    self.assertIs(sync.last_h2d_request, req)
    self.assertIs(sync.applied_to, sampler)

  async def test_abort_after_pre_reinitializes_freed_kv_cache_and_keeps_version(
      self,
  ):
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=True)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=_FakeWorker("fs_rollout", h2d_mutates_in_place=False)
    )
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)

    # Commit version 1 first.
    req1 = _request(policy_version=1, req_id="req-1")
    req1.extra_config["uuid"] = 1
    await delegate.pre_weight_sync(sync_request=req1)
    await delegate.weight_sync(sync_request=req1)
    self.assertEqual(delegate._version, 0)
    await delegate.post_weight_sync(sync_request=req1)
    self.assertEqual(delegate._version, 1)
    self.assertEqual(sampler.reinitialize_cache.call_count, 1)

    # Stage version 2 then abort: KV cache must be reinitialized once and
    # committed version must stay at 1.
    req2 = _request(policy_version=2, req_id="req-2")
    req2.extra_config["uuid"] = 2
    await delegate.pre_weight_sync(sync_request=req2)
    self.assertEqual(await delegate.weight_sync(sync_request=req2), 2)
    self.assertEqual(delegate._version, 1)
    self.assertTrue(await delegate.abort_weight_sync(sync_request=req2))
    self.assertEqual(sampler.reinitialize_cache.call_count, 2)
    self.assertEqual(delegate._version, 1)
    # Duplicate abort is a no-op and does not double-reinitialize KV cache.
    self.assertFalse(await delegate.abort_weight_sync(sync_request=req2))
    self.assertEqual(sampler.reinitialize_cache.call_count, 2)

  async def test_h2d_and_apply_to_sampler_run_off_event_loop_thread(self):
    loop_thread_id = threading.get_ident()
    observed_threads: dict[str, int] = {}

    class _ThreadRecordingWorker(_FakeWorker):

      def h2d(self, sync_request=None):
        observed_threads["h2d"] = threading.get_ident()
        super().h2d(sync_request=sync_request)

      def apply_to_sampler(self, sampler):
        observed_threads["apply"] = threading.get_ident()
        super().apply_to_sampler(sampler)

    worker = _ThreadRecordingWorker("gcs_rollout", h2d_mutates_in_place=False)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=worker
    )
    sampler = _sampler()
    req = _request(policy_version=4, req_id="req-4")
    req.extra_config["uuid"] = 4
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)
    await delegate.post_weight_sync(sync_request=req)
    self.assertNotEqual(observed_threads["h2d"], loop_thread_id)
    self.assertNotEqual(observed_threads["apply"], loop_thread_id)
    self.assertEqual(delegate._version, 4)

  async def test_abort_serializes_behind_inflight_h2d_and_failed_pre_not_marked(
      self,
  ):
    events: list[str] = []
    h2d_started = threading.Event()
    allow_h2d_finish = threading.Event()

    class _BlockingH2dWorker(_FakeWorker):

      def h2d(self, sync_request=None):
        events.append("h2d_start")
        h2d_started.set()
        allow_h2d_finish.wait(timeout=5.0)
        events.append("h2d_end")
        super().h2d(sync_request=sync_request)

      def abort(self, sync_request=None):
        events.append("abort")
        super().abort(sync_request=sync_request)

    # A failing pre_weight_sync must not mark the round "prepared".
    no_sampler_delegate = self._delegate()
    await no_sampler_delegate.bind_weight_sync(state={"w": 1})
    bad_req = _request(policy_version=1, req_id="req-bad")
    bad_req.extra_config["uuid"] = 1
    with self.assertRaisesRegex(RuntimeError, "Sampler is not available"):
      await no_sampler_delegate.pre_weight_sync(sync_request=bad_req)
    self.assertNotEqual(
        no_sampler_delegate.get_weight_sync_status().get("phase"), "prepared"
    )

    worker = _BlockingH2dWorker("fs_rollout", h2d_mutates_in_place=False)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=worker
    )
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=True)
    req = _request(policy_version=5, req_id="req-5")
    req.extra_config["uuid"] = 5
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    await delegate.pre_weight_sync(sync_request=req)

    h2d_task = asyncio.create_task(delegate.weight_sync(sync_request=req))
    await asyncio.to_thread(h2d_started.wait, 5.0)
    abort_task = asyncio.create_task(
        delegate.abort_weight_sync(sync_request=req)
    )
    await asyncio.sleep(0.02)
    # abort_weight_sync must stay blocked on _sync_lock until h2d returns.
    self.assertEqual(events, ["h2d_start"])
    allow_h2d_finish.set()
    await asyncio.gather(h2d_task, abort_task)
    self.assertEqual(events, ["h2d_start", "h2d_end", "abort"])
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "aborted")
    sampler.reinitialize_cache.assert_called_once()

  async def test_cancellation_keeps_sync_lock_held_until_worker_thread_exits(
      self,
  ):
    events: list[str] = []
    h2d_started = threading.Event()
    allow_h2d_finish = threading.Event()
    apply_started = threading.Event()
    allow_apply_finish = threading.Event()

    class _BlockingWorker(_FakeWorker):

      def h2d(self, sync_request=None):
        events.append("h2d_start")
        h2d_started.set()
        allow_h2d_finish.wait(timeout=5.0)
        events.append("h2d_end")
        super().h2d(sync_request=sync_request)

      def apply_to_sampler(self, sampler):
        events.append("apply_start")
        apply_started.set()
        allow_apply_finish.wait(timeout=5.0)
        events.append("apply_end")
        super().apply_to_sampler(sampler)

      def abort(self, sync_request=None):
        events.append("abort")
        super().abort(sync_request=sync_request)

    worker = _BlockingWorker("fs_rollout", h2d_mutates_in_place=False)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=worker
    )
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=True)
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)

    # 1. Cancelled weight_sync (h2d) must keep _sync_lock until h2d returns.
    req1 = _request(policy_version=6, req_id="req-6")
    req1.extra_config["uuid"] = 6
    await delegate.pre_weight_sync(sync_request=req1)
    h2d_task = asyncio.create_task(delegate.weight_sync(sync_request=req1))
    await asyncio.to_thread(h2d_started.wait, 5.0)
    h2d_task.cancel()
    abort_task = asyncio.create_task(
        delegate.abort_weight_sync(sync_request=req1)
    )
    await asyncio.sleep(0.02)
    self.assertEqual(events, ["h2d_start"])
    allow_h2d_finish.set()
    with self.assertRaises(asyncio.CancelledError):
      await h2d_task
    await abort_task
    self.assertEqual(events, ["h2d_start", "h2d_end", "abort"])

    # 2. Cancelled post_weight_sync (apply_to_sampler) must keep _sync_lock
    # until apply_to_sampler returns.
    events.clear()
    h2d_started.clear()
    req2 = _request(policy_version=7, req_id="req-7")
    req2.extra_config["uuid"] = 7
    await delegate.pre_weight_sync(sync_request=req2)
    await delegate.weight_sync(sync_request=req2)
    events.clear()
    post_task = asyncio.create_task(
        delegate.post_weight_sync(sync_request=req2)
    )
    await asyncio.to_thread(apply_started.wait, 5.0)
    post_task.cancel()
    retry_post_task = asyncio.create_task(
        delegate.post_weight_sync(sync_request=req2)
    )
    await asyncio.sleep(0.02)
    self.assertEqual(events, ["apply_start"])
    allow_apply_finish.set()
    with self.assertRaises(asyncio.CancelledError):
      await post_task
    await retry_post_task
    self.assertEqual(
        events, ["apply_start", "apply_end", "apply_start", "apply_end"]
    )

  async def test_h2d_failure_latches_serving_corrupted_and_blocks_future_rounds(
      self,
  ):
    delegate = self._delegate()
    sampler = _sampler()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    req1 = _request(policy_version=1, req_id="req-1", uuid=1)
    await delegate.pre_weight_sync(sync_request=req1)

    with mock.patch.object(
        delegate._synchronizers[0],
        "h2d",
        side_effect=RuntimeError("partial h2d failure"),
    ):
      with self.assertRaisesRegex(RuntimeError, "partial h2d failure"):
        await delegate.weight_sync(sync_request=req1)

    self.assertTrue(delegate.serving_corrupted)
    self.assertTrue(delegate.has_uncommitted_mutation)

    req2 = _request(policy_version=2, req_id="req-2", uuid=2)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.abort_weight_sync(sync_request=req1)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.pre_weight_sync(sync_request=req2)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.weight_sync(sync_request=req2)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.post_weight_sync(sync_request=req2)

  async def test_abort_after_live_h2d_latches_serving_corrupted(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    req = _request(policy_version=1, req_id="req-1", uuid=1)
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)
    self.assertTrue(delegate.has_uncommitted_mutation)

    with self.assertRaisesRegex(RuntimeError, "Cannot roll back uncommitted"):
      await delegate.abort_weight_sync(sync_request=req)

    self.assertTrue(delegate.serving_corrupted)
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "h2d_done")

  async def test_abort_after_pre_only_does_not_latch(self):
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    req1 = _request(policy_version=1, req_id="req-1", uuid=1)
    await delegate.pre_weight_sync(sync_request=req1)
    self.assertFalse(delegate.has_uncommitted_mutation)

    self.assertTrue(await delegate.abort_weight_sync(sync_request=req1))
    self.assertFalse(delegate.serving_corrupted)
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "aborted")

    req2 = _request(policy_version=2, req_id="req-2", uuid=2)
    await delegate.pre_weight_sync(sync_request=req2)
    await delegate.weight_sync(sync_request=req2)
    self.assertTrue(delegate.has_uncommitted_mutation)
    await delegate.post_weight_sync(sync_request=req2)
    self.assertFalse(delegate.has_uncommitted_mutation)
    self.assertFalse(delegate.serving_corrupted)
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "committed")

  async def test_pre_weight_sync_failure_does_not_report_prepared(self):
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=False)
    sampler.reset_prefix_cache.side_effect = RuntimeError("cache reset boom")
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    req = _request(policy_version=1, req_id="req-1", uuid=1)

    with self.assertRaisesRegex(RuntimeError, "cache reset boom"):
      await delegate.pre_weight_sync(sync_request=req)

    self.assertEqual(delegate.get_weight_sync_status()["phase"], "idle")

    sampler.reset_prefix_cache.side_effect = None
    self.assertTrue(await delegate.pre_weight_sync(sync_request=req))
    self.assertEqual(sampler.reset_prefix_cache.call_count, 2)
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "prepared")

  async def test_pre_weight_sync_failure_allows_clean_abort(self):
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=False)
    sampler.reset_prefix_cache.side_effect = RuntimeError("cache reset boom")
    delegate = self._delegate()
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    req = _request(policy_version=1, req_id="req-1", uuid=1)

    with self.assertRaisesRegex(RuntimeError, "cache reset boom"):
      await delegate.pre_weight_sync(sync_request=req)

    self.assertEqual(delegate.get_weight_sync_status()["phase"], "idle")

    self.assertTrue(await delegate.abort_weight_sync(sync_request=req))
    self.assertFalse(delegate.serving_corrupted)
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "aborted")

  def test_rejects_non_bool_h2d_mutates_in_place(self):
    for bad in ("false", None, 1):
      with self.subTest(h2d_mutates_in_place=bad):
        worker = _FakeWorker("bad", h2d_mutates_in_place=bad)
        with self.assertRaisesRegex(
            TypeError, "synchronizer.h2d_mutates_in_place must be a bool"
        ):
          raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
              synchronizer=worker
          )

  async def test_injected_in_place_synchronizer_latches_on_h2d_failure(self):
    worker = _FakeWorker("custom_raiden", h2d_mutates_in_place=True)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=worker
    )
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    req = _request(policy_version=1, req_id="req-1", uuid=1)
    await delegate.pre_weight_sync(sync_request=req)

    with mock.patch.object(
        worker, "h2d", side_effect=RuntimeError("partial h2d failure")
    ):
      with self.assertRaisesRegex(RuntimeError, "partial h2d failure"):
        await delegate.weight_sync(sync_request=req)

    self.assertTrue(delegate.serving_corrupted)
    self.assertTrue(delegate.has_uncommitted_mutation)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.abort_weight_sync(sync_request=req)

  async def test_abort_after_cancelled_post_apply_latches_serving_corrupted(
      self,
  ):
    apply_started = threading.Event()
    allow_apply_finish = threading.Event()

    class _BlockingApplyWorker(_FakeWorker):

      def apply_to_sampler(self, sampler):
        apply_started.set()
        allow_apply_finish.wait(timeout=5.0)
        super().apply_to_sampler(sampler)

    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=_BlockingApplyWorker(
            "fs_rollout", h2d_mutates_in_place=False
        )
    )
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=True)
    req = _request(policy_version=2, req_id="req-2", uuid=2)
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)

    post_task = asyncio.create_task(delegate.post_weight_sync(sync_request=req))
    await asyncio.to_thread(apply_started.wait, 5.0)
    post_task.cancel()
    allow_apply_finish.set()
    with self.assertRaises(asyncio.CancelledError):
      await post_task

    self.assertTrue(delegate.has_uncommitted_mutation)
    self.assertFalse(delegate.serving_corrupted)
    with self.assertRaisesRegex(RuntimeError, "Cannot roll back uncommitted"):
      await delegate.abort_weight_sync(sync_request=req)
    self.assertTrue(delegate.serving_corrupted)
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "h2d_done")

    req_next = _request(policy_version=3, req_id="req-3", uuid=3)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.pre_weight_sync(sync_request=req_next)

  async def test_abort_after_reinitialize_cache_failure_latches_corrupted(
      self,
  ):
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=True)
    sampler.reinitialize_cache.side_effect = RuntimeError("kv realloc boom")
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=_FakeWorker("fs_rollout", h2d_mutates_in_place=False)
    )
    req = _request(policy_version=2, req_id="req-2", uuid=2)
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)

    with self.assertRaisesRegex(RuntimeError, "kv realloc boom"):
      await delegate.post_weight_sync(sync_request=req)
    self.assertTrue(delegate.has_uncommitted_mutation)
    self.assertFalse(delegate.serving_corrupted)

    sampler.reinitialize_cache.side_effect = None
    with self.assertRaisesRegex(RuntimeError, "Cannot roll back uncommitted"):
      await delegate.abort_weight_sync(sync_request=req)
    self.assertTrue(delegate.serving_corrupted)
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "h2d_done")

  async def test_apply_to_sampler_exception_latches_corrupted_immediately(self):
    worker = _FakeWorker("fs_rollout", h2d_mutates_in_place=False)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=worker
    )
    req = _request(policy_version=2, req_id="req-2", uuid=2)
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)

    with mock.patch.object(
        worker, "apply_to_sampler", side_effect=RuntimeError("partial swap")
    ):
      with self.assertRaisesRegex(RuntimeError, "partial swap"):
        await delegate.post_weight_sync(sync_request=req)

    self.assertTrue(delegate.serving_corrupted)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.post_weight_sync(sync_request=req)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.abort_weight_sync(sync_request=req)

  async def test_cancelled_post_apply_exception_latches_corrupted_immediately(
      self,
  ):
    apply_started = threading.Event()
    allow_apply_fail = threading.Event()

    class _FailingAfterCancelApplyWorker(_FakeWorker):

      def apply_to_sampler(self, sampler):
        del sampler
        apply_started.set()
        allow_apply_fail.wait(timeout=5.0)
        raise RuntimeError("partial swap")

    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=_FailingAfterCancelApplyWorker(
            "fs_rollout", h2d_mutates_in_place=False
        )
    )
    req = _request(policy_version=2, req_id="req-2", uuid=2)
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    await delegate.pre_weight_sync(sync_request=req)
    await delegate.weight_sync(sync_request=req)

    post_task = asyncio.create_task(delegate.post_weight_sync(sync_request=req))
    await asyncio.to_thread(apply_started.wait, 5.0)
    post_task.cancel()
    allow_apply_fail.set()
    with self.assertRaises(asyncio.CancelledError):
      await post_task

    self.assertTrue(delegate.serving_corrupted)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.post_weight_sync(sync_request=req)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.abort_weight_sync(sync_request=req)

  async def test_cancelled_in_place_h2d_exception_latches_corrupted_immediately(
      self,
  ):
    h2d_started = threading.Event()
    allow_h2d_fail = threading.Event()

    class _FailingAfterCancelH2dWorker(_FakeWorker):

      def h2d(self, sync_request=None, *, uuid=None):
        del sync_request, uuid
        h2d_started.set()
        allow_h2d_fail.wait(timeout=5.0)
        raise RuntimeError("partial h2d")

    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=_FailingAfterCancelH2dWorker(
            "custom_raiden", h2d_mutates_in_place=True
        )
    )
    req = _request(policy_version=2, req_id="req-2", uuid=2)
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    await delegate.pre_weight_sync(sync_request=req)

    h2d_task = asyncio.create_task(delegate.weight_sync(sync_request=req))
    await asyncio.to_thread(h2d_started.wait, 5.0)
    h2d_task.cancel()
    allow_h2d_fail.set()
    with self.assertRaises(asyncio.CancelledError):
      await h2d_task

    self.assertTrue(delegate.serving_corrupted)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.weight_sync(sync_request=req)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.abort_weight_sync(sync_request=req)

  async def test_staged_h2d_failure_allows_clean_abort(self):
    # Synchronous staged h2d failure must not latch corruption.
    worker = _FakeWorker("fs_rollout", h2d_mutates_in_place=False)
    sampler = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=True)
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=worker
    )
    await delegate.bind_weight_sync(state={"w": 1}, sampler=sampler)
    req1 = _request(policy_version=1, req_id="req-1", uuid=1)
    await delegate.pre_weight_sync(sync_request=req1)

    with mock.patch.object(
        worker, "h2d", side_effect=RuntimeError("transient fs read error")
    ):
      with self.assertRaisesRegex(RuntimeError, "transient fs read error"):
        await delegate.weight_sync(sync_request=req1)

    self.assertFalse(delegate.serving_corrupted)
    self.assertFalse(delegate.has_uncommitted_mutation)
    self.assertTrue(await delegate.abort_weight_sync(sync_request=req1))
    self.assertEqual(delegate.get_weight_sync_status()["phase"], "aborted")
    sampler.reinitialize_cache.assert_called_once()

    # Cancelled staged h2d that also raises must still allow clean abort.
    h2d_started = threading.Event()
    allow_h2d_fail = threading.Event()

    class _FailingAfterCancelStagedWorker(_FakeWorker):

      def h2d(self, sync_request=None, *, uuid=None):
        del sync_request, uuid
        h2d_started.set()
        allow_h2d_fail.wait(timeout=5.0)
        raise RuntimeError("cancelled fs read error")

    delegate2 = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        synchronizer=_FailingAfterCancelStagedWorker(
            "fs_rollout", h2d_mutates_in_place=False
        )
    )
    sampler2 = _sampler(rollout_vllm_free_kv_cache_during_weight_sync=True)
    await delegate2.bind_weight_sync(state={"w": 1}, sampler=sampler2)
    req2 = _request(policy_version=2, req_id="req-2", uuid=2)
    await delegate2.pre_weight_sync(sync_request=req2)

    h2d_task = asyncio.create_task(delegate2.weight_sync(sync_request=req2))
    await asyncio.to_thread(h2d_started.wait, 5.0)
    h2d_task.cancel()
    allow_h2d_fail.set()
    with self.assertRaises(asyncio.CancelledError):
      await h2d_task

    self.assertFalse(delegate2.serving_corrupted)
    self.assertFalse(delegate2.has_uncommitted_mutation)
    self.assertTrue(await delegate2.abort_weight_sync(sync_request=req2))
    self.assertEqual(delegate2.get_weight_sync_status()["phase"], "aborted")
    sampler2.reinitialize_cache.assert_called_once()

  async def test_deferred_auto_h2d_false_failure_latches_serving_corrupted(
      self,
  ):
    delegate = raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
        auto_h2d=False
    )
    worker = delegate._synchronizers[0]
    await delegate.bind_weight_sync(state={"w": 1}, sampler=_sampler())
    req = _request(policy_version=1, req_id="req-1", uuid=42)
    await delegate.pre_weight_sync(sync_request=req)

    seen_uuids: list[int | None] = []

    def _failing_h2d(sync_request=None, *, uuid=None):
      del sync_request
      seen_uuids.append(uuid)
      raise RuntimeError("deferred h2d boom")

    with mock.patch.object(worker, "h2d", side_effect=_failing_h2d):
      with self.assertRaisesRegex(RuntimeError, "deferred h2d boom"):
        await delegate.weight_sync(sync_request=req)

    self.assertEqual(seen_uuids, [42])
    self.assertTrue(delegate.serving_corrupted)
    self.assertTrue(delegate.has_uncommitted_mutation)
    with self.assertRaisesRegex(RuntimeError, "corrupted"):
      await delegate.abort_weight_sync(sync_request=req)


if __name__ == "__main__":
  absltest.main()

