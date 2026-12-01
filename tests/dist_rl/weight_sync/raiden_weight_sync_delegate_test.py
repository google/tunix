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

import unittest
from unittest import mock

from absl.testing import absltest
from tunix.common import configs
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.weight_sync import raiden_weight_sync_delegate


class _FakeWorker:

  def __init__(self, job_name, worker_index=0, **kwargs):
    self.job_name = job_name
    self.worker_index = worker_index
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

  def h2d(self, *, uuid=None):
    self.h2d_calls += 1
    self.h2d_uuids.append(uuid)

  def metrics(self):
    return {}

  def checksums(self):
    return {}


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


if __name__ == "__main__":
  absltest.main()

