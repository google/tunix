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

"""Tests for RolloutWorker weight sync phases."""

import unittest

from absl.testing import absltest
from tunix.rl.common import datatypes
from tunix.rl.infra.worker import rollout_worker as rollout_worker_lib
from tunix.tests.rl import test_utils as mocks

WorkerState = datatypes.WorkerState


class _FakeManager:

  def __init__(self, traffic, sync_result=1):
    self._traffic = traffic
    self.calls = []
    self.bind_kwargs = []
    self.admission_open = True
    self.sync_result = sync_result
    self._policy_version = 0
    self.mesh_shapes = {"token_embedder.embedding": [8, 1]}

  async def pre_weight_sync(self, sync_request=None, **kwargs):
    del sync_request, kwargs
    self.calls.append("pre")
    return "ok"

  async def weight_sync(self, sync_request=None, **kwargs):
    del sync_request, kwargs
    self.calls.append("sync")
    return self.sync_result

  async def post_weight_sync(self, sync_request=None, **kwargs):
    del kwargs
    self.calls.append("post")
    if sync_request is not None:
      self._policy_version = sync_request.policy_version
    self._traffic.reopen()
    return "ok"

  async def bind_weight_sync(self, **kwargs):
    self.calls.append("bind")
    self.bind_kwargs.append(kwargs)
    return None

  async def get_weight_mesh_shapes(self):
    self.calls.append("mesh_shapes")
    return self.mesh_shapes

  async def get_weight_sync_metadata(self, **kwargs):
    del kwargs
    self.calls.append("metadata")
    return [{"unit": "u0"}]

  async def abort_weight_sync(self, sync_request=None, **kwargs):
    del sync_request, kwargs
    self.calls.append("abort")
    self.resume_all()
    self.reopen_admission()
    return None

  def resume_all(self):
    self.calls.append("resume")

  def reopen_admission(self):
    self.admission_open = self._traffic.reopen()
    return self.admission_open


def _sync_req(req_id: str, uuid: int) -> datatypes.WeightSyncRequest:
  return datatypes.WeightSyncRequest(
      policy_version=1,
      extra_config={"req_id": req_id, "uuid": uuid},
  )


class WeightSyncPhasesTest(unittest.IsolatedAsyncioTestCase):

  def _worker(self):
    worker = rollout_worker_lib.RolloutWorker(
        config=rollout_worker_lib.RolloutConfig(),
        worker_id="w0",
        sampler=mocks.MockBaseSamplerImpl(sampler_name="mock_sampler"),
        env_name="mock_env",
        agent_name="mock_agent",
        tokenizer="mock",
        chat_parser="mock",
    )
    worker.initialize()
    worker.manager = _FakeManager(worker._traffic)  # pylint: disable=protected-access
    return worker

  async def test_pre_leaves_worker_syncing(self):
    worker = self._worker()
    await worker.pre_weight_sync(_sync_req("r1", 1))
    self.assertEqual(worker.state, WorkerState.SYNCING)

  async def test_post_restores_ready(self):
    worker = self._worker()
    await worker.pre_weight_sync(_sync_req("r1", 1))
    await worker.weight_sync(_sync_req("r1", 1))
    await worker.post_weight_sync(_sync_req("r1", 1))
    self.assertEqual(worker.state, WorkerState.READY)

  async def test_status_reports_round(self):
    worker = self._worker()
    await worker.pre_weight_sync(_sync_req("r1", 1))
    status = await worker.get_weight_sync_status()
    self.assertEqual(status["req_id"], "r1")
    self.assertEqual(status["uuid"], 1)
    self.assertEqual(status["phase"], "prepared")

  async def test_abort_resumes_serving(self):
    worker = self._worker()
    await worker.pre_weight_sync(_sync_req("r1", 1))
    await worker.abort_weight_sync(_sync_req("r1", 1))
    self.assertEqual(worker.state, WorkerState.READY)
    status = await worker.get_weight_sync_status()
    self.assertEqual(status["phase"], "aborted")

  async def test_metadata_delegates_to_manager(self):
    worker = self._worker()
    result = await worker.get_weight_sync_metadata()
    self.assertEqual(result, [{"unit": "u0"}])

  async def test_full_round_call_order(self):
    worker = self._worker()
    req = _sync_req("r1", 1)
    await worker.bind_weight_sync()
    await worker.get_weight_sync_metadata()
    await worker.pre_weight_sync(req)
    await worker.weight_sync(req)
    await worker.post_weight_sync(req)
    self.assertEqual(
        worker.manager.calls, ["bind", "metadata", "pre", "sync", "post"]
    )

  async def test_bind_delegates_to_manager(self):
    worker = self._worker()
    await worker.bind_weight_sync()
    await worker.bind_weight_sync(delta_layers=None)
    delta_layers = {"moe/wi": {"capacity": 128, "trainer_shards": [8, 4]}}
    await worker.bind_weight_sync(delta_layers=delta_layers)
    self.assertEqual(worker.manager.calls, ["bind", "bind", "bind"])
    self.assertEqual(
        worker.manager.bind_kwargs,
        [{}, {}, {"delta_layers": delta_layers}],
    )

  async def test_get_weight_mesh_shapes_delegates_to_manager(self):
    worker = self._worker()
    shapes = await worker.get_weight_mesh_shapes()
    self.assertEqual(shapes, {"token_embedder.embedding": [8, 1]})
    self.assertEqual(worker.manager.calls, ["mesh_shapes"])

  async def test_abort_reopens_admission(self):
    worker = self._worker()
    await worker.pre_weight_sync(_sync_req("r1", 1))
    worker.manager.admission_open = False
    await worker.abort_weight_sync(_sync_req("r1", 1))
    self.assertTrue(worker.manager.admission_open)
    self.assertEqual(worker.state, WorkerState.READY)

  async def test_policy_version_advances_on_post_not_weight_sync(self):
    worker = self._worker()
    req = datatypes.WeightSyncRequest(policy_version=4)

    await worker.weight_sync(req)
    self.assertEqual(worker._policy_version, 0)

    await worker.post_weight_sync(req)
    self.assertEqual(worker._policy_version, 4)


if __name__ == "__main__":
  absltest.main()
