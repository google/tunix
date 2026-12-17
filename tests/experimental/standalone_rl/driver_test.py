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

"""End-to-end hermetic CPU test of standalone_rl driver + rollout_server."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import types
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from tunix.experimental.standalone_rl import config as config_lib
from tunix.experimental.standalone_rl import driver
from tunix.experimental.standalone_rl import rollout_server
from tunix.experimental.standalone_rl import rpc
from tunix.experimental.standalone_rl import weight_sync as ws_lib
from tunix.rl.common import datatypes
from tunix.rl.infra.worker import staging_buffer as staging_buffer_lib
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.weight_sync import weight_sync


class _FakeTrainer:
  """Minimal in-process fake implementing `AbstractTrainer` hooks."""

  def __init__(self) -> None:
    self.compiled_dummy: Any = None
    self.fwd_bwd_payloads: list[datatypes.RLTrainerPayload] = []
    self.updates: int = 0
    self.prepared_rounds: int = 0
    self.released_rounds: int = 0
    self.loss_fn: Any = None
    self.gen_model_input_fn: Any = None
    self.model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            num_layers=2,
            num_experts_per_tok=4,
            num_experts=8,
        )
    )

  def with_loss_fn(self, loss_fn: Any, has_aux: bool = False) -> _FakeTrainer:
    del has_aux
    self.loss_fn = loss_fn
    return self

  def with_gen_model_input_fn(self, fn: Any) -> _FakeTrainer:
    self.gen_model_input_fn = fn
    return self

  def compile(self, dummy_data: Any = None) -> None:
    self.compiled_dummy = dummy_data

  def fwd_bwd(self, payload: datatypes.RLTrainerPayload) -> None:
    self.fwd_bwd_payloads.append(payload)

  def update(self) -> int:
    self.updates += 1
    return self.updates

  def get_metrics(self) -> datatypes.MetricsBuffer:
    val = 0.5 / max(1, self.updates)
    wm = types.SimpleNamespace(
        unreduced_sum=np.asarray([val, val]),
        denominator=np.asarray([1.0, 1.0]),
    )
    return datatypes.MetricsBuffer(
        id=self.updates,
        weighted_metrics={"loss": wm},  # type: ignore[dict-item]
    )

  def prepare_weight_sync(
      self, *, sync_request: Any = None
  ) -> list[weight_sync.WorkUnitMetadata]:
    del sync_request
    self.prepared_rounds += 1
    return [
        weight_sync.WorkUnitMetadata(
            unit=weight_sync.WorkUnitId(job_name="trainer", job_replica_id="0"),
            shards=("127.0.0.1:9999",),
            mesh_shape=(1,),
            mesh_axes=("fsdp",),
            variables=(
                weight_sync.TensorMetadata(
                    name="w",
                    shape=(4,),
                    mesh_shape=(1,),
                    layout=(0,),
                    item_size=4,
                ),
            ),
        )
    ]

  def release_weight_sync(self, *, sync_request: Any = None) -> bool:
    del sync_request
    self.released_rounds += 1
    return True


class _FakeWeightSyncHandler(weight_sync.WeightSyncHandler):
  """Records registrations and transfers without invoking real Raiden."""

  def __init__(self) -> None:
    self.registered: list[weight_sync.WorkUnitId] = []
    self.transfers: list[
        tuple[
            list[weight_sync.WorkUnitId],
            list[weight_sync.WorkUnitId],
            int | None,
        ]
    ] = []

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    return weight_sync.WeightSyncMode.RAIDEN

  def register_work_unit(self, metadata: weight_sync.WorkUnitMetadata) -> None:
    self.registered.append(metadata.unit)

  def transfer(
      self,
      src_units: Sequence[weight_sync.WorkUnitId],
      dst_units: Sequence[weight_sync.WorkUnitId],
      req_id: str | None = None,
      generation: int | None = None,
      **kwargs: Any,
  ) -> weight_sync.TransferResult:
    del kwargs
    self.transfers.append((list(src_units), list(dst_units), generation))
    return weight_sync.TransferResult(
        success=True, req_id=req_id or "req", message="ok"
    )

  def close(self) -> None:
    return


class _FakeRolloutManager:
  """Minimal rollout manager backed by a real `RolloutStagingBuffer`."""

  def __init__(
      self,
      *,
      worker_id: str,
      staging_buffer: staging_buffer_lib.RolloutStagingBuffer,
      return_routed_experts: bool,
  ) -> None:
    self.worker_id = worker_id
    self.staging_buffer = staging_buffer
    self.return_routed_experts = return_routed_experts
    self._policy_version = 0
    self._active_tasks: dict[str, Any] = {}
    self.sync_events: list[tuple[str, int]] = []

    class _FakeSampler:

      def routed_experts_shape(self) -> tuple[int, int] | None:
        return (2, 4) if return_routed_experts else None

      async def stop(self) -> None:
        return

    self.sampler = _FakeSampler()

  @property
  def active_tasks(self) -> tuple[Any, ...]:
    return tuple(self._active_tasks.values())

  def cancel_all(self) -> None:
    return

  async def generate(
      self, request: datatypes.RolloutRequest
  ) -> datatypes.TrajectoryItem:
    prompt_tokens = np.array([1, 2, 3, 4], dtype=np.int32)
    comp_tokens = np.array([5, 6, 7, 8], dtype=np.int32)
    traj: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "conversation_tokens": comp_tokens,
        "conversation_masks": np.ones(4, dtype=np.float32),
        "old_logprobs": np.full(4, -0.5, dtype=np.float32),
        "trajectory_reward": float(request.group_index + 1),
        "policy_version": self._policy_version,
        "policy_versions": [self._policy_version],
        "status": datatypes.TrajectoryStatus.SUCCEEDED,
    }
    item = datatypes.TrajectoryItem(
        prompt_id=request.prompt_id,
        group_index=request.group_index,
        start_step=0,
        traj=traj,
        metadata={
            "prompt_id": request.prompt_id,
            "group_index": request.group_index,
            "policy_version": self._policy_version,
        },
    )
    if request.stage_routed_experts and self.return_routed_experts:
      routed = np.ones((8, 2, 4), dtype=np.int16)
      item.traj["routed_experts"] = routed
      res = await self.staging_buffer.reserve(routed.nbytes)
      res.attach_to_task()
      self.staging_buffer.stage_trajectory_item(
          res, item, traj_id=request.traj_id
      )
    return item

  async def bind_weight_sync(self) -> bool:
    return True

  async def get_weight_sync_metadata(
      self,
  ) -> list[weight_sync.WorkUnitMetadata]:
    return [
        weight_sync.WorkUnitMetadata(
            unit=weight_sync.WorkUnitId(
                job_name=self.worker_id, job_replica_id="0"
            ),
            shards=("127.0.0.1:9998",),
            mesh_shape=(1,),
            mesh_axes=("fsdp",),
            variables=(
                weight_sync.TensorMetadata(
                    name="w",
                    shape=(4,),
                    mesh_shape=(1,),
                    layout=(0,),
                    item_size=4,
                ),
            ),
        )
    ]

  async def get_weight_mesh_shapes(self) -> dict[str, list[int]] | None:
    return None

  async def pre_weight_sync(self, req: sampler_lib.WeightSyncRequest) -> bool:
    self.sync_events.append(("pre", req.policy_version))
    return True

  async def weight_sync(self, req: sampler_lib.WeightSyncRequest) -> int:
    self.sync_events.append(("h2d", req.policy_version))
    return req.policy_version

  async def post_weight_sync(self, req: sampler_lib.WeightSyncRequest) -> bool:
    self._policy_version = req.policy_version
    self.sync_events.append(("post", req.policy_version))
    self.staging_buffer.on_post_weight_sync(
        req.policy_version,
        min_retained_policy_version=req.min_retained_policy_version,
    )
    return True

  async def stop(self) -> None:
    return


class DriverEndToEndTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="on_policy_no_routed_experts",
          off_policy_steps=0,
          max_version_span=None,
          return_routed_experts=False,
      ),
      dict(
          testcase_name="off_policy_with_routed_experts_relay",
          off_policy_steps=1,
          max_version_span=2,
          return_routed_experts=True,
      ),
  )
  def test_driver_with_real_rpc_and_raiden_sync_loop(
      self,
      off_policy_steps: int,
      max_version_span: int | None,
      return_routed_experts: bool,
  ):
    async def _run():
      cfg = config_lib.StandaloneRLConfig(
          run_name="unit-test",
          model=config_lib.ModelConfig(
              model_name="tiny",
              model_id="tiny",
              maxtext_model_name="tiny",
              model_path="/tmp/none",
          ),
          trainer=config_lib.TrainerConfig(
              mesh_fsdp=2,
              train_micro_batch_size=2,
              max_seq_tokens_per_device=32,
              precompile_trainer=True,
          ),
          rollout=config_lib.RolloutConfig(
              replicas=2,
              max_prompt_length=8,
              max_response_length=8,
              max_model_len=16,
              return_routed_experts=return_routed_experts,
              routed_experts_encode_mode="int16",
              max_concurrency=8,
          ),
          algo=config_lib.AlgoConfig(
              batch_size=2,
              num_generations=2,
              max_steps=3,
              off_policy_steps=off_policy_steps,
              max_version_span=max_version_span,
              use_rollout_logps=True,
          ),
          weight_sync=config_lib.WeightSyncConfig(
              mode="raiden",
              in_flight_weight_updates=off_policy_steps > 0,
          ),
          task=config_lib.TaskConfig(
              data_module="unused",
              registry_module="unused",
              env_name="unused",
              agent_name="unused",
          ),
      )

      servers: list[rpc.RpcServer] = []
      clients: list[rpc.RpcClient] = []
      managers: list[_FakeRolloutManager] = []
      buffers: list[staging_buffer_lib.RolloutStagingBuffer] = []
      for idx in range(2):
        wid = f"rollout-{idx}"
        buf = staging_buffer_lib.RolloutStagingBuffer(
            worker_id=wid, instance_id=f"inst-{idx}", max_bytes=16 * 1024 * 1024
        )
        mgr = _FakeRolloutManager(
            worker_id=wid,
            staging_buffer=buf,
            return_routed_experts=return_routed_experts,
        )
        svc = rollout_server.StandaloneRolloutService(
            worker_id=wid,
            manager=mgr,  # type: ignore[arg-type]
            staging_buffer=buf,
        )
        srv = rpc.RpcServer(
            svc.handlers(),
            host="127.0.0.1",
            port=0,
            auth_token="test-rpc-secret",
        )
        await srv.start()
        servers.append(srv)
        clients.append(
            rpc.RpcClient(
                f"127.0.0.1:{srv.port}", auth_token="test-rpc-secret"
            )
        )
        managers.append(mgr)
        buffers.append(buf)

      fake_trainer = _FakeTrainer()
      fake_handler = _FakeWeightSyncHandler()
      dataset = [{"prompt": f"Solve {i} + {i}"} for i in range(20)]

      loop = asyncio.get_running_loop()

      async def _run_sync_inline(fn):
        return fn()

      syncer = ws_lib.RaidenWeightSyncer(
          trainer=fake_trainer,
          rollout_clients=clients,
          run_on_trainer=lambda fn: asyncio.ensure_future(
              _run_sync_inline(fn), loop=loop
          ),
          handler=fake_handler,
      )
      try:
        results = await driver.run_driver(
            cfg,
            trainer=fake_trainer,  # type: ignore[arg-type]
            rollout_clients=clients,
            dataset=dataset,
            pad_id=0,
            eos_id=1,
            weight_syncer=syncer,
        )
        self.assertLen(results, 3)
        self.assertEqual(3, fake_trainer.updates)
        self.assertIsNotNone(fake_trainer.compiled_dummy)
        # Initial sync (v=0) + 3 post-step syncs (v=1,2,3) = 4 rounds.
        self.assertEqual(4, fake_trainer.prepared_rounds)
        self.assertEqual(4, fake_trainer.released_rounds)
        self.assertLen(fake_handler.transfers, 4)
        for mgr in managers:
          self.assertEqual(3, mgr._policy_version)  # pylint: disable=protected-access
        if return_routed_experts:
          for payload in fake_trainer.fwd_bwd_payloads:
            self.assertIsNotNone(payload.routed_experts)
          # Staged buffers must have been released after packing.
          for buf in buffers:
            self.assertEqual(0, buf.used_bytes)
      finally:
        for client in clients:
          await client.close()
        for srv in servers:
          await srv.close()

    asyncio.run(_run())

  def test_single_use_iterator_exhaustion_fails_fast(self):
    async def _run():
      cfg = config_lib.StandaloneRLConfig(
          run_name="exhaust-test",
          model=config_lib.ModelConfig(
              model_name="tiny",
              model_id="tiny",
              maxtext_model_name="tiny",
              model_path="/tmp/none",
          ),
          trainer=config_lib.TrainerConfig(
              mesh_fsdp=2,
              train_micro_batch_size=2,
              max_seq_tokens_per_device=32,
              precompile_trainer=False,
          ),
          rollout=config_lib.RolloutConfig(
              replicas=1,
              max_prompt_length=8,
              max_response_length=8,
              max_model_len=16,
              max_concurrency=4,
          ),
          algo=config_lib.AlgoConfig(
              batch_size=2,
              num_generations=2,
              max_steps=1,
              off_policy_steps=0,
          ),
          weight_sync=config_lib.WeightSyncConfig(mode="none"),
          task=config_lib.TaskConfig(
              data_module="unused",
              registry_module="unused",
              env_name="unused",
              agent_name="unused",
          ),
      )
      buf = staging_buffer_lib.RolloutStagingBuffer(
          worker_id="rollout-0", instance_id="inst-0", max_bytes=1024 * 1024
      )
      mgr = _FakeRolloutManager(
          worker_id="rollout-0",
          staging_buffer=buf,
          return_routed_experts=False,
      )
      svc = rollout_server.StandaloneRolloutService(
          worker_id="rollout-0",
          manager=mgr,  # type: ignore[arg-type]
          staging_buffer=buf,
      )
      srv = rpc.RpcServer(svc.handlers(), host="127.0.0.1", port=0)
      await srv.start()
      client = rpc.RpcClient(f"127.0.0.1:{srv.port}")
      try:
        # Only 1 prompt in a single-use iterator, while batch_size=2.
        with self.assertRaisesRegex(RuntimeError, "Dataset exhausted"):
          await driver.run_driver(
              cfg,
              trainer=_FakeTrainer(),  # type: ignore[arg-type]
              rollout_clients=[client],
              dataset=iter([{"prompt": "only one"}]),
              pad_id=0,
              eos_id=1,
          )
      finally:
        await client.close()
        await srv.close()

    asyncio.run(_run())

  def test_dispatch_exception_propagates_without_hanging(self):
    async def _run():
      cfg = config_lib.StandaloneRLConfig(
          run_name="err-test",
          model=config_lib.ModelConfig(
              model_name="tiny",
              model_id="tiny",
              maxtext_model_name="tiny",
              model_path="/tmp/none",
          ),
          trainer=config_lib.TrainerConfig(
              mesh_fsdp=2,
              train_micro_batch_size=2,
              max_seq_tokens_per_device=32,
              precompile_trainer=False,
          ),
          rollout=config_lib.RolloutConfig(
              replicas=1,
              max_prompt_length=8,
              max_response_length=8,
              max_model_len=16,
              max_concurrency=4,
          ),
          algo=config_lib.AlgoConfig(
              batch_size=1, num_generations=2, max_steps=1
          ),
          weight_sync=config_lib.WeightSyncConfig(mode="none"),
          task=config_lib.TaskConfig(
              data_module="unused",
              registry_module="unused",
              env_name="unused",
              agent_name="unused",
          ),
      )

      def _failing_dataset():
        raise ValueError("broken dataset")
        yield {}  # pylint: disable=unreachable

      buf = staging_buffer_lib.RolloutStagingBuffer(
          worker_id="rollout-0", instance_id="inst-0", max_bytes=1024 * 1024
      )
      mgr = _FakeRolloutManager(
          worker_id="rollout-0",
          staging_buffer=buf,
          return_routed_experts=False,
      )
      svc = rollout_server.StandaloneRolloutService(
          worker_id="rollout-0",
          manager=mgr,  # type: ignore[arg-type]
          staging_buffer=buf,
      )
      srv = rpc.RpcServer(svc.handlers(), host="127.0.0.1", port=0)
      await srv.start()
      client = rpc.RpcClient(f"127.0.0.1:{srv.port}")
      try:
        with self.assertRaisesRegex(
            RuntimeError, "Prompt dispatch loop failed"
        ):
          await driver.run_driver(
              cfg,
              trainer=_FakeTrainer(),  # type: ignore[arg-type]
              rollout_clients=[client],
              dataset=_failing_dataset(),
              pad_id=0,
              eos_id=1,
          )
      finally:
        await client.close()
        await srv.close()

    asyncio.run(_run())

  def test_duplicate_worker_id_rejected(self):
    async def _run():
      cfg = config_lib.StandaloneRLConfig(
          run_name="dup-wid",
          model=config_lib.ModelConfig(
              model_name="tiny",
              model_id="tiny",
              maxtext_model_name="tiny",
              model_path="/tmp/none",
          ),
          trainer=config_lib.TrainerConfig(precompile_trainer=False),
          rollout=config_lib.RolloutConfig(
              replicas=2,
              max_prompt_length=8,
              max_response_length=8,
              max_model_len=16,
          ),
          algo=config_lib.AlgoConfig(
              batch_size=1, num_generations=2, max_steps=1
          ),
          weight_sync=config_lib.WeightSyncConfig(mode="none"),
          task=config_lib.TaskConfig(
              data_module="unused",
              registry_module="unused",
              env_name="unused",
              agent_name="unused",
          ),
      )
      servers = []
      clients = []
      for idx in range(2):
        buf = staging_buffer_lib.RolloutStagingBuffer(
            worker_id="rollout-0",
            instance_id=f"inst-{idx}",
            max_bytes=1024 * 1024,
        )
        mgr = _FakeRolloutManager(
            worker_id="rollout-0",
            staging_buffer=buf,
            return_routed_experts=False,
        )
        svc = rollout_server.StandaloneRolloutService(
            worker_id="rollout-0",
            manager=mgr,  # type: ignore[arg-type]
            staging_buffer=buf,
        )
        srv = rpc.RpcServer(svc.handlers(), host="127.0.0.1", port=0)
        await srv.start()
        servers.append(srv)
        clients.append(rpc.RpcClient(f"127.0.0.1:{srv.port}"))
      try:
        with self.assertRaisesRegex(ValueError, "duplicate rollout worker_id"):
          await driver.run_driver(
              cfg,
              trainer=_FakeTrainer(),  # type: ignore[arg-type]
              rollout_clients=clients,
              dataset=[{"prompt": "hi"}],
              pad_id=0,
              eos_id=1,
          )
      finally:
        for c in clients:
          await c.close()
        for s in servers:
          await s.close()

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
