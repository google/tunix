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

"""Thin standalone rollout server wrapping `RolloutManager` and `VllmSampler`."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import importlib
import os
import signal
from typing import Any
import uuid

from absl import app
from absl import flags
from absl import logging
import numpy as np

from tunix.experimental.standalone_rl import config as config_lib
from tunix.experimental.standalone_rl import rpc
from tunix.rl.common import datatypes
from tunix.rl.common import registry
from tunix.rl.infra.worker import staging_buffer as staging_buffer_lib
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.rollout import sampler as sampler_lib
from tunix.trajectory import trajectory as trajectory_lib

_HOST = flags.DEFINE_string(
    "host",
    default="0.0.0.0",
    help="Bind address for the rollout RPC server.",
)
_PORT = flags.DEFINE_integer(
    "port",
    default=0,
    help="Port override (0 uses rollout.port from config).",
)
_REPLICA_INDEX = flags.DEFINE_integer(
    "replica_index",
    default=-1,
    help="Rollout replica index (-1 reads JOB_INDEX env var, else 0).",
)


def _to_rollout_response(
    item: manager_lib.TrajectoryOrError,
    request_id: str,
) -> datatypes.RolloutResponse:
  """Converts a `RolloutManager` trajectory or error into `RolloutResponse`."""
  if isinstance(item, trajectory_lib.TrajectoryError):
    return datatypes.RolloutResponse(
        request_id=request_id or item.trajectory_id or item.prompt_id,
        status="ERROR",
        error=datatypes.ErrorInfo(
            error_type="TrajectoryError",
            message=str(item.error_message),
        ),
        payload=None,
        metadata=dict(item.metadata or {}),
    )
  if isinstance(item, datatypes.TrajectoryItem):
    return datatypes.RolloutResponse(
        request_id=request_id or item.traj_id,
        status="COMPLETED",
        payload=item,
        metadata=dict(item.metadata),
    )
  raise TypeError(f"Unsupported rollout result type: {type(item).__name__}")


class StandaloneRolloutService:
  """Exposes a `RolloutManager` + `RolloutStagingBuffer` over `RpcServer`."""

  def __init__(
      self,
      *,
      worker_id: str,
      manager: manager_lib.RolloutManager,
      staging_buffer: staging_buffer_lib.RolloutStagingBuffer,
      on_shutdown: asyncio.Event | None = None,
  ) -> None:
    self.worker_id = worker_id
    self.manager = manager
    self.staging_buffer = staging_buffer
    self._shutdown_event = on_shutdown or asyncio.Event()

  def handlers(self) -> dict[str, rpc.RpcHandler]:
    return {
        "health": self.health,
        "generate": self.generate,
        "bind_weight_sync": self.bind_weight_sync,
        "pre_weight_sync": self.pre_weight_sync,
        "weight_sync": self.weight_sync,
        "post_weight_sync": self.post_weight_sync,
        "fetch_routed_experts": self.fetch_routed_experts,
        "release_routed_experts": self.release_routed_experts,
        "shutdown": self.shutdown,
    }

  async def health(self) -> dict[str, Any]:
    return {
        "worker_id": self.worker_id,
        "policy_version": self.manager._policy_version,  # pylint: disable=protected-access
        "inflight": len(self.manager.active_tasks),
        "routed_experts_shape": self.manager.sampler.routed_experts_shape(),
    }

  async def generate(
      self, request: datatypes.RolloutRequest
  ) -> datatypes.RolloutResponse:
    result = await self.manager.generate(request)
    if isinstance(result, Sequence):
      raise TypeError("Expected single RolloutResponse from single request.")
    return _to_rollout_response(result, request.request_id)

  async def bind_weight_sync(self) -> dict[str, Any]:
    await self.manager.bind_weight_sync()
    metadata = await self.manager.get_weight_sync_metadata()
    mesh_shapes = (
        await self.manager.get_weight_mesh_shapes()
        if hasattr(self.manager, "get_weight_mesh_shapes")
        else None
    )
    return {
        "worker_id": self.worker_id,
        "metadata": list(metadata or ()),
        "routed_experts_shape": self.manager.sampler.routed_experts_shape(),
        "weight_mesh_shapes": mesh_shapes,
    }

  async def pre_weight_sync(
      self, sync_request: sampler_lib.WeightSyncRequest
  ) -> Any:
    return await self.manager.pre_weight_sync(sync_request)

  async def weight_sync(
      self, sync_request: sampler_lib.WeightSyncRequest
  ) -> Any:
    return await self.manager.weight_sync(sync_request)

  async def post_weight_sync(
      self, sync_request: sampler_lib.WeightSyncRequest
  ) -> Any:
    return await self.manager.post_weight_sync(sync_request)

  async def fetch_routed_experts(
      self, refs: Sequence[datatypes.RoutedExpertsRef]
  ) -> dict[datatypes.RoutedExpertsRef, np.ndarray]:
    if not refs:
      return {}
    ref_ids = [ref.ref_id for ref in refs]
    by_id = self.staging_buffer.fetch_staged(ref_ids)
    return {ref: by_id[ref.ref_id] for ref in refs}

  async def release_routed_experts(
      self, refs: Sequence[datatypes.RoutedExpertsRef]
  ) -> int:
    if not refs:
      return 0
    return self.staging_buffer.release_staged([ref.ref_id for ref in refs])

  async def stop(self) -> None:
    self.manager.cancel_all()
    active_tasks = list(self.manager.active_tasks)
    if active_tasks:
      await asyncio.gather(*active_tasks, return_exceptions=True)
    self.staging_buffer.close()
    await self.manager.sampler.stop()

  async def shutdown(self) -> bool:
    await self.stop()
    self._shutdown_event.set()
    return True


def _build_chat_parser(
    cfg: config_lib.StandaloneRLConfig, tokenizer: Any
) -> Any:
  from tunix.rl.agentic.parser.chat_template_parser import parser as chat_parser_lib  # pylint: disable=g-import-not-at-top

  parser_type = cfg.model.chat_parser_type
  if parser_type == "raw":
    return chat_parser_lib.RawTextParser(tokenizer)
  if parser_type == "auto":
    parser_cls = chat_parser_lib.resolve_chat_parser_cls(cfg.model.model_id)
    return parser_cls(tokenizer, enable_thinking=cfg.model.enable_thinking)
  raise ValueError(f"Unsupported chat_parser_type: {parser_type!r}.")


def _resolve_eos_ids(
    cfg: config_lib.StandaloneRLConfig, tokenizer: Any
) -> list[int]:
  if cfg.rollout.eos_tokens:
    return list(cfg.rollout.eos_tokens)
  eos = getattr(tokenizer, "eos_token_id", None)
  if isinstance(eos, int):
    return [eos]
  if isinstance(eos, Sequence):
    return [int(x) for x in eos]
  return []


def build_rollout_service(
    cfg: config_lib.StandaloneRLConfig,
    *,
    replica_index: int,
    shutdown_event: asyncio.Event,
) -> StandaloneRolloutService:
  """Constructs `VllmSampler`, `RolloutManager`, and `StandaloneRolloutService`."""
  os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
  os.environ.setdefault("VLLM_TPU_RPA_VERSION", "2")
  os.environ.setdefault("DISABLE_MOSAIC_ATTN", "1")
  os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
  os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
  os.environ.setdefault("NEW_MODEL_DESIGN", "1")

  import transformers  # pylint: disable=g-import-not-at-top
  from tunix.generate import tokenizer_adapter  # pylint: disable=g-import-not-at-top
  from tunix.rl.rollout import vllm_sampler  # pylint: disable=g-import-not-at-top

  importlib.import_module(cfg.task.registry_module)
  worker_id = f"rollout-{replica_index}"
  tokenizer_path = cfg.model.tokenizer_path or cfg.model.model_id
  hf_tokenizer = transformers.AutoTokenizer.from_pretrained(
      tokenizer_path, trust_remote_code=cfg.model.trust_remote_code
  )
  eos_ids = _resolve_eos_ids(cfg, hf_tokenizer)
  rollout_cfg = config_lib.build_rollout_worker_config(
      cfg, replica_index=replica_index, eos_token_ids=eos_ids
  )
  sampler = vllm_sampler.VllmSampler(
      server_id=worker_id,
      config=rollout_cfg,
      parallelism=cfg.weight_sync.raiden_parallelism,
  )
  staging_buffer = staging_buffer_lib.RolloutStagingBuffer(
      worker_id=worker_id,
      instance_id=uuid.uuid4().hex,
      max_bytes=rollout_cfg.staging_max_bytes,
  )
  manager = manager_lib.RolloutManager(
      config=rollout_cfg,
      sampler=sampler,
      env_factory=registry.ENV_REGISTRY.get(cfg.task.env_name),
      agent_factory=registry.AGENT_REGISTRY.get(cfg.task.agent_name),
      env_config=dict(cfg.task.env_kwargs),
      agent_config=dict(cfg.task.agent_kwargs),
      max_concurrency=cfg.rollout.max_concurrency,
      tokenizer=tokenizer_adapter.TokenizerAdapter(hf_tokenizer),
      chat_parser=_build_chat_parser(cfg, hf_tokenizer),
      drain_timeout_s=rollout_cfg.drain_timeout_s,
      staging_buffer=staging_buffer,
  )
  return StandaloneRolloutService(
      worker_id=worker_id,
      manager=manager,
      staging_buffer=staging_buffer,
      on_shutdown=shutdown_event,
  )


async def _serve(
    cfg: config_lib.StandaloneRLConfig,
    *,
    host: str,
    port: int,
    replica_index: int,
) -> None:
  """Initializes `VllmSampler`, serves RPC requests, and handles shutdown."""
  shutdown_event = asyncio.Event()
  service = build_rollout_service(
      cfg, replica_index=replica_index, shutdown_event=shutdown_event
  )
  logging.info(
      "Initializing and starting VllmSampler on %s...", service.worker_id
  )
  service.manager.sampler.initialize()
  await service.manager.sampler.start()
  server = rpc.RpcServer(
      service.handlers(),
      host=host,
      port=port,
      auth_token=rpc.auth_token_from_env(),
  )
  await server.start()

  loop = asyncio.get_running_loop()
  for sig in (signal.SIGTERM, signal.SIGINT):
    try:
      loop.add_signal_handler(sig, shutdown_event.set)
    except NotImplementedError:
      pass

  await shutdown_event.wait()
  await server.close()
  await service.stop()


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if not config_lib.CONFIG_FLAG.value:
    raise app.UsageError("--config is required.")
  cfg = config_lib.load_config(
      config_lib.CONFIG_FLAG.value, config_lib.SET_FLAG.value
  )
  replica_index = _REPLICA_INDEX.value
  if replica_index < 0:
    replica_index = int(os.environ.get("JOB_INDEX", "0"))
  port = _PORT.value if _PORT.value > 0 else cfg.rollout.port
  asyncio.run(
      _serve(cfg, host=_HOST.value, port=port, replica_index=replica_index)
  )


if __name__ == "__main__":
  app.run(main)
