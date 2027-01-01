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

"""Single standalone disaggregated RL driver (Pathways trainer + remote vLLM).

Runs the MaxText trainer directly in-process as a single-controller Pathways
client alongside an async dispatch/collect/train/sync loop, talking to thin
`rollout_server.py` pods over `rpc.py` and syncing weights over Raiden.

Reuses Tunix's canonical core libraries (`algo_core`, `function_registry`,
`payload_builder`, `SequencePackedBatchAssembler`, `DispatchWindow`,
`TrajectoryQueueManager`, `relay_coordinator.min_retained_policy_version`,
`RaidenHandler`, and `MaxTextTrainingEngine`) so algorithmic behavior matches
`StandardRLProgram` with zero duplicated RL math.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent import futures
import contextlib
import dataclasses
import functools
import importlib
import os
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np

from tunix.common import datatypes as common_datatypes
from tunix.experimental.standalone_rl import config as config_lib
from tunix.experimental.standalone_rl import rpc
from tunix.experimental.standalone_rl import weight_sync as ws_lib
from tunix.rl.algo import algo_core
from tunix.rl.algo import function_registry
from tunix.rl.common import datatypes
from tunix.rl.common import dispatch_window
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import payload_builder
from tunix.rl.infra.orchestrator import relay_coordinator
from tunix.rl.infra.queue import trajectory_queue_manager
from tunix.rl.train import abstract_trainer
from tunix.sft import metrics_logger as metrics_logger_lib

_ROLLOUT_ADDRS = flags.DEFINE_list(
    "rollout_addrs",
    default=[],
    help=(
        "Explicit host:port list of rollout servers. If empty, derived from"
        " ROLLOUT_JOBSET_NAME + rollout.replicas + rollout.port."
    ),
)


@dataclasses.dataclass(frozen=True)
class StepResult:
  """Summary metrics from one completed RL optimizer step."""

  step: int
  policy_version: int
  loss: float
  mean_reward: float
  valid_ratio: float
  microbatches: int
  gen_time_s: float
  train_time_s: float
  sync_time_s: float


def _init_jax_runtime() -> None:
  """Initializes Pathways proxy if requested, else standard JAX."""
  jax_platforms = os.environ.get("JAX_PLATFORMS", "")
  if "proxy" in jax_platforms and os.environ.get("JAX_BACKEND_TARGET"):
    import pathwaysutils  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    pathwaysutils.initialize()
    logging.info("Initialized Pathways proxy client.")
  else:
    import jax  # pylint: disable=g-import-not-at-top

    logging.info(
        "Using local/default JAX runtime (%d devices).", jax.device_count()
    )


def _resolve_rollout_addrs(
    cfg: config_lib.StandaloneRLConfig,
    explicit_addrs: Sequence[str],
) -> list[str]:
  """Resolves rollout server `host:port` addresses from flags or JobSet DNS."""
  if explicit_addrs:
    return [addr.strip() for addr in explicit_addrs if addr.strip()]
  rollout_jobset = os.environ.get("ROLLOUT_JOBSET_NAME", "").strip()
  if not rollout_jobset:
    raise ValueError(
        "Provide --rollout_addrs or set ROLLOUT_JOBSET_NAME environment var."
    )
  port = cfg.rollout.port
  return [
      f"{rollout_jobset}-proc-{r}-0.{rollout_jobset}:{port}"
      for r in range(cfg.rollout.replicas)
  ]


def _load_tokenizer(cfg: config_lib.StandaloneRLConfig) -> tuple[Any, int, int]:
  """Loads the configured HuggingFace tokenizer and resolves pad/eos IDs."""
  import transformers  # pylint: disable=g-import-not-at-top

  tokenizer_path = cfg.model.tokenizer_path or cfg.model.model_id
  tok = transformers.AutoTokenizer.from_pretrained(
      tokenizer_path, trust_remote_code=cfg.model.trust_remote_code
  )
  eos_id = (
      int(cfg.rollout.eos_tokens[0])
      if cfg.rollout.eos_tokens
      else int(getattr(tok, "eos_token_id", 0) or 0)
  )
  pad_id = getattr(tok, "pad_token_id", None)
  pad_id = int(eos_id if pad_id is None else pad_id)
  return tok, pad_id, eos_id


def _load_dataset(
    cfg: config_lib.StandaloneRLConfig,
) -> tuple[Iterable[dict[str, Any]], contextlib.AbstractContextManager[Any]]:
  """Loads prompt records and optional sandbox prewarm context."""
  mod = importlib.import_module(cfg.task.data_module)
  dataset = mod.create_dataset(**cfg.task.data_kwargs)
  # Reuse DeepSWE sandbox prewarming when the data module provides it.
  if (
      hasattr(mod, "prewarm_sandboxes")
      and cfg.task.env_kwargs.get("use_agent_sandbox", False)
  ):
    os.environ.setdefault("ORCHESTRATOR_ID", cfg.run_name)
    ctx = mod.prewarm_sandboxes(
        dataset,
        batch_size=cfg.algo.batch_size,
        num_generations=cfg.algo.num_generations,
        max_staleness=cfg.algo.off_policy_steps,
        env_kwargs=cfg.task.env_kwargs,
        max_concurrency=min(
            1024, cfg.rollout.max_concurrency * cfg.rollout.replicas
        ),
        max_warmpool_replicas=cfg.algo.num_generations,
    )
    return dataset, ctx
  return dataset, contextlib.nullcontext(None)


def _format_maxtext_extra_flags(extra: Mapping[str, Any]) -> list[str]:
  flags_list: list[str] = []
  for key, value in extra.items():
    if isinstance(value, bool):
      flags_list.append(f"{key}={'true' if value else 'false'}")
    else:
      flags_list.append(f"{key}={value}")
  return flags_list


def _build_maxtext_trainer(
    cfg: config_lib.StandaloneRLConfig,
    *,
    pad_id: int,
) -> abstract_trainer.AbstractTrainer:
  """Constructs `MaxTextTrainingEngine` directly in-process."""
  import jax  # pylint: disable=g-import-not-at-top
  from tunix.utils import maxtext_utils  # pylint: disable=g-import-not-at-top

  tc = cfg.trainer
  rc = cfg.rollout
  adamw_options = maxtext_utils.AdamWOptions(
      b1=tc.adam_b1,
      b2=tc.adam_b2,
      eps=tc.adam_eps,
      weight_decay=tc.weight_decay,
      gradient_clipping_threshold=tc.max_grad_norm,
  )
  use_packing = tc.max_seq_tokens_per_device > 0 or bool(
      tc.maxtext_extra_config.get("packing", False)
  )
  if use_packing:
    grad_accum = 1
  else:
    grad_accum = max(
        1,
        (cfg.algo.batch_size * cfg.algo.num_generations)
        // max(1, tc.train_micro_batch_size),
    )
  maxtext_cfg = maxtext_utils.build_maxtext_config(
      model_name=cfg.model.maxtext_model_name,
      worker_id=f"{cfg.run_name}-trainer",
      train_micro_batch_size=tc.train_micro_batch_size,
      mesh_fsdp=tc.mesh_fsdp,
      mesh_tp=tc.mesh_tp,
      mesh_expert=tc.mesh_expert,
      mesh_context=tc.mesh_context,
      num_devices=jax.device_count(),
      max_prompt_length=rc.max_prompt_length,
      max_response_length=rc.max_response_length,
      learning_rate=tc.learning_rate,
      warmup_steps_fraction=tc.warmup_steps_fraction,
      adamw_options=adamw_options,
      load_parameters_path=cfg.model.model_path,
      padded_moe_mlp_dim=tc.padded_moe_mlp_dim,
      base_output_directory=tc.maxtext_output_dir,
      gradient_accumulation_steps=grad_accum,
      checkpoint_save_interval_steps=tc.save_interval_steps,
      checkpoint_max_to_keep=tc.checkpoint_max_to_keep,
      base_num_kv_heads=tc.base_num_kv_heads,
      rollout_mesh_tp=rc.tensor_parallel_size,
      prefuse_moe_weights=tc.prefuse_moe_weights,
      use_weight_converter=cfg.weight_sync.use_weight_converter,
      max_seq_token_per_tpu=tc.max_seq_tokens_per_device,
      weight_dtype=cfg.model.load_dtype,
      attention=tc.attention,
      device_host_concurrent_gb=tc.ckpt_d2h_concurrent_gb,
      extra_flags=_format_maxtext_extra_flags(tc.maxtext_extra_config),
      skip_step_on_nan=tc.skip_step_on_nan,
  )
  mesh = maxtext_utils.create_maxtext_mesh(maxtext_cfg)
  logging.info("Created MaxText trainer mesh: %s", mesh)
  return maxtext_utils.create_maxtext_engine(
      maxtext_cfg,
      mesh=mesh,
      tokenizer_pad_id=pad_id,
      wrap_with_tunix_adapter=True,
  )


def _configure_trainer_loss(
    trainer: abstract_trainer.AbstractTrainer,
    cfg: config_lib.StandaloneRLConfig,
    *,
    pad_id: int,
    eos_id: int,
) -> None:
  """Installs Tunix's canonical GRPO policy loss & input adapter on trainer."""
  grpo_cfg = config_lib.build_grpo_config(cfg)
  loss_fn = function_registry.get_policy_loss_fn(grpo_cfg.policy_loss_fn)
  if cfg.trainer.compute_logps_chunk_size > 0:
    loss_fn = functools.partial(
        loss_fn, compute_logps_chunk_size=cfg.trainer.compute_logps_chunk_size
    )
  gen_fn = algo_core.build_gen_model_input_fn(
      grpo_cfg, pad_id=pad_id, eos_id=eos_id
  )
  trainer.with_loss_fn(loss_fn, has_aux=True)
  trainer.with_gen_model_input_fn(gen_fn)


def _extract_loss(metrics_buf: datatypes.MetricsBufferLike | None) -> float:
  """Extracts scalar loss from a Tunix/MaxText `MetricsBufferLike`."""
  if metrics_buf is None:
    return 0.0
  for key in ("loss", "trainer/loss", "actor/loss"):
    if key in metrics_buf.weighted_metrics:
      wm = metrics_buf.weighted_metrics[key]
      denom = float(np.sum(np.asarray(wm.denominator)))
      if denom != 0.0:
        return float(np.sum(np.asarray(wm.unreduced_sum))) / denom
      return 0.0
    if key in metrics_buf.scalar_metrics:
      return float(np.mean(np.asarray(metrics_buf.scalar_metrics[key])))
  return 0.0


def _extract_env_rewards(
    group: Sequence[datatypes.TrajectoryItem],
) -> np.ndarray:
  """Extracts environment trajectory rewards for each item in a prompt group."""
  rewards = []
  for item in group:
    if not item.is_valid:
      rewards.append(0.0)
      continue
    if not isinstance(item.traj, dict) or "trajectory_reward" not in item.traj:
      raise KeyError(
          "Valid TrajectoryItem.traj is missing 'trajectory_reward'; keys="
          f"{sorted(item.traj) if isinstance(item.traj, dict) else type(item.traj)}"
      )
    rewards.append(float(item.traj["trajectory_reward"]))
  return np.asarray(rewards, dtype=np.float32)


def _make_tombstone_item(
    prompt_id: str,
    group_index: int,
    policy_version: int,
    error_message: str,
) -> datatypes.TrajectoryItem:
  return datatypes.TrajectoryItem(
      prompt_id=prompt_id,
      group_index=group_index,
      start_step=0,
      traj={
          "prompt_tokens": np.zeros(1, dtype=np.int32),
          "conversation_tokens": np.zeros(1, dtype=np.int32),
          "conversation_masks": np.zeros(1, dtype=np.float32),
          "old_logprobs": np.zeros(1, dtype=np.float32),
          "trajectory_reward": 0.0,
          "status": datatypes.TrajectoryStatus.FAILED,
          "error": error_message,
      },
      metadata={
          "prompt_id": prompt_id,
          "group_index": group_index,
          "policy_version": policy_version,
      },
      is_valid=False,
  )


async def _fetch_staged_routed_experts(
    refs: Sequence[datatypes.RoutedExpertsRef],
    clients_by_worker_id: Mapping[str, rpc.RpcClient],
) -> dict[datatypes.RoutedExpertsRef, np.ndarray]:
  """Fetches staged routed-expert arrays from their owning rollout servers."""
  if not refs:
    return {}
  by_worker: dict[str, list[datatypes.RoutedExpertsRef]] = (
      collections.defaultdict(list)
  )
  for ref in refs:
    by_worker[ref.worker_id].append(ref)
  replies = await asyncio.gather(
      *(
          clients_by_worker_id[wid].call("fetch_routed_experts", w_refs)
          for wid, w_refs in by_worker.items()
      )
  )
  merged: dict[datatypes.RoutedExpertsRef, np.ndarray] = {}
  for reply in replies:
    merged.update(reply)
  return merged


async def _release_staged_routed_experts(
    refs: Sequence[datatypes.RoutedExpertsRef],
    clients_by_worker_id: Mapping[str, rpc.RpcClient],
) -> None:
  if not refs:
    return
  by_worker: dict[str, list[datatypes.RoutedExpertsRef]] = (
      collections.defaultdict(list)
  )
  for ref in refs:
    by_worker[ref.worker_id].append(ref)
  await asyncio.gather(
      *(
          clients_by_worker_id[wid].call("release_routed_experts", w_refs)
          for wid, w_refs in by_worker.items()
      ),
      return_exceptions=True,
  )


async def run_driver(
    cfg: config_lib.StandaloneRLConfig,
    *,
    trainer: abstract_trainer.AbstractTrainer,
    rollout_clients: Sequence[rpc.RpcClient],
    dataset: Iterable[dict[str, Any]],
    pad_id: int,
    eos_id: int,
    weight_syncer: ws_lib.WeightSyncer | None = None,
    on_prompt_finished: Callable[[int], None] | None = None,
    shutdown_rollouts_on_exit: bool = True,
) -> list[StepResult]:
  """Executes the standalone disaggregated RL training loop."""
  if not rollout_clients:
    raise ValueError("run_driver requires at least one rollout client.")

  loop = asyncio.get_running_loop()
  trainer_executor = futures.ThreadPoolExecutor(
      max_workers=1, thread_name_prefix="standalone-trainer"
  )

  def _run_on_trainer(fn: Callable[[], Any]) -> asyncio.Future[Any]:
    return loop.run_in_executor(trainer_executor, fn)

  stop_dispatch = asyncio.Event()
  inflight_tasks: set[asyncio.Task[None]] = set()
  dispatch_task: asyncio.Task[None] | None = None
  inflight_sync_task: asyncio.Task[float] | None = None
  window: dispatch_window.DispatchWindow | None = None
  metrics_logger = None
  connected_clients = False

  try:
    grpo_cfg = config_lib.build_grpo_config(cfg)
    assembler = config_lib.build_batch_assembler(cfg, pad_id=pad_id)
    _configure_trainer_loss(trainer, cfg, pad_id=pad_id, eos_id=eos_id)

    # 1. Connect to rollout servers & collect unique worker IDs.
    await asyncio.gather(*(client.connect() for client in rollout_clients))
    connected_clients = True
    health_replies = await asyncio.gather(
        *(client.call("health") for client in rollout_clients)
    )
    clients_by_worker_id: dict[str, rpc.RpcClient] = {}
    for reply, client in zip(health_replies, rollout_clients):
      wid = str(reply.get("worker_id", ""))
      if not wid or wid in clients_by_worker_id:
        raise ValueError(f"Invalid or duplicate rollout worker_id: {wid!r}.")
      clients_by_worker_id[wid] = client
    logging.info(
        "Connected to %d rollout server(s): %s",
        len(rollout_clients),
        sorted(clients_by_worker_id),
    )

    # 2. Bind weight sync & configure routed_experts + trainer precompile.
    if weight_syncer is None:
      if cfg.weight_sync.mode == "raiden":
        weight_syncer = ws_lib.RaidenWeightSyncer(
            trainer=trainer,
            rollout_clients=rollout_clients,
            run_on_trainer=_run_on_trainer,
            auto_h2d=cfg.weight_sync.auto_h2d,
            parallelism=cfg.weight_sync.raiden_parallelism,
            group_size=cfg.weight_sync.raiden_group_size,
        )
      else:
        weight_syncer = ws_lib.NoopWeightSyncer(rollout_clients)

    routed_shape, mesh_shapes = await weight_syncer.bind_all()
    if mesh_shapes is not None and hasattr(trainer, "set_rollout_mesh_shapes"):
      await _run_on_trainer(
          lambda: trainer.set_rollout_mesh_shapes(mesh_shapes)
      )
    if cfg.rollout.return_routed_experts:
      if routed_shape is None:
        raise RuntimeError(
            "rollout.return_routed_experts=True but rollout workers reported no"
            " routed_experts_shape."
        )
      encoding = common_datatypes.resolve_routed_experts_wire_encoding(
          cfg.rollout.routed_experts_encode_mode,
          cfg.rollout.routed_experts_num_experts,
      )
      assembler.set_routed_experts_spec(
          batch_assembly.RoutedExpertsSpec(
              num_layers=routed_shape[0],
              top_k=routed_shape[1],
              encoding=encoding,
          )
      )

    if cfg.trainer.precompile_trainer:
      dummy = assembler.build_dummy_payload(
          with_old_per_token_logps=cfg.algo.use_rollout_logps,
          with_ref_per_token_logps=False,
          with_routed_experts=cfg.rollout.return_routed_experts,
          routed_experts_encode_mode=cfg.rollout.routed_experts_encode_mode,
      )
      dummy = abstract_trainer.resolve_dummy_routed_experts(trainer, dummy)
      logging.info("Precompiling MaxText trainer...")
      t_compile = time.perf_counter()
      await _run_on_trainer(lambda: trainer.compile(dummy))
      logging.info(
          "Trainer compiled in %.2fs.", time.perf_counter() - t_compile
      )

    # 3. Initial weight sync (policy_version = 0) before dispatching rollouts.
    trainer_policy_version = 0
    rollout_policy_version = 0
    await weight_syncer.sync(policy_version=trainer_policy_version)

    # 4. Set up off-policy window, trajectory queue, and optional logger.
    current_step = 0
    prompt_index_by_id: dict[str, int] = {}
    window = dispatch_window.DispatchWindow(
        max_staleness=cfg.algo.off_policy_steps,
        next_batch_fn=lambda: (
            current_step - int(inflight_sync_task is not None)
        ),
        full_batch_size=cfg.algo.batch_size,
    )

    def _on_group_filtered(group: list[datatypes.TrajectoryItem]) -> None:
      assert window is not None
      window.on_group_filtered(group)
      if on_prompt_finished is not None and group:
        pid = str(group[0].prompt_id)
        pidx = prompt_index_by_id.pop(pid, None)
        if pidx is not None:
          on_prompt_finished(pidx)
      refs = [
          item.routed_experts_ref
          for item in group
          if item.routed_experts_ref is not None
      ]
      if refs:
        loop.create_task(
            _release_staged_routed_experts(refs, clients_by_worker_id)
        )

    raw_q = trajectory_queue_manager.TrajectoryQueueManager.create(
        num_generations=cfg.algo.num_generations,
        max_staleness=cfg.algo.off_policy_steps,
        current_policy_version=lambda: trainer_policy_version,
        on_group_filtered=_on_group_filtered,
        max_version_span=cfg.algo.max_version_span,
    )

    if cfg.wandb_project:
      metrics_logger = metrics_logger_lib.MetricsLogger(
          metrics_logger_lib.MetricsLoggerOptions(
              log_dir=cfg.log_dir,
              project_name=cfg.wandb_project,
              run_name=cfg.run_name,
              flush_every_n_steps=1,
              backend_kwargs={
                  "wandb": {
                      "project": cfg.wandb_project,
                      "name": cfg.run_name,
                  }
              },
          )
      )

    # 5. Concurrent dispatch/collect task.
    inflight_per_client = [0] * len(rollout_clients)
    total_concurrency = cfg.rollout.max_concurrency * len(rollout_clients)
    sem = asyncio.Semaphore(total_concurrency)

    def _pick_client() -> int:
      return min(
          range(len(rollout_clients)), key=lambda i: inflight_per_client[i]
      )

    async def _run_one_rollout(
        req: datatypes.RolloutRequest,
        prompt_id: str,
        group_index: int,
    ) -> None:
      async with sem:
        client_idx = _pick_client()
        inflight_per_client[client_idx] += 1
        try:
          resp: datatypes.RolloutResponse = await rollout_clients[
              client_idx
          ].call("generate", req)
          if resp.status == "COMPLETED" and resp.payload is not None:
            item = resp.payload
          else:
            err_msg = (
                resp.error.message if resp.error is not None else resp.status
            )
            item = _make_tombstone_item(
                prompt_id, group_index, req.target_policy_version, err_msg
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
          logging.exception(
              "Rollout RPC failed for prompt=%s g=%d", prompt_id, group_index
          )
          item = _make_tombstone_item(
              prompt_id, group_index, req.target_policy_version, str(exc)
          )
        finally:
          inflight_per_client[client_idx] -= 1
        await raw_q.put(item)

    async def _dispatch_loop() -> None:
      assert window is not None
      prompt_idx = 0
      while not stop_dispatch.is_set():
        yielded = False
        for record in dataset:
          yielded = True
          if stop_dispatch.is_set():
            break
          prompt_id = f"p{prompt_idx}"
          admitted = await window.admit(prompt_id)
          if not admitted or stop_dispatch.is_set():
            break
          prompt_index_by_id[prompt_id] = prompt_idx
          prompt_text = record.get("prompt", "")
          base_meta = dict(record.get("metadata", {}))
          base_meta["prompt_id"] = prompt_id
          target_ver = rollout_policy_version
          for g in range(cfg.algo.num_generations):
            req = datatypes.RolloutRequest(
                request_id=f"{prompt_id}_g{g}",
                prompt=prompt_text,
                prompt_id=prompt_id,
                group_index=g,
                target_policy_version=target_ver,
                max_response_length=cfg.rollout.max_response_length,
                stage_routed_experts=cfg.rollout.return_routed_experts,
                metadata=dict(base_meta),
            )
            task = asyncio.create_task(_run_one_rollout(req, prompt_id, g))
            inflight_tasks.add(task)
            task.add_done_callback(inflight_tasks.discard)
          prompt_idx += 1
        if not yielded:
          break

    async def _run_overlapped_sync(
        target_version: int,
        min_retained_ver: int | None,
        prepared: asyncio.Event,
    ) -> float:
      nonlocal rollout_policy_version, inflight_sync_task
      elapsed = await weight_syncer.sync(
          policy_version=target_version,
          min_retained_policy_version=min_retained_ver,
          source_prepared=prepared,
      )
      rollout_policy_version = target_version
      inflight_sync_task = None
      assert window is not None
      window.release()
      return elapsed

    dispatch_task = asyncio.create_task(_dispatch_loop())

    async def _next_group() -> list[datatypes.TrajectoryItem]:
      assert dispatch_task is not None
      if inflight_sync_task is not None and inflight_sync_task.done():
        await inflight_sync_task
      if dispatch_task.done() and not dispatch_task.cancelled():
        exc = dispatch_task.exception()
        if exc is not None:
          raise RuntimeError("Prompt dispatch loop failed.") from exc

      get_task = asyncio.create_task(raw_q.get_group())
      try:
        while not get_task.done():
          wait_set: set[asyncio.Task[Any]] = {get_task}
          if inflight_sync_task is not None and not inflight_sync_task.done():
            wait_set.add(inflight_sync_task)
          if not dispatch_task.done():
            wait_set.add(dispatch_task)
          elif inflight_tasks:
            wait_set.update(inflight_tasks)
          else:
            # Give a just-completed put() one loop turn to satisfy get_task.
            await asyncio.sleep(0)
            if get_task.done():
              break
            raise RuntimeError(
                "Dataset exhausted before collecting a full batch of groups."
            )
          done, _ = await asyncio.wait(
              wait_set, return_when=asyncio.FIRST_COMPLETED
          )
          if get_task in done:
            break
          if inflight_sync_task is not None and inflight_sync_task in done:
            await inflight_sync_task
          if dispatch_task in done and not dispatch_task.cancelled():
            exc = dispatch_task.exception()
            if exc is not None:
              raise RuntimeError("Prompt dispatch loop failed.") from exc
        group = get_task.result()
      except BaseException:
        if not get_task.done():
          get_task.cancel()
          await asyncio.gather(get_task, return_exceptions=True)
        raise
      if not group:
        raise RuntimeError("TrajectoryQueueManager closed before batch ready.")
      return group

    results: list[StepResult] = []

    for step in range(cfg.algo.max_steps):
      current_step = step
      t_step = time.perf_counter()
      groups: list[list[datatypes.TrajectoryItem]] = []
      all_rewards: list[np.ndarray] = []
      valid_count = 0
      total_count = 0

      # Pull `batch_size` completed prompt groups from the filtered queue.
      t_gen = time.perf_counter()
      while len(groups) < cfg.algo.batch_size:
        groups.append(await _next_group())
      gen_time_s = time.perf_counter() - t_gen

      # Score, build payloads, pack microbatches, and run fwd_bwd + update.
      t_train = time.perf_counter()
      microbatches = 0
      assembler.reset()

      async def _run_planned(plan: batch_assembly.BatchPlan) -> None:
        nonlocal microbatches
        fetched = await _fetch_staged_routed_experts(
            plan.refs, clients_by_worker_id
        )
        try:
          assembled = assembler.pack_planned_batch(plan, fetched)
        finally:
          if plan.refs:
            await _release_staged_routed_experts(
                plan.refs, clients_by_worker_id
            )
        await _run_on_trainer(lambda b=assembled.payload: trainer.fwd_bwd(b))
        microbatches += 1

      for group in groups:
        rewards = _extract_env_rewards(group)
        all_rewards.append(rewards)
        valid_count += sum(1 for item in group if item.is_valid)
        total_count += len(group)
        payloads = payload_builder.create_trainer_payloads(
            group, rewards, algo_config=grpo_cfg
        )
        kept_refs = {
            p.routed_experts_ref
            for p in payloads
            if p.routed_experts_ref is not None
        }
        dropped_refs = [
            item.routed_experts_ref
            for item in group
            if item.routed_experts_ref is not None
            and item.routed_experts_ref not in kept_refs
        ]
        if dropped_refs:
          await _release_staged_routed_experts(
              dropped_refs, clients_by_worker_id
          )
        assembler.ingest(payloads)
        while (plan := assembler.plan_next_batch(drain_all=False)) is not None:
          await _run_planned(plan)

      while (plan := assembler.plan_next_batch(drain_all=True)) is not None:
        await _run_planned(plan)

      # Ensure previous overlapped sync finished before mutating weights.
      if inflight_sync_task is not None:
        pending_sync = inflight_sync_task
        await pending_sync
        inflight_sync_task = None

      await _run_on_trainer(trainer.update)
      metrics_buf = await _run_on_trainer(trainer.get_metrics)
      train_time_s = time.perf_counter() - t_train

      # Mark groups committed on queue + optional sandbox cleanup.
      raw_q.commit(step + 1, groups)
      window.record_committed_groups(groups)
      if on_prompt_finished is not None:
        for group in groups:
          pid = str(group[0].prompt_id)
          pidx = prompt_index_by_id.pop(pid, None)
          if pidx is not None:
            on_prompt_finished(pidx)

      # Publish updated policy weights (overlapping transfer if off-policy).
      trainer_policy_version += 1
      min_retained = None
      if cfg.rollout.return_routed_experts:
        min_retained = relay_coordinator.min_retained_policy_version(
            trainer_policy_version,
            max_staleness=cfg.algo.off_policy_steps,
            max_version_span=cfg.algo.max_version_span,
        )
      t_sync = time.perf_counter()
      if cfg.algo.off_policy_steps > 0:
        source_prepared = asyncio.Event()
        sync_task = asyncio.create_task(
            _run_overlapped_sync(
                trainer_policy_version, min_retained, source_prepared
            )
        )
        inflight_sync_task = sync_task
        staged = asyncio.create_task(source_prepared.wait())
        try:
          await asyncio.wait(
              (sync_task, staged), return_when=asyncio.FIRST_COMPLETED
          )
        finally:
          staged.cancel()
        if sync_task.done():
          sync_task.result()
          inflight_sync_task = None
        current_step = step + 1
        if inflight_sync_task is None:
          window.release()
      else:
        await weight_syncer.sync(
            policy_version=trainer_policy_version,
            min_retained_policy_version=min_retained,
        )
        rollout_policy_version = trainer_policy_version
        current_step = step + 1
        window.release()
      sync_time_s = time.perf_counter() - t_sync

      loss_val = _extract_loss(metrics_buf)
      mean_reward = float(np.mean(np.concatenate(all_rewards)))
      valid_ratio = valid_count / max(1, total_count)
      step_res = StepResult(
          step=step + 1,
          policy_version=trainer_policy_version,
          loss=loss_val,
          mean_reward=mean_reward,
          valid_ratio=valid_ratio,
          microbatches=microbatches,
          gen_time_s=gen_time_s,
          train_time_s=train_time_s,
          sync_time_s=sync_time_s,
      )
      results.append(step_res)
      logging.info(
          "STEP %d/%d | v=%d | loss=%.4f | reward=%.4f | valid=%.2f |"
          " mbs=%d | gen=%.2fs train=%.2fs sync=%.2fs total=%.2fs",
          step_res.step,
          cfg.algo.max_steps,
          step_res.policy_version,
          step_res.loss,
          step_res.mean_reward,
          step_res.valid_ratio,
          step_res.microbatches,
          step_res.gen_time_s,
          step_res.train_time_s,
          step_res.sync_time_s,
          time.perf_counter() - t_step,
      )
      if metrics_logger is not None:
        mode = metrics_logger_lib.Mode.TRAIN
        metrics_logger.log("rl", "loss", loss_val, mode, step + 1)
        metrics_logger.log("rl", "mean_reward", mean_reward, mode, step + 1)
        metrics_logger.log("rl", "valid_ratio", valid_ratio, mode, step + 1)
        metrics_logger.log("time", "gen_s", gen_time_s, mode, step + 1)
        metrics_logger.log("time", "train_s", train_time_s, mode, step + 1)
        metrics_logger.log("time", "sync_s", sync_time_s, mode, step + 1)

    if inflight_sync_task is not None:
      pending_sync = inflight_sync_task
      await pending_sync
      inflight_sync_task = None
    return results
  finally:
    stop_dispatch.set()
    if window is not None:
      window.release()
    to_await: list[asyncio.Task[Any]] = []
    if dispatch_task is not None:
      dispatch_task.cancel()
      to_await.append(dispatch_task)
    for task in list(inflight_tasks):
      task.cancel()
      to_await.append(task)
    if to_await:
      await asyncio.gather(*to_await, return_exceptions=True)
    # Drain any live background weight transfer before closing clients or
    # RaidenHandler so host-staged buffers are released cleanly.
    if inflight_sync_task is not None:
      await asyncio.gather(inflight_sync_task, return_exceptions=True)
      inflight_sync_task = None
    if metrics_logger is not None:
      metrics_logger.close()
    if shutdown_rollouts_on_exit and connected_clients:
      await asyncio.gather(
          *(
              client.call("shutdown", timeout_s=30.0)
              for client in rollout_clients
          ),
          return_exceptions=True,
      )
    await asyncio.gather(
        *(client.close() for client in rollout_clients), return_exceptions=True
    )
    if weight_syncer is not None:
      weight_syncer.close()
    trainer_executor.shutdown(wait=True)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if not config_lib.CONFIG_FLAG.value:
    raise app.UsageError("--config is required.")
  cfg = config_lib.load_config(
      config_lib.CONFIG_FLAG.value, config_lib.SET_FLAG.value
  )
  rollout_addrs = _resolve_rollout_addrs(cfg, _ROLLOUT_ADDRS.value)
  _init_jax_runtime()
  _, pad_id, eos_id = _load_tokenizer(cfg)
  dataset, prewarm_ctx = _load_dataset(cfg)
  trainer = _build_maxtext_trainer(cfg, pad_id=pad_id)
  auth_token = rpc.auth_token_from_env()
  rollout_clients = [
      rpc.RpcClient(addr, auth_token=auth_token) for addr in rollout_addrs
  ]

  with prewarm_ctx as scope:
    prompt_items = scope.items if scope is not None else dataset
    on_finished = scope.on_prompt_finished if scope is not None else None
    asyncio.run(
        run_driver(
            cfg,
            trainer=trainer,
            rollout_clients=rollout_clients,
            dataset=prompt_items,
            pad_id=pad_id,
            eos_id=eos_id,
            on_prompt_finished=on_finished,
        )
    )


if __name__ == "__main__":
  app.run(main)
