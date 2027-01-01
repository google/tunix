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

"""Standalone disaggregated RL driver on Cerebro (single-controller).

Runs the MaxText trainer on one set of Cerebro TPU slice(s) and `R` in-process
`RolloutManager(InprocessVllmSampler)` replicas on disjoint Cerebro slice(s),
all orchestrated from a single Python process with zero custom RPC server,
zero separate rollout pods, and zero Raiden weight sync.

Weights transfer directly between trainer and rollout slices via
`jax.device_put`
(Cerebro `IfrtClient::ReshardArrays` over DCN), while preserving off-policy
overlap, in-flight partial rollouts (`pause(mode="keep")` / `resume()`),
sequence packing, and Tunix's canonical GRPO loss.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Sequence
from concurrent import futures
import gc
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import numpy as np
from tunix.experimental.standalone_rl import cerebro_runtime
from tunix.experimental.standalone_rl import config as config_lib
from tunix.experimental.standalone_rl import driver as driver_lib
from tunix.experimental.standalone_rl import rollout_server
from tunix.rl.common import datatypes
from tunix.rl.common import dispatch_window
from tunix.rl.infra.orchestrator import payload_builder
from tunix.rl.infra.queue import trajectory_queue_manager
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.train import abstract_trainer
from tunix.sft import metrics_logger as metrics_logger_lib

_TRAINER_SLICES = flags.DEFINE_integer(
    "trainer_slices",
    default=1,
    help="Number of Cerebro TPU slices assigned to the trainer.",
)


async def _sync_disaggregated_weights(
    *,
    trainer: Any,
    samplers: Sequence[Any],
    managers: Sequence[manager_lib.RolloutManager],
    policy_version: int,
    rollout_dtype: str,
    partial_rollout: bool,
    run_on_trainer: Callable[[Callable[[], Any]], asyncio.Future[Any]],
) -> float:
  """Pauses rollouts, transfers weights via Cerebro ReshardArrays, resumes."""
  t0 = time.perf_counter()
  # 1. Extract BF16 rollout weights on trainer slice(s) while rollouts still run.
  t_extract = time.perf_counter()
  weights = await run_on_trainer(
      lambda: cerebro_runtime.extract_rollout_weights(
          trainer, rollout_dtype=rollout_dtype
      )
  )
  extract_s = time.perf_counter() - t_extract

  # 2. Close rollout admission and pause in-flight requests (or drain if strict).
  t_pause = time.perf_counter()
  pause_s = 0.0
  transfer_s = 0.0
  resume_s = 0.0
  paused_managers: list[manager_lib.RolloutManager] = []
  paused_samplers: list[Any] = []
  try:
    for mgr in managers:
      mgr._traffic.transition_to_syncing()  # pylint: disable=protected-access
      paused_managers.append(mgr)
    if not partial_rollout:
      await asyncio.gather(*(
          mgr._traffic.drain(mgr._drain_timeout_s)  # pylint: disable=protected-access
          for mgr in managers
      ))
    for mgr in managers:
      mgr.pause_all()
    await asyncio.gather(*(s.pause(mode="keep") for s in samplers))
    paused_samplers.extend(samplers)
    pause_s = time.perf_counter() - t_pause

    # 3. Direct cross-slice weight sync via Cerebro IfrtClient::ReshardArrays.
    t_transfer = time.perf_counter()
    await run_on_trainer(
        lambda: cerebro_runtime.sync_weights_to_samplers(
            weights,
            samplers,
            preserve_active_kv_cache=partial_rollout,
        )
    )
    transfer_s = time.perf_counter() - t_transfer
    for mgr in managers:
      mgr._policy_version = policy_version  # pylint: disable=protected-access
  finally:
    t_resume = time.perf_counter()
    if paused_samplers:
      await asyncio.gather(
          *(s.resume() for s in paused_samplers), return_exceptions=True
      )
    for mgr in paused_managers:
      mgr.resume_all()
      mgr._traffic.reopen()  # pylint: disable=protected-access
    resume_s = time.perf_counter() - t_resume
    src_state = (
        trainer._get_trainable_params_state()  # pylint: disable=protected-access
        if hasattr(trainer, "_get_trainable_params_state")
        else getattr(trainer, "model", None)
    )
    cerebro_runtime.release_weights_tree(weights, protected=src_state)

  elapsed = time.perf_counter() - t0
  logging.info(
      "Cerebro disaggregated weight sync v=%d completed in %.3fs"
      " (extract=%.3fs pause=%.3fs transfer=%.3fs resume=%.3fs,"
      " partial_rollout=%s, replicas=%d).",
      policy_version,
      elapsed,
      extract_s,
      pause_s,
      transfer_s,
      resume_s,
      partial_rollout,
      len(samplers),
  )
  return elapsed


async def run_cerebro_driver(
    cfg: config_lib.StandaloneRLConfig,
    *,
    trainer: abstract_trainer.AbstractTrainer,
    samplers: Sequence[Any],
    managers: Sequence[manager_lib.RolloutManager],
    dataset: Iterable[dict[str, Any]],
    pad_id: int,
    eos_id: int,
    on_prompt_finished: Callable[[int], None] | None = None,
) -> list[driver_lib.StepResult]:
  """Executes the disaggregated RL training loop on a single Cerebro cluster."""
  if not managers or len(managers) != len(samplers):
    raise ValueError(
        "run_cerebro_driver requires matching non-empty samplers and managers."
    )

  loop = asyncio.get_running_loop()
  trainer_executor = futures.ThreadPoolExecutor(
      max_workers=1, thread_name_prefix="cerebro-trainer"
  )

  def _run_on_trainer(fn: Callable[[], Any]) -> asyncio.Future[Any]:
    return loop.run_in_executor(trainer_executor, fn)

  stop_dispatch = asyncio.Event()
  inflight_tasks: set[asyncio.Task[None]] = set()
  dispatch_task: asyncio.Task[None] | None = None
  window: dispatch_window.DispatchWindow | None = None
  metrics_logger = None

  try:
    grpo_cfg = config_lib.build_grpo_config(cfg)
    assembler = config_lib.build_batch_assembler(cfg, pad_id=pad_id)
    driver_lib._configure_trainer_loss(trainer, cfg, pad_id=pad_id, eos_id=eos_id)  # pylint: disable=protected-access
    cerebro_runtime.configure_routed_experts(cfg, assembler, managers)

    if cfg.trainer.precompile_trainer:
      dummy = assembler.build_dummy_payload(
          with_old_per_token_logps=cfg.algo.use_rollout_logps,
          with_ref_per_token_logps=False,
          with_routed_experts=cfg.rollout.return_routed_experts,
          routed_experts_encode_mode=cfg.rollout.routed_experts_encode_mode,
      )
      dummy = abstract_trainer.resolve_dummy_routed_experts(trainer, dummy)
      t_compile = time.perf_counter()
      await _run_on_trainer(lambda: trainer.compile(dummy))
      logging.info(
          "Trainer compiled in %.2fs.", time.perf_counter() - t_compile
      )
      gc.collect()
      gc.freeze()

    # Initial weight sync (policy_version = 0) before dispatching rollouts.
    trainer_policy_version = 0
    rollout_policy_version = 0
    await _sync_disaggregated_weights(
        trainer=trainer,
        samplers=samplers,
        managers=managers,
        policy_version=trainer_policy_version,
        rollout_dtype=cfg.rollout.dtype,
        partial_rollout=cfg.weight_sync.in_flight_weight_updates,
        run_on_trainer=_run_on_trainer,
    )

    current_step = 0
    prompt_index_by_id: dict[str, int] = {}
    window = dispatch_window.DispatchWindow(
        max_staleness=cfg.algo.off_policy_steps,
        next_batch_fn=lambda: current_step,
        full_batch_size=cfg.algo.batch_size,
    )

    def _on_group_filtered(group: list[datatypes.TrajectoryItem]) -> None:
      assert window is not None
      window.on_group_filtered(group)
      if on_prompt_finished is not None and group:
        pidx = prompt_index_by_id.pop(str(group[0].prompt_id), None)
        if pidx is not None:
          on_prompt_finished(pidx)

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

    inflight_per_replica = [0] * len(managers)
    sem = asyncio.Semaphore(cfg.rollout.max_concurrency * len(managers))

    def _pick_replica() -> int:
      return min(range(len(managers)), key=lambda i: inflight_per_replica[i])

    async def _run_one_rollout(
        req: datatypes.RolloutRequest,
        prompt_id: str,
        group_index: int,
    ) -> None:
      async with sem:
        replica_idx = _pick_replica()
        inflight_per_replica[replica_idx] += 1
        try:
          raw_res = await managers[replica_idx].generate(req)
          if isinstance(raw_res, Sequence):
            raise TypeError(
                "Expected single trajectory from single RolloutRequest."
            )
          resp = rollout_server._to_rollout_response(raw_res, req.request_id)  # pylint: disable=protected-access
          if resp.status == "COMPLETED" and resp.payload is not None:
            item = resp.payload
          else:
            err_msg = (
                resp.error.message if resp.error is not None else resp.status
            )
            item = driver_lib._make_tombstone_item(  # pylint: disable=protected-access
                prompt_id, group_index, req.target_policy_version, err_msg
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
          logging.exception(
              "Rollout failed for prompt=%s g=%d", prompt_id, group_index
          )
          item = driver_lib._make_tombstone_item(  # pylint: disable=protected-access
              prompt_id, group_index, req.target_policy_version, str(exc)
          )
        finally:
          inflight_per_replica[replica_idx] -= 1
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
                stage_routed_experts=False,
                metadata=dict(base_meta),
            )
            task = asyncio.create_task(_run_one_rollout(req, prompt_id, g))
            inflight_tasks.add(task)
            task.add_done_callback(inflight_tasks.discard)
          prompt_idx += 1
        if not yielded:
          break

    dispatch_task = asyncio.create_task(_dispatch_loop())

    async def _next_group() -> list[datatypes.TrajectoryItem]:
      assert dispatch_task is not None
      if dispatch_task.done() and not dispatch_task.cancelled():
        exc = dispatch_task.exception()
        if exc is not None:
          raise RuntimeError("Prompt dispatch loop failed.") from exc
      get_task = asyncio.create_task(raw_q.get_group())
      try:
        while not get_task.done():
          wait_set: set[asyncio.Task[Any]] = {get_task}
          if not dispatch_task.done():
            wait_set.add(dispatch_task)
          elif inflight_tasks:
            wait_set.update(inflight_tasks)
          else:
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

    results: list[driver_lib.StepResult] = []
    with cerebro_runtime.suspend_cyclic_gc():
      for step in range(cfg.algo.max_steps):
        current_step = step
        t_step = time.perf_counter()
        groups: list[list[datatypes.TrajectoryItem]] = []
        all_rewards: list[np.ndarray] = []
        valid_count = 0
        total_count = 0

        t_gen = time.perf_counter()
        while len(groups) < cfg.algo.batch_size:
          groups.append(await _next_group())
        gen_time_s = time.perf_counter() - t_gen

        t_train = time.perf_counter()
        microbatches = 0
        assembler.reset()
        for group in groups:
          rewards = driver_lib._extract_env_rewards(group)  # pylint: disable=protected-access
          all_rewards.append(rewards)
          valid_count += sum(1 for item in group if item.is_valid)
          total_count += len(group)
          payloads = payload_builder.create_trainer_payloads(
              group, rewards, algo_config=grpo_cfg
          )
          assembler.ingest(payloads)
          while (
              plan := assembler.plan_next_batch(drain_all=False)
          ) is not None:
            assembled = assembler.pack_planned_batch(plan, {})
            await _run_on_trainer(
                lambda b=assembled.payload: trainer.fwd_bwd(b)
            )
            microbatches += 1

        while (plan := assembler.plan_next_batch(drain_all=True)) is not None:
          assembled = assembler.pack_planned_batch(plan, {})
          await _run_on_trainer(lambda b=assembled.payload: trainer.fwd_bwd(b))
          microbatches += 1

        await _run_on_trainer(trainer.update)
        metrics_buf = await _run_on_trainer(trainer.get_metrics)
        train_time_s = time.perf_counter() - t_train

        raw_q.commit(step + 1, groups)
        window.record_committed_groups(groups)
        if on_prompt_finished is not None:
          for group in groups:
            pidx = prompt_index_by_id.pop(str(group[0].prompt_id), None)
            if pidx is not None:
              on_prompt_finished(pidx)

        trainer_policy_version += 1
        sync_time_s = await _sync_disaggregated_weights(
            trainer=trainer,
            samplers=samplers,
            managers=managers,
            policy_version=trainer_policy_version,
            rollout_dtype=cfg.rollout.dtype,
            partial_rollout=cfg.weight_sync.in_flight_weight_updates,
            run_on_trainer=_run_on_trainer,
        )
        rollout_policy_version = trainer_policy_version
        current_step = step + 1
        window.release()

        loss_val = driver_lib._extract_loss(metrics_buf)  # pylint: disable=protected-access
        mean_reward = float(np.mean(np.concatenate(all_rewards)))
        valid_ratio = valid_count / max(1, total_count)
        step_res = driver_lib.StepResult(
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
        total_resp_toks, mean_resp_toks, max_resp_toks = (
            cerebro_runtime.summarize_response_tokens(groups)
        )
        del groups
        gc.collect()
        step_wall_s = time.perf_counter() - t_step
        logging.info(
            "CEREBRO_DISAGG STEP %d/%d | v=%d | loss=%.4f | reward=%.4f |"
            " valid=%.2f | mbs=%d | gen=%.2fs train=%.2fs sync=%.2fs"
            " total=%.2fs | resp_tok_mean=%.0f max=%d tok/s=%.0f",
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
            step_wall_s,
            mean_resp_toks,
            max_resp_toks,
            total_resp_toks / max(step_wall_s, 1e-6),
        )
        if metrics_logger is not None:
          mode = metrics_logger_lib.Mode.TRAIN
          metrics_logger.log("rl", "loss", loss_val, mode, step + 1)
          metrics_logger.log("rl", "mean_reward", mean_reward, mode, step + 1)
          metrics_logger.log("rl", "valid_ratio", valid_ratio, mode, step + 1)
          metrics_logger.log("time", "gen_s", gen_time_s, mode, step + 1)
          metrics_logger.log("time", "train_s", train_time_s, mode, step + 1)
          metrics_logger.log("time", "sync_s", sync_time_s, mode, step + 1)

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
    for mgr in managers:
      mgr.cancel_all()
      if mgr.active_tasks:
        await asyncio.gather(*list(mgr.active_tasks), return_exceptions=True)
    await asyncio.gather(*(s.stop() for s in samplers), return_exceptions=True)
    if metrics_logger is not None:
      metrics_logger.close()
    trainer_executor.shutdown(wait=True)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if not config_lib.CONFIG_FLAG.value:
    raise app.UsageError("--config is required.")
  cfg = config_lib.load_config(
      config_lib.CONFIG_FLAG.value, config_lib.SET_FLAG.value
  )
  devices = cerebro_runtime.init_cerebro_jax()
  trainer_devices, rollout_device_groups = cerebro_runtime.partition_devices(
      devices,
      mode="disaggregated",
      trainer_slices=_TRAINER_SLICES.value,
      rollout_replicas=cfg.rollout.replicas,
  )
  tokenizer, pad_id, eos_id = driver_lib._load_tokenizer(cfg)  # pylint: disable=protected-access
  eos_ids = rollout_server._resolve_eos_ids(cfg, tokenizer)  # pylint: disable=protected-access
  dataset, prewarm_ctx = driver_lib._load_dataset(cfg)  # pylint: disable=protected-access

  trainer = cerebro_runtime.build_maxtext_trainer_on_devices(
      cfg, devices=trainer_devices, pad_id=pad_id
  )
  samplers = []
  managers = []
  for r, r_devices in enumerate(rollout_device_groups):
    r_mesh = cerebro_runtime.build_rollout_mesh(cfg, r_devices)
    sampler, mgr = cerebro_runtime.build_inprocess_rollout_manager(
        cfg,
        replica_index=r,
        mesh=r_mesh,
        tokenizer=tokenizer,
        eos_ids=eos_ids,
        partial_rollout=cfg.weight_sync.in_flight_weight_updates,
        free_kv_cache_during_weight_sync=False,
    )
    samplers.append(sampler)
    managers.append(mgr)

  with prewarm_ctx as scope:
    prompt_items = scope.items if scope is not None else dataset
    on_finished = scope.on_prompt_finished if scope is not None else None
    asyncio.run(
        run_cerebro_driver(
            cfg,
            trainer=trainer,
            samplers=samplers,
            managers=managers,
            dataset=prompt_items,
            pad_id=pad_id,
            eos_id=eos_id,
            on_prompt_finished=on_finished,
        )
    )


if __name__ == "__main__":
  app.run(main)
