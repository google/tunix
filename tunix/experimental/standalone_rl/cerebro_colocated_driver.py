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

"""Colocated shared-chip RL driver on Cerebro (single-controller).

Runs `MaxTextTrainingEngine` and in-process
`RolloutManager(InprocessVllmSampler)`
on the EXACT SAME Cerebro TPU slice(s), alternating cleanly between rollout and
training phases with explicit host offloading so each phase gets full HBM:

  1. Rollout phase (trainer offloaded to `pinned_host`): generate one full batch
     of prompt groups (`batch_size * num_generations` trajectories).
  2. Handoff Rollout -> Trainer: release rollout KV cache & weight buffers
     (`release_for_training(free_weights=True)`), then restore trainer state
     from `pinned_host` to TPU HBM.
  3. Train phase: score trajectories, build GRPO payloads, pack microbatches,
     and run `fwd_bwd` + `update`.
  4. Handoff Trainer -> Rollout: extract updated BF16 rollout weights, offload
     trainer state (FP32 weights + AdamW moments) back to `pinned_host`, and
     install the updated weights + reallocate KV cache on the shared TPU chips.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Sequence
import gc
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
import jax
import numpy as np
from tunix.experimental.standalone_rl import cerebro_runtime
from tunix.experimental.standalone_rl import config as config_lib
from tunix.experimental.standalone_rl import driver as driver_lib
from tunix.experimental.standalone_rl import rollout_server
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import payload_builder
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.train import abstract_trainer
from tunix.sft import metrics_logger as metrics_logger_lib

_NUM_SLICES = flags.DEFINE_integer(
    "num_slices",
    default=0,
    help=(
        "Optional limit on how many Cerebro TPU slices to use (0 uses all"
        " slices reported by the Cerebro cluster)."
    ),
)


async def _pause_and_drain_samplers(samplers: Sequence[Any]) -> None:
  """Pauses in-process sampler loops and drains any queued async step outputs.

  With `async_scheduling=True` and `return_routed_experts=True`,
  `delete_cache()` resets the prefix cache and bumps the routed-experts
  generation. Pausing with `mode="keep"` stops new scheduling after the active
  step finishes and draining `engine_core.batch_queue` ensures every pending
  `TPUAuxOutputWorker.begin_step()` has finished `process_step()` before the
  generation advances.
  """
  await asyncio.gather(*(s.pause(mode="keep") for s in samplers))
  for sampler in samplers:
    vllm_s = getattr(sampler, "vllm_sampler", None)
    driver = getattr(vllm_s, "_driver", None) if vllm_s is not None else None
    llm_engine = getattr(driver, "llm_engine", None) if driver else None
    engine_core = (
        getattr(llm_engine, "engine_core", None) if llm_engine else None
    )
    batch_queue = (
        getattr(engine_core, "batch_queue", None) if engine_core else None
    )
    if llm_engine is not None and batch_queue is not None:
      while batch_queue:
        llm_engine.step()


def _release_samplers_for_training(
    samplers: Sequence[Any],
    *,
    free_weights: bool = True,
    src_states: Sequence[Any] | None = None,
) -> float:
  """Releases rollout KV caches and optionally weight buffers before training."""
  t0 = time.perf_counter()
  for idx, sampler in enumerate(samplers):
    src_state = src_states[idx] if src_states is not None else None
    vllm_s = getattr(sampler, "vllm_sampler", None)
    if vllm_s is not None and hasattr(vllm_s, "release_for_training"):
      vllm_s.release_for_training(
          free_weights=free_weights, src_state=src_state
      )
    elif hasattr(sampler, "release_for_training"):
      sampler.release_for_training(
          free_weights=free_weights, src_state=src_state
      )
  return time.perf_counter() - t0


async def _collect_batch_groups(
    cfg: config_lib.StandaloneRLConfig,
    *,
    managers: Sequence[manager_lib.RolloutManager],
    prompt_iter: Any,
    policy_version: int,
    prompt_counter: list[int],
    on_prompt_finished: Callable[[int], None] | None,
) -> list[list[datatypes.TrajectoryItem]]:
  """Generates `cfg.algo.batch_size` prompt groups concurrently on `managers`."""
  inflight_per_replica = [0] * len(managers)
  sem = asyncio.Semaphore(cfg.rollout.max_concurrency * len(managers))

  def _pick_replica() -> int:
    return min(range(len(managers)), key=lambda i: inflight_per_replica[i])

  async def _run_one(
      req: datatypes.RolloutRequest,
      prompt_id: str,
      group_index: int,
  ) -> datatypes.TrajectoryItem:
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
          return resp.payload
        err_msg = resp.error.message if resp.error is not None else resp.status
        return driver_lib._make_tombstone_item(  # pylint: disable=protected-access
            prompt_id, group_index, req.target_policy_version, err_msg
        )
      except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.exception(
            "Colocated rollout failed for prompt=%s g=%d",
            prompt_id,
            group_index,
        )
        return driver_lib._make_tombstone_item(  # pylint: disable=protected-access
            prompt_id, group_index, req.target_policy_version, str(exc)
        )
      finally:
        inflight_per_replica[replica_idx] -= 1

  records: list[tuple[int, str, dict[str, Any]]] = []
  for _ in range(cfg.algo.batch_size):
    record = next(prompt_iter)
    pidx = prompt_counter[0]
    prompt_counter[0] += 1
    records.append((pidx, f"p{pidx}", record))

  group_tasks: list[
      tuple[int, list[asyncio.Task[datatypes.TrajectoryItem]]]
  ] = []
  for pidx, prompt_id, record in records:
    prompt_text = record.get("prompt", "")
    base_meta = dict(record.get("metadata", {}))
    base_meta["prompt_id"] = prompt_id
    tasks = []
    for g in range(cfg.algo.num_generations):
      req = datatypes.RolloutRequest(
          request_id=f"{prompt_id}_g{g}",
          prompt=prompt_text,
          prompt_id=prompt_id,
          group_index=g,
          target_policy_version=policy_version,
          max_response_length=cfg.rollout.max_response_length,
          stage_routed_experts=False,
          metadata=dict(base_meta),
      )
      tasks.append(asyncio.create_task(_run_one(req, prompt_id, g)))
    group_tasks.append((pidx, tasks))

  groups: list[list[datatypes.TrajectoryItem]] = []
  for pidx, tasks in group_tasks:
    group = list(await asyncio.gather(*tasks))
    groups.append(group)
    if on_prompt_finished is not None:
      on_prompt_finished(pidx)
  return groups


def _cycling_iter(dataset: Iterable[dict[str, Any]]):
  """Yields records from `dataset`, cycling if exhausted."""
  while True:
    yielded = False
    for record in dataset:
      yielded = True
      yield record
    if not yielded:
      raise RuntimeError("Dataset is empty.")


async def run_cerebro_colocated_driver(
    cfg: config_lib.StandaloneRLConfig,
    *,
    trainer: cerebro_runtime.ColocatedTrainer,
    samplers: Sequence[Any],
    managers: Sequence[manager_lib.RolloutManager],
    dataset: Iterable[dict[str, Any]],
    pad_id: int,
    eos_id: int,
    on_prompt_finished: Callable[[int], None] | None = None,
    offload_trainer: bool = True,
) -> list[driver_lib.StepResult]:
  """Executes the colocated shared-chip RL loop on Cerebro."""
  if not managers or len(managers) != len(samplers):
    raise ValueError(
        "run_cerebro_colocated_driver requires matching non-empty samplers and"
        " managers."
    )

  metrics_logger = None
  try:
    grpo_cfg = config_lib.build_grpo_config(cfg)
    assembler = config_lib.build_batch_assembler(cfg, pad_id=pad_id)
    driver_lib._configure_trainer_loss(trainer, cfg, pad_id=pad_id, eos_id=eos_id)  # pylint: disable=protected-access
    cerebro_runtime.configure_routed_experts(cfg, assembler, managers)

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

    weight_key_masks: list[Any] | None = None

    def _build_weight_key_masks(weights: Any) -> list[Any]:
      masks: list[Any] = []
      for sampler in samplers:
        vllm_s = getattr(sampler, "vllm_sampler", None)
        if (
            vllm_s is not None
            and getattr(vllm_s, "transformer_state", None) is not None
            and not getattr(vllm_s, "to_hf_key_mappings", None)
        ):
          masks.append(
              cerebro_runtime.build_weight_key_mask(
                  weights, vllm_s.transformer_state
              )
              or None
          )
        else:
          masks.append(None)
      return masks

    # Precompile trainer while rollout buffers are released so trainer has full
    # HBM during compilation. Derive the overwritten-weight key mask first so
    # `release_for_training(free_weights=True)` preserves unmatched auxiliary
    # buffers in `transformer_state`.
    if cfg.trainer.precompile_trainer:
      probe_weights = cerebro_runtime.extract_rollout_weights(
          trainer, rollout_dtype=cfg.rollout.dtype, detach=False
      )
      try:
        weight_key_masks = _build_weight_key_masks(probe_weights)
      finally:
        src_state = (
            trainer._get_trainable_params_state()  # pylint: disable=protected-access
            if hasattr(trainer, "_get_trainable_params_state")
            else getattr(trainer, "model", None)
        )
        cerebro_runtime.release_weights_tree(probe_weights, protected=src_state)
        del probe_weights
      _release_samplers_for_training(
          samplers, free_weights=True, src_states=weight_key_masks
      )
      dummy = assembler.build_dummy_payload(
          with_old_per_token_logps=cfg.algo.use_rollout_logps,
          with_ref_per_token_logps=False,
          with_routed_experts=cfg.rollout.return_routed_experts,
          routed_experts_encode_mode=cfg.rollout.routed_experts_encode_mode,
      )
      dummy = abstract_trainer.resolve_dummy_routed_experts(trainer, dummy)
      t_compile = time.perf_counter()
      trainer.compile(dummy)
      logging.info(
          "Colocated trainer compiled in %.2fs.",
          time.perf_counter() - t_compile,
      )
      if offload_trainer:
        # Move long-lived trainer compilation artifacts into the permanent GC
        # generation so subsequent rollout steps do not scan them on every
        # gen-2 collection (DPScheduler only freezes objects created before it
        # initializes).
        gc.collect()
        gc.freeze()

    def _handoff_trainer_to_rollout(policy_version: int) -> float:
      nonlocal weight_key_masks
      t_handoff = time.perf_counter()
      t_extract = time.perf_counter()
      weights = cerebro_runtime.extract_rollout_weights(
          trainer, rollout_dtype=cfg.rollout.dtype, detach=offload_trainer
      )
      if weight_key_masks is None:
        weight_key_masks = _build_weight_key_masks(weights)
      offload_s = 0.0
      if offload_trainer:
        # Wait for async dtype-cast/copy reads of trainer.state to finish
        # before offloading and deleting trainer.state buffers.
        jax.block_until_ready(cerebro_runtime._iter_jax_arrays(weights))  # pylint: disable=protected-access
        extract_s = time.perf_counter() - t_extract
        offload_s = cerebro_runtime.move_trainer_state_memory_kind(
            trainer, "pinned_host"
        )
      else:
        extract_s = time.perf_counter() - t_extract
      t_sync_w = time.perf_counter()
      try:
        cerebro_runtime.sync_weights_to_samplers(
            weights,
            samplers,
            preserve_active_kv_cache=False,
        )
      finally:
        # Drop Python references without calling `.delete()`: on shared
        # colocated devices, IFRT `CopyArrays`/`ReshardArrays` may reuse a
        # source buffer zero-copy in the sampler's `transformer_state`, so
        # refcount-based release frees copied buffers without invalidating
        # aliased sampler weights.
        del weights
      transfer_s = time.perf_counter() - t_sync_w
      for mgr in managers:
        mgr._policy_version = policy_version  # pylint: disable=protected-access
      total_s = time.perf_counter() - t_handoff
      logging.info(
          "Colocated handoff trainer->rollout v=%d completed in %.3fs"
          " (extract=%.3fs offload=%.3fs transfer=%.3fs replicas=%d).",
          policy_version,
          total_s,
          extract_s,
          offload_s,
          transfer_s,
          len(samplers),
      )
      return total_s

    # Initial handoff: sync policy v=0 to rollout and offload trainer to host.
    policy_version = 0
    init_sync_s = _handoff_trainer_to_rollout(policy_version)
    logging.info(
        "Colocated initial handoff (v=0) completed in %.3fs.", init_sync_s
    )

    prompt_iter = _cycling_iter(dataset)
    prompt_counter = [0]
    results: list[driver_lib.StepResult] = []

    for step in range(cfg.algo.max_steps):
      t_step = time.perf_counter()

      # 1. Rollout phase (trainer is offloaded to pinned_host).
      t_gen = time.perf_counter()
      with cerebro_runtime.suspend_cyclic_gc():
        groups = await _collect_batch_groups(
            cfg,
            managers=managers,
            prompt_iter=prompt_iter,
            policy_version=policy_version,
            prompt_counter=prompt_counter,
            on_prompt_finished=on_prompt_finished,
        )
      gen_time_s = time.perf_counter() - t_gen

      # 2. Handoff Rollout -> Trainer.
      t_sync = time.perf_counter()
      await _pause_and_drain_samplers(samplers)
      try:
        release_s = _release_samplers_for_training(
            samplers, free_weights=True, src_states=weight_key_masks
        )
        restore_s = (
            cerebro_runtime.move_trainer_state_memory_kind(trainer, "device")
            if offload_trainer
            else 0.0
        )
        handoff_to_train_s = time.perf_counter() - t_sync
        logging.info(
            "Colocated handoff rollout->trainer completed in %.3fs"
            " (release=%.3fs restore=%.3fs).",
            handoff_to_train_s,
            release_s,
            restore_s,
        )

        # 3. Train phase (rollout buffers are freed; trainer owns full HBM).
        t_train = time.perf_counter()
        all_rewards: list[np.ndarray] = []
        valid_count = 0
        total_count = 0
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
            trainer.fwd_bwd(assembled.payload)
            microbatches += 1

        while (plan := assembler.plan_next_batch(drain_all=True)) is not None:
          assembled = assembler.pack_planned_batch(plan, {})
          trainer.fwd_bwd(assembled.payload)
          microbatches += 1

        trainer.update()
        metrics_buf = trainer.get_metrics()
        train_time_s = time.perf_counter() - t_train

        # 4. Handoff Trainer -> Rollout (sync updated weights + offload trainer).
        policy_version += 1
        handoff_to_rollout_s = _handoff_trainer_to_rollout(policy_version)
      finally:
        await asyncio.gather(
            *(s.resume() for s in samplers), return_exceptions=True
        )
      sync_time_s = handoff_to_train_s + handoff_to_rollout_s

      loss_val = driver_lib._extract_loss(metrics_buf)  # pylint: disable=protected-access
      mean_reward = float(np.mean(np.concatenate(all_rewards)))
      valid_ratio = valid_count / max(1, total_count)
      step_res = driver_lib.StepResult(
          step=step + 1,
          policy_version=policy_version,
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
      tok_per_s = total_resp_toks / max(gen_time_s, 1e-6)
      logging.info(
          "CEREBRO_COLOCATED STEP %d/%d | v=%d | loss=%.4f | reward=%.4f |"
          " valid=%.2f | mbs=%d | gen=%.2fs train=%.2fs sync=%.2fs total=%.2fs"
          " | resp_tok_mean=%.0f max=%d tok/s=%.0f",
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
          mean_resp_toks,
          max_resp_toks,
          tok_per_s,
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
    for mgr in managers:
      mgr.cancel_all()
      if mgr.active_tasks:
        await asyncio.gather(*list(mgr.active_tasks), return_exceptions=True)
    await asyncio.gather(*(s.stop() for s in samplers), return_exceptions=True)
    if metrics_logger is not None:
      metrics_logger.close()


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
  if not config_lib.CONFIG_FLAG.value:
    raise app.UsageError("--config is required.")
  cfg = config_lib.load_config(
      config_lib.CONFIG_FLAG.value, config_lib.SET_FLAG.value
  )
  devices = cerebro_runtime.init_cerebro_jax()
  if _NUM_SLICES.value > 0:
    grouped = cerebro_runtime._group_devices_by_slice(devices)  # pylint: disable=protected-access
    if _NUM_SLICES.value > len(grouped):
      raise ValueError(
          f"--num_slices={_NUM_SLICES.value} exceeds available Cerebro slices"
          f" ({len(grouped)})."
      )
    devices = [d for s in grouped[: _NUM_SLICES.value] for d in s]
  trainer_devices, rollout_device_groups = cerebro_runtime.partition_devices(
      devices,
      mode="colocated",
      rollout_replicas=cfg.rollout.replicas,
  )
  tokenizer, pad_id, eos_id = driver_lib._load_tokenizer(cfg)  # pylint: disable=protected-access
  eos_ids = rollout_server._resolve_eos_ids(cfg, tokenizer)  # pylint: disable=protected-access
  dataset, prewarm_ctx = driver_lib._load_dataset(cfg)  # pylint: disable=protected-access

  # Build rollout samplers first on empty chips, capture the actual compiled
  # device order (tpu-inference rebuilds the mesh for DP > 1), release rollout
  # HBM, and then build the trainer aligned to that device order when sharing
  # a single mesh so colocated weight handoffs stay on the zero-copy SPMD
  # `jax.jit` path over ICI without crossing the gRPC data plane.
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
        partial_rollout=False,
        free_kv_cache_during_weight_sync=True,
    )
    samplers.append(sampler)
    managers.append(mgr)

  preferred_trainer_order = None
  if len(samplers) == 1:
    candidate_order = cerebro_runtime.get_sampler_device_order(samplers[0])
    if candidate_order is not None and {int(d.id) for d in candidate_order} == {
        int(d.id) for d in trainer_devices
    }:
      preferred_trainer_order = candidate_order

  # Release only the KV cache before building the trainer; model weights (and
  # their unmatched auxiliary buffers) stay intact until
  # `run_cerebro_colocated_driver` derives the matched-weight key mask from
  # `trainer` and frees only the overwritten weight buffers.
  _release_samplers_for_training(samplers, free_weights=False)
  trainer = cerebro_runtime.build_maxtext_trainer_on_devices(
      cfg,
      devices=trainer_devices,
      pad_id=pad_id,
      preferred_device_order=preferred_trainer_order,
  )

  with prewarm_ctx as scope:
    prompt_items = scope.items if scope is not None else dataset
    on_finished = scope.on_prompt_finished if scope is not None else None
    asyncio.run(
        run_cerebro_colocated_driver(
            cfg,
            trainer=trainer,
            samplers=samplers,
            managers=managers,
            dataset=prompt_items,
            pad_id=pad_id,
            eos_id=eos_id,
            on_prompt_finished=on_finished,
            offload_trainer=True,
        )
    )


if __name__ == "__main__":
  app.run(main)
