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

"""Runnable TPU/CPU VLM SFT trainer matching Miles `run_geo3k_vlm_sft.sh`.

Trains Qwen3-VL, Qwen3.5, or Gemma 3 with frozen vision tower, assistant-only
cross-entropy loss on GEO3K (`Answer: \\boxed{...}`), AdamW (`lr=1e-5` ->
`min_lr=1e-6` cosine with 10% warmup, `wd=0.1`, `beta2=0.95`), gradient
accumulation, optional held-out eval loss, and Orbax checkpoint saving.

Usage:
  python -m tunix.dist_rl.examples.vlm_rl.sft_train \
    --config tunix/dist_rl/examples/vlm_rl/geo3k_sft.yaml
  python -m tunix.dist_rl.examples.vlm_rl.sft_train \
    --config tunix/dist_rl/examples/vlm_rl/geo3k_sft.yaml --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import logging
import math
import os
from pathlib import Path
import random
import time
from typing import Any

from flax import nnx
import jax
from jax.experimental import mesh_utils
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import optax
import orbax.checkpoint as ocp
import transformers
import yaml

from tunix.dist_rl.examples.vlm_rl import native
from tunix.dist_rl.examples.vlm_rl import sft
from tunix.dist_rl.examples.vlm_rl.tasks import data
from tunix.dist_rl.launch.nodes import trainer as trainer_node
from tunix.dist_rl.train import peft_trainer_v2
from tunix.generate import gemma3_vision_tokenizer
from tunix.models import automodel
from tunix.models.gemma3 import vision as gemma3_vision
from tunix.models.qwen3_vl import processor as qwen_vl_proc
from tunix.sft import checkpoint_manager


@dataclasses.dataclass
class VlmSftConfig:
  """Configuration mirroring Miles `run_geo3k_vlm_sft.sh`."""

  model_name: str = "Qwen3-VL-8B-Instruct"
  model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
  model_path: str = ""
  model_source: str = "huggingface"
  dtype: str = "bfloat16"
  load_dtype: str = "float32"
  remat_config: str = "decoder"
  use_flash_attention: bool = True
  flash_attention_block_size: int = 512
  logits_chunk_size: int = 512
  mesh_shape: tuple[int, int] = (1, 4)

  wandb_project: str = ""
  wandb_entity: str = ""
  wandb_run_name: str = ""

  train_path: str = "/root/datasets/geo3k_imgurl/train.parquet"
  eval_path: str = ""
  limit: int | None = None
  eval_limit: int | None = None
  max_seq_len: int = 2048
  max_images: int = 1
  max_visual_tokens: int = 1024
  min_pixels: int = 65536
  max_pixels: int = 1048576
  feature_cache_dir: str = ""

  global_batch_size: int = 128
  micro_batch_size: int = 1
  max_steps: int = 300
  eval_every_n_steps: int = 20
  save_interval_steps: int = 50
  max_to_keep: int = 5
  checkpoint_dir: str = "artifacts/vlm_rl/geo3k_sft/checkpoints"

  learning_rate: float = 1e-5
  min_learning_rate: float = 1e-6
  warmup_ratio: float = 0.1
  weight_decay: float = 0.1
  beta1: float = 0.9
  beta2: float = 0.95
  grad_clip_norm: float = 1.0
  seed: int = 42


def load_sft_config(
    config_path: str | None = None, overrides: list[str] | None = None
) -> VlmSftConfig:
  """Loads `VlmSftConfig` from YAML + optional `key=value` CLI overrides."""
  raw: dict[str, Any] = {}
  if config_path:
    with open(config_path, encoding="utf-8") as fh:
      loaded = yaml.safe_load(fh) or {}
      if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}.")
      raw.update(loaded)
  for item in overrides or []:
    if "=" not in item:
      raise ValueError(f"Expected key=value override, got {item!r}.")
    k, v = item.split("=", 1)
    raw[k.strip()] = yaml.safe_load(v)
  valid_fields = {f.name for f in dataclasses.fields(VlmSftConfig)}
  unknown = sorted(set(raw) - valid_fields)
  if unknown:
    raise ValueError(f"Unknown VlmSftConfig fields: {unknown}")
  if "mesh_shape" in raw and isinstance(raw["mesh_shape"], list):
    raw["mesh_shape"] = tuple(int(x) for x in raw["mesh_shape"])
  # YAML 1.1 parses scientific notation like `1e-5` without a decimal as str.
  for f in dataclasses.fields(VlmSftConfig):
    if f.name not in raw or raw[f.name] is None:
      continue
    if f.type in (float, "float"):
      raw[f.name] = float(raw[f.name])
    elif f.type in (int, "int"):
      raw[f.name] = int(raw[f.name])
    elif f.type in (bool, "bool") and isinstance(raw[f.name], str):
      raw[f.name] = raw[f.name].lower() in ("1", "true", "yes")
  return VlmSftConfig(**raw)


def create_sft_schedule(cfg: VlmSftConfig) -> optax.Schedule:
  """Builds Miles' exact SFT LR schedule (cosine decay + 10% warmup)."""
  warmup_steps = max(1, int(math.ceil(cfg.max_steps * cfg.warmup_ratio)))
  decay_steps = max(warmup_steps + 1, cfg.max_steps)
  return optax.warmup_cosine_decay_schedule(
      init_value=cfg.learning_rate / float(warmup_steps),
      peak_value=cfg.learning_rate,
      warmup_steps=warmup_steps,
      decay_steps=decay_steps,
      end_value=cfg.min_learning_rate,
  )


def create_sft_optimizer(cfg: VlmSftConfig) -> optax.GradientTransformation:
  """Builds Miles' exact SFT optimizer (AdamW + cosine decay + 10% warmup)."""
  schedule = create_sft_schedule(cfg)
  return optax.chain(
      optax.clip_by_global_norm(cfg.grad_clip_norm),
      optax.adamw(
          learning_rate=schedule,
          b1=cfg.beta1,
          b2=cfg.beta2,
          weight_decay=cfg.weight_decay,
      ),
  )


def _is_gemma3(name: str) -> bool:
  low = name.lower()
  return "gemma-3" in low or "gemma3" in low


def _resolve_model_dir(cfg: VlmSftConfig) -> str:
  if cfg.model_path and os.path.isdir(cfg.model_path):
    return cfg.model_path
  from huggingface_hub import snapshot_download  # pylint: disable=g-import-not-at-top

  return snapshot_download(repo_id=cfg.model_id)


def run_sft(cfg: VlmSftConfig) -> dict[str, Any]:
  """Runs the VLM SFT loop on TPU or CPU and returns summary metrics."""
  if cfg.global_batch_size % cfg.micro_batch_size != 0:
    raise ValueError(
        f"global_batch_size ({cfg.global_batch_size}) must be divisible by"
        f" micro_batch_size ({cfg.micro_batch_size})."
    )
  grad_accum_steps = cfg.global_batch_size // cfg.micro_batch_size

  devices = jax.devices()
  mesh_shape = cfg.mesh_shape
  if math.prod(mesh_shape) > len(devices):
    mesh_shape = (1, len(devices))
    logging.warning(
        "Requested mesh_shape %s exceeds %d devices; falling back to %s.",
        cfg.mesh_shape,
        len(devices),
        mesh_shape,
    )
  mesh = Mesh(
      mesh_utils.create_device_mesh(mesh_shape),
      axis_names=("fsdp", "tp"),
  )
  logging.info("VLM SFT mesh: %s", mesh)

  model_dir = _resolve_model_dir(cfg)
  source = automodel.ModelSource(cfg.model_source)
  use_fa = (
      cfg.use_flash_attention
      and jax.default_backend() != "cpu"
      and cfg.flash_attention_block_size > 0
      and cfg.max_seq_len % cfg.flash_attention_block_size == 0
  )
  with mesh:
    model, _ = automodel.AutoModel.from_pretrained(
        model_id=cfg.model_name,
        model_source=source,
        mesh=mesh,
        model_path=model_dir,
        dtype=cfg.dtype,
        load_dtype=cfg.load_dtype,
        remat_config=cfg.remat_config,
        use_flash_attention=use_fa,
        flash_attention_block_size=cfg.flash_attention_block_size,
        multimodal=True,
    )

  is_gemma3 = _is_gemma3(cfg.model_name)
  hf_tok = transformers.AutoTokenizer.from_pretrained(
      model_dir, trust_remote_code=True
  )
  if is_gemma3:
    tokenizer: Any = gemma3_vision_tokenizer.Gemma3VisionTokenizer(
        hf_tok,
        soft_token_id=gemma3_vision.SigLIPConfig().soft_token_placeholder,
    )
    pad_id = int(tokenizer.pad_id())
    eos_id = int(tokenizer.eos_id())
    qwen_proc = None
    vision_jit = None
    feature_cache = None
  else:
    tokenizer = hf_tok
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
      tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    qwen_proc = native._get_qwen_processor(  # pylint: disable=protected-access
        cfg.model_name,
        model_path=model_dir,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
    )
    vision_jit = functools.partial(
        nnx.jit(lambda enc, *a: enc.forward_frames(*a)),
        model.vision_encoder,
    )
    feature_cache = qwen_vl_proc.VisionFeatureCache(
        max_entries=4096,
        cache_dir=cfg.feature_cache_dir or None,
    )

  train_tasks = data.load_geo3k(cfg.train_path, limit=cfg.limit)
  eval_tasks = (
      data.load_geo3k(cfg.eval_path, limit=cfg.eval_limit)
      if cfg.eval_path and os.path.isfile(cfg.eval_path)
      else []
  )
  logging.info(
      "Loaded %d train tasks and %d eval tasks.",
      len(train_tasks),
      len(eval_tasks),
  )

  trainable_filter = nnx.All(nnx.Param, trainer_node._multimodal_language_param)  # pylint: disable=protected-access
  lr_schedule = create_sft_schedule(cfg)
  tx = create_sft_optimizer(cfg)
  with mesh:
    optimizer = nnx.Optimizer(model, tx, wrt=trainable_filter)
    grad_accumulator = peft_trainer_v2.GradientAccumulator(
        model,
        trainable_filter,
        allocate_grads=grad_accum_steps > 1,
        accumulator_dtype=jnp.float32,
    )

  ckpt_mgr = None
  if cfg.save_interval_steps > 0 and cfg.checkpoint_dir:
    if "://" in cfg.checkpoint_dir:
      ckpt_root = cfg.checkpoint_dir
    else:
      Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
      ckpt_root = os.path.abspath(cfg.checkpoint_dir)
    ckpt_mgr = checkpoint_manager.CheckpointManager(
        root_directory=ckpt_root,
        options=ocp.CheckpointManagerOptions(
            save_interval_steps=cfg.save_interval_steps,
            max_to_keep=cfg.max_to_keep,
        ),
    )

  wb_run = None
  if (
      jax.process_index() == 0
      and os.environ.get("WANDB_MODE", "").lower() != "disabled"
      and (os.environ.get("WANDB_API_KEY") or cfg.wandb_project)
  ):
    try:
      import wandb  # pylint: disable=g-import-not-at-top

      wb_run = wandb.init(
          project=cfg.wandb_project
          or os.environ.get("WANDB_PROJECT", "tunix-vlm-sft"),
          entity=cfg.wandb_entity or os.environ.get("WANDB_ENTITY") or None,
          name=cfg.wandb_run_name or os.environ.get("WANDB_RUN_NAME") or None,
          config=dataclasses.asdict(cfg),
      )
      logging.info("W&B run initialized: %s", getattr(wb_run, "url", wb_run))
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logging.warning("W&B initialization skipped: %s", exc)
      wb_run = None

  def _make_batch(batch_tasks: list[data.VisionTask]) -> sft.VlmSftBatch:
    if is_gemma3:
      return sft.build_geo3k_sft_batch(
          batch_tasks,
          tokenizer,
          max_seq_len=cfg.max_seq_len,
          max_images=cfg.max_images,
      )
    assert qwen_proc is not None
    return sft.build_qwen_geo3k_sft_batch(
        batch_tasks,
        tokenizer,
        model.vision_encoder,
        qwen_proc,
        max_seq_len=cfg.max_seq_len,
        max_visual_tokens=cfg.max_visual_tokens,
        feature_cache=feature_cache,
        vision_jit_fn=vision_jit,
        model_tag=cfg.model_name,
    )

  @nnx.jit
  def _fwd_bwd_accum(
      model_in: nnx.Module,
      grad_acc: peft_trainer_v2.GradientAccumulator,
      batch: sft.VlmSftBatch,
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    (loss, aux), grads = nnx.value_and_grad(
        sft.vlm_sft_loss_fn,
        argnums=nnx.DiffState(0, trainable_filter),
        has_aux=True,
    )(
        model_in,
        batch,
        pad_id=pad_id,
        eos_id=eos_id,
        chunk_size=cfg.logits_chunk_size,
    )
    grad_acc.add(grads)
    return loss, aux

  @nnx.jit
  def _apply_grads(
      model_in: nnx.Module,
      opt_in: nnx.Optimizer,
      grad_acc: peft_trainer_v2.GradientAccumulator,
  ) -> jax.Array:
    grads = grad_acc.get()
    gnorm = optax.global_norm(
        jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), grads)
    )
    opt_in.update(model_in, grads)
    grad_acc.reset()
    return gnorm

  @nnx.jit
  def _eval_loss(model_in: nnx.Module, batch: sft.VlmSftBatch) -> jax.Array:
    loss, _ = sft.vlm_sft_loss_fn(
        model_in,
        batch,
        pad_id=pad_id,
        eos_id=eos_id,
        chunk_size=cfg.logits_chunk_size,
    )
    return loss

  rng = random.Random(cfg.seed)
  order = list(range(len(train_tasks)))
  rng.shuffle(order)
  cursor = 0
  losses: list[float] = []
  eval_losses: list[float] = []

  try:
    with mesh:
      for step in range(1, cfg.max_steps + 1):
        t0 = time.perf_counter()
        step_loss_sum = 0.0
        step_tokens = 0.0
        for _ in range(grad_accum_steps):
          batch_tasks: list[data.VisionTask] = []
          for _ in range(cfg.micro_batch_size):
            if cursor >= len(order):
              rng.shuffle(order)
              cursor = 0
            batch_tasks.append(train_tasks[order[cursor]])
            cursor += 1
          batch = _make_batch(batch_tasks)
          loss, aux = _fwd_bwd_accum(model, grad_accumulator, batch)
          step_loss_sum += float(jax.device_get(loss))
          step_tokens += float(jax.device_get(aux["num_loss_tokens"]))

        lr_val = float(lr_schedule(step - 1))
        gnorm = float(
            jax.device_get(_apply_grads(model, optimizer, grad_accumulator))
        )
        mean_loss = step_loss_sum / grad_accum_steps
        losses.append(mean_loss)
        dt = time.perf_counter() - t0
        logging.info(
            "SFT step %d/%d - loss=%.4f grad_norm=%.4f lr=%.3e"
            " loss_tokens=%.0f dt=%.2fs",
            step,
            cfg.max_steps,
            mean_loss,
            gnorm,
            lr_val,
            step_tokens,
            dt,
        )
        metrics_to_log: dict[str, float] = {
            "train/loss": mean_loss,
            "train/grad_norm": gnorm,
            "train/lr": lr_val,
            "train/loss_tokens": step_tokens,
            "train/step_time_s": dt,
        }
        if ckpt_mgr is not None and step % cfg.save_interval_steps == 0:
          ckpt_mgr.save(step, model, optimizer, force=True)

        if (
            eval_tasks
            and cfg.eval_every_n_steps > 0
            and step % cfg.eval_every_n_steps == 0
        ):
          e_losses = []
          for i in range(0, len(eval_tasks), cfg.micro_batch_size):
            eb = eval_tasks[i : i + cfg.micro_batch_size]
            if len(eb) < cfg.micro_batch_size:
              break
            e_losses.append(
                float(jax.device_get(_eval_loss(model, _make_batch(eb))))
            )
          if e_losses:
            ev = float(np.mean(e_losses))
            eval_losses.append(ev)
            metrics_to_log["eval/loss"] = ev
            logging.info("SFT eval step %d - eval_loss=%.4f", step, ev)

        if wb_run is not None:
          wb_run.log(metrics_to_log, step=step)
  finally:
    if ckpt_mgr is not None:
      ckpt_mgr.close()
    if wb_run is not None:
      wb_run.finish()

  return {
      "steps": len(losses),
      "first_loss": losses[0] if losses else None,
      "final_loss": losses[-1] if losses else None,
      "eval_losses": eval_losses,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description="Native Tunix VLM SFT trainer (Miles run_geo3k_vlm_sft.sh)."
  )
  parser.add_argument(
      "--config", type=str, default=None, help="Path to YAML SFT config."
  )
  parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Validate and print resolved SFT config without running training.",
  )
  parser.add_argument(
      "overrides",
      nargs="*",
      help="Optional key=value overrides (e.g. max_steps=10 learning_rate=5e-6).",
  )
  args = parser.parse_args(argv)
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - [VlmSft] %(message)s",
      force=True,
  )
  cfg = load_sft_config(args.config, args.overrides)
  if args.dry_run:
    print(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
    return 0
  summary = run_sft(cfg)
  logging.info("VLM SFT complete: %s", summary)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
