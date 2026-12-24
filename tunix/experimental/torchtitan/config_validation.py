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

"""TorchTitan configuration validation rules."""

from __future__ import annotations

from collections.abc import Mapping
import math

from tunix.common import datatypes as common_datatypes
from tunix.deployment.launch import resolve_config
from tunix.rl.common import execution_target


def validate_torchtitan_config(hp: resolve_config.DistHyperParameters) -> None:
  """Validates all TorchTitan invariants for distributed training.

  Args:
    hp: Validated DistHyperParameters tree.

  Raises:
    ValueError: If any invariant is violated.
  """
  if hp.cluster_targets.trainer != execution_target.TORCH_TPU:
    raise ValueError(
        "TorchTitan trainer requires execution_targets.trainer='torch:tpu',"
        f" got '{hp.cluster_targets.trainer}'."
    )
  actor_cfg = hp.config_mapping("actor_model_config")
  if actor_cfg["model_source"] == "maxtext":
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') requires"
        " Hugging Face safetensors weights"
        " (actor_model_config.model_source != 'maxtext'), got 'maxtext'."
    )

  actor_axes = hp.mesh_axes("actor_model_config")
  if (
      actor_axes["tp"] != 1
      or actor_axes["dp"] != 1
      or actor_axes["expert"] != 1
  ):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') requires"
        f" 1D FSDP (tp=1, dp=1, expert=1), got mesh axes: {actor_axes}."
    )

  rl_train = hp.config_mapping("rl_training_config")
  if rl_train["max_seq_tokens_per_device"] is not None:
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " support sequence packing"
        " (rl_training_config.max_seq_tokens_per_device must be null)."
    )
  if bool(rl_train["skip_step_on_nan"]):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " yet support rl_training_config.skip_step_on_nan=True."
    )

  micro_batch = int(rl_train["train_micro_batch_size"])
  if micro_batch % actor_axes["fsdp"] != 0:
    raise ValueError(
        f"rl_training_config.train_micro_batch_size ({micro_batch}) must"
        " be divisible by actor_model_config.mesh fsdp"
        f" ({actor_axes['fsdp']}) for TorchTitan trainer"
        " (execution_targets.trainer='torch:tpu')."
    )

  grpo_cfg = hp.config_mapping("agentic_grpo_config")
  if bool(grpo_cfg["score_centering"]):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " yet support agentic_grpo_config.score_centering=True."
    )
  if grpo_cfg["sampler_is"] not in (None, "token"):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') only"
        " supports agentic_grpo_config.sampler_is in (None, 'token'), got"
        f" {grpo_cfg['sampler_is']!r}."
    )
  if grpo_cfg["sampler_is_threshold"] is not None:
    thresh = float(grpo_cfg["sampler_is_threshold"])
    if not math.isfinite(thresh) or thresh <= 0:
      raise ValueError(
          "TorchTitan trainer (execution_targets.trainer='torch:tpu') requires"
          " agentic_grpo_config.sampler_is_threshold > 0 and finite when set,"
          f" got {grpo_cfg['sampler_is_threshold']!r}."
      )
  if (
      grpo_cfg["sampler_rs"] is not None
      or grpo_cfg["sampler_rs_min"] is not None
      or grpo_cfg["sampler_rs_max"] is not None
  ):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " yet support agentic_grpo_config.sampler_rs (got"
        f" sampler_rs={grpo_cfg['sampler_rs']!r},"
        f" sampler_rs_min={grpo_cfg['sampler_rs_min']!r},"
        f" sampler_rs_max={grpo_cfg['sampler_rs_max']!r})."
    )
  if grpo_cfg["seq_logprob_error_threshold"] is not None:
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " yet support agentic_grpo_config.seq_logprob_error_threshold (got"
        f" {grpo_cfg['seq_logprob_error_threshold']!r})."
    )
  loss_algo = str(grpo_cfg["loss_algo"])
  if loss_algo not in ("grpo", "gspo-token"):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') only"
        " supports agentic_grpo_config.loss_algo in ('grpo', 'gspo-token'),"
        f" got {loss_algo!r}."
    )
  loss_agg_mode = str(grpo_cfg["loss_agg_mode"])
  if loss_agg_mode not in ("token-mean", "sequence-mean-token-mean"):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') only"
        " supports agentic_grpo_config.loss_agg_mode in ('token-mean',"
        f" 'sequence-mean-token-mean'), got {loss_agg_mode!r}."
    )
  kl_loss_mode = str(grpo_cfg["kl_loss_mode"])
  if kl_loss_mode not in ("kl", "mse_kl", "low_var_kl"):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') only"
        " supports agentic_grpo_config.kl_loss_mode in ('kl', 'mse_kl',"
        f" 'low_var_kl'), got {kl_loss_mode!r}."
    )

  if bool(hp.config_mapping("vllm_config")["return_routed_experts"]):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " support vllm_config.return_routed_experts=True (router replay)."
    )

  actor_master_dtype = str(actor_cfg["load_dtype"])
  if actor_master_dtype not in ("bfloat16", "float32"):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') requires"
        " actor_model_config.load_dtype to be 'bfloat16' or 'float32', got"
        f" {actor_master_dtype!r}."
    )

  actor_export_dtype = str(actor_cfg["dtype"])
  if actor_export_dtype not in ("bfloat16", "float32"):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') requires"
        " actor_model_config.dtype to be 'bfloat16' or 'float32', got"
        f" {actor_export_dtype!r}."
    )

  if "remat_config" in actor_cfg:
    raw_remat = actor_cfg["remat_config"]
    remat_norm = raw_remat.lower() if isinstance(raw_remat, str) else raw_remat
    if remat_norm not in (None, "", "none", "decoder"):
      raise ValueError(
          "TorchTitan trainer (execution_targets.trainer='torch:tpu') does"
          f" not support remat_config={raw_remat!r} (must be 'none',"
          " 'decoder', '', or null)."
      )
  use_flash_attention = actor_cfg["use_flash_attention"]
  if not isinstance(use_flash_attention, bool):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') requires"
        " actor_model_config.use_flash_attention to be a bool, got"
        f" {use_flash_attention!r}."
    )
  flash_block_size = actor_cfg["flash_attention_block_size"]
  if flash_block_size is not None and (
      isinstance(flash_block_size, bool)
      or not isinstance(flash_block_size, int)
      or flash_block_size <= 0
      or flash_block_size % 128 != 0
  ):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu')"
        " requires actor_model_config.flash_attention_block_size to be a"
        " positive multiple of 128 for Tokamax SplashAttention, got"
        f" {flash_block_size!r}."
    )
  if actor_cfg["lora_config"]:
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " yet support"
        f" actor_model_config.lora_config={actor_cfg['lora_config']!r} (must"
        " be empty)."
    )
  if bool(actor_cfg["freeze_router"]):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " support actor_model_config.freeze_router=True."
    )
  actor_kwargs = actor_cfg["kwargs"]
  if actor_kwargs is not None:
    if not isinstance(actor_kwargs, Mapping):
      raise ValueError(
          "TorchTitan trainer (execution_targets.trainer='torch:tpu')"
          " requires actor_model_config.kwargs to be a mapping or null, got"
          f" {actor_kwargs!r}."
      )
    non_null_kwargs = {k: v for k, v in actor_kwargs.items() if v is not None}
    if non_null_kwargs:
      raise ValueError(
          "TorchTitan trainer (execution_targets.trainer='torch:tpu') does"
          " not support actor_model_config.kwargs overrides (including"
          " mesh_context context parallelism), got"
          f" {sorted(non_null_kwargs)!r} (must be empty)."
      )

  ws_cfg = hp.config_mapping("weight_sync_config")
  ws_mode = ws_cfg["mode"]
  allowed_ws_modes = (
      common_datatypes.WeightSyncMode.BASIC.value,
      common_datatypes.WeightSyncMode.NONE.value,
      common_datatypes.WeightSyncMode.NOOP.value,
  )
  if ws_mode not in allowed_ws_modes:
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') requires"
        f" weight_sync_config.mode to be one of {allowed_ws_modes},"
        f" got {ws_mode!r}."
    )
  if bool(ws_cfg["use_hf_mapping"]):
    raise ValueError(
        "TorchTitan trainer (execution_targets.trainer='torch:tpu') does not"
        " support weight_sync_config.use_hf_mapping=True."
    )

  if ws_mode == common_datatypes.WeightSyncMode.BASIC.value:
    vllm_dtype = str(hp.config_mapping("vllm_config")["dtype"])
    if actor_export_dtype != vllm_dtype:
      raise ValueError(
          "TorchTitan export dtype"
          f" (actor_model_config.dtype={actor_export_dtype!r}) must match"
          f" explicit vllm_config.dtype ({vllm_dtype!r}; 'auto' is not"
          " supported) when weight_sync_config.mode='basic'."
      )

  opt = rl_train["actor_optimizer_config"]
  if str(opt["opt_type"]).lower() != "adamw":
    raise ValueError(
        "TorchTitan trainer only supports AdamW optimizer, got:"
        f" {opt['opt_type']}"
    )

  schedule_type = str(opt["schedule_type"]) if opt["schedule_type"] else ""
  if schedule_type not in (
      "",
      "constant_schedule",
      "warmup_cosine_decay_schedule",
  ):
    raise ValueError(
        f"Unsupported schedule_type for TorchTitan: {schedule_type}"
    )

  if schedule_type == "constant_schedule" and opt["value"] is None:
    raise ValueError(
        "constant_schedule requires non-null"
        " rl_training_config.actor_optimizer_config.value."
    )
  if schedule_type != "constant_schedule" and opt["value"] is not None:
    raise ValueError(
        "rl_training_config.actor_optimizer_config.value is only supported"
        f" with constant_schedule, got schedule_type={schedule_type!r}."
    )

  if schedule_type == "warmup_cosine_decay_schedule":
    if opt["init_value"] is None or opt["end_value"] is None:
      raise ValueError(
          "warmup_cosine_decay_schedule requires non-null init_value and"
          " end_value"
      )
    if opt["decay_steps"] is None or int(opt["decay_steps"]) <= 0:
      raise ValueError(
          "warmup_cosine_decay_schedule requires decay_steps > 0, got:"
          f" {opt['decay_steps']}"
      )
    if opt["warmup_steps"] is None or int(opt["warmup_steps"]) < 0:
      raise ValueError(
          "warmup_cosine_decay_schedule requires warmup_steps >= 0, got:"
          f" {opt['warmup_steps']}"
      )

  opt_chain = opt["opt_chain_type"]
  if opt_chain not in (None, "", "clip_by_global_norm"):
    raise ValueError(f"Unsupported opt_chain_type for TorchTitan: {opt_chain}")

  if opt_chain == "clip_by_global_norm":
    chain_kwargs = opt["chain_kwargs"]
    if (
        not chain_kwargs
        or "max_norm" not in chain_kwargs
        or float(chain_kwargs["max_norm"]) <= 0
    ):
      raise ValueError("clip_by_global_norm requires chain_kwargs.max_norm > 0")
