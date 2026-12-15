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

"""Rollout worker node for distributed RL.

Launched as
`python -m tunix.deployment.runtime.main --discovery_addrs=...
--process_main=tunix.deployment.nodes.rollout.main <config overrides>`.
The overrides are resolved once by `resolve_config.initialize`, and the sampler,
rollout config and worker are built directly from that validated config.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import contextlib
import dataclasses
import functools
import importlib
import logging
import os
import signal
import sys
import types
from typing import Any, cast
import uuid

from tunix.common import configs as common_configs
from tunix.common import datatypes as common_datatypes
from tunix.deployment.launch import resolve_config
from tunix.deployment.nodes import node_utils
from tunix.deployment.runtime import context as context_lib
from tunix.generate import vllm_model_config
from tunix.models import automodel
from tunix.models import naming
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_parser_lib
from tunix.rl.common import execution_target
from tunix.rl.common import gcs_cache
from tunix.rl.common import timeouts
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import vllm_from_hf_manifest
from tunix.rl.weight_sync import fs_synchronizer
from tunix.rl.weight_sync import raiden_weight_sync_delegate
from tunix.rl.weight_sync import weight_sync as weight_sync_lib
from tunix.utils import maxtext_utils

LOCAL_WORKER_ID = "rollout-0"

# This must be set before the first vLLM import. Keep vLLM imports lazy so the
# rollout process can start with non-vLLM samplers in environments where vLLM is
# not installed.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

_ROLLOUT_KEY = "rollout_model_config"

CHAT_PARSERS: dict[str, type[chat_parser_lib.BaseChatTemplateParser]] = (
    chat_parser_lib.MODEL_FAMILY_CHAT_PARSERS
)

ChatParser = (
    chat_parser_lib.BaseChatTemplateParser | chat_parser_lib.RawTextParser
)
Tokenizer = node_utils.HfTokenizer

# Keep in sync with every vLLM kwarg set from other config fields or rollout
# invariants in `_rollout_config`, `VllmSampler` and `InprocessVllmSampler`
# (`hbm_utilization` is an alias guard for `gpu_memory_utilization`;
# `server_mode` is always on, and the in-process sampler would otherwise drop
# it).
_FORBIDDEN_ROLLOUT_KWARGS = frozenset({
    "model",
    "tokenizer",
    "tensor_parallel_size",
    "data_parallel_size",
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "async_scheduling",
    "enable_prefix_caching",
    "gpu_memory_utilization",
    "hbm_utilization",
    "enable_return_routed_experts",
    "hf_overrides",
    "dtype",
    "enable_lora",
    "max_lora_rank",
    "max_loras",
    "max_logprobs",
    "logprobs_mode",
    "trust_remote_code",
    "server_mode",
    "seed",
})

# Keep in sync with config-owned keys and rollout invariants in
# `maxtext_utils.build_vllm_maxtext_additional_config`.
_FORBIDDEN_MAXTEXT_CONFIG_KEYS = frozenset({
    "model_name",
    "model_call_mode",
    "scan_layers",
    "attention",
    "prefuse_moe_weights",
    "return_routed_experts",
    "float32_gate_logits",
    "float32_logits",
})


def _import_vllm_sampler() -> types.ModuleType:
  logging.info(
      "Importing tunix.generate.vllm_sampler before rollout adapters..."
  )
  vllm_sampler = importlib.import_module("tunix.generate.vllm_sampler")
  logging.info("Finished importing tunix.generate.vllm_sampler.")
  return vllm_sampler


def _rollout_model_family_name(hp: resolve_config.DistHyperParameters) -> str:
  """Returns the name used to detect the rollout model family.

  `rollout_model_config.model_id` (e.g. "Qwen/Qwen3-8B"), or `model_name` when
  the id is empty (e.g. MaxText checkpoints addressed by name only).

  Args:
    hp: Validated distributed RL configuration.
  """
  return resolve_config.rollout_model_family_name(hp)


def _maxtext_model_name(hp: resolve_config.DistHyperParameters) -> str:
  """Returns the MaxText model name, or "" when the rollout is not MaxText.

  Args:
    hp: Validated distributed RL configuration.

  Returns:
    `rollout_model_config.kwargs.maxtext_model_name` when `model_source` is
    "maxtext" (`DistHyperParameters` requires it there), else "".
  """
  rollout_model = hp.config_mapping(_ROLLOUT_KEY)
  if rollout_model["model_source"] != "maxtext":
    return ""
  return str(rollout_model["kwargs"]["maxtext_model_name"])


def _episode_timeout_secs(hp: resolve_config.DistHyperParameters) -> float:
  """Returns `agentic_grpo_config.episode_timeout`, validated positive finite."""
  return timeouts.validate_positive_finite(
      float(hp.config_mapping("agentic_grpo_config")["episode_timeout"]),
      "episode_timeout_secs",
  )


def _tensor_parallel_size(hp: resolve_config.DistHyperParameters) -> int:
  """Returns the rollout TP degree, `rollout_model_config.mesh` tp."""
  return hp.mesh_axes(_ROLLOUT_KEY)["tp"]


def _data_parallel_size(hp: resolve_config.DistHyperParameters) -> int:
  """Returns the rollout DP degree, `rollout_model_config.mesh` fsdp."""
  return hp.mesh_axes(_ROLLOUT_KEY)["fsdp"]


def _lora_rank(hp: resolve_config.DistHyperParameters) -> int | None:
  """Returns `rollout_model_config.lora_config.rank`, or None without LoRA.

  Args:
    hp: Validated distributed RL configuration.

  Raises:
    ValueError: If `lora_config` is set without `rank`.
  """
  lora_cfg = hp.config_mapping(_ROLLOUT_KEY)["lora_config"]
  if not lora_cfg:
    return None
  if "rank" not in lora_cfg:
    raise ValueError("rollout_model_config.lora_config is missing 'rank'.")
  return int(lora_cfg["rank"])


def _vllm_engine_kwargs(
    hp: resolve_config.DistHyperParameters,
) -> dict[str, Any]:
  """Returns validated `vllm_config.engine_kwargs` for the vLLM engine args.

  `rollout_engine: vllm` passes them to `AsyncEngineArgs` (`VllmSampler`),
  `rollout_engine: inprocess_vllm` to `EngineArgs` (`InprocessVllmSampler`).

  Args:
    hp: Validated distributed RL configuration.

  Returns:
    A copy of the validated overrides (empty when unset).

  Raises:
    ValueError: If the overrides are set with `rollout_engine: vanilla`, are not
      a mapping, contain keys owned by other config fields or rollout
      invariants, set `load_format` for an `inprocess_vllm` rollout that starts
      from random weights, or carry a malformed `additional_config` /
      `additional_config.maxtext_config` (the latter also needs a MaxText
      rollout model).
  """
  engine_kwargs = hp.config_mapping("vllm_config")["engine_kwargs"]
  if not isinstance(engine_kwargs, Mapping):
    raise ValueError(
        "vllm_config.engine_kwargs must be a mapping, got"
        f" {type(engine_kwargs).__name__}."
    )
  if not engine_kwargs:
    return {}
  rollout_engine = hp.config["rollout_engine"]
  if rollout_engine not in ("vllm", "inprocess_vllm"):
    raise ValueError(
        "vllm_config.engine_kwargs needs a vLLM rollout_engine (vllm or"
        f" inprocess_vllm); got rollout_engine: {rollout_engine!r}."
    )
  forbidden = sorted(set(engine_kwargs) & _FORBIDDEN_ROLLOUT_KWARGS)
  if forbidden:
    raise ValueError(
        "vllm_config.engine_kwargs contains keys managed by other config"
        f" fields or rollout invariants: {forbidden}"
    )
  if (
      "load_format" in engine_kwargs
      and rollout_engine == "inprocess_vllm"
      and resolve_config.rollout_init_with_random_weights(hp)
  ):
    # `tunix.generate.vllm_sampler` sets `load_format="dummy"` over it.
    raise ValueError(
        "vllm_config.engine_kwargs.load_format has no effect with"
        " rollout_engine: inprocess_vllm while vllm_config."
        "init_with_random_weights is true (the default with"
        " weight_sync_config.mode: raiden or fs): the rollout starts from"
        " random weights. Set vllm_config.init_with_random_weights: false to"
        " load the checkpoint instead."
    )
  if "additional_config" in engine_kwargs:
    additional = engine_kwargs["additional_config"]
    if not isinstance(additional, Mapping):
      raise ValueError(
          "vllm_config.engine_kwargs.additional_config must be a mapping."
      )
    if "maxtext_config" in additional:
      maxtext_cfg = additional["maxtext_config"]
      if not isinstance(maxtext_cfg, Mapping):
        raise ValueError(
            "vllm_config.engine_kwargs.additional_config.maxtext_config must"
            " be a mapping."
        )
      if not _maxtext_model_name(hp):
        raise ValueError(
            "vllm_config.engine_kwargs.additional_config.maxtext_config"
            " requires a MaxText rollout model"
            " (rollout_model_config.model_source: maxtext)."
        )
      forbidden_mt = sorted(set(maxtext_cfg) & _FORBIDDEN_MAXTEXT_CONFIG_KEYS)
      if forbidden_mt:
        raise ValueError(
            "vllm_config.engine_kwargs.additional_config.maxtext_config"
            " contains keys managed by other config fields or rollout"
            f" invariants: {forbidden_mt}"
        )
  return dict(engine_kwargs)


def _is_torch_tpu_vllm_rollout(hp: resolve_config.DistHyperParameters) -> bool:
  """Returns whether the rollout uses out-of-process vllm-torchtpu (`torch:tpu`)."""
  return (
      hp.cluster_targets.rollout == execution_target.TORCH_TPU
      and str(hp.config["rollout_engine"]) == "vllm"
  )


def _validate_vllm_model_config(hp: resolve_config.DistHyperParameters) -> None:
  """Validates model-family vLLM rollout constraints for `hp`."""
  if (
      _is_torch_tpu_vllm_rollout(hp)
      and hp.config_mapping("actor_model_config")["model_source"] == "maxtext"
  ):
    # MaxText actor -> `vllm-torchtpu` rollout converts weights on the trainer
    # side (enforced by `resolve_config._validate_maxtext_pairing`), bypassing
    # Tunix-trainer `MappingConfig` weight sync.
    return
  vllm_model_config.validate_vllm_rollout_config(
      _rollout_model_family_name(hp),
      sampler_type=str(hp.config["rollout_engine"]),
      tp_size=_tensor_parallel_size(hp),
      weight_sync_mode=str(hp.config_mapping("weight_sync_config")["mode"]),
      maxtext_model_name=_maxtext_model_name(hp),
      use_lora=_lora_rank(hp) is not None,
      init_with_random_weights=resolve_config.rollout_init_with_random_weights(
          hp
      ),
  )


def _validate_rollout_config(hp: resolve_config.DistHyperParameters) -> None:
  """Validates rollout-only settings before any heavy import or JAX init.

  Args:
    hp: Validated distributed RL configuration.

  Raises:
    ValueError: On a non-positive episode timeout, a `lora_config` without
      `rank`, invalid `vllm_config.engine_kwargs`, an unsupported model-family
      vLLM sampler combination, or a setting the configured `rollout_engine`
      would silently ignore. The typed `vllm_config` routed-experts and
      detokenize settings are validated by `DistHyperParameters`.
    TypeError: If `chat_parser_config.reasoning_effort` is neither a string nor
      None.
    NotImplementedError: On model-family or tensor-parallel rollout weight-sync
      combinations that are not yet implemented.
  """
  _episode_timeout_secs(hp)
  lora_rank = _lora_rank(hp)
  _vllm_engine_kwargs(hp)
  rollout_engine = str(hp.config["rollout_engine"])
  if rollout_engine == "vanilla" and lora_rank is not None:
    raise ValueError(
        "rollout_model_config.lora_config is not supported with"
        " rollout_engine: vanilla (the vanilla sampler loads the base model"
        " only); use a vLLM rollout_engine or drop lora_config."
    )
  tpu_backend_type = str(hp.config_mapping("vllm_config")["tpu_backend_type"])
  if rollout_engine != "inprocess_vllm" and tpu_backend_type != "jax":
    raise ValueError(
        "vllm_config.tpu_backend_type is only supported with rollout_engine:"
        f" inprocess_vllm; got tpu_backend_type={tpu_backend_type!r} with"
        f" rollout_engine: {rollout_engine!r}."
    )
  _validate_vllm_model_config(hp)


def _chat_parser_for(
    model_id: str,
    tokenizer: Tokenizer,
    mode: str,
    *,
    enable_thinking: bool,
    reasoning_effort: str | None = None,
) -> ChatParser:
  """Selects the chat parser: `raw` text, or the model family's template.

  `BasePipeline._create_chat_parser` is not used: the dist schema selects
  `auto`/`raw` (validated by `DistHyperParameters`), and `auto` resolves the
  template from the model family rather than from `chat_parser_config.type`.

  Args:
    model_id: Model name used to pick the family-specific template parser.
    tokenizer: Tokenizer handed to the parser.
    mode: Either `auto` (model family's template) or `raw` (no template).
    enable_thinking: Whether the template parser opens a thinking block.
    reasoning_effort: Optional reasoning effort for `Qwen38ChatTemplateParser`
      ("xhigh", "medium", or "low"). None keeps the parser default.

  Returns:
    The chat parser to use for this rollout worker.
  """
  return resolve_config.build_chat_parser_for(
      model_id,
      tokenizer,
      mode,
      enable_thinking=enable_thinking,
      reasoning_effort=reasoning_effort,
      parsers=CHAT_PARSERS,
  )


def _create_chat_parser(
    hp: resolve_config.DistHyperParameters, tokenizer: Tokenizer
) -> ChatParser:
  return resolve_config.build_chat_parser(hp, tokenizer, parsers=CHAT_PARSERS)


def _vllm_hf_overrides(
    hp: resolve_config.DistHyperParameters,
    sampler_type: str | None = None,
) -> dict[str, Any]:
  """Returns the vLLM `hf_overrides` to apply for the rollout model."""
  return vllm_model_config.vllm_hf_overrides_for_model(
      _rollout_model_family_name(hp),
      sampler_type=sampler_type or str(hp.config["rollout_engine"]),
      maxtext_model_name=_maxtext_model_name(hp),
      weight_sync_mode=str(hp.config_mapping("weight_sync_config")["mode"]),
      init_with_random_weights=resolve_config.rollout_init_with_random_weights(
          hp
      ),
  )


def _maxtext_additional_config(
    hp: resolve_config.DistHyperParameters,
) -> dict[str, Any] | None:
  """Returns the vLLM `additional_config` of a MaxText rollout, else None."""
  maxtext_model_name = _maxtext_model_name(hp)
  if not maxtext_model_name:
    return None
  # The architectures override is applied by `_vllm_hf_overrides`.
  logging.info(
      "Loading MaxText model %r natively via maxtext_vllm_adapter's"
      " MaxTextForCausalLM (architectures override).",
      maxtext_model_name,
  )
  kwargs = hp.config_mapping(_ROLLOUT_KEY)["kwargs"]
  return maxtext_utils.build_vllm_maxtext_additional_config(
      maxtext_model_name,
      attention=str(kwargs["attention"]) if "attention" in kwargs else "",
      prefuse_moe_weights=bool(
          hp.config_mapping("weight_sync_config")["prefuse_moe_weights"]
      ),
      return_routed_experts=bool(
          hp.config_mapping("vllm_config")["return_routed_experts"]
      ),
      float32_gate_logits=node_utils.optional_bool(
          kwargs, "float32_gate_logits"
      ),
      float32_logits=node_utils.optional_bool(kwargs, "float32_logits"),
  )


def _eos_token_ids(
    hp: resolve_config.DistHyperParameters, tokenizer: Tokenizer
) -> list[int] | None:
  """Resolves `rollout_config.eos_tokens` into token ids, or None when empty.

  Entries are either literal token ids or token strings (e.g. `<|im_end|>` for
  Qwen chat models), given as a comma-separated string or a list.

  Args:
    hp: Validated distributed RL configuration.
    tokenizer: Tokenizer used to resolve token strings to ids.

  Returns:
    The resolved token ids, or None when no entry is configured.

  Raises:
    ValueError: If an entry does not map to exactly one token id.
  """
  eos_raw = hp.config_mapping("rollout_config")["eos_tokens"]
  if eos_raw is None:
    raw_entries = []
  elif isinstance(eos_raw, (list, tuple)):
    raw_entries = [str(entry) for entry in eos_raw]
  else:
    raw_entries = str(eos_raw).split(",")
  entries = [entry.strip() for entry in raw_entries if entry.strip()]
  if not entries:
    return None
  token_ids = []
  for entry in entries:
    if entry.lstrip("-").isdigit():
      token_ids.append(int(entry))
      continue
    ids = tokenizer.encode(entry, add_special_tokens=False)
    if len(ids) != 1:
      raise ValueError(
          f"rollout_config.eos_tokens entry {entry!r} is not a single token"
          f" for this tokenizer (encoded to {ids})."
      )
    token_ids.extend(ids)
  logging.info("Resolved eos_tokens %s to ids %s", entries, token_ids)
  return token_ids


def _rollout_config(
    hp: resolve_config.DistHyperParameters,
    tokenizer: Tokenizer,
    sampler_type: str,
) -> rollout_worker.RolloutConfig:
  """Builds the dist `rollout_worker.RolloutConfig`.

  `BasePipeline.create_rollout_config()` is not used: it builds the base
  `RolloutConfig` (not the dist subclass with weight-sync, drain, and
  trajectory-store fields), passes `eos_tokens` through as a raw string, and
  adds 256 to `kv_cache_size`.

  Args:
    hp: Validated distributed RL configuration.
    tokenizer: Tokenizer used to resolve `eos_tokens` strings.
    sampler_type: Sampler adapter the worker runs ("vanilla", "inprocess_vllm",
      "vllm").

  Returns:
    The rollout config.
  """
  rollout = hp.config_mapping("rollout_config")
  ws = hp.config_mapping("weight_sync_config")
  vllm = hp.config_mapping("vllm_config")
  grpo = hp.config_mapping("agentic_grpo_config")
  num_experts = vllm["routed_experts_num_experts"]
  max_prompt_length = int(rollout["max_prompt_length"])
  max_tokens_to_generate = int(rollout["total_generation_steps"])
  episode_timeout_secs = _episode_timeout_secs(hp)
  seed = common_configs.replica_seed(
      int(rollout["seed"]), node_utils.rollout_replica_index(hp)
  )
  openai_cfg = resolve_config.build_openai_server_config(hp)
  openai_server_config = (
      openai_cfg
      if openai_cfg.mode != openai_wire.OpenAIServerMode.DISABLED
      else None
  )
  config = rollout_worker.RolloutConfig(
      weight_sync_mode=weight_sync_lib.WeightSyncMode(str(ws["mode"])),
      weight_sync_auto_h2d=bool(ws["raiden"]["auto_h2d"]),
      max_prompt_length=max_prompt_length,
      max_tokens_to_generate=max_tokens_to_generate,
      max_response_length=max_tokens_to_generate,
      kv_cache_size=max_prompt_length + max_tokens_to_generate,
      temperature=float(rollout["temperature"]),
      top_p=float(rollout["top_p"]),
      # <= 0 disables top-k filtering in both the vanilla and vLLM samplers.
      top_k=int(rollout["top_k"]),
      overlong_filter=bool(grpo["overlong_filter"]),
      episode_timeout=episode_timeout_secs,
      # Only compute rollout logprobs when the trainer consumes them.
      return_logprobs=bool(grpo["use_rollout_logps"]),
      num_logprobs=int(rollout["num_logprobs"]),
      eos_tokens=_eos_token_ids(hp, tokenizer),
      seed=seed,
      partial_rollout=bool(ws["in_flight_weight_updates"]),
      drain_timeout_s=timeouts.drain_timeout_for(episode_timeout_secs),
      trajectory_store_config=node_utils.trajectory_store_config(hp),
      return_routed_experts=bool(vllm["return_routed_experts"]),
      routed_experts_encode_mode=cast(
          common_datatypes.RoutedExpertsEncodeMode,
          str(vllm["routed_experts_encode_mode"]),
      ),
      routed_experts_num_experts=(
          None if num_experts is None else int(num_experts)
      ),
      openai_server_config=openai_server_config,
  )
  if sampler_type == "vanilla":
    return config
  return _with_vllm_settings(hp, config, sampler_type)


def _with_vllm_settings(
    hp: resolve_config.DistHyperParameters,
    config: rollout_worker.RolloutConfig,
    sampler_type: str,
) -> rollout_worker.RolloutConfig:
  """Returns a copy of `config` with the vLLM sampler settings filled in.

  Args:
    hp: Validated distributed RL configuration.
    config: Rollout config with the settings every sampler shares.
    sampler_type: vLLM sampler the worker runs ("inprocess_vllm" or "vllm").
  """
  vllm = hp.config_mapping("vllm_config")
  ws = hp.config_mapping("weight_sync_config")
  family_name = _rollout_model_family_name(hp)
  is_gemma4 = vllm_model_config.is_gemma4_model(family_name)
  vllm_model = _vllm_model(hp)
  lora_rank = _lora_rank(hp)
  lora_config = (
      {"max_lora_rank": lora_rank, "max_loras": 1}
      if lora_rank is not None
      else None
  )
  rollout_vllm_kwargs = _vllm_passthrough_kwargs(
      hp,
      vllm_model=vllm_model,
      partial_rollout=config.partial_rollout,
      is_gemma4=is_gemma4,
      sampler_type=sampler_type,
  )
  sampling_kwargs: dict[str, Any] = (
      {"skip_special_tokens": False} if is_gemma4 else {}
  )
  if sampler_type == "vllm":
    sampling_kwargs["detokenize"] = bool(vllm["detokenize"])
  mapping_config = None
  if (
      sampler_type == "inprocess_vllm"
      and str(ws["mode"]) != common_datatypes.WeightSyncMode.FS
  ):
    mapping_config = vllm_model_config.vllm_mapping_config_for_model(
        family_name,
        maxtext_model_name=_maxtext_model_name(hp),
        weight_sync_mode=str(ws["mode"]),
    )

  return dataclasses.replace(
      config,
      kv_cache_size=_max_model_len(hp),
      tensor_parallel_size=_tensor_parallel_size(hp),
      data_parallel_size=max(1, _data_parallel_size(hp)),
      rollout_mapping_config=mapping_config,
      rollout_vllm_model_version=vllm_model,
      # Both vLLM samplers always run in server mode.
      rollout_vllm_server_mode=True,
      rollout_vllm_init_with_random_weights=(
          resolve_config.rollout_init_with_random_weights(hp)
      ),
      rollout_vllm_hbm_utilization=(
          float(vllm["hbm_utilization"])
          if vllm["hbm_utilization"] is not None
          else None
      ),
      rollout_vllm_tpu_backend_type=str(vllm["tpu_backend_type"]),
      rollout_vllm_lora_config=lora_config,
      rollout_vllm_additional_config=_maxtext_additional_config(hp),
      rollout_vllm_async_scheduling=bool(vllm["async_scheduling"]),
      rollout_vllm_max_num_seqs=(
          int(vllm["max_num_seqs"])
          if vllm["max_num_seqs"] is not None
          else None
      ),
      rollout_vllm_max_num_batched_tokens=(
          int(vllm["max_num_batched_tokens"])
          if vllm["max_num_batched_tokens"] is not None
          else None
      ),
      rollout_vllm_kwargs=rollout_vllm_kwargs,
      rollout_vllm_sampling_kwargs=sampling_kwargs,
  )


def _max_model_len(hp: resolve_config.DistHyperParameters) -> int:
  """Returns `vllm_config.max_model_len`, or prompt + response length."""
  max_model_len = hp.config_mapping("vllm_config")["max_model_len"]
  if max_model_len is not None:
    return int(max_model_len)
  rollout = hp.config_mapping("rollout_config")
  return int(rollout["max_prompt_length"]) + int(
      rollout["total_generation_steps"]
  )


def _vllm_model(hp: resolve_config.DistHyperParameters) -> str:
  """Returns the local model dir when it holds files, else the model id."""
  rollout_model = hp.config_mapping(_ROLLOUT_KEY)
  model_dir = str(rollout_model["model_download_path"])
  if model_dir and os.path.isdir(model_dir) and os.listdir(model_dir):
    return model_dir
  return str(rollout_model["model_id"])


# TODO(yatlas): Remove Gemma4-specific model handling.
def _vllm_passthrough_kwargs(
    hp: resolve_config.DistHyperParameters,
    vllm_model: str,
    partial_rollout: bool,
    is_gemma4: bool,
    sampler_type: str,
) -> dict[str, Any]:
  """Builds the pass-through `rollout_vllm_kwargs` for vLLM rollout samplers."""
  vllm = hp.config_mapping("vllm_config")
  tokenizer_path = str(hp.config_mapping("tokenizer_config")["tokenizer_path"])
  kwargs: dict[str, Any] = {
      "tokenizer": tokenizer_path or vllm_model,
      "enable_prefix_caching": bool(
          vllm["enable_prefix_caching"] or partial_rollout
      ),
      "dtype": str(vllm["dtype"]),
  }
  hf_overrides = _vllm_hf_overrides(hp, sampler_type=sampler_type)
  if hf_overrides:
    kwargs["hf_overrides"] = hf_overrides
  if is_gemma4:
    # Defaults that `vllm_config.engine_kwargs` can override, so they are not
    # in `_FORBIDDEN_ROLLOUT_KWARGS`.
    kwargs["kv_cache_metrics"] = True
    kwargs["disable_log_stats"] = False
  if bool(hp.config_mapping("otel_config")["enable"]):
    # Enable vLLM V1 Prometheus stats when OTel export is active so
    # `RolloutWorkerOtelMetrics` can export live queue, KV cache, and decode
    # token metrics; explicit `vllm_config.engine_kwargs` can still opt out.
    kwargs["disable_log_stats"] = False
  if bool(hp.config_mapping("opd_config")["enabled"]):
    # OPD's sampled-token estimator needs the student's full distribution, so
    # ignore the checkpoint's generation_config.json sampling defaults (e.g.
    # min_p, repetition_penalty).
    kwargs["generation_config"] = "vllm"
  kwargs.update(_vllm_engine_kwargs(hp))
  return kwargs


def _create_vanilla_sampler(
    hp: resolve_config.DistHyperParameters,
    worker_id: str,
    tokenizer: Tokenizer,
    config: rollout_worker.RolloutConfig,
) -> sampler_lib.Sampler:
  """Creates the vanilla (native JAX) sampler on the rollout mesh."""
  from tunix.rl.rollout import (  # pylint: disable=g-import-not-at-top
      vanilla_sampler,
  )

  rollout_model = hp.config_mapping(_ROLLOUT_KEY)
  # `model_download_path` is always set by `DistHyperParameters`; make sure it
  # holds the weights (downloading `model_id` on a cold start) before loading.
  model_dir = node_utils.ensure_local_safetensors(
      str(rollout_model["model_download_path"]),
      str(rollout_model["model_id"]),
      model_key=_ROLLOUT_KEY,
  )
  logging.info("Creating native sampler on the rollout mesh...")
  mesh = node_utils.create_mesh(hp, _ROLLOUT_KEY, "Rollout")
  logging.info("Rollout mesh: %s", mesh)
  with mesh:
    model, _ = automodel.AutoModel.from_pretrained(
        model_id=str(rollout_model["model_name"]),
        mesh=mesh,
        model_path=model_dir,
        dtype=str(rollout_model["dtype"]),
        load_dtype=str(rollout_model["load_dtype"]),
    )
  return vanilla_sampler.VanillaSampler(
      server_id=worker_id,
      transformer=model,
      tokenizer=tokenizer,
      config=config,
  )


def _create_inprocess_vllm_sampler(
    hp: resolve_config.DistHyperParameters,
    worker_id: str,
    tokenizer: Tokenizer,
    config: rollout_worker.RolloutConfig,
) -> sampler_lib.Sampler:
  """Creates the in-process vLLM sampler."""
  _validate_vllm_model_config(hp)
  sync_delegate = _fs_sync_delegate(hp, worker_id, config)
  _import_vllm_sampler()
  from tunix.rl.rollout import (  # pylint: disable=g-import-not-at-top
      inprocess_vllm_sampler,
  )

  multihost_backend = os.environ.get("TPU_MULTIHOST_BACKEND", "")
  rollout_mesh = (
      None
      if multihost_backend
      else node_utils.create_mesh(hp, _ROLLOUT_KEY, "Rollout")
  )
  max_concurrency = int(
      hp.config_mapping("agentic_grpo_config")["max_concurrency"]
  )
  return inprocess_vllm_sampler.InprocessVllmSampler(
      server_id=worker_id,
      tokenizer=tokenizer,
      config=config,
      mesh=rollout_mesh,
      max_concurrency=max_concurrency,
      raiden_sync_delegate=sync_delegate,
  )


def _resolve_vllm_jax_hf_manifest_builder(
    model_name: str, *, mode: str
) -> vllm_from_hf_manifest.VllmJaxManifestBuilder:
  """Returns the `HF -> vllm_jax` manifest builder for `model_name`."""
  model_family = naming.ModelNaming(model_name=model_name).model_config_category
  if not model_family:
    raise ValueError(
        f"weight_sync_config.mode={mode!r} cannot resolve model family for"
        f" {model_name!r}."
    )
  try:
    return vllm_from_hf_manifest.resolve_vllm_jax_from_hf_manifest_builder(
        model_family
    )
  except ValueError as exc:
    raise ValueError(
        f"weight_sync_config.mode={mode!r} does not support {model_name!r}:"
        f" {exc}"
    ) from exc


def _fs_sync_delegate(
    hp: resolve_config.DistHyperParameters,
    worker_id: str,
    config: rollout_worker.RolloutConfig,
) -> raiden_weight_sync_delegate.RaidenWeightSyncDelegate | None:
  """Returns the FS destination delegate, or None for other modes.

  The rollout reads canonical HF safetensors directly through the rollout
  family's declarative `HF -> vllm_jax` manifest, fitted to the live vLLM state
  shapes at first bind.

  Args:
    hp: Validated distributed RL configuration.
    worker_id: Rollout worker id, used as the synchronizer job name.
    config: Resolved rollout config.

  Raises:
    ValueError: If mode is "fs" but preconditions are not met (Ray
      multihost backend, non-JAX vLLM backend, or a model family/variant
      without `HF -> vllm_jax` manifest support).
  """
  ws = hp.config_mapping("weight_sync_config")
  mode = str(ws["mode"])
  if mode != common_datatypes.WeightSyncMode.FS:
    return None
  multihost_backend = os.environ.get("TPU_MULTIHOST_BACKEND", "")
  if multihost_backend:
    raise ValueError(
        f"weight_sync_config.mode={mode!r} does not support"
        f" TPU_MULTIHOST_BACKEND={multihost_backend!r}: inprocess_vllm cannot"
        " bind live local model weights through the external executor."
    )
  if config.rollout_vllm_tpu_backend_type != "jax":
    raise ValueError(
        f"weight_sync_config.mode={mode!r} requires"
        " vllm_config.tpu_backend_type='jax', got"
        f" {config.rollout_vllm_tpu_backend_type!r}."
    )
  model_name = str(hp.config_mapping(_ROLLOUT_KEY)["model_name"])
  manifest_builder = _resolve_vllm_jax_hf_manifest_builder(
      model_name, mode=mode
  )
  model_cfg = automodel.call_model_config(model_name)
  # Validate config compatibility (e.g. rejecting unsupported MoE variants)
  # before spinning up the vLLM engine.
  manifest_builder(model_cfg, None)
  fs_config = fs_synchronizer.FSSynchronizerConfig(
      staging_dir=str(ws["staging_dir"])
  )
  return raiden_weight_sync_delegate.RaidenWeightSyncDelegate(
      server_id=worker_id,
      synchronizer=fs_synchronizer.FSSynchronizer(
          worker_id,
          fs_config,
          from_hf_manifest=functools.partial(manifest_builder, model_cfg),
      ),
  )


def _create_vllm_sampler(
    hp: resolve_config.DistHyperParameters,
    worker_id: str,
    tokenizer: Tokenizer,
    config: rollout_worker.RolloutConfig,
) -> sampler_lib.Sampler:
  """Creates the vLLM `AsyncLLM` sampler."""
  del tokenizer
  _validate_vllm_model_config(hp)
  from tunix.rl.rollout import (  # pylint: disable=g-import-not-at-top
      vllm_sampler,
  )

  return vllm_sampler.VllmSampler(
      server_id=worker_id,
      config=config,
  )


SamplerBuilder = Callable[
    [
        resolve_config.DistHyperParameters,
        str,
        Tokenizer,
        rollout_worker.RolloutConfig,
    ],
    sampler_lib.Sampler,
]

# `rollout_engine` -> sampler builder; every builder takes the same arguments
# and the shared `RolloutConfig`.
_SAMPLER_BUILDERS: Mapping[str, SamplerBuilder] = {
    "vanilla": _create_vanilla_sampler,
    "inprocess_vllm": _create_inprocess_vllm_sampler,
    "vllm": _create_vllm_sampler,
}


def _create_rollout_worker(
    hp: resolve_config.DistHyperParameters, worker_id: str, tokenizer: Tokenizer
) -> rollout_worker.RolloutWorker:
  """Builds the `RolloutConfig` and sampler, and wraps them in a worker."""
  rollout_engine = str(hp.config["rollout_engine"])
  config = _rollout_config(hp, tokenizer, sampler_type=rollout_engine)
  sampler = _SAMPLER_BUILDERS[rollout_engine](hp, worker_id, tokenizer, config)
  openai_enabled = (
      config.openai_server_config is not None
      and config.openai_server_config.mode
      != openai_wire.OpenAIServerMode.DISABLED
  )
  if openai_enabled:
    worker_tokenizer: Any = tokenizer
    chat_parser: Any = None
  else:
    from tunix.generate import (  # pylint: disable=g-import-not-at-top
        tokenizer_adapter as tokenizer_adapter_lib,
    )

    worker_tokenizer = tokenizer_adapter_lib.TokenizerAdapter(tokenizer)
    chat_parser = _create_chat_parser(hp, tokenizer)
  logging.info("Creating RolloutWorker wrapper...")
  return rollout_worker.RolloutWorker(
      worker_id=worker_id,
      config=config,
      sampler=sampler,
      tokenizer=worker_tokenizer,
      chat_parser=chat_parser,
      env_name=str(hp.config["env_class_path"]),
      agent_name=str(hp.config["agent_class_path"]),
      env_config=hp.config_mapping("env_kwargs"),
      agent_config=hp.config_mapping("agent_kwargs"),
      max_concurrency=int(
          hp.config_mapping("agentic_grpo_config")["max_concurrency"]
      ),
  )


def _load_eval_checkpoint_into_sampler(
    hp: resolve_config.DistHyperParameters,
    sampler: sampler_lib.Sampler,
    checkpoint_path: str,
    *,
    initialize_fn: Callable[[], Any] | None = None,
) -> None:
  """Initializes `sampler` and replaces its weights with `checkpoint_path`."""
  # pylint: disable=g-import-not-at-top
  from maxtext.integration.vllm import scanned_checkpoint_loader
  from tunix.rl.rollout import inprocess_vllm_sampler
  # pylint: enable=g-import-not-at-top

  not_supported = TypeError(
      "Loading an evaluation checkpoint needs a MaxText inprocess_vllm"
      f" rollout; got a {type(sampler).__name__} for rollout model"
      f" {_rollout_model_family_name(hp)!r}."
  )
  if not isinstance(sampler, inprocess_vllm_sampler.InprocessVllmSampler):
    raise not_supported
  additional_config = sampler.vllm_additional_config()
  if additional_config is None or "maxtext_config" not in additional_config:
    raise not_supported
  # `resolve_config` rejects the Ray backend it can see in the config; this
  # catches one set in the worker's own environment.
  multihost_backend = os.environ.get("TPU_MULTIHOST_BACKEND", "")
  if multihost_backend:
    raise ValueError(
        "Loading an evaluation checkpoint does not support"
        f" TPU_MULTIHOST_BACKEND={multihost_backend!r}: inprocess_vllm cannot"
        " bind live local model weights through the external executor."
    )
  # Fails on a bad path before the slow sampler startup.
  scanned_checkpoint_loader.resolve_scanned_checkpoint(checkpoint_path)
  (initialize_fn or sampler.initialize)()
  logging.info("Loading evaluation checkpoint %s...", checkpoint_path)
  scanned_checkpoint_loader.load_scanned_checkpoint(
      checkpoint_path, sampler, additional_config["maxtext_config"]
  )
  logging.info("Rollout worker serves checkpoint %s.", checkpoint_path)


def _load_eval_checkpoint(
    hp: resolve_config.DistHyperParameters,
    worker: rollout_worker.RolloutWorker,
    checkpoint_path: str,
) -> None:
  """Loads the training checkpoint that an evaluation run evaluates."""
  _load_eval_checkpoint_into_sampler(
      hp, worker.sampler, checkpoint_path, initialize_fn=worker.initialize
  )


async def _wait_for_shutdown_signal() -> None:
  """Waits until SIGINT or SIGTERM, restoring handlers on exit or cancel."""
  stop_event = asyncio.Event()
  loop = asyncio.get_running_loop()
  installed: list[signal.Signals] = []
  try:
    for sig in (signal.SIGINT, signal.SIGTERM):
      with contextlib.suppress(NotImplementedError):
        loop.add_signal_handler(sig, stop_event.set)
        installed.append(sig)
    await stop_event.wait()
  finally:
    for sig in installed:
      loop.remove_signal_handler(sig)


async def _serve_stateless_eval(
    hp: resolve_config.DistHyperParameters,
    *,
    worker_id: str,
    tokenizer: Tokenizer,
) -> None:
  """Serves standalone `STATELESS_EVAL` OpenAI HTTP directly over a sampler.

  Deliberately bypasses `RolloutWorker`, `RolloutManager`, staging buffers,
  trajectory stores, and worker-level RL OTel metrics because standalone eval
  has no orchestrator, gRPC control plane, or trajectory recording.

  Args:
    hp: Validated distributed RL configuration.
    worker_id: Rollout node identifier used for logs and cache sync.
    tokenizer: Raw Hugging Face chat tokenizer for `HfJinjaChatRenderer`.
  """
  # pylint: disable=g-import-not-at-top
  from tunix.rl.rollout import openai_renderer
  from tunix.rl.rollout import openai_server
  from tunix.rl.rollout import openai_types
  # pylint: enable=g-import-not-at-top

  rollout_engine = str(hp.config["rollout_engine"])
  config = _rollout_config(hp, tokenizer, sampler_type=rollout_engine)
  openai_cfg = config.openai_server_config
  assert openai_cfg is not None and openai_cfg.model_profile is not None
  sampler = _SAMPLER_BUILDERS[rollout_engine](hp, worker_id, tokenizer, config)
  profile = openai_types.resolve_model_profile(
      profile_name=openai_cfg.model_profile
  )
  renderer = openai_renderer.HfJinjaChatRenderer(
      cast(Any, tokenizer),
      profile=profile,
      eos_token_ids=config.eos_tokens or None,
      preserve_reasoning_on_stripping_template=(
          openai_cfg.preserve_reasoning_on_stripping_template
      ),
  )
  server = openai_server.OpenAIRolloutServer(
      openai_cfg,
      worker_id=worker_id,
      instance_id=uuid.uuid4().hex[:12],
      sampler=sampler,
      renderer=renderer,
      max_model_len=config.kv_cache_size,
      default_max_tokens=config.max_tokens_to_generate,
  )
  eval_checkpoint_path = resolve_config.eval_checkpoint_path(hp)
  jax_cache_syncer = gcs_cache.JaxCacheSyncer(worker_id)
  async with contextlib.AsyncExitStack() as stack:
    stack.push_async_callback(sampler.stop)
    if eval_checkpoint_path is not None:
      _load_eval_checkpoint_into_sampler(hp, sampler, eval_checkpoint_path)
    else:
      sampler.initialize()
    await sampler.start()
    jax_cache_syncer.sync(wait=False)
    stack.callback(jax_cache_syncer.wait)
    stack.push_async_callback(server.stop)
    await server.start()
    logging.info(
        "Serving standalone OpenAI stateless_eval HTTP server at %s.",
        server.base_url,
    )
    await _wait_for_shutdown_signal()


async def _serve_rollout_worker(
    hp: resolve_config.DistHyperParameters,
    *,
    process_context: context_lib.ProcessContext,
    worker_id: str,
    tokenizer: Tokenizer,
    port: int,
    config_sha256: str,
    openai_mode: openai_wire.OpenAIServerMode,
) -> None:
  """Builds the rollout worker and serves it over gRPC."""
  logging.info("Creating rollout worker service...")
  worker_service = _create_rollout_worker(hp, worker_id, tokenizer)
  openai_enabled = openai_mode == openai_wire.OpenAIServerMode.RL_SESSION
  drained = False

  async def _drain() -> None:
    nonlocal drained
    if drained:
      return
    drained = True
    # Stop and await any OpenAI HTTP server tasks first so detached session
    # handlers finish unwinding before `stop()` closes worker resources and
    # `sampler.stop()` tears down the engine. AsyncExitStack guarantees later
    # callbacks still run if an earlier step raises.
    async with contextlib.AsyncExitStack() as stack:
      stack.push_async_callback(worker_service.sampler.stop)
      stack.callback(worker_service.stop)
      if openai_enabled:
        await worker_service.stop_openai_server()

  extra_metadata: dict[str, object] = {
      "trajectory_store_config": (
          worker_service.trajectory_store.to_config()
          if worker_service.trajectory_store is not None
          else None
      ),
  }
  eval_checkpoint_path = resolve_config.eval_checkpoint_path(hp)
  try:
    if eval_checkpoint_path is not None:
      _load_eval_checkpoint(hp, worker_service, eval_checkpoint_path)
    await node_utils.serve_worker(
        worker_service,
        process_context=process_context,
        role="rollout",
        worker_id_str=worker_id,
        port=port,
        config_sha256=config_sha256,
        extra_metadata=extra_metadata,
        drain_fn=_drain,
    )
  except BaseException:
    # A checkpoint load failure, port-bind error, or startup cancellation
    # before `serve_worker`'s drain hook still stops the server and engine.
    await _drain()
    raise


@node_utils.flush_otel_on_exit
def main(
    argv: list[str], context: context_lib.ProcessContext | None = None
) -> None:
  """Serves a RolloutWorker over gRPC (or standalone HTTP) until SIGINT/SIGTERM.

  Args:
    argv: `override_config_file=...` and `section.key=value` overrides.
    context: Runtime process context providing JAX init and discovery.
  """
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - [RolloutNode] %(message)s",
      force=True,
  )

  hp = resolve_config.initialize(argv)
  openai_mode = openai_wire.OpenAIServerMode(
      str(hp.config_mapping("openai_server_config")["mode"])
  )
  if openai_mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
    process_context = (
        context if context is not None else context_lib.ProcessContext()
    )
  else:
    process_context = node_utils.require_discovery_context(context)
    resolve_config.validate_task(hp)
  node_utils.apply_library_env(hp, "rollout")
  _validate_rollout_config(hp)
  worker_id = node_utils.worker_id(hp, "rollout", LOCAL_WORKER_ID)
  port = (
      0
      if openai_mode == openai_wire.OpenAIServerMode.STATELESS_EVAL
      else node_utils.service_port(hp, "rollout")
  )
  # Before the slow startup below (registry import, JAX cache restore, JAX
  # initialization), so a malformed port or OpenTelemetry setting fails fast.
  node_utils.setup_otel_metrics(hp, "rollout", worker_id)
  cluster = hp.config_mapping("cluster_config")
  if cluster["debug"]:
    logging.getLogger().setLevel(logging.DEBUG)
    os.environ["TUNIX_LOG_ROLLOUT_TEXT"] = "1"

  node_utils.ensure_repo_root_on_path()

  registry_module = str(hp.config["registry_module"])
  if (
      registry_module
      and openai_mode != openai_wire.OpenAIServerMode.STATELESS_EVAL
  ):
    logging.info("Importing rollout registry module: %s", registry_module)
    importlib.import_module(registry_module)

  rollout_target = hp.cluster_targets.rollout
  if rollout_target.framework == execution_target.Framework.JAX:
    gcs_cache.restore_jax_cache(params=resolve_config.rollout_cache_params(hp))

  os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
  if rollout_target.accelerator == execution_target.Accelerator.TPU:
    os.environ.setdefault("VLLM_TPU_RPA_VERSION", "2")
    os.environ.setdefault("DISABLE_MOSAIC_ATTN", "1")
  os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
  # `AsyncLLMEngine` (`rollout_engine: vllm`) still launches an `EngineCore`
  # child process; default to `spawn` (`vllm.envs` reads this lazily) rather
  # than `os.fork()`ing the multithreaded gRPC server on single-host TPU slices.
  os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
  if _maxtext_model_name(hp):
    os.environ.setdefault("NEW_MODEL_DESIGN", "1")
  # Logged after the defaults above, so the record holds the effective env, and
  # before the JAX initialization, which can block on the other processes.
  config_sha256 = node_utils.log_resolved_config(hp, "rollout")

  sampler_type = str(hp.config["rollout_engine"])
  # On JAX, vLLM samplers (`inprocess_vllm`, `vllm`) initialize the JAX/Ray
  # distributed runtime internally; vanilla JAX and non-JAX (e.g. `torch:tpu`)
  # rollouts initialize their runtime here.
  if (
      sampler_type == "vanilla"
      or rollout_target.framework != execution_target.Framework.JAX
  ):
    process_context.initialize_runtime(rollout_target)

  tokenizer = node_utils.load_hf_tokenizer(hp)
  if openai_mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
    asyncio.run(
        _serve_stateless_eval(
            hp,
            worker_id=worker_id,
            tokenizer=tokenizer,
        )
    )
  else:
    asyncio.run(
        _serve_rollout_worker(
            hp,
            process_context=process_context,
            worker_id=worker_id,
            tokenizer=tokenizer,
            port=port,
            config_sha256=config_sha256,
            openai_mode=openai_mode,
        )
    )


if __name__ == "__main__":
  main(sys.argv[1:])
