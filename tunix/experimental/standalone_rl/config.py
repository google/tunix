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

"""Standalone RL driver configuration (typed dataclasses + plain YAML)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import pathlib
from typing import Any, Literal, cast

from absl import flags
from tunix.common import configs as common_configs
from tunix.common import datatypes as common_datatypes
from tunix.generate import vllm_model_config
from tunix.rl.algo import algorithm_config
from tunix.rl.common import timeouts
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.weight_sync import weight_sync
from tunix.utils import maxtext_utils
import yaml

CONFIG_FLAG = flags.DEFINE_string(
    "config",
    default="",
    help="Path to the standalone RL YAML config.",
)
SET_FLAG = flags.DEFINE_multi_string(
    "set",
    default=[],
    help="Config overrides in dotted section.key=value format.",
)


@dataclasses.dataclass(frozen=True)
class ModelConfig:
  """Model identity and checkpoint locations."""

  model_name: str
  model_id: str
  maxtext_model_name: str
  model_path: str
  tokenizer_path: str = ""
  dtype: str = "float32"
  load_dtype: str = "float32"
  chat_parser_type: str = "raw"
  enable_thinking: bool = False
  trust_remote_code: bool = False


@dataclasses.dataclass(frozen=True)
class TrainerConfig:
  """MaxText Pathways trainer configuration."""

  mesh_fsdp: int = 4
  mesh_tp: int = 1
  mesh_expert: int = 1
  mesh_context: int = 1
  attention: str = "flash"
  base_num_kv_heads: int = 0
  prefuse_moe_weights: bool = False
  padded_moe_mlp_dim: int = 0
  learning_rate: float = 1e-6
  warmup_steps_fraction: float = 0.0
  adam_b1: float = 0.9
  adam_b2: float = 0.999
  adam_eps: float = 1e-8
  weight_decay: float = 0.0
  max_grad_norm: float = 1.0
  train_micro_batch_size: int = 1
  compute_logps_chunk_size: int = 512
  max_seq_tokens_per_device: int = 0
  max_segments_per_packed_row: int | None = None
  segment_alignment_boundary: int = 1
  pack_pad_position: common_configs.PadPosition = "end"
  precompile_trainer: bool = True
  ckpt_d2h_concurrent_gb: int = 32
  save_interval_steps: int = 0
  checkpoint_max_to_keep: int = 5
  maxtext_output_dir: str = "/tmp/maxtext_standalone"
  skip_step_on_nan: bool | None = None
  maxtext_extra_config: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class RolloutConfig:
  """vLLM rollout worker configuration."""

  replicas: int = 1
  port: int = 20001
  tensor_parallel_size: int = 1
  data_parallel_size: int = 1
  expert_parallel_size: int = 1
  max_prompt_length: int = 1024
  max_response_length: int = 2048
  max_model_len: int = 3072
  max_num_seqs: int = 16
  max_num_batched_tokens: int = 2048
  hbm_utilization: float = 0.85
  temperature: float = 1.0
  top_p: float = 1.0
  top_k: int = -1
  eos_tokens: tuple[int, ...] = ()
  seed: int = 42
  dtype: str = "bfloat16"
  async_scheduling: bool = True
  enable_prefix_caching: bool = True
  return_routed_experts: bool = False
  routed_experts_encode_mode: common_datatypes.RoutedExpertsEncodeMode = "auto"
  routed_experts_num_experts: int | None = None
  init_with_random_weights: bool = True
  prefuse_moe_weights: bool = False
  float32_gate_logits: bool = False
  float32_logits: bool = False
  attention: str = ""
  episode_timeout: float = 600.0
  max_concurrency: int = 32
  reshard_chunk_size: int | None = None
  engine_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class AlgoConfig:
  """GRPO / off-policy algorithm configuration."""

  batch_size: int = 4
  num_generations: int = 4
  max_steps: int = 5
  beta: float = 0.0
  epsilon: float = 0.2
  epsilon_high: float | None = None
  loss_algo: str = "grpo"
  loss_agg_mode: str = "token-mean"
  kl_loss_mode: str = "kl"
  advantage_estimator: str = "grpo"
  sampler_is: str | None = None
  sampler_is_threshold: float | None = None
  sampler_rs: str | None = None
  sampler_rs_min: float | None = None
  sampler_rs_max: float | None = None
  seq_logprob_error_threshold: float | None = None
  use_rollout_logps: bool = True
  off_policy_steps: int = 0
  max_version_span: int | None = None
  overlong_filter: bool = False
  reward_mode: Literal["env"] = "env"


@dataclasses.dataclass(frozen=True)
class WeightSyncConfig:
  """Weight synchronization configuration."""

  mode: Literal["raiden", "cerebro", "none"] = "raiden"
  use_weight_converter: bool = True
  in_flight_weight_updates: bool = False
  auto_h2d: bool = True
  raiden_parallelism: int = 16
  raiden_group_size: int = 128


@dataclasses.dataclass(frozen=True)
class TaskConfig:
  """Dataset, environment, and agent configuration."""

  data_module: str
  registry_module: str
  env_name: str
  agent_name: str
  data_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
  env_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
  agent_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class StandaloneRLConfig:
  """Root configuration for the standalone disaggregated RL driver."""

  run_name: str
  model: ModelConfig
  trainer: TrainerConfig
  rollout: RolloutConfig
  algo: AlgoConfig
  weight_sync: WeightSyncConfig
  task: TaskConfig
  log_dir: str = "/tmp/standalone_rl_logs"
  wandb_project: str = ""

  def validate(self) -> None:
    """Validates invariants fail-fast."""
    if self.algo.batch_size <= 0:
      raise ValueError(
          f"algo.batch_size must be > 0, got {self.algo.batch_size}"
      )
    if self.algo.num_generations < 2:
      raise ValueError(
          f"algo.num_generations must be >= 2, got {self.algo.num_generations}"
      )
    if self.algo.max_steps <= 0:
      raise ValueError(f"algo.max_steps must be > 0, got {self.algo.max_steps}")
    if self.algo.off_policy_steps < 0:
      raise ValueError(
          f"algo.off_policy_steps must be >= 0, got"
          f" {self.algo.off_policy_steps}"
      )
    if self.rollout.replicas <= 0:
      raise ValueError(
          f"rollout.replicas must be > 0, got {self.rollout.replicas}"
      )
    if self.rollout.max_model_len < (
        self.rollout.max_prompt_length + self.rollout.max_response_length
    ):
      raise ValueError(
          f"rollout.max_model_len ({self.rollout.max_model_len}) <"
          f" max_prompt_length ({self.rollout.max_prompt_length}) +"
          f" max_response_length ({self.rollout.max_response_length})."
      )
    if self.algo.beta != 0.0:
      raise ValueError(
          "Standalone RL driver currently requires algo.beta == 0.0 (no"
          " separate reference model)."
      )
    if self.algo.reward_mode != "env":
      raise ValueError(
          "Standalone RL driver only supports algo.reward_mode == 'env', got"
          f" {self.algo.reward_mode!r}."
      )
    if self.rollout.temperature <= 0:
      raise ValueError(
          f"rollout.temperature must be > 0, got {self.rollout.temperature}."
      )
    if (
        self.rollout.reshard_chunk_size is not None
        and self.rollout.reshard_chunk_size <= 0
    ):
      raise ValueError(
          "rollout.reshard_chunk_size must be > 0 when set, got"
          f" {self.rollout.reshard_chunk_size}."
      )
    if self.trainer.train_micro_batch_size <= 0:
      raise ValueError(
          "trainer.train_micro_batch_size must be > 0, got"
          f" {self.trainer.train_micro_batch_size}."
      )
    for axis_name, axis_val in (
        ("mesh_fsdp", self.trainer.mesh_fsdp),
        ("mesh_tp", self.trainer.mesh_tp),
        ("mesh_expert", self.trainer.mesh_expert),
        ("mesh_context", self.trainer.mesh_context),
    ):
      if axis_val <= 0:
        raise ValueError(f"trainer.{axis_name} must be > 0, got {axis_val}.")


def _apply_override(raw: dict[str, Any], override: str) -> None:
  """Applies a `section.key=yaml_value` override in place."""
  key_path, sep, raw_val = override.partition("=")
  if not sep or not key_path:
    raise ValueError(f"Override must be 'key.path=value', got {override!r}.")
  value = yaml.safe_load(raw_val)
  parts = key_path.split(".")
  target: dict[str, Any] = raw
  for part in parts[:-1]:
    existing = target.get(part)
    if existing is None:
      target[part] = {}
      existing = target[part]
    if not isinstance(existing, dict):
      raise ValueError(
          f"Cannot traverse into non-mapping at {part!r} in {override!r}."
      )
    target = existing
  target[parts[-1]] = value


def _build_dataclass(cls: type[Any], data: Mapping[str, Any]) -> Any:
  """Constructs a dataclass strictly, rejecting unknown keys."""
  valid_fields = {f.name: f for f in dataclasses.fields(cls)}
  unknown = set(data) - set(valid_fields)
  if unknown:
    raise ValueError(
        f"Unknown config key(s) for {cls.__name__}: {sorted(unknown)}"
    )
  kwargs: dict[str, Any] = {}
  for name, val in data.items():
    if name == "eos_tokens" and isinstance(val, (list, str)):
      if isinstance(val, str):
        val = tuple(int(x.strip()) for x in val.split(",") if x.strip())
      else:
        val = tuple(int(x) for x in val)
    kwargs[name] = val
  return cls(**kwargs)


def load_config(
    config_path: str | pathlib.Path,
    overrides: Sequence[str] = (),
) -> StandaloneRLConfig:
  """Loads and validates `StandaloneRLConfig` from YAML plus CLI overrides."""
  raw = yaml.safe_load(pathlib.Path(config_path).read_text(encoding="utf-8"))
  if not isinstance(raw, dict):
    raise ValueError(f"Config file {config_path} must be a YAML mapping.")
  for item in overrides:
    _apply_override(raw, item)
  cfg = StandaloneRLConfig(
      run_name=str(raw["run_name"]),
      model=_build_dataclass(ModelConfig, raw["model"]),
      trainer=_build_dataclass(TrainerConfig, raw.get("trainer") or {}),
      rollout=_build_dataclass(RolloutConfig, raw.get("rollout") or {}),
      algo=_build_dataclass(AlgoConfig, raw.get("algo") or {}),
      weight_sync=_build_dataclass(
          WeightSyncConfig, raw.get("weight_sync") or {}
      ),
      task=_build_dataclass(TaskConfig, raw["task"]),
      log_dir=str(raw.get("log_dir", "/tmp/standalone_rl_logs")),
      wandb_project=str(raw.get("wandb_project", "")),
  )
  cfg.validate()
  return cfg


def build_grpo_config(cfg: StandaloneRLConfig) -> algorithm_config.GRPOConfig:
  """Builds Tunix's canonical `GRPOConfig` from `StandaloneRLConfig`."""
  grpo_cfg = algorithm_config.GRPOConfig(
      num_generations=cfg.algo.num_generations,
      beta=cfg.algo.beta,
      epsilon=cfg.algo.epsilon,
      epsilon_high=cfg.algo.epsilon_high,
      loss_algo=cfg.algo.loss_algo,
      loss_agg_mode=cfg.algo.loss_agg_mode,
      kl_loss_mode=cfg.algo.kl_loss_mode,
      advantage_estimator=cfg.algo.advantage_estimator,
      sampler_is=cfg.algo.sampler_is,
      sampler_is_threshold=cfg.algo.sampler_is_threshold,
      sampler_rs=cfg.algo.sampler_rs,
      sampler_rs_min=cfg.algo.sampler_rs_min,
      sampler_rs_max=cfg.algo.sampler_rs_max,
      seq_logprob_error_threshold=cfg.algo.seq_logprob_error_threshold,
      use_rollout_logps=cfg.algo.use_rollout_logps,
      routed_experts_encode_mode=cfg.rollout.routed_experts_encode_mode,
      routed_experts_num_experts=cfg.rollout.routed_experts_num_experts,
  )
  grpo_cfg.temperature = cfg.rollout.temperature
  return grpo_cfg


def build_batch_assembler(
    cfg: StandaloneRLConfig,
    *,
    pad_id: int,
) -> batch_assembly.SequencePackedBatchAssembler:
  """Builds Tunix's canonical `SequencePackedBatchAssembler`."""
  max_packed_len = cfg.rollout.max_model_len
  if cfg.trainer.max_seq_tokens_per_device > 0:
    max_packed_len = min(max_packed_len, cfg.trainer.max_seq_tokens_per_device)
  return batch_assembly.SequencePackedBatchAssembler(
      batch_size=(
          cfg.trainer.mesh_fsdp * cfg.trainer.mesh_expert
          if cfg.trainer.max_seq_tokens_per_device > 0
          else cfg.trainer.train_micro_batch_size
      ),
      num_generations=cfg.algo.num_generations,
      mini_batch_size=cfg.algo.batch_size,
      max_packed_len=max_packed_len,
      pad_id=pad_id,
      max_segments_per_packed_row=cfg.trainer.max_segments_per_packed_row,
      segment_alignment_boundary=cfg.trainer.segment_alignment_boundary,
      pad_position=cfg.trainer.pack_pad_position,
  )


_FORBIDDEN_ENGINE_KWARGS = frozenset({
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
    "load_format",
    "seed",
})

_FORBIDDEN_MAXTEXT_CONFIG_KEYS = frozenset({
    "model_name",
    "model_call_mode",
    "scan_layers",
    "attention",
    "prefuse_moe_weights",
    "return_routed_experts",
    "float32_gate_logits",
    "float32_logits",
    "load_scanned_parameters_path",
})


def build_rollout_worker_config(
    cfg: StandaloneRLConfig,
    *,
    replica_index: int,
    eos_token_ids: Sequence[int],
) -> rollout_worker.RolloutConfig:
  """Builds Tunix's canonical `rollout_worker.RolloutConfig` for `VllmSampler`."""
  rc = cfg.rollout
  ws = cfg.weight_sync
  forbidden_engine = sorted(set(rc.engine_kwargs) & _FORBIDDEN_ENGINE_KWARGS)
  if forbidden_engine:
    raise ValueError(
        "rollout.engine_kwargs contains reserved key(s) owned by top-level"
        f" config: {forbidden_engine}."
    )
  tokenizer_path = cfg.model.tokenizer_path or cfg.model.model_id
  vllm_model = cfg.model.model_id
  vllm_kwargs: dict[str, Any] = {
      "tokenizer": tokenizer_path,
      "enable_prefix_caching": bool(
          rc.enable_prefix_caching or ws.in_flight_weight_updates
      ),
      "dtype": rc.dtype,
  }
  hf_overrides = vllm_model_config.vllm_hf_overrides_for_model(
      cfg.model.model_id,
      sampler_type="vllm",
      maxtext_model_name=cfg.model.maxtext_model_name,
      weight_sync_mode="raiden" if ws.mode == "cerebro" else ws.mode,
      init_with_random_weights=rc.init_with_random_weights,
  )
  if hf_overrides:
    vllm_kwargs["hf_overrides"] = hf_overrides
  vllm_kwargs.update(rc.engine_kwargs)

  extra_additional: dict[str, Any] = dict(
      vllm_kwargs.pop("additional_config", None) or {}
  )
  additional_config = maxtext_utils.build_vllm_maxtext_additional_config(
      cfg.model.maxtext_model_name,
      attention=rc.attention,
      prefuse_moe_weights=True if rc.prefuse_moe_weights else None,
      return_routed_experts=rc.return_routed_experts,
      float32_gate_logits=True if rc.float32_gate_logits else None,
      float32_logits=True if rc.float32_logits else None,
  )
  for k, v in extra_additional.items():
    if k == "maxtext_config" and isinstance(v, Mapping):
      forbidden_mt = sorted(set(v) & _FORBIDDEN_MAXTEXT_CONFIG_KEYS)
      if forbidden_mt:
        raise ValueError(
            "rollout.engine_kwargs.additional_config.maxtext_config contains"
            f" reserved key(s): {forbidden_mt}."
        )
      additional_config["maxtext_config"].update(v)
    else:
      additional_config[k] = v
  if rc.expert_parallel_size > 1:
    sharding = dict(additional_config.get("sharding") or {})
    sharding_strategy = dict(sharding.get("sharding_strategy") or {})
    sharding_strategy.setdefault("tensor_parallelism", rc.tensor_parallel_size)
    sharding_strategy.setdefault("expert_parallelism", rc.expert_parallel_size)
    sharding["sharding_strategy"] = sharding_strategy
    additional_config["sharding"] = sharding

  ws_mode = (
      weight_sync.WeightSyncMode.RAIDEN
      if ws.mode == "raiden"
      else weight_sync.WeightSyncMode.NONE
  )
  return rollout_worker.RolloutConfig(
      weight_sync_mode=ws_mode,
      weight_sync_auto_h2d=ws.auto_h2d,
      max_prompt_length=rc.max_prompt_length,
      max_tokens_to_generate=rc.max_response_length,
      max_response_length=rc.max_response_length,
      kv_cache_size=rc.max_model_len,
      temperature=rc.temperature,
      top_p=rc.top_p,
      top_k=rc.top_k,
      overlong_filter=cfg.algo.overlong_filter,
      episode_timeout=rc.episode_timeout,
      return_logprobs=cfg.algo.use_rollout_logps,
      eos_tokens=list(eos_token_ids),
      seed=common_configs.replica_seed(rc.seed, replica_index),
      partial_rollout=ws.in_flight_weight_updates,
      drain_timeout_s=timeouts.drain_timeout_for(rc.episode_timeout),
      return_routed_experts=rc.return_routed_experts,
      routed_experts_encode_mode=cast(
          common_datatypes.RoutedExpertsEncodeMode,
          rc.routed_experts_encode_mode,
      ),
      routed_experts_num_experts=rc.routed_experts_num_experts,
      tensor_parallel_size=rc.tensor_parallel_size,
      data_parallel_size=rc.data_parallel_size,
      rollout_vllm_model_version=vllm_model,
      rollout_vllm_server_mode=True,
      rollout_vllm_init_with_random_weights=rc.init_with_random_weights,
      rollout_vllm_hbm_utilization=rc.hbm_utilization,
      rollout_vllm_tpu_backend_type="jax",
      rollout_vllm_additional_config=additional_config,
      rollout_vllm_async_scheduling=rc.async_scheduling,
      rollout_vllm_max_num_seqs=rc.max_num_seqs,
      rollout_vllm_max_num_batched_tokens=rc.max_num_batched_tokens,
      rollout_vllm_reshard_chunk_size=rc.reshard_chunk_size,
      rollout_vllm_kwargs=vllm_kwargs,
      rollout_vllm_sampling_kwargs={"detokenize": True},
  )
