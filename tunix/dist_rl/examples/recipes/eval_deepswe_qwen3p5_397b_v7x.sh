#!/bin/bash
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
# ==============================================================================
# Distributed Eval Recipe: Qwen3.5-397B-A17B on DeepSWE (TPU v7x, 64 chips)
# ==============================================================================
# Standalone GKE evaluation recipe (`run_mode=eval`, no trainer) layered on
# `../../../examples/rl/deepswe/k8s_launcher.sh` (`../../../examples/rl/deepswe/deepswe.yaml`):
# - Rollout: 8 Pathways slices (`8 x tpu7x:2x2x2`, 64 chips / 128 devices;
#   16 devices per slice with EP=16, TP=1) running MaxText `inprocess_vllm`
#   with `cluster_config.pathways.rollout.persistence=true` so plain Zarr v2
#   scanned checkpoints stream directly onto TPU workers instead of staging
#   740+ GiB through controller host RAM.
# - Orchestrator: runs `EvalProgram` (with `env_kwargs.use_agent_sandbox=true`),
#   evaluating 4 attempts per prompt at `temperature=0.1` (`top_p=0.95`, 30
#   turns).
# ==============================================================================
# Usage (pass checkpoint args to `stop` as well, since `launch.sh` resolves
# config before command dispatch):
#   # Scanned MaxText training checkpoint:
#   bash eval_deepswe_qwen3p5_397b_v7x.sh [start|stop] [--dry-run] \
#     cluster_config.k8s.tunix_image=<image> \
#     eval_config.checkpoint_dir=gs://<bucket>/checkpoints \
#     eval_config.checkpoint_step=<step> \
#     rl_training_config.metrics_logging_options.log_dir=gs://<bucket>/eval \
#     [section.key=value ...]
#
#   # Unscanned MaxText checkpoint (instead of `eval_config.checkpoint_*`):
#   bash eval_deepswe_qwen3p5_397b_v7x.sh [start|stop] [--dry-run] \
#     cluster_config.k8s.tunix_image=<image> \
#     vllm_config.engine_kwargs.additional_config.maxtext_config.load_parameters_path=gs://<bucket>/unscanned/0/items \
#     rl_training_config.metrics_logging_options.log_dir=gs://<bucket>/eval \
#     [section.key=value ...]

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly DIR

ROLLOUT_LIBTPU="--xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false --xla_tpu_check_legacy_constraints_in_reduce_scatter_legalizer=false --xla_tpu_dvfs_p_state=7"
readonly ROLLOUT_LIBTPU

exec "${DIR}/../../../examples/rl/deepswe/k8s_launcher.sh" \
  run_mode=eval \
  weight_sync_config.mode=none \
  rollout_model_config.model_name="Qwen3.5-397B-A17B" \
  rollout_model_config.model_id="Qwen/Qwen3.5-397B-A17B" \
  rollout_model_config.model_source="maxtext" \
  rollout_model_config.kwargs.maxtext_model_name="qwen3.5-397b-a17b" \
  tokenizer_config.tokenizer_path="Qwen/Qwen3.5-397B-A17B" \
  rollout_model_config.mesh.shape="(1,16)" \
  rollout_model_config.kwargs.float32_gate_logits=true \
  rollout_model_config.kwargs.float32_logits=true \
  rollout_config.max_prompt_length=8192 \
  rollout_config.total_generation_steps=57344 \
  rollout_config.top_p=0.95 \
  'rollout_config.eos_tokens="248046,248044"' \
  vllm_config.max_num_seqs=16 \
  vllm_config.max_num_batched_tokens=2048 \
  vllm_config.async_scheduling=true \
  vllm_config.hbm_utilization=0.84 \
  vllm_config.enable_prefix_caching=true \
  vllm_config.skip_jax_precompile=false \
  'vllm_config.engine_kwargs={"mamba_cache_mode":"align","block_size":256,"limit_mm_per_prompt":{"image":0,"video":0},"additional_config":{"sharding":{"sharding_strategy":{"expert_parallelism":16,"tensor_parallelism":1}},"custom_mamba_cache_multiplier":16,"maxtext_config":{"per_device_batch_size":0.0,"checkpoint_storage_concurrent_gb":64}}}' \
  eval_config.attempts_per_prompt=4 \
  eval_config.temperature=0.1 \
  agentic_grpo_config.max_turns=30 \
  agentic_grpo_config.episode_timeout=1800 \
  agentic_grpo_config.max_concurrency=16 \
  env_kwargs.max_steps=30 \
  env_kwargs.step_timeout=60 \
  env_kwargs.reward_timeout=60 \
  env_kwargs.use_agent_sandbox=true \
  cluster_config.rollout_replicas=8 \
  cluster_config.rpc_timeout_s=10800 \
  cluster_config.init_timeout_s=7200 \
  cluster_config.k8s.use_dynamic_slicing=true \
  cluster_config.k8s.cpu_machine="c3d-standard-60" \
  cluster_config.k8s.rollout.jobset_yaml="jobset.pathways.yaml" \
  cluster_config.k8s.rollout.tpu_slice="tpu7x:2x2x2" \
  cluster_config.pathways.rollout.persistence=true \
  cluster_config.roles.rollout.memory.limit="120G" \
  "cluster_config.pathways.proxy_extra_args=${ROLLOUT_LIBTPU}" \
  "cluster_config.roles.rollout.env.LIBTPU_INIT_ARGS=${ROLLOUT_LIBTPU}" \
  'cluster_config.roles.rollout.env.VLLM_TPU_USING_PATHWAYS="1"' \
  'cluster_config.roles.rollout.env.HF_HOME="/dev/shm/hf"' \
  'cluster_config.roles.rollout.env.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="1800"' \
  'cluster_config.roles.rollout.env.NUM_PRECOMPILE_WORKERS="8"' \
  'cluster_config.roles.rollout.env.ATTN_BUCKETIZED_NUM_REQS="true"' \
  'cluster_config.roles.rollout.env.ATTN_CUSTOM_NUM_REQS_BUCKETS="4"' \
  'cluster_config.roles.rollout.env.ONEHOT_MOE_PERMUTE_THRESHOLD="2048"' \
  'cluster_config.roles.rollout.env.VLLM_MOE_CHUNK_SIZE="256"' \
  'cluster_config.roles.rollout.env.TPU_MOE_SINGLE_SORT="1"' \
  'cluster_config.roles.rollout.env.TPU_MOE_ROUTER_TOPK="rowmax"' \
  'cluster_config.roles.rollout.env.TPU_MOE_LOWTOK="1"' \
  "$@"
