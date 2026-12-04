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

# Stage 1C launcher for the Qwen3.8-2.4T-A95B 92-layer MoE data-plane benchmark
# on GKE TPU v7x:
# - Orchestrator: 1-host `tpu7x:2x2x1` CPU-only (`jobset.tpu.orchestrator.yaml`,
#   `JAX_PLATFORMS=cpu`, 224 vCPU / 960 GiB RAM / 2x200G NICs).
# - Mock Trainer: `jobset.tpu.yaml` (`tpu7x:2x2x1`, emulating 512c `FSDP=32`
#   packed-row geometry on a 200G-NIC host).
# - Mock Rollouts: 16 x `tpu7x:2x2x1` (`jobset.tpu.yaml`, emulating 32c
#   `DP=8, TP=8` geometry; scale via `cluster_config.rollout_replicas=24|32|64`).
#
# Usage (64k default):
#   bash qwen3p8_2p4t_k8s_launcher.sh [start|stop|orchestrator|trainer|rollout] \
#     [--dry-run] cluster_config.k8s.tunix_image=<IMAGE> [section.key=value ...]
#
# Usage (128k context stress test):
#   bash qwen3p8_2p4t_k8s_launcher.sh start \
#     cluster_config.k8s.tunix_image=<IMAGE> \
#     rollout_config.total_generation_steps=122880 \
#     rl_training_config.max_seq_tokens_per_device=131072 \
#     cluster_config.rollout_replicas=32

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Live GKE runs MUST pass `cluster_config.k8s.tunix_image=<IMAGE>` built from a
# commit that includes `tunix.dist_rl.benchmarks.data_plane`.
TUNIX_IMAGE=${TUNIX_IMAGE:-}

exec "${DIR}/../../launch/common/launch.sh" \
  "override_config_file=${DIR}/qwen3p8_2p4t_benchmark.yaml" \
  actor_model_config.mesh.shape="(32,1,2)" \
  actor_model_config.mesh.axis_names="('fsdp','tp','expert')" \
  rollout_model_config.mesh.shape="(8,8)" \
  rollout_model_config.mesh.axis_names="('fsdp','tp')" \
  cluster_config.target="k8s" \
  cluster_config.k8s.tunix_image="${TUNIX_IMAGE}" \
  cluster_config.k8s.use_dynamic_slicing=true \
  cluster_config.k8s.fail_fast=true \
  cluster_config.k8s.teardown_gang_on_exit=true \
  cluster_config.roles.orchestrator.port=20000 \
  cluster_config.roles.rollout.port=20001 \
  cluster_config.roles.trainer.port=20002 \
  cluster_config.roles.inference.port=20003 \
  cluster_config.k8s.orchestrator.jobset_yaml="jobset.tpu.orchestrator.yaml" \
  cluster_config.k8s.orchestrator.tpu_slice="tpu7x:2x2x1" \
  cluster_config.k8s.trainer.jobset_yaml="jobset.tpu.yaml" \
  cluster_config.k8s.trainer.tpu_slice="tpu7x:2x2x1" \
  cluster_config.k8s.rollout.jobset_yaml="jobset.tpu.yaml" \
  cluster_config.k8s.rollout.tpu_slice="tpu7x:2x2x1" \
  cluster_config.rollout_replicas=16 \
  "$@"
