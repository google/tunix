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

# Launches the distributed GSM8K GRPO recipe on GKE (JobSet /
# LeaderWorkerSet), layering the GKE cluster and mesh overrides below on top of
# `gsm8k.yaml`. `otel` / `stop-otel` deploy / delete the OpenTelemetry
# collector (see `deployment/launch/k8s.sh`).
#
# Usage:
#   bash k8s_launcher.sh [start|stop|orchestrator|trainer|rollout|otel|stop-otel] \
#     [--dry-run] [section.key=value ...]
# Evaluate on the test split (`eval_config` in `gsm8k.yaml`), without training:
#   bash k8s_launcher.sh start run_mode=eval

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Container image for the trainer/rollout pods. Override with
# `cluster_config.k8s.tunix_image=...` on the command line.
TUNIX_IMAGE=${TUNIX_IMAGE:-}

exec "${DIR}/../../../deployment/launch/launch.sh" \
  "override_config_file=${DIR}/gsm8k.yaml" \
  actor_model_config.mesh.shape="(16,1,1)" \
  actor_model_config.mesh.axis_names="('fsdp','tp','expert')" \
  rollout_model_config.mesh.shape="(1,16)" \
  rollout_model_config.mesh.axis_names="('fsdp','tp')" \
  cluster_config.target="k8s" \
  cluster_config.k8s.tunix_image="${TUNIX_IMAGE}" \
  cluster_config.roles.orchestrator.port=20000 \
  cluster_config.roles.rollout.port=20001 \
  cluster_config.roles.trainer.port=20002 \
  cluster_config.k8s.trainer.jobset_yaml="jobset.pathways.yaml" \
  cluster_config.k8s.trainer.tpu_slice="tpuv5e:4x4" \
  cluster_config.k8s.rollout.jobset_yaml="leaderworkerset.mcjax.ray.yaml" \
  cluster_config.k8s.rollout.tpu_slice="tpuv5e:4x4" \
  cluster_config.rollout_replicas=1 \
  "$@"
