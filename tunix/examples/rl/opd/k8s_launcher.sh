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

# Launches distributed on-policy distillation (OPD) on GSM8K on GKE TPU v5p,
# layering the GKE overrides below on top of `opd_gsm8k.yaml`: one single-host
# `tpuv5:2x2x1` slice each for the trainer and the rollout (Qwen3-0.6B, TP=4).
# Deploy the frozen Qwen3-8B teacher first with `k8s_teacher.yaml` in the same
# namespace; its Service `opd-teacher` is `opd_config.teacher_urls.default`
# (see README.md). `otel` / `stop-otel` deploy / delete the OpenTelemetry
# collector (see `deployment/launch/k8s.sh`).
#
# Usage:
#   bash k8s_launcher.sh [start|stop|orchestrator|trainer|rollout|otel|stop-otel] \
#     [--dry-run] [section.key=value ...]

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Container image for the trainer/rollout pods. Override with
# `cluster_config.k8s.tunix_image=...` on the command line.
TUNIX_IMAGE=${TUNIX_IMAGE:-}

exec "${DIR}/../../../deployment/launch/launch.sh" \
  "override_config_file=${DIR}/opd_gsm8k.yaml" \
  opd_config.teacher_urls.default="http://opd-teacher:8000" \
  cluster_config.target="k8s" \
  cluster_config.k8s.tunix_image="${TUNIX_IMAGE}" \
  cluster_config.roles.orchestrator.port=20000 \
  cluster_config.roles.rollout.port=20001 \
  cluster_config.roles.trainer.port=20002 \
  cluster_config.k8s.trainer.jobset_yaml="jobset.tpu.yaml" \
  cluster_config.k8s.trainer.tpu_slice="tpuv5:2x2x1" \
  cluster_config.k8s.rollout.jobset_yaml="jobset.tpu.yaml" \
  cluster_config.k8s.rollout.tpu_slice="tpuv5:2x2x1" \
  cluster_config.rollout_replicas=1 \
  "$@"
