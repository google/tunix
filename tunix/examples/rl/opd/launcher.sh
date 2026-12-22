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

# Launches distributed on-policy distillation (OPD) on GSM8K on a single TPU
# host (`opd_gsm8k.yaml` on top of `deployment/launch/base_dist_config.yaml`):
# a Qwen3-0.6B student trained against a frozen Qwen3-8B teacher served by
# vLLM. See README.md.
#
# Usage:
#   bash launcher.sh opd_config.teacher_urls.default=http://teacher-host:8000 \
#     [--dry-run] [section.key=value ...]

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${DIR}/../../../deployment/launch/launch.sh" \
  "override_config_file=${DIR}/opd_gsm8k.yaml" \
  "$@"
