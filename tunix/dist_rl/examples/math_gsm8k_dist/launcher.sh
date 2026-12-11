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

# Launches the distributed GSM8K GRPO recipe on a single TPU host
# (`gsm8k.yaml` on top of `deployment/launch/base_dist_config.yaml`).
#
# Usage:
#   bash launcher.sh [--dry-run] [section.key=value ...]
# Evaluate on the test split (`eval_config` in `gsm8k.yaml`), without training:
#   bash launcher.sh run_mode=eval

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${DIR}/../../../deployment/launch/launch.sh" \
  "override_config_file=${DIR}/gsm8k.yaml" \
  "$@"
