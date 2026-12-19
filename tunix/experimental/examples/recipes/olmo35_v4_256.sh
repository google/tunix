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

# Launches the OLMo 3.5 72B DeepSWE RL recipe (`olmo35_v4_256.yaml`:
# 128 trainer + 16x8 rollout TPU v4 chips) on GKE through the shared launcher
# (`tunix/deployment/`). Pass per-run settings as `section.key=value`
# arguments; see `README.md`.

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${DIR}/../../../deployment/launch/launch.sh" \
  "override_config_file=${DIR}/olmo35_v4_256.yaml" \
  "$@"
