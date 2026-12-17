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

# Launches the MLPerf 35B DeepSWE recipe (`mlperf_35b_128_v5p.sh`) with
# multi-round Reinforce-Ada adaptive sampling enabled (round schedule
# `[8, 8, 16]`, trained group size `G=16`, `min_per_class=1`).
#
# Trailing arguments override these defaults; for example, pass
# `agentic_grpo_config.adaptive_sampling_round_sizes='[16,16]'` early in
# training to avoid the round-0-to-1 barrier on prompts that succeed within 16
# rollouts, or `agentic_grpo_config.adaptive_sampling_min_per_class=8` for
# Reinforce-Ada-balance. Accepts `start`, `stop`, and `--dry-run`; see
# `README.md`.

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${DIR}/mlperf_35b_128_v5p.sh" \
  "agentic_grpo_config.drop_zero_variance_groups=true" \
  "agentic_grpo_config.adaptive_sampling_round_sizes=[8,8,16]" \
  "agentic_grpo_config.adaptive_sampling_min_per_class=1" \
  "$@"
