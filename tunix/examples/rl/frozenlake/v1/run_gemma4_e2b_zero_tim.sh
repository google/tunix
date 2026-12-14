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

# Install dependencies if running outside an already-configured virtualenv:
#   pip install -e '.[tpu,frozenlake]'
#
# Runs Gemma 4 E2B FrozenLake GRPO with Zero-TIM enabled (Tokamax Splash
# Attention + vanilla_v2 paged rollout). Default topology targets an 8-chip TPU
# host with >=32 GiB/chip HBM, e.g. TPU v6e-8 (`(8,1)` FSDP actor, `dp=4, tp=2`
# rollout).

set -Eeuo pipefail
set -x

# Disable XLA excess-precision promotion so trainer and sampler match bit-for-bit.
export XLA_FLAGS="${XLA_FLAGS:+${XLA_FLAGS} }--xla_allow_excess_precision=false"

batch_size=${batch_size:-64}
num_batches=${num_batches:-5}

echo "Using parameters:"
echo "  Batch Size: $batch_size"
echo "  Num Batches: $num_batches"

python3 -m tunix.cli.grpo_main \
  tunix/cli/base_agentic_config.yaml \
  override_config_file=tunix/examples/rl/frozenlake/v1/configs/gemma4_e2b_zero_tim.yaml \
  batch_size="$batch_size" \
  rl_training_config.mini_batch_size="$batch_size" \
  num_batches="$num_batches" \
  "$@"
