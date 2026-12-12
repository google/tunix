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

set -Eeuo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  geo3k) base="geo3k.yaml"; config=() ;;
  geo3k-multi) base="geo3k.yaml"; config=("override_config_file=${dir}/geo3k_multi.yaml") ;;
  timelens) base="geo3k.yaml"; config=("override_config_file=${dir}/timelens.yaml") ;;
  avqa) base="avqa.yaml"; config=() ;;
  geo3k-qwen3-vl) base="geo3k_qwen3_vl.yaml"; config=() ;;
  geo3k-multi-qwen3-vl) base="geo3k_qwen3_vl.yaml"; config=("override_config_file=${dir}/geo3k_multi_qwen3_vl.yaml") ;;
  geo3k-qwen3.5) base="geo3k_qwen3_5.yaml"; config=() ;;
  geo3k-multi-qwen3.5) base="geo3k_qwen3_5.yaml"; config=("override_config_file=${dir}/geo3k_multi_qwen3_5.yaml") ;;
  timelens-qwen3.5) base="timelens_qwen3_5.yaml"; config=() ;;
  geo3k-sft)
    shift
    exec python3 -m tunix.dist_rl.examples.vlm_rl.sft_train --config "${dir}/geo3k_sft.yaml" "$@"
    ;;
  *)
    echo "Usage: $0 {geo3k|geo3k-multi|timelens|avqa|geo3k-qwen3-vl|geo3k-multi-qwen3-vl|geo3k-qwen3.5|geo3k-multi-qwen3.5|timelens-qwen3.5|geo3k-sft} [--dry-run] [section.key=value ...]" >&2
    exit 2
    ;;
esac
shift
exec bash "${dir}/../../launch/common/launch.sh" \
  "override_config_file=${dir}/${base}" ${config[@]+"${config[@]}"} "$@"
