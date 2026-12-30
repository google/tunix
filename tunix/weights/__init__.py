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

"""Engine-agnostic weight conversion and safetensors I/O utilities.

This leaf package is shared across SFT/RL checkpointing, `models/`,
`generate/`, `rl/rollout/`, `rl/weight_sync/`, and `experimental/torchtitan/`.
Do not eagerly import JAX, Flax, `models/`, `generate/`, or `rl/` at import
time (see TODO(b/599846230) to also move stdlib manifest helpers out of
`tunix.models.hf_mapping` into `tunix.weights`).
"""
