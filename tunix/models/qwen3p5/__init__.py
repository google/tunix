# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3.5 API."""

from typing import Any
from tunix.models.qwen3p5 import mapping_vllm_jax
from tunix.models.qwen3p5 import model
from tunix.models.qwen3p5 import params

BACKEND_MAPPINGS: dict[str, Any] = {
    'vllm_jax': mapping_vllm_jax.VLLM_JAX_MAPPING,
    'vllm_jax_multimodal': mapping_vllm_jax.VLLM_JAX_MULTIMODAL_MAPPING,
}

__all__ = ['BACKEND_MAPPINGS', 'mapping_vllm_jax', 'model', 'params']
