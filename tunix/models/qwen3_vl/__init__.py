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

"""JAX/NNX Qwen3-VL and Qwen3.5 multimodal vision tower and media processor."""

from tunix.models.qwen3_vl import processor
from tunix.models.qwen3_vl import vision

Qwen3VisionConfig = vision.Qwen3VisionConfig
Qwen3VisionTower = vision.Qwen3VisionTower
load_vision_tower_from_safetensors = vision.load_vision_tower_from_safetensors
apply_interleaved_mrope = processor.apply_interleaved_mrope
compute_mrope_positions = processor.compute_mrope_positions
scatter_visual_embeddings = processor.scatter_visual_embeddings
add_deepstack_embeddings = processor.add_deepstack_embeddings
QwenVLMediaProcessor = processor.QwenVLMediaProcessor
VisionFeatureCache = processor.VisionFeatureCache
decode_video_frames_timelens = processor.decode_video_frames_timelens

__all__ = [
    "Qwen3VisionConfig",
    "Qwen3VisionTower",
    "load_vision_tower_from_safetensors",
    "apply_interleaved_mrope",
    "compute_mrope_positions",
    "QwenVLMediaProcessor",
    "VisionFeatureCache",
    "decode_video_frames_timelens",
]
