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

"""Datasets and task rewards for VLM RL recipes."""

from tunix.dist_rl.examples.vlm_rl.tasks.data import ImageSource
from tunix.dist_rl.examples.vlm_rl.tasks.data import VisionTask
from tunix.dist_rl.examples.vlm_rl.tasks.data import load_geo3k
from tunix.dist_rl.examples.vlm_rl.tasks.data import load_timelens
from tunix.dist_rl.examples.vlm_rl.tasks.data import open_image
from tunix.dist_rl.examples.vlm_rl.tasks.geo3k import CropObservation
from tunix.dist_rl.examples.vlm_rl.tasks.geo3k import Geo3kCropEnvironment
from tunix.dist_rl.examples.vlm_rl.tasks.geo3k import geo3k_prompt_text
from tunix.dist_rl.examples.vlm_rl.tasks.geo3k import geometry_reward
from tunix.dist_rl.examples.vlm_rl.tasks.timelens import temporal_reward

__all__ = [
    "CropObservation",
    "Geo3kCropEnvironment",
    "ImageSource",
    "VisionTask",
    "geo3k_prompt_text",
    "geometry_reward",
    "load_geo3k",
    "load_timelens",
    "open_image",
    "temporal_reward",
]
