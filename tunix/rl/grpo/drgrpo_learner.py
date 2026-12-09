# Copyright 2025 Google LLC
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
"""Helper functions for GRPO Trainer."""

from tunix.rl import rl_learner
from tunix.rl.algo import algorithm_config as algo_config_lib
from tunix.rl.grpo import grpo_learner as grpo_learner_lib

TrainingInputT = rl_learner.TrainingInputT
RewardFn = rl_learner.RewardFn
MetricFn = rl_learner.MetricFn

# Re-export canonical DrGRPOConfig for backward compatibility.
DrGRPOConfig = algo_config_lib.DrGRPOConfig


class DrGRPOLearner(grpo_learner_lib.GrpoLearner[DrGRPOConfig]):
  """Dr. GRPO Learner."""
