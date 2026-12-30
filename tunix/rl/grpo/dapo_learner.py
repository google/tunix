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

from typing import Any, Dict, List, Sequence
from absl import logging
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl import rl_learner
from tunix.rl.algo import algorithm_config as algo_config_lib
from tunix.rl.grpo import grpo_learner as grpo_learner_lib
from tunix.utils import compat

TrainingInputT = rl_learner.TrainingInputT
RewardFn = rl_learner.RewardFn
MetricFn = rl_learner.MetricFn

# Re-export the canonical `DAPOConfig` for backward compatibility.
DAPOConfig = algo_config_lib.DAPOConfig


def reward_shaping(
    prompts: List[str],
    completions: List[str],
    mode: rl_engine_lib.Mode,
    overlong_buffer: Dict[str, Any] | None = None,
    **kwargs,
) -> List[float]:
  """Reward shaping function for DAPO."""
  del prompts, mode, kwargs
  if overlong_buffer is None:
    raise ValueError("reward_shaping is called but with empty overlong_buffer.")

  overlong_buffer_length = overlong_buffer["overlong_buffer_length"]
  overlong_buffer_penalty = overlong_buffer["overlong_buffer_penalty"]
  max_response_length = overlong_buffer["max_response_length"]

  expected_response_length = max_response_length - overlong_buffer_length
  scores = []
  for completion in completions:
    output_length = len(completion)
    exceed_length = output_length - expected_response_length
    overlong_reward = min(
        -exceed_length / overlong_buffer_length * overlong_buffer_penalty, 0
    )
    scores.append(overlong_reward)
  return scores


class DAPOLearner(grpo_learner_lib.GrpoLearner[DAPOConfig]):
  """DAPO learner."""

  _allow_unimplemented_drop_zero_variance: bool = True

  @compat.alias_init_param("rl_cluster", "rl_engine")
  def __init__(
      self,
      rl_engine: rl_engine_lib.RLEngine,
      algo_config: DAPOConfig,
      reward_fns: RewardFn | List[RewardFn],
      metric_fns: Sequence[MetricFn] | None = None,
      data_shuffle_seed: int | None = None,
  ):
    """Initializes the `DAPOLearner`."""
    if algo_config.drop_zero_variance_groups:
      logging.warning(
          "DAPOConfig.drop_zero_variance_groups=True is not yet implemented in"
          " non-distributed DAPOLearner and will have no effect; use"
          " distributed StandardRLProgram to drop zero-variance groups."
      )
    reward_fns = (
        [reward_fns]
        if not isinstance(reward_fns, Sequence)
        else list(reward_fns)
    )
    if algo_config.overlong_buffer and algo_config.overlong_buffer["enable"]:
      reward_fns.append(reward_shaping)
    super().__init__(
        rl_engine=rl_engine,
        algo_config=algo_config,
        reward_fns=reward_fns,
        metric_fns=metric_fns,
        data_shuffle_seed=data_shuffle_seed,
    )
