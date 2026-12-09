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

"""Unit tests for RL Trainer."""

from absl.testing import absltest
from flax import nnx
import numpy as np
import optax
from tunix.rl import trainer as rl_trainer
from tunix.rl.common import train_common as common
from tunix.sft import peft_trainer


class TrainerTest(absltest.TestCase):

  def test_with_rl_metrics_to_log_accepts_mapping_and_copies_defensively(self):
    trainer = rl_trainer.Trainer(
        model=nnx.Linear(2, 2, rngs=nnx.Rngs(0)),
        optimizer=optax.sgd(1e-3),
        training_config=peft_trainer.TrainingConfig(
            eval_every_n_steps=1,
            max_steps=1,
        ),
        custom_checkpoint_metadata_fn=dict,
    )

    trainer.with_rl_metrics_to_log(common.ROLLOUT_CORR_METRICS)
    self.assertIsInstance(trainer.rl_metrics_to_log, dict)
    self.assertEqual(
        trainer.rl_metrics_to_log, dict(common.ROLLOUT_CORR_METRICS)
    )
    trainer.rl_metrics_to_log["extra"] = np.mean
    self.assertNotIn("extra", common.ROLLOUT_CORR_METRICS)
    with self.assertRaises(TypeError):
      common.ROLLOUT_CORR_METRICS["extra"] = np.mean  # type: ignore[index]

    caller_metrics: dict[str, common.MetricReducer] = {
        "kl": common.mean_of_means,
    }
    trainer.with_rl_metrics_to_log(caller_metrics)
    caller_metrics["kl"] = np.max
    self.assertIs(trainer.rl_metrics_to_log["kl"], common.mean_of_means)


if __name__ == "__main__":
  absltest.main()
