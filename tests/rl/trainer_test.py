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

import warnings

from absl.testing import absltest
from flax import nnx
import jax.numpy as jnp
import numpy as np
import optax
from tunix.rl import trainer as rl_trainer
from tunix.rl.common import train_common as common
from tunix.sft import peft_trainer
from tunix.sft import utils as sft_utils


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

  def test_loss_output_honors_scalar_reducers_without_double_buffering(self):
    trainer = rl_trainer.Trainer(
        model=nnx.Linear(2, 2, rngs=nnx.Rngs(0)),
        optimizer=optax.sgd(1e-3),
        training_config=peft_trainer.TrainingConfig(
            eval_every_n_steps=100,
            max_steps=10,
        ),
        custom_checkpoint_metadata_fn=dict,
    )
    trainer.with_rl_metrics_to_log({
        "kl": common.mean_of_means,
        **common.ROLLOUT_CORR_METRICS,
    })

    kl_wm = sft_utils.WeightedMetric(jnp.array(2.0), jnp.array(4.0))
    self.assertIs(
        trainer._aux_metric_reducer("kl", kl_wm),
        sft_utils.weighted_metric_mean,
    )
    self.assertIs(
        trainer._aux_metric_reducer(
            "rollout_corr/seq_error_masked_count", jnp.array(1.0)
        ),
        np.sum,
    )
    self.assertIs(
        trainer._aux_metric_reducer("is_ratio/min", jnp.array(0.5)),
        np.nanmin,
    )

    # Simulate 2 LossOutput microbatches followed by _post_process_train_step:
    # values must not be appended twice.
    buf = None
    for masked_count, is_min in ((1.0, 0.8), (2.0, np.nan)):
      aux = {
          "kl": kl_wm,
          "rollout_corr/seq_error_masked_count": jnp.array(masked_count),
          "is_ratio/min": jnp.array(is_min, dtype=jnp.float32),
      }
      buf = trainer._buffer_metrics(
          buf,
          loss=sft_utils.WeightedMetric(jnp.array(1.0), jnp.array(1.0)),
          step=0,
          additional_metrics={
              name: (metric, trainer._aux_metric_reducer(name, metric))
              for name, metric in aux.items()
          },
      )
      trainer._buffered_train_metrics = buf
      trainer._post_process_train_step(aux)

    assert buf is not None
    self.assertLen(buf.additional_metrics["kl"][0], 2)
    self.assertLen(
        buf.additional_metrics["rollout_corr/seq_error_masked_count"][0], 2
    )
    self.assertLen(buf.additional_metrics["is_ratio/min"][0], 2)

    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      trainer._write_metrics(buf)

    self.assertEmpty(
        [w for w in caught if issubclass(w.category, RuntimeWarning)]
    )
    metrics_logger = trainer.metrics_logger
    assert metrics_logger is not None
    self.assertAlmostEqual(
        metrics_logger.get_metric(
            "rollout_corr", "seq_error_masked_count", "train"
        ),
        3.0,
        places=5,
    )
    self.assertAlmostEqual(
        metrics_logger.get_metric("", "is_ratio/min", "train"),
        0.8,
        places=5,
    )

    # All-NaN step omits is_ratio/min without RuntimeWarning.
    all_nan_buf = peft_trainer.MetricsBuffer(
        step=1,
        losses=[jnp.array(1.0)],
        additional_metrics={
            "is_ratio/min": (
                [jnp.array(np.nan, dtype=jnp.float32)],
                np.nanmin,
            ),
        },
    )
    trainer._buffered_train_metrics = all_nan_buf
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      trainer._post_process_train_step(
          {"is_ratio/min": jnp.array(np.nan, dtype=jnp.float32)}
      )
      trainer._write_metrics(all_nan_buf)

    self.assertEmpty(
        [w for w in caught if issubclass(w.category, RuntimeWarning)]
    )
    self.assertAlmostEqual(
        metrics_logger.get_metric("", "is_ratio/min", "train"),
        0.8,
        places=5,
    )


if __name__ == "__main__":
  absltest.main()
