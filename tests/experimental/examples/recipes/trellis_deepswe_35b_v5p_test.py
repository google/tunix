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

"""Dry-run tests for `experimental/examples/recipes/trellis_deepswe_35b_v5p.sh`."""

from __future__ import annotations

import pathlib

from absl.testing import absltest
from tunix.dist_rl.launch.common import launcher_testing
from tunix.dist_rl.launch.common import resolve_config
import yaml

_RECIPE = (
    pathlib.Path(resolve_config.__file__).parents[3]
    / "experimental/examples/recipes/trellis_deepswe_35b_v5p.sh"
)


class TrellisDeepswe35bV5pRecipeTest(launcher_testing.LauncherTestCase):

  def test_resolves_and_renders_18_jobsets(self):
    run = self.dry_run(
        str(_RECIPE),
        "cluster_config.k8s.tunix_image=test-image",
        "actor_model_config.model_path=gs://test-bucket/ckpt",
        "data_config.dataset_path=gs://test-bucket/data",
    )
    cfg = run.resolve().config

    self.assertEqual(cfg["model_config"]["model_name"], "Qwen3.5-35B-A3B")
    self.assertEqual(cfg["model_config"]["model_source"], "maxtext")
    self.assertEqual(cfg["cluster_config"]["k8s"]["namespace"], "trellis")
    self.assertEqual(
        cfg["actor_model_config"]["model_path"], "gs://test-bucket/ckpt"
    )
    self.assertEqual(
        cfg["data_config"]["dataset_path"], "gs://test-bucket/data"
    )
    self.assertTrue(cfg["data_config"]["shuffle"])
    self.assertEqual(cfg["data_config"]["seed"], 1331187234)
    self.assertTrue(cfg["agentic_grpo_config"]["drop_zero_variance_groups"])
    self.assertEqual(cfg["agentic_grpo_config"]["sampler_is_threshold"], 5.0)
    self.assertEqual(cfg["agentic_grpo_config"]["sampler_rs"], "geometric")
    self.assertEqual(cfg["agentic_grpo_config"]["sampler_rs_min"], 0.98)
    self.assertEqual(cfg["agentic_grpo_config"]["sampler_rs_max"], 1.02)
    self.assertEqual(
        cfg["agentic_grpo_config"]["seq_logprob_error_threshold"], 3.5
    )
    self.assertEqual(cfg["agentic_grpo_config"]["max_turns"], 50)
    self.assertEqual(cfg["env_kwargs"]["max_steps"], 50)
    self.assertFalse(cfg["agentic_grpo_config"]["overlong_filter"])
    self.assertEqual(
        cfg["dist_training_config"]["maxtext_extra_config"][
            "decoder_layer_input"
        ],
        "device",
    )
    self.assertEqual(
        cfg["cluster_config"]["roles"]["rollout"]["env"][
            "OPENHANDS_MULTI_TOOL_CALLS"
        ],
        "true",
    )

    jobsets = {}
    for section in run.stdout.split("\n---\n")[1:]:
      for doc in yaml.safe_load_all(section):
        if doc and doc.get("kind") == "JobSet":
          jobsets[doc["metadata"]["name"]] = doc
    self.assertLen(jobsets, 18)
    self.assertContainsSubset(
        {"testuser-orch", "testuser-train", "testuser-roll-15"}, jobsets
    )

  def test_stop(self):
    run = self.dry_run(
        str(_RECIPE),
        "stop",
        "actor_model_config.model_path=gs://test-bucket/ckpt",
    )
    self.assertIn("kubectl delete jobset testuser-orch", run.stdout)


if __name__ == "__main__":
  absltest.main()
