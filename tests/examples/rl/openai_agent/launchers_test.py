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

"""Dry-runs `openai_agent/launcher.sh` for RL_SESSION, eval, and serving."""

from __future__ import annotations

from absl.testing import absltest
from tunix.deployment.launch import launcher_testing
from tunix.deployment.launch import resolve_config
import yaml

_SCRIPT = "openai_agent/launcher.sh"
_MODULE = "tunix.examples.rl.openai_agent.openai_agent"


class LaunchersTest(launcher_testing.LauncherTestCase):

  def test_local_rl_session_dry_run_defaults(self):
    run = self.dry_run(_SCRIPT)
    for node in ("Trainer", "Rollout", "Orchestrator"):
      self.assertIn(f"{node} command:", run.stdout)
    self.assertNotIn("Inference command:", run.stdout)
    hp = run.resolve()
    config = hp.config
    self.assertEqual(config["cluster_config"]["target"], "local")
    self.assertEqual(config["data_module"], _MODULE)
    self.assertEqual(config["registry_module"], _MODULE)
    self.assertEqual(config["task_name"], "openai_tool_agent")
    self.assertEqual(config["env_class_path"], "")
    self.assertEqual(config["agent_class_path"], "")
    self.assertEqual(config["agent_kwargs"], {"max_tool_calls": 6})
    self.assertEqual(config["weight_sync_config"]["mode"], "raiden")
    self.assertTrue(config["weight_sync_config"]["in_flight_weight_updates"])
    openai_cfg = resolve_config.build_openai_server_config(hp)
    self.assertEqual(openai_cfg.mode.value, "rl_session")
    self.assertEqual(openai_cfg.runner_name, "openai_tool_agent")
    self.assertEqual(openai_cfg.model_profile, "qwen3")
    self.assertEqual(openai_cfg.max_turns, 8)
    self.assertEqual(openai_cfg.bind_host, "127.0.0.1")

  def test_local_eval_skips_trainer_and_keeps_in_flight_updates(self):
    run = self.dry_run(_SCRIPT, "run_mode=eval")
    self.assertNotIn("Trainer command:", run.stdout)
    self.assertIn("Rollout command:", run.stdout)
    self.assertIn("Orchestrator command:", run.stdout)
    config = run.resolve().config
    self.assertEqual(config["weight_sync_config"]["mode"], "none")
    self.assertTrue(config["weight_sync_config"]["in_flight_weight_updates"])
    self.assertEqual(config["eval_config"]["data_config"]["split"], "test")

  def test_k8s_stateless_eval_rollout_serving_dry_run(self):
    run = self.dry_run(
        _SCRIPT,
        "rollout",
        "cluster_config.target=k8s",
        "cluster_config.k8s.tunix_image=test-image",
        "openai_server_config.mode=stateless_eval",
        "weight_sync_config.mode=none",
    )
    self.assertIn("nodes.rollout.main", run.stdout)
    self.assertNotIn("nodes.trainer.main", run.stdout)
    self.assertNotIn("nodes.orchestrator.main", run.stdout)
    yaml_sections = run.stdout.split("\n---\n")[1:]
    self.assertNotEmpty(yaml_sections)
    for section in yaml_sections:
      self.assertNotEmpty(list(yaml.safe_load_all(section)))
    config = run.resolve().config
    self.assertEqual(config["openai_server_config"]["mode"], "stateless_eval")


if __name__ == "__main__":
  absltest.main()
