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

"""Dry-runs the OPD `launcher.sh` (local) and `k8s_launcher.sh` (GKE)."""

from __future__ import annotations

import pathlib
import urllib.parse

from absl.testing import absltest
from tunix.deployment.launch import launcher_testing
import yaml

_SCRIPT = "opd/launcher.sh"
_TEACHER = "opd_config.teacher_urls.default=http://teacher:8000"
_GSM8K = "tunix.examples.rl.math_gsm8k.gsm8k"
_K8S_SCRIPT = "opd/k8s_launcher.sh"
_K8S_IMAGE = "cluster_config.k8s.tunix_image=test-image"


class LaunchersTest(launcher_testing.LauncherTestCase):

  def test_local_dry_run_defaults(self):
    run = self.dry_run(_SCRIPT, _TEACHER)
    for node in ("Trainer", "Rollout", "Orchestrator"):
      self.assertIn(f"{node} command:", run.stdout)
    hp = run.resolve()
    config = hp.config
    self.assertEqual(config["cluster_config"]["target"], "local")
    self.assertEqual(config["data_module"], _GSM8K)
    self.assertEqual(config["registry_module"], _GSM8K)
    self.assertEqual(
        config["eval_config"]["data_config"],
        {"split": "test", "shuffle": False},
    )
    self.assertEqual(config["model_config"]["load_dtype"], "float32")
    self.assertEqual(
        config["actor_model_config"]["model_id"], "Qwen/Qwen3-0.6B"
    )
    self.assertEqual(
        config["tokenizer_config"]["tokenizer_path"], "Qwen/Qwen3-0.6B"
    )
    self.assertEqual(hp.parse_mesh_config("actor_model_config")[0], (1, 4))
    self.assertEqual(hp.parse_mesh_config("rollout_model_config")[0], (1, 4))
    self.assertEqual(config["batch_size"], 16)
    self.assertEqual(config["rl_training_config"]["mini_batch_size"], 16)
    self.assertEqual(config["agentic_grpo_config"]["num_generations"], 4)
    opd = config["opd_config"]
    self.assertTrue(opd["enabled"])
    self.assertEqual(
        (opd["coefficient"], opd["task_reward_coefficient"]), (1.0, 0.0)
    )
    self.assertEqual(opd["teacher_engine"], "vllm")
    self.assertEqual(opd["teacher_urls"], {"default": "http://teacher:8000"})
    self.assertEqual(opd["teacher_tokenizer_path"], "Qwen/Qwen3-8B")
    self.assertEqual(config["weight_sync_config"]["mode"], "raiden")

  def test_local_overrides_and_missing_teacher(self):
    hybrid = (
        self.dry_run(
            _SCRIPT, _TEACHER, "opd_config.task_reward_coefficient=0.5"
        )
        .resolve()
        .config
    )
    self.assertEqual(
        (
            hybrid["opd_config"]["coefficient"],
            hybrid["opd_config"]["task_reward_coefficient"],
        ),
        (1.0, 0.5),
    )
    # Omitting teacher_urls fails config validation.
    failed = self.run_launcher(_SCRIPT)
    self.assertNotEqual(failed.returncode, 0)
    self.assertIn("teacher_urls", failed.stderr)

  def test_local_eval_disables_opd_and_skips_the_trainer(self):
    run = self.dry_run(_SCRIPT, "run_mode=eval")
    self.assertNotIn("Trainer command:", run.stdout)
    self.assertIn("Rollout command:", run.stdout)
    config = run.resolve().config
    self.assertFalse(config["opd_config"]["enabled"])
    self.assertEqual(config["weight_sync_config"]["mode"], "none")

  def test_k8s_dry_run_matches_teacher_manifest(self):
    run = self.dry_run(_K8S_SCRIPT, _K8S_IMAGE)
    self.assertIn("kubectl delete jobset testuser-orch", run.stdout)
    self.assertIn(
        "override_config_file=tunix/examples/rl/opd/opd_gsm8k.yaml",
        run.stdout,
    )
    yaml_sections = run.stdout.split("\n---\n")[1:]
    self.assertNotEmpty(yaml_sections)
    for section in yaml_sections:
      self.assertNotEmpty(list(yaml.safe_load_all(section)))
    config = run.resolve().config
    cluster = config["cluster_config"]
    self.assertEqual(cluster["target"], "k8s")
    for role in ("trainer", "rollout"):
      self.assertEqual(cluster["k8s"][role]["jobset_yaml"], "jobset.tpu.yaml")
      self.assertEqual(cluster["k8s"][role]["tpu_slice"], "tpuv5:2x2x1")
    self.assertTrue(config["opd_config"]["enabled"])
    # User args override k8s_launcher.sh defaults.
    custom = (
        self.dry_run(
            _K8S_SCRIPT,
            _K8S_IMAGE,
            "opd_config.teacher_urls.default=http://custom:8001",
        )
        .resolve()
        .config
    )
    self.assertEqual(
        custom["opd_config"]["teacher_urls"]["default"], "http://custom:8001"
    )

    url = urllib.parse.urlsplit(
        config["opd_config"]["teacher_urls"]["default"]
    )
    manifest = pathlib.Path(self.base_dir, "opd", "k8s_teacher.yaml")
    service, jobset = (
        doc for doc in yaml.safe_load_all(manifest.read_text()) if doc
    )
    self.assertEqual((service["kind"], jobset["kind"]), ("Service", "JobSet"))
    self.assertEqual(url.hostname, service["metadata"]["name"])
    self.assertEqual(url.port, service["spec"]["ports"][0]["port"])
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]
    self.assertEqual(pod["metadata"]["labels"], service["spec"]["selector"])
    self.assertFalse(pod["spec"]["automountServiceAccountToken"])
    (container,) = pod["spec"]["containers"]
    self.assertEqual(
        {e["name"]: e["value"] for e in container["env"]}["MODEL_ID"],
        config["opd_config"]["teacher_tokenizer_path"],
    )


if __name__ == "__main__":
  absltest.main()
