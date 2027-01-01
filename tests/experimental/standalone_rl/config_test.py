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

import os
import pathlib
import subprocess

from absl.testing import absltest
from absl.testing import parameterized
from tunix.experimental.standalone_rl import config as config_lib
import yaml


# Do not call `.resolve()` so Blaze runfile symlinks stay in the runfiles tree.
_BASE_DIR = pathlib.Path(config_lib.__file__).parent


class ConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="qwen3_06b",
          recipe="qwen3_0.6b_openmath_v5p.yaml",
          expected_replicas=1,
          expected_routed=False,
          expected_packed_batch=4,
      ),
      dict(
          testcase_name="mlperf_35b",
          recipe="mlperf_35b_128_v5p.yaml",
          expected_replicas=16,
          expected_routed=True,
          expected_packed_batch=32,
      ),
  )
  def test_recipes_load_and_build_configs(
      self,
      recipe: str,
      expected_replicas: int,
      expected_routed: bool,
      expected_packed_batch: int,
  ):
    cfg = config_lib.load_config(_BASE_DIR / "recipes" / recipe)
    self.assertEqual(expected_replicas, cfg.rollout.replicas)
    self.assertEqual(expected_routed, cfg.rollout.return_routed_experts)
    self.assertFalse(cfg.model.trust_remote_code)
    grpo = config_lib.build_grpo_config(cfg)
    self.assertEqual(cfg.algo.num_generations, grpo.num_generations)
    assembler = config_lib.build_batch_assembler(cfg, pad_id=0)
    self.assertEqual(expected_packed_batch, assembler.batch_size)
    rollout_cfg = config_lib.build_rollout_worker_config(
        cfg, replica_index=0, eos_token_ids=[1]
    )
    self.assertEqual(
        cfg.weight_sync.in_flight_weight_updates, rollout_cfg.partial_rollout
    )

  def test_cli_overrides_and_validation(self):
    recipe = _BASE_DIR / "recipes" / "qwen3_0.6b_openmath_v5p.yaml"
    cfg = config_lib.load_config(
        recipe, overrides=["algo.max_steps=12", "rollout.replicas=2"]
    )
    self.assertEqual(12, cfg.algo.max_steps)
    self.assertEqual(2, cfg.rollout.replicas)
    with self.assertRaisesRegex(ValueError, "Unknown config key"):
      config_lib.load_config(recipe, overrides=["algo.nonexistent_flag=1"])
    with self.assertRaisesRegex(ValueError, "reward_mode"):
      config_lib.load_config(recipe, overrides=["algo.reward_mode=reward_fn"])
    with self.assertRaisesRegex(ValueError, "temperature"):
      config_lib.load_config(recipe, overrides=["rollout.temperature=0"])
    with self.assertRaisesRegex(ValueError, "train_micro_batch_size"):
      config_lib.load_config(
          recipe, overrides=["trainer.train_micro_batch_size=0"]
      )

  def test_forbidden_engine_kwargs_rejected(self):
    recipe = _BASE_DIR / "recipes" / "qwen3_0.6b_openmath_v5p.yaml"
    cfg = config_lib.load_config(
        recipe, overrides=["rollout.engine_kwargs.trust_remote_code=true"]
    )
    with self.assertRaisesRegex(ValueError, "reserved key"):
      config_lib.build_rollout_worker_config(
          cfg, replica_index=0, eos_token_ids=[1]
      )
    cfg_mt = config_lib.load_config(
        recipe,
        overrides=[
            "rollout.engine_kwargs.additional_config.maxtext_config.attention=foo"
        ],
    )
    with self.assertRaisesRegex(ValueError, "reserved key"):
      config_lib.build_rollout_worker_config(
          cfg_mt, replica_index=0, eos_token_ids=[1]
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="qwen3_06b_dry_run",
          recipe="qwen3_0.6b_openmath_v5p.yaml",
          expected_topology="2x2x1",
          expected_replicas=1,
      ),
      dict(
          testcase_name="mlperf_35b_dry_run",
          recipe="mlperf_35b_128_v5p.yaml",
          expected_topology="4x4x4",
          expected_replicas=16,
      ),
  )
  def test_launch_dry_run_renders_valid_jobset_yaml(
      self,
      recipe: str,
      expected_topology: str,
      expected_replicas: int,
  ):
    env = {k: v for k, v in os.environ.items() if k != "USER"}
    out = subprocess.check_output(
        [
            "bash",
            str(_BASE_DIR / "launch.sh"),
            "start",
            f"--recipe={recipe}",
            "--run-id=test-sa",
            "--dry-run",
        ],
        env=env,
        text=True,
    )
    # Strip the `=== ... ===` banner lines and parse both YAML documents.
    yaml_lines = [
        line for line in out.splitlines() if not line.startswith("===")
    ]
    docs = list(yaml.safe_load_all("\n".join(yaml_lines)))
    self.assertLen(docs, 2)
    drv_doc, roll_doc = docs
    self.assertEqual("test-sa-drv", drv_doc["metadata"]["name"])
    self.assertEqual("test-sa-roll", roll_doc["metadata"]["name"])
    self.assertEqual(
        expected_topology,
        drv_doc["spec"]["replicatedJobs"][1]["template"]["spec"]["template"][
            "spec"
        ]["nodeSelector"]["cloud.google.com/gke-tpu-topology"],
    )
    self.assertEqual(
        expected_replicas,
        roll_doc["spec"]["replicatedJobs"][0]["replicas"],
    )
    # Secrets must be referenced via secretKeyRef, never plaintext literals.
    driver_env = {
        e["name"]: e
        for e in drv_doc["spec"]["replicatedJobs"][0]["template"]["spec"][
            "template"
        ]["spec"]["containers"][0]["env"]
    }
    self.assertIn("valueFrom", driver_env["WANDB_API_KEY"])
    self.assertIn("valueFrom", driver_env["STANDALONE_RL_RPC_TOKEN"])

  def test_launch_rejects_invalid_k8s_run_id(self):
    proc = subprocess.run(
        [
            "bash",
            str(_BASE_DIR / "launch.sh"),
            "start",
            "--run-id=bad;rm -rf /",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertNotEqual(0, proc.returncode)
    self.assertIn("Invalid Kubernetes name", proc.stderr)


if __name__ == "__main__":
  absltest.main()
