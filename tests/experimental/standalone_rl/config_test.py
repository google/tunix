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
from typing import Any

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

  def test_launch_cerebro_dry_run_homogeneous_and_heterogeneous(self):
    env = {k: v for k, v in os.environ.items() if k != "USER"}

    def _render(*extra_args: str) -> dict[str, Any]:
      out = subprocess.check_output(
          [
              "bash",
              str(_BASE_DIR / "launch.sh"),
              "start",
              "--run-id=test-cb",
              "--dry-run",
              "--insecure-proxy",
              *extra_args,
          ],
          env=env,
          text=True,
      )
      yaml_lines = [
          line for line in out.splitlines() if not line.startswith("===")
      ]
      docs = list(yaml.safe_load_all("\n".join(yaml_lines)))
      self.assertLen(docs, 1)
      return docs[0]

    het = _render(
        "--mode=cerebro-disaggregated", "--recipe=mlperf_35b_128_v5p.yaml"
    )
    rjobs = {j["name"]: j for j in het["spec"]["replicatedJobs"]}
    self.assertCountEqual(["proc", "trainer-node", "rollout-node"], rjobs)
    self.assertEqual(1, rjobs["trainer-node"]["replicas"])
    self.assertEqual(
        16, rjobs["trainer-node"]["template"]["spec"]["completions"]
    )
    self.assertEqual(16, rjobs["rollout-node"]["replicas"])
    self.assertEqual(
        1, rjobs["rollout-node"]["template"]["spec"]["completions"]
    )
    proxy_args = rjobs["proc"]["template"]["spec"]["template"]["spec"][
        "initContainers"
    ][1]["args"]
    self.assertIn("--cerebro_expected_devices=128", proxy_args)
    self.assertIn("--xla_tpu_scoped_vmem_limit_kib=65536", proxy_args)
    self.assertEqual(
        {"operator": "All", "targetReplicatedJobs": ["proc"]},
        het["spec"]["successPolicy"],
    )

    hom = _render(
        "--mode=cerebro-disaggregated",
        "--recipe=mlperf_35b_128_v5p.yaml",
        "--slice-topology=2x2x1",
        "--slice-hosts=1",
        "--num-slices=5",
        "--trainer-slices=4",
    )
    hom_jobs = {j["name"]: j for j in hom["spec"]["replicatedJobs"]}
    self.assertCountEqual(["proc", "tpu-node"], hom_jobs)
    self.assertEqual(5, hom_jobs["tpu-node"]["replicas"])
    hom_proxy_args = hom_jobs["proc"]["template"]["spec"]["template"]["spec"][
        "initContainers"
    ][1]["args"]
    self.assertIn("--cerebro_expected_devices=20", hom_proxy_args)

    coloc = _render(
        "--mode=cerebro-colocated", "--recipe=qwen3_0.6b_openmath_v5p.yaml"
    )
    coloc_jobs = {j["name"]: j for j in coloc["spec"]["replicatedJobs"]}
    self.assertCountEqual(["proc", "tpu-node"], coloc_jobs)
    self.assertEqual(1, coloc_jobs["tpu-node"]["replicas"])

  @parameterized.named_parameters(
      dict(
          testcase_name="cerebro_disaggregated",
          mode="cerebro-disaggregated",
          expected_driver_module=(
              "tunix.experimental.standalone_rl.cerebro_driver"
          ),
      ),
      dict(
          testcase_name="cerebro_colocated",
          mode="cerebro-colocated",
          expected_driver_module=(
              "tunix.experimental.standalone_rl.cerebro_colocated_driver"
          ),
      ),
  )
  def test_launch_cerebro_dry_run_renders_driver_sandbox_env(
      self,
      mode: str,
      expected_driver_module: str,
  ):
    env = {k: v for k, v in os.environ.items() if k != "USER"}
    out = subprocess.check_output(
        [
            "bash",
            str(_BASE_DIR / "launch.sh"),
            "start",
            f"--mode={mode}",
            "--recipe=mlperf_35b_128_v5p.yaml",
            "--run-id=test-sa",
            "--namespace=team-ns",
            "--dry-run",
        ],
        env=env,
        text=True,
    )
    yaml_lines = [
        line for line in out.splitlines() if not line.startswith("===")
    ]
    docs = list(yaml.safe_load_all("\n".join(yaml_lines)))
    self.assertLen(docs, 1)
    drv_doc = docs[0]
    self.assertEqual("test-sa-drv", drv_doc["metadata"]["name"])
    self.assertEqual("team-ns", drv_doc["metadata"]["namespace"])
    driver_env = {
        e["name"]: e
        for e in drv_doc["spec"]["replicatedJobs"][0]["template"]["spec"][
            "template"
        ]["spec"]["containers"][0]["env"]
    }
    self.assertEqual("test-sa-drv", driver_env["ORCHESTRATOR_ID"]["value"])
    self.assertEqual("team-ns", driver_env["NAMESPACE"]["value"])
    self.assertEqual(
        expected_driver_module, driver_env["DRIVER_MODULE"]["value"]
    )

  def test_launch_cerebro_multislice_sets_exclusive_topology(self):
    env = {k: v for k, v in os.environ.items() if k != "USER"}
    out = subprocess.check_output(
        [
            "bash",
            str(_BASE_DIR / "launch.sh"),
            "start",
            "--mode=cerebro-disaggregated",
            "--recipe=mlperf_35b_128_v5p.yaml",
            "--run-id=test-sa",
            "--namespace=team-ns",
            "--slice-topology=4x4x4",
            "--slice-hosts=16",
            "--num-slices=2",
            "--trainer-slices=1",
            "--rollout-replicas=1",
            "--dry-run",
        ],
        env=env,
        text=True,
    )
    yaml_lines = [
        line for line in out.splitlines() if not line.startswith("===")
    ]
    doc = yaml.safe_load("\n".join(yaml_lines))
    worker_jobs = doc["spec"]["replicatedJobs"][1:]
    self.assertEqual(
        [j["name"] for j in worker_jobs], ["tpu-node", "tpu-node-1"]
    )
    for job in worker_jobs:
      self.assertEqual(1, job["replicas"])
      anti = job["template"]["spec"]["template"]["spec"]["affinity"][
          "podAntiAffinity"
      ]["requiredDuringSchedulingIgnoredDuringExecution"]
      self.assertLen(anti, 2)
      same_js = {
          e["key"]: e["values"]
          for e in anti[1]["labelSelector"]["matchExpressions"]
      }
      self.assertEqual(
          same_js["jobset.sigs.k8s.io/replicatedjob-name"],
          [job["name"], "proc"],
      )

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
