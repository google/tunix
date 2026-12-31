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

"""Unit tests for distributed RL `resolve_config` built on `HyperParameters`."""

from __future__ import annotations

import json
import os
import re
import subprocess
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import omegaconf
from tunix.cli import config as cli_config
from tunix.common import datatypes as common_datatypes
from tunix.deployment.launch import resolve_config
from tunix.rl.common import execution_target
from tunix.rl.common import gcs_cache


class ResolveConfigTest(parameterized.TestCase):

  def test_rejects_program_name_or_base_yaml(self):
    for argv in (
        ["resolve_config", "batch_size=8"],
        [str(resolve_config.DEFAULT_BASE_CONFIG_PATH), "batch_size=8"],
        ["batch_size=8", "bare_token"],
    ):
      with self.subTest(argv=argv):
        with self.assertRaisesRegex(ValueError, "no program name"):
          resolve_config.initialize(argv)

  def test_main_drops_program_name(self):
    with mock.patch("sys.stdout") as stdout:
      self.assertEqual(
          resolve_config.main(["any_prog", "cluster_config.run_id=main_run"]),
          0,
      )
    rendered = "".join(c.args[0] for c in stdout.write.call_args_list)
    self.assertIn("export RUN_ID=main_run\n", rendered)

  def test_main_requires_program_name(self):
    for argv in ([], ["cluster_config.run_id=main_run"]):
      with self.subTest(argv=argv):
        with self.assertRaisesRegex(ValueError, "must start with the program"):
          resolve_config.main(argv)

  def test_subclasses_hyperparameters_and_matches_launcher_defaults(self):
    hp = resolve_config.initialize([])
    self.assertIsInstance(hp, cli_config.HyperParameters)
    self.assertEqual(hp.config["model_config"]["model_name"], "Qwen3-1.7B")
    self.assertEqual(hp.config["model_config"]["model_id"], "Qwen/Qwen3-1.7B")
    self.assertEqual(hp.config["model_config"]["dtype"], "float32")
    self.assertEqual(hp.config["model_config"]["load_dtype"], "float32")
    self.assertEqual(hp.config["model_config"]["mesh"]["shape"], "(1,2)")
    self.assertEqual(
        hp.config["model_config"]["mesh"]["axis_names"], "('fsdp','tp')"
    )
    self.assertEqual(hp.config["batch_size"], 4)
    self.assertEqual(hp.config["rl_training_config"]["mini_batch_size"], 4)
    self.assertEqual(hp.config["rl_training_config"]["max_steps"], 1)
    self.assertEqual(hp.config["rollout_config"]["max_prompt_length"], 1024)
    self.assertEqual(
        hp.config["rollout_config"]["total_generation_steps"], 1024
    )
    self.assertEqual(hp.config["agentic_grpo_config"]["num_generations"], 8)
    self.assertEqual(hp.config["agentic_grpo_config"]["beta"], 0.0)
    self.assertEqual(hp.config["agentic_grpo_config"]["epsilon"], 0.2)
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "none")
    self.assertEqual(
        hp.config["cluster_config"]["local"]["trainer_devices"], "0,1"
    )
    self.assertEqual(
        hp.config["cluster_config"]["local"]["rollout_devices"], "2,3"
    )
    # The default beta is 0, so no reference inference node is started.
    self.assertFalse(hp.config["cluster_config"]["run_inference_node"])

  def test_model_config_inheritance_and_role_specific_override(self):
    hp = resolve_config.initialize([
        "model_config.model_name=Qwen3-0.6B",
        "model_config.model_id=Qwen/Qwen3-0.6B",
        "model_config.dtype=bfloat16",
        "model_config.load_dtype=bfloat16",
        "actor_model_config.dtype=float32",
        "model_config.mesh.shape=(2,2)",
        "rollout_model_config.mesh.shape=(1,4)",
        "agentic_grpo_config.beta=0.0",
    ])
    self.assertEqual(
        hp.config["actor_model_config"]["model_name"], "Qwen3-0.6B"
    )
    self.assertEqual(
        hp.config["rollout_model_config"]["model_name"], "Qwen3-0.6B"
    )
    self.assertEqual(hp.config["actor_model_config"]["dtype"], "float32")
    self.assertEqual(hp.config["rollout_model_config"]["dtype"], "bfloat16")
    self.assertEqual(
        hp.mesh_axes("actor_model_config"),
        {"fsdp": 2, "tp": 2, "expert": 1, "dp": 1},
    )
    self.assertEqual(
        hp.mesh_axes("rollout_model_config"),
        {"fsdp": 1, "tp": 4, "expert": 1, "dp": 1},
    )
    self.assertFalse(hp.config["cluster_config"]["run_inference_node"])

  def test_override_config_file_merges_and_cli_wins(self):
    tmp_dir = self.create_tempdir()
    recipe_yaml = tmp_dir.create_file(
        "gsm8k_verl.yaml",
        """\
model_config:
  model_name: "Qwen3-4B"
  model_id: "Qwen/Qwen3-4B"
  dtype: "bfloat16"
batch_size: 8
rl_training_config:
  mini_batch_size: 4
  max_steps: 20
weight_sync_config:
  mode: "raiden"
""",
    )
    hp = resolve_config.initialize([
        f"override_config_file={recipe_yaml.full_path}",
        "rl_training_config.max_steps=5",
    ])
    self.assertEqual(hp.config["actor_model_config"]["model_name"], "Qwen3-4B")
    self.assertEqual(hp.config["batch_size"], 8)
    self.assertEqual(hp.config["rl_training_config"]["mini_batch_size"], 4)
    self.assertEqual(hp.config["rl_training_config"]["max_steps"], 5)
    # Sibling keys in rl_training_config are preserved (not wiped).
    self.assertEqual(
        hp.config["rl_training_config"]["train_micro_batch_size"], 1
    )
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "raiden")

  def test_tokenizer_uses_base_cli_validation(self):
    # A Hugging Face hub id or local path works without HF_TOKEN.
    env_without_token = {
        k: v for k, v in os.environ.items() if k != "HF_TOKEN"
    }
    with mock.patch.dict(os.environ, env_without_token, clear=True):
      hp_hub = resolve_config.initialize([])
      self.assertEqual(
          hp_hub.config["tokenizer_config"]["tokenizer_path"],
          "Qwen/Qwen3-1.7B",
      )
      hp = resolve_config.initialize(
          ["tokenizer_config.tokenizer_path=/tmp/models/qwen"]
      )
    self.assertEqual(
        hp.config["tokenizer_config"]["tokenizer_path"], "/tmp/models/qwen"
    )
    with self.assertRaisesRegex(
        ValueError, "tokenizer_path must be specified"
    ):
      resolve_config.initialize(["tokenizer_config.tokenizer_path="])
    with self.assertRaisesRegex(ValueError, "tokenizer_type"):
      resolve_config.initialize(["tokenizer_config.tokenizer_type=bpe"])

  def test_unknown_key_fails_loud(self):
    with self.assertRaisesRegex(
        ValueError, "rl_training_config.nonexistent_flag"
    ):
      resolve_config.initialize(["rl_training_config.nonexistent_flag=123"])

  def test_run_inference_node_defaults_to_kl_penalty(self):
    cluster = resolve_config.initialize([]).config["cluster_config"]
    self.assertFalse(cluster["run_inference_node"])
    kl_penalty = "agentic_grpo_config.beta=0.04"
    cluster = resolve_config.initialize([kl_penalty]).config["cluster_config"]
    self.assertTrue(cluster["run_inference_node"])
    # A reference worker started separately registers through discovery; there
    # is no address to configure.
    cluster = resolve_config.initialize(
        [kl_penalty, "cluster_config.run_inference_node=false"]
    ).config["cluster_config"]
    self.assertFalse(cluster["run_inference_node"])
    with self.assertRaisesRegex(ValueError, "cluster_config.inference_addr"):
      resolve_config.initialize(["cluster_config.inference_addr=host:20002"])

  def test_artifact_root_and_model_download_path_defaults(self):
    local = resolve_config.initialize([
        "cluster_config.artifact_root=artifacts/my_task",
        "model_config.model_name=Qwen3-0.6B",
    ])
    root = resolve_config.REPO_ROOT / "artifacts" / "my_task"
    self.assertEqual(local.config["cluster_config"]["artifact_root"], str(root))
    self.assertEqual(
        local.config["actor_model_config"]["model_download_path"],
        str(root / "models" / "Qwen3-0.6B"),
    )

    k8s = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.artifact_root=artifacts/my_task",
        "agentic_grpo_config.beta=0.0",
    ])
    self.assertEqual(
        k8s.config["cluster_config"]["artifact_root"], "artifacts/my_task"
    )
    self.assertEqual(
        k8s.config["rollout_model_config"]["model_download_path"],
        "artifacts/my_task/models/Qwen3-1.7B",
    )

    with self.assertRaisesRegex(ValueError, "artifact_root must not be empty"):
      resolve_config.initialize(["cluster_config.artifact_root="])

  def test_artifact_root_rejects_uris(self):
    # `pathlib` would turn the URI into the relative path `gs:/bucket/run`.
    for target in ("local", "k8s", "external"):
      with self.subTest(target=target):
        with self.assertRaisesRegex(
            ValueError,
            "cluster_config.artifact_root must be a filesystem path, got"
            " 'gs://bucket/run'",
        ):
          resolve_config.initialize([
              f"cluster_config.target={target}",
              "agentic_grpo_config.beta=0.0",
              "cluster_config.artifact_root=gs://bucket/run",
          ])

  def test_output_paths_can_be_uris(self):
    hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "rl_training_config.checkpoint_root_directory=gs://bucket/ckpt",
        "rl_training_config.metrics_logging_options.log_dir=gs://bucket/logs",
        "trajectory_store_config.enable=true",
        "trajectory_store_config.dir=gs://bucket/store",
    ])
    rl_train = hp.config_mapping("rl_training_config")
    self.assertEqual(rl_train["checkpoint_root_directory"], "gs://bucket/ckpt")
    self.assertEqual(
        rl_train["metrics_logging_options"]["log_dir"], "gs://bucket/logs"
    )
    self.assertEqual(
        hp.config_mapping("trajectory_store_config")["dir"], "gs://bucket/store"
    )

  def test_null_sandbox_namespace_follows_the_gke_namespace(self):
    hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.k8s.namespace=team-ns",
        "kubernetes_config.namespace=null",
    ])
    self.assertEqual(hp.config["kubernetes_config"]["namespace"], "team-ns")
    self.assertIn(
        "export SANDBOX_NAMESPACE=team-ns",
        resolve_config.render_bash_exports(hp),
    )
    # An explicit sandbox namespace wins.
    hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.k8s.namespace=team-ns",
        "kubernetes_config.namespace=swe-ns",
    ])
    self.assertEqual(hp.config["kubernetes_config"]["namespace"], "swe-ns")
    with self.assertRaisesRegex(ValueError, "needs cluster_config.target=k8s"):
      resolve_config.initialize(["kubernetes_config.namespace=null"])

  def test_file_trajectory_store_dir_defaults_under_artifact_root(self):
    hp = resolve_config.initialize([
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run",
        "trajectory_store_config.enable=true",
    ])
    self.assertEqual(
        hp.config_mapping("trajectory_store_config")["dir"],
        "/artifacts/run/trajectory_store",
    )
    hp = resolve_config.initialize([
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run",
        "trajectory_store_config.dir=/stores/run",
    ])
    self.assertEqual(
        hp.config_mapping("trajectory_store_config")["dir"], "/stores/run"
    )

  def test_cluster_target_choices(self):
    with self.assertRaisesRegex(
        ValueError,
        r"cluster_config.target must be one of \('local', 'k8s', 'external'\),"
        r" got 'borg'",
    ):
      resolve_config.initialize(["cluster_config.target=borg"])

  def test_external_target_requires_an_absolute_artifact_root(self):
    cluster = resolve_config.initialize([
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run_1",
        "agentic_grpo_config.beta=0.04",
    ]).config_mapping("cluster_config")
    self.assertEqual(cluster["target"], "external")
    # Never joined to the repo root.
    self.assertEqual(cluster["artifact_root"], "/artifacts/run_1")
    # Only `target: k8s` rejects a reference worker.
    self.assertTrue(cluster["run_inference_node"])
    # Each process would resolve a relative root against its own working
    # directory, including the base config's.
    for overrides in (["cluster_config.artifact_root=artifacts/run_1"], []):
      with self.subTest(overrides=overrides):
        with self.assertRaisesRegex(
            ValueError,
            "cluster_config.target=external requires an absolute"
            " cluster_config.artifact_root",
        ):
          resolve_config.initialize(
              ["cluster_config.target=external", *overrides]
          )

  def test_rollout_replicas(self):
    k8s = ("cluster_config.target=k8s", "agentic_grpo_config.beta=0.0")
    external = (
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run",
    )

    def replicas(*overrides: str) -> object:
      cluster = resolve_config.initialize(list(overrides)).config_mapping(
          "cluster_config"
      )
      return cluster["rollout_replicas"]

    self.assertEqual(replicas(), 1)
    self.assertEqual(replicas(*k8s, "cluster_config.rollout_replicas=2"), 2)
    self.assertEqual(
        replicas(*external, "cluster_config.rollout_replicas=16"), 16
    )
    # `local.sh` starts one rollout.
    with self.assertRaisesRegex(
        ValueError, "cluster_config.rollout_replicas must be 1, got 2"
    ):
      replicas("cluster_config.rollout_replicas=2")
    for value in ("0", "-1", "1.5", "two", "true"):
      with self.subTest(value=value):
        with self.assertRaisesRegex(
            ValueError, "cluster_config.rollout_replicas must be an int >= 1"
        ):
          replicas(*k8s, f"cluster_config.rollout_replicas={value}")
    # The k8s-only key it replaces is unknown now.
    with self.assertRaisesRegex(
        ValueError,
        "Unknown configuration key 'cluster_config.k8s.rollout.replicas'",
    ):
      replicas(*k8s, "cluster_config.k8s.rollout.replicas=2")
    # `k8s.sh` deploys `ROLLOUT_REPLICAS` rollouts.
    exports = resolve_config.render_bash_exports(
        resolve_config.initialize([*k8s, "cluster_config.rollout_replicas=2"])
    )
    self.assertIn("export ROLLOUT_REPLICAS=2\n", exports)
    self.assertNotIn("K8S_ROLLOUT_REPLICAS", exports)

  def test_startup_min_rollout_replicas(self):
    k8s = ("cluster_config.target=k8s", "agentic_grpo_config.beta=0.0")
    external = (
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run",
    )

    def min_replicas(*overrides: str) -> object:
      cluster = resolve_config.initialize(list(overrides)).config_mapping(
          "cluster_config"
      )
      return cluster["startup_min_rollout_replicas"]

    self.assertIsNone(min_replicas())
    self.assertEqual(
        min_replicas("cluster_config.startup_min_rollout_replicas=1"), 1
    )
    self.assertIsNone(
        min_replicas(
            *k8s,
            "cluster_config.rollout_replicas=4",
            "cluster_config.startup_min_rollout_replicas=null",
        )
    )
    self.assertEqual(
        min_replicas(
            *k8s,
            "cluster_config.rollout_replicas=4",
            "cluster_config.startup_min_rollout_replicas=2",
        ),
        2,
    )
    self.assertEqual(
        min_replicas(
            *k8s,
            "cluster_config.rollout_replicas=4",
            "cluster_config.startup_min_rollout_replicas=4",
        ),
        4,
    )
    self.assertEqual(
        min_replicas(
            *external,
            "cluster_config.rollout_replicas=16",
            "cluster_config.startup_min_rollout_replicas=4",
        ),
        4,
    )
    for value in ("0", "-1", "1.5", "two", "true", "false"):
      with self.subTest(value=value):
        with self.assertRaisesRegex(
            ValueError,
            "cluster_config.startup_min_rollout_replicas must be null or an"
            " int >= 1",
        ):
          min_replicas(
              *k8s,
              "cluster_config.rollout_replicas=4",
              f"cluster_config.startup_min_rollout_replicas={value}",
          )
    with self.assertRaisesRegex(
        ValueError,
        r"cluster_config\.startup_min_rollout_replicas \(3\) must be <="
        r" cluster_config\.rollout_replicas \(2\)",
    ):
      min_replicas(
          *k8s,
          "cluster_config.rollout_replicas=2",
          "cluster_config.startup_min_rollout_replicas=3",
      )
    with self.assertRaisesRegex(
        ValueError,
        r"cluster_config\.startup_min_rollout_replicas \(2\) must be <="
        r" cluster_config\.rollout_replicas \(1\)",
    ):
      min_replicas("cluster_config.startup_min_rollout_replicas=2")
    with self.assertRaisesRegex(
        ValueError,
        r"cluster_config\.min_rollout_replicas.*renamed to"
        r" cluster_config\.startup_min_rollout_replicas",
    ):
      resolve_config.initialize(["cluster_config.min_rollout_replicas=1"])
    exports = resolve_config.render_bash_exports(
        resolve_config.initialize([
            *k8s,
            "cluster_config.rollout_replicas=4",
            "cluster_config.startup_min_rollout_replicas=2",
        ])
    )
    self.assertIn("export ROLLOUT_REPLICAS=4\n", exports)
    self.assertNotIn("MIN_ROLLOUT_REPLICAS", exports)

  def test_output_dirs_default_under_artifact_root(self):
    def output_dirs(*overrides: str) -> tuple[object, object]:
      rl_train = resolve_config.initialize(list(overrides)).config_mapping(
          "rl_training_config"
      )
      return (
          rl_train["checkpoint_root_directory"],
          rl_train["metrics_logging_options"]["log_dir"],
      )

    root = resolve_config.REPO_ROOT / "artifacts" / "my_task"
    self.assertEqual(
        output_dirs("cluster_config.artifact_root=artifacts/my_task"),
        (str(root / "checkpoints"), str(root / "metrics")),
    )
    # A relative k8s root stays relative to the container working directory.
    self.assertEqual(
        output_dirs(
            "cluster_config.target=k8s",
            "agentic_grpo_config.beta=0.0",
            "cluster_config.artifact_root=artifacts/my_task",
        ),
        ("artifacts/my_task/checkpoints", "artifacts/my_task/metrics"),
    )
    self.assertEqual(
        output_dirs(
            "cluster_config.target=external",
            "cluster_config.artifact_root=/artifacts/run_1",
        ),
        ("/artifacts/run_1/checkpoints", "/artifacts/run_1/metrics"),
    )
    # Explicit directories are kept.
    self.assertEqual(
        output_dirs(
            "rl_training_config.checkpoint_root_directory=/ckpt",
            "rl_training_config.metrics_logging_options.log_dir=/logs",
        ),
        ("/ckpt", "/logs"),
    )
    # Null metrics logging options log no metrics; nothing is derived.
    rl_train = resolve_config.initialize(
        ["rl_training_config.metrics_logging_options=null"]
    ).config_mapping("rl_training_config")
    self.assertIsNone(rl_train["metrics_logging_options"])
    with self.assertRaisesRegex(
        TypeError,
        "rl_training_config.metrics_logging_options must be a mapping or null",
    ):
      resolve_config.initialize(
          ["rl_training_config.metrics_logging_options=off"]
      )

  def test_trajectory_logging(self):
    dist_train = resolve_config.initialize([]).config_mapping(
        "dist_training_config"
    )
    self.assertIs(dist_train["trajectory_logging"], True)
    self.assertEqual(dist_train["trajectory_log_dir"], "")
    dist_train = resolve_config.initialize(
        ["dist_training_config.trajectory_logging=false"]
    ).config_mapping("dist_training_config")
    self.assertIs(dist_train["trajectory_logging"], False)
    # A directory for trajectories that are never logged is contradictory.
    with self.assertRaisesRegex(
        ValueError,
        "trajectory_logging=false logs no trajectories, but"
        " dist_training_config.trajectory_log_dir is set",
    ):
      resolve_config.initialize([
          "dist_training_config.trajectory_logging=false",
          "dist_training_config.trajectory_log_dir=/logs/trajectories",
      ])
    for value in ("yes_please", "0"):
      with self.subTest(value=value):
        with self.assertRaisesRegex(
            TypeError, "dist_training_config.trajectory_logging must be a bool"
        ):
          resolve_config.initialize(
              [f"dist_training_config.trajectory_logging={value}"]
          )

  def test_pack_padding_defaults(self):
    hp_default = resolve_config.initialize([])
    dist_train = hp_default.config_mapping("dist_training_config")
    self.assertEqual(dist_train["pack_pad_position"], "end")
    self.assertNotIn("pack_pad_align", dist_train)
    self.assertEqual(
        resolve_config.resolve_pack_padding(hp_default), ("end", None)
    )

    # Unset `sa_block_kv` defaults to 4096.
    hp_unset = resolve_config.initialize([
        "rl_training_config.max_seq_tokens_per_device=8192",
        "dist_training_config.segment_alignment_boundary=64",
        "dist_training_config.pack_pad_position=start",
    ])
    self.assertEqual(
        resolve_config.resolve_pack_padding(hp_unset), ("start", 4096)
    )

  @parameterized.named_parameters(
      ("valid_512", "512"),
      ("zero", "0"),
      ("non_int", "bad"),
  )
  def test_pack_padding_end_ignores_sa_block_kv(self, sa_val):
    hp_end = resolve_config.initialize([
        *self._MAXTEXT_TRAINER,
        "rl_training_config.max_seq_tokens_per_device=4096",
        f"{self._EXTRA}.sa_block_kv={sa_val}",
    ])
    self.assertEqual(resolve_config.resolve_pack_padding(hp_end), ("end", None))

  @parameterized.named_parameters(
      ("sa_512_sam_1", 512, 1, 4096, 512),
      ("sa_512_sam_64", 512, 64, 4096, 512),
      ("sa_1024_sam_64", 1024, 64, 4096, 1024),
      ("sa_4096_sam_64", 4096, 64, 8192, 4096),
      ("lcm_512_96", 512, 96, 4096, 1536),
  )
  def test_pack_padding_start_derives_alignment(
      self, sa_block_kv, sam, budget, expected_align
  ):
    hp_start = resolve_config.initialize([
        *self._MAXTEXT_TRAINER,
        f"rl_training_config.max_seq_tokens_per_device={budget}",
        f"dist_training_config.segment_alignment_boundary={sam}",
        "dist_training_config.pack_pad_position=start",
        f"{self._EXTRA}.sa_block_kv={sa_block_kv}",
    ])
    self.assertEqual(
        resolve_config.resolve_pack_padding(hp_start),
        ("start", expected_align),
    )

  @parameterized.named_parameters(
      (
          "unknown_position",
          ["dist_training_config.pack_pad_position=middle"],
          "pack_pad_position",
      ),
      (
          "int_position",
          ["dist_training_config.pack_pad_position=1"],
          "pack_pad_position",
      ),
      (
          "start_without_packing",
          ["dist_training_config.pack_pad_position=start"],
          "does not pack",
      ),
      (
          "default_align_ge_max_packed_len",
          [
              "rl_training_config.max_seq_tokens_per_device=4096",
              "dist_training_config.pack_pad_position=start",
          ],
          "never moves a row",
      ),
      (
          "derived_sa_align_ge_max_packed_len",
          [
              "model_config.model_source=maxtext",
              "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
              "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              "weight_sync_config.mode=raiden",
              "rl_training_config.max_seq_tokens_per_device=1024",
              "dist_training_config.segment_alignment_boundary=96",
              "dist_training_config.pack_pad_position=start",
              "dist_training_config.maxtext_extra_config.sa_block_kv=512",
          ],
          "never moves a row",
      ),
      (
          "zero_sa_block_kv",
          [
              "model_config.model_source=maxtext",
              "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
              "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              "weight_sync_config.mode=raiden",
              "rl_training_config.max_seq_tokens_per_device=8192",
              "dist_training_config.pack_pad_position=start",
              "dist_training_config.maxtext_extra_config.sa_block_kv=0",
          ],
          "sa_block_kv",
      ),
      (
          "negative_sa_block_kv",
          [
              "model_config.model_source=maxtext",
              "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
              "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              "weight_sync_config.mode=raiden",
              "rl_training_config.max_seq_tokens_per_device=8192",
              "dist_training_config.pack_pad_position=start",
              "dist_training_config.maxtext_extra_config.sa_block_kv=-1",
          ],
          "sa_block_kv",
      ),
      (
          "bool_sa_block_kv",
          [
              "model_config.model_source=maxtext",
              "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
              "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              "weight_sync_config.mode=raiden",
              "rl_training_config.max_seq_tokens_per_device=8192",
              "dist_training_config.pack_pad_position=start",
              "dist_training_config.maxtext_extra_config.sa_block_kv=true",
          ],
          "sa_block_kv",
      ),
      (
          "string_sa_block_kv",
          [
              "model_config.model_source=maxtext",
              "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
              "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              "weight_sync_config.mode=raiden",
              "rl_training_config.max_seq_tokens_per_device=8192",
              "dist_training_config.pack_pad_position=start",
              "dist_training_config.maxtext_extra_config.sa_block_kv=bad",
          ],
          "sa_block_kv",
      ),
      (
          "zero_segment_alignment_boundary",
          ["dist_training_config.segment_alignment_boundary=0"],
          "segment_alignment_boundary",
      ),
      (
          "negative_segment_alignment_boundary",
          ["dist_training_config.segment_alignment_boundary=-64"],
          "segment_alignment_boundary",
      ),
      (
          "bool_segment_alignment_boundary",
          ["dist_training_config.segment_alignment_boundary=true"],
          "segment_alignment_boundary",
      ),
      (
          "string_segment_alignment_boundary",
          ["dist_training_config.segment_alignment_boundary=abc"],
          "segment_alignment_boundary",
      ),
  )
  def test_pack_padding_rejects_invalid_settings(self, overrides, regex):
    with self.assertRaisesRegex(ValueError, regex):
      resolve_config.initialize(overrides)

  def test_pack_padding_validates_after_maxtext_extra_config(self):
    # Bad `maxtext_extra_config` fails with its own validation error before
    # `resolve_pack_padding` inspects `sa_block_kv`.
    with self.assertRaisesRegex(TypeError, "must be a mapping"):
      resolve_config.initialize([
          *self._MAXTEXT_TRAINER,
          "rl_training_config.max_seq_tokens_per_device=8192",
          "dist_training_config.pack_pad_position=start",
          f"{self._EXTRA}=3",
      ])
    with self.assertRaisesRegex(
        ValueError, "maxtext_extra_config configures a MaxText trainer"
    ):
      resolve_config.initialize([
          "rl_training_config.max_seq_tokens_per_device=8192",
          "dist_training_config.pack_pad_position=start",
          f"{self._EXTRA}.sa_block_kv=512",
      ])

  def test_rollout_logps_settings(self):
    rs_band = [
        "agentic_grpo_config.sampler_rs_min=0.999",
        "agentic_grpo_config.sampler_rs_max=1.002",
    ]
    grpo = resolve_config.initialize([
        "agentic_grpo_config.sampler_rs=geometric",
        *rs_band,
        "agentic_grpo_config.seq_logprob_error_threshold=2.0",
    ]).config_mapping("agentic_grpo_config")
    self.assertIs(grpo["use_rollout_logps"], True)
    self.assertEqual(grpo["sampler_rs"], "geometric")
    # `sampler_is` keeps its "token" default without rollout log-probabilities.
    grpo = resolve_config.initialize(
        ["agentic_grpo_config.use_rollout_logps=false"]
    ).config_mapping("agentic_grpo_config")
    self.assertEqual(grpo["sampler_is"], "token")
    for overrides, ignored in (
        (["agentic_grpo_config.sampler_rs=geometric", *rs_band], "sampler_rs"),
        (
            ["agentic_grpo_config.seq_logprob_error_threshold=2.0"],
            "seq_logprob_error_threshold",
        ),
    ):
      with self.subTest(ignored=ignored):
        with self.assertRaisesRegex(
            ValueError,
            rf"agentic_grpo_config sets \['{ignored}'\], which only take"
            " effect with agentic_grpo_config.use_rollout_logps=true",
        ):
          resolve_config.initialize(
              ["agentic_grpo_config.use_rollout_logps=false", *overrides]
          )
    with self.assertRaisesRegex(
        TypeError, "agentic_grpo_config.use_rollout_logps must be a bool"
    ):
      resolve_config.initialize(["agentic_grpo_config.use_rollout_logps=0"])

  def test_invariants_fail_loud(self):
    with self.assertRaisesRegex(ValueError, "must be divisible by"):
      resolve_config.initialize(
          ["batch_size=5", "rl_training_config.mini_batch_size=2"]
      )

    with self.assertRaisesRegex(ValueError, "must be divisible by.*train_micro"):
      resolve_config.initialize([
          "batch_size=2",
          "rl_training_config.mini_batch_size=1",
          "agentic_grpo_config.num_generations=3",
          "rl_training_config.train_micro_batch_size=2",
      ])

    with self.assertRaisesRegex(ValueError, "requires.*model_path"):
      resolve_config.initialize(
          ["model_config.model_source=maxtext", "model_config.model_path="]
      )

    # GRPO needs at least two generations per prompt.
    with self.assertRaisesRegex(ValueError, "num_generations must be > 1"):
      resolve_config.initialize(["agentic_grpo_config.num_generations=1"])

  def test_rollout_random_init_defaults_to_weight_sync_modes(self):
    hp = resolve_config.initialize([])
    self.assertIsNone(hp.config["vllm_config"]["init_with_random_weights"])
    self.assertIs(resolve_config.rollout_init_with_random_weights(hp), False)
    fs_extra = (
        "weight_sync_config.mode=fs",
        "weight_sync_config.staging_dir=gs://b/ws",
    )
    for extra, init, expected in (
        # Null: random weights when bootstrap sync (raiden/fs) replaces them.
        (("weight_sync_config.mode=raiden",), "null", True),
        (fs_extra, "null", True),
        (("weight_sync_config.mode=none",), "null", False),
        (("weight_sync_config.mode=in_memory",), "null", False),
        # Explicit values are kept; any mode may load the checkpoint.
        (("weight_sync_config.mode=raiden",), "true", True),
        (("weight_sync_config.mode=raiden",), "false", False),
        (fs_extra, "true", True),
        (fs_extra, "false", False),
        (("weight_sync_config.mode=none",), "false", False),
    ):
      with self.subTest(extra=extra, init=init):
        hp = resolve_config.initialize([
            *extra,
            f"vllm_config.init_with_random_weights={init}",
        ])
        self.assertIs(
            resolve_config.rollout_init_with_random_weights(hp), expected
        )

  def test_rollout_random_init_without_raiden_fails_loud(self):
    for mode in ("none", "in_memory"):
      with self.subTest(mode=mode):
        with self.assertRaisesRegex(
            ValueError,
            f"weight_sync_config.mode='{mode}' never loads the trainer's"
            " weights.*sample from random weights for the whole run",
        ):
          resolve_config.initialize([
              f"weight_sync_config.mode={mode}",
              "vllm_config.init_with_random_weights=true",
          ])
    # Only the in-process vLLM rollout reads it.
    for rollout_engine in ("vllm", "vanilla"):
      with self.subTest(rollout_engine=rollout_engine):
        resolve_config.initialize([
            f"rollout_engine={rollout_engine}",
            "vllm_config.init_with_random_weights=true",
        ])
    for init in ("1", "yes_please"):
      with self.subTest(init=init):
        with self.assertRaisesRegex(
            TypeError, "init_with_random_weights must be a bool or null"
        ):
          resolve_config.initialize(
              [f"vllm_config.init_with_random_weights={init}"]
          )

  def test_maxtext_vllm_rollout_requires_raiden(self):
    maxtext = [
        "model_config.model_source=maxtext",
        "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
        "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
    ]
    for rollout_engine in ("inprocess_vllm", "vllm"):
      # Without a checkpoint path, `MaxTextForCausalLM` starts from random
      # weights.
      for mode in ("none", "in_memory"):
        with self.subTest(rollout_engine=rollout_engine, mode=mode):
          with self.assertRaisesRegex(
              ValueError,
              f"A MaxText {rollout_engine} rollout.* needs"
              f" weight_sync_config.mode=raiden, got '{mode}'",
          ):
            resolve_config.initialize([
                *maxtext,
                f"rollout_engine={rollout_engine}",
                f"weight_sync_config.mode={mode}",
            ])
      with self.subTest(rollout_engine=rollout_engine, mode="raiden"):
        hp = resolve_config.initialize([
            *maxtext,
            f"rollout_engine={rollout_engine}",
            "weight_sync_config.mode=raiden",
        ])
        self.assertEqual(
            hp.config["rollout_model_config"]["model_source"], "maxtext"
        )

  _MAXTEXT_NONE = (
      "model_config.model_source=maxtext",
      "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
      "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
      "weight_sync_config.mode=none",
  )
  _UNSCANNED_CKPT = (
      "vllm_config.engine_kwargs={'additional_config': {'maxtext_config':"
      " {'load_parameters_path': '/ckpt/unscanned/0/items'}}}"
  )

  @parameterized.named_parameters(
      dict(
          testcase_name="unscanned",
          overrides=(*_MAXTEXT_NONE, _UNSCANNED_CKPT),
          expected_random_init=False,
      ),
      dict(
          testcase_name="unscanned_vllm",
          overrides=(*_MAXTEXT_NONE, "rollout_engine=vllm", _UNSCANNED_CKPT),
          expected_random_init=False,
      ),
      dict(
          testcase_name="raiden_with_empty_load_parameters_path",
          overrides=(
              *_MAXTEXT_NONE,
              "weight_sync_config.mode=raiden",
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config': {'load_parameters_path': ''}}}"
              ),
          ),
          expected_random_init=True,
      ),
  )
  def test_maxtext_rollout_checkpoint_accepts(
      self,
      overrides: tuple[str, ...],
      expected_random_init: bool,
  ):
    hp = resolve_config.initialize(list(overrides))
    self.assertIs(
        resolve_config.rollout_init_with_random_weights(hp),
        expected_random_init,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="unscanned_with_raiden",
          overrides=(
              *_MAXTEXT_NONE,
              "weight_sync_config.mode=raiden",
              _UNSCANNED_CKPT,
          ),
          exc_type=ValueError,
          error="load_parameters_path has no effect",
      ),
      dict(
          testcase_name="unscanned_with_raiden_vllm",
          overrides=(
              *_MAXTEXT_NONE,
              "rollout_engine=vllm",
              "weight_sync_config.mode=raiden",
              _UNSCANNED_CKPT,
          ),
          exc_type=ValueError,
          error="load_parameters_path has no effect",
      ),
      dict(
          testcase_name="unscanned_with_non_none_mode",
          overrides=(
              *_MAXTEXT_NONE,
              "weight_sync_config.mode=in_memory",
              _UNSCANNED_CKPT,
          ),
          exc_type=ValueError,
          error="needs weight_sync_config.mode=raiden",
      ),
      dict(
          testcase_name="unscanned_empty_is_unset",
          overrides=(
              *_MAXTEXT_NONE,
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config': {'load_parameters_path': ''}}}"
              ),
          ),
          exc_type=ValueError,
          error="needs weight_sync_config.mode=raiden",
      ),
      dict(
          testcase_name="null_load_parameters_path",
          overrides=(
              *_MAXTEXT_NONE,
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config': {'load_parameters_path': null}}}"
              ),
          ),
          exc_type=ValueError,
          error="load_parameters_path cannot be null.*remove the key instead",
      ),
      dict(
          testcase_name="whitespace_load_parameters_path",
          overrides=(
              *_MAXTEXT_NONE,
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config': {'load_parameters_path': '   '}}}"
              ),
          ),
          exc_type=ValueError,
          error="must not start or end with whitespace",
      ),
      dict(
          testcase_name="padded_load_parameters_path",
          overrides=(
              *_MAXTEXT_NONE,
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config':"
                  " {'load_parameters_path': ' /ckpt/unscanned/0/items '}}}"
              ),
          ),
          exc_type=ValueError,
          error="must not start or end with whitespace",
      ),
      dict(
          testcase_name="non_string_load_parameters_path",
          overrides=(
              *_MAXTEXT_NONE,
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config': {'load_parameters_path': false}}}"
              ),
          ),
          exc_type=TypeError,
          error="load_parameters_path must be a str, got",
      ),
  )
  def test_maxtext_rollout_checkpoint_rejects(
      self,
      overrides: tuple[str, ...],
      exc_type: type[Exception],
      error: str,
  ):
    with self.assertRaisesRegex(exc_type, error):
      resolve_config.initialize(list(overrides))

  def test_k8s_target_resolves_reference_worker(self):
    # `k8s.sh` rejects the reference worker only for the commands that start
    # nodes, so `stop` and `otel` resolve a KL penalty on k8s too.
    kl_penalty = "agentic_grpo_config.beta=0.04"
    hp = resolve_config.initialize(["cluster_config.target=k8s", kl_penalty])
    self.assertTrue(hp.config["cluster_config"]["run_inference_node"])
    self.assertIn(
        "export RUN_INFERENCE_NODE=true\n",
        resolve_config.render_bash_exports(hp),
    )
    # A reference worker started separately joins through discovery.
    hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        kl_penalty,
        "cluster_config.run_inference_node=false",
    ])
    self.assertEqual(hp.config["agentic_grpo_config"]["beta"], 0.04)
    self.assertFalse(hp.config["cluster_config"]["run_inference_node"])

  def test_k8s_worker_jobset_settings_fail_loud_and_are_exported(self):
    # `k8s.sh` applies the orchestrator before it renders the workers, so the
    # resolver rejects what the YAML generator would reject for a worker.
    k8s = ["cluster_config.target=k8s", "agentic_grpo_config.beta=0.0"]

    # Scalar type and range validation.
    with self.assertRaisesRegex(
        TypeError, "cluster_config.k8s.fail_fast must be a bool"
    ):
      resolve_config.initialize([*k8s, "cluster_config.k8s.fail_fast=1"])
    with self.assertRaisesRegex(
        TypeError, "cluster_config.k8s.preemptible must be a bool"
    ):
      resolve_config.initialize([*k8s, "cluster_config.k8s.preemptible=1"])
    for str_override in (
        "kueue_queue_name=123",
        "priority_class=123",
        "service_account=true",
        "otel_service_account=true",
        "otel_kueue_queue_name=123",
        "cpu_nodepool=123",
        "head_nodepool=true",
    ):
      key = str_override.split("=")[0]
      with self.subTest(str_key=key):
        with self.assertRaisesRegex(
            TypeError, rf"cluster_config\.k8s\.{key} must be a str"
        ):
          resolve_config.initialize([
              *k8s,
              "cluster_config.k8s.rollout.jobset_yaml=jobset.pathways.yaml",
              "cluster_config.k8s.use_dynamic_slicing=true",
              f"cluster_config.k8s.{str_override}",
          ])
    for bad_sa in (
        "'bad sa'",
        "'--kubeconfig=/tmp/evil'",
        "BadSA",
        "'[a]'",
        "'sa\nfoo'",
        "'.sa'",
        "'sa.'",
        "'a..b'",
        "'a.-b'",
        "a" * 254,
    ):
      with self.subTest(bad_sa=bad_sa):
        with self.assertRaisesRegex(
            ValueError,
            r"Invalid cluster_config\.k8s\.otel_service_account",
        ):
          resolve_config.initialize(
              [*k8s, f"cluster_config.k8s.otel_service_account={bad_sa}"]
          )
    for queue_key in ("kueue_queue_name", "otel_kueue_queue_name"):
      for bad_q in (
          "'   '",
          "'--flag'",
          "'[a]'",
          "'q\nfoo'",
          "a" * 64,
      ):
        with self.subTest(queue_key=queue_key, bad_q=bad_q):
          with self.assertRaisesRegex(
              ValueError,
              rf"Invalid cluster_config\.k8s\.{queue_key}",
          ):
            resolve_config.initialize(
                [*k8s, f"cluster_config.k8s.{queue_key}={bad_q}"]
            )
    # Valid dotted DNS subdomain and boundary-length values (253 / 63) succeed.
    resolve_config.initialize([
        *k8s,
        "cluster_config.k8s.otel_service_account=otel.collector",
        "cluster_config.k8s.kueue_queue_name=queue.1_a",
        "cluster_config.k8s.otel_kueue_queue_name=queue.1_a",
    ])
    resolve_config.initialize([
        *k8s,
        f"cluster_config.k8s.otel_service_account={'a' * 253}",
        f"cluster_config.k8s.kueue_queue_name={'a' * 63}",
        f"cluster_config.k8s.otel_kueue_queue_name={'a' * 63}",
    ])
    with self.assertRaisesRegex(
        ValueError, "startup_retries must be an int >= 0"
    ):
      resolve_config.initialize(
          [*k8s, "cluster_config.k8s.startup_retries=true"]
      )
    with self.assertRaisesRegex(
        ValueError, "termination_grace_seconds must be an int >= 0 or null"
    ):
      resolve_config.initialize(
          [*k8s, "cluster_config.k8s.termination_grace_seconds=-1"]
      )
    with self.assertRaisesRegex(
        ValueError, "termination_grace_seconds must be an int >= 0 or null"
    ):
      resolve_config.initialize(
          [*k8s, "cluster_config.k8s.termination_grace_seconds=true"]
      )

    with self.assertRaisesRegex(
        ValueError, "startup_retries must be an int >= 0"
    ):
      resolve_config.initialize([*k8s, "cluster_config.k8s.startup_retries=-1"])
    with self.assertRaisesRegex(
        ValueError, "head_nodepool requires .*use_dynamic_slicing=true"
    ):
      resolve_config.initialize([*k8s, "cluster_config.k8s.head_nodepool=np"])
    with self.assertRaisesRegex(
        TypeError, "head_excluded_nodepools must be a list of str"
    ):
      resolve_config.initialize(
          [*k8s, "cluster_config.k8s.head_excluded_nodepools=cpu-np"]
      )
    with self.assertRaisesRegex(
        ValueError, "head_excluded_nodepools: Invalid .*'cpu np'"
    ):
      resolve_config.initialize(
          [*k8s, "cluster_config.k8s.head_excluded_nodepools=['cpu np']"]
      )
    with self.assertRaisesRegex(
        ValueError, "head_excluded_nodepools requires .*use_dynamic_slicing"
    ):
      resolve_config.initialize([
          *k8s,
          "cluster_config.k8s.rollout.jobset_yaml=jobset.pathways.yaml",
          "cluster_config.k8s.use_dynamic_slicing=true",
          "cluster_config.k8s.head_excluded_nodepools=[cpu-np]",
      ])

    # teardown_gang_on_exit requires run_id to be a valid K8s label value.
    with self.assertRaisesRegex(
        ValueError,
        "cluster_config.run_id must be a valid Kubernetes label value",
    ):
      resolve_config.initialize([
          *k8s,
          "cluster_config.run_id=bad/run",
          "cluster_config.k8s.teardown_gang_on_exit=true",
          "cluster_config.k8s.rollout.jobset_yaml=jobset.mcjax.ray.yaml",
      ])
    # run_id=bad/run remains allowed when teardown_gang_on_exit=false.
    resolve_config.initialize([
        *k8s,
        "cluster_config.run_id=bad/run",
        "cluster_config.k8s.teardown_gang_on_exit=false",
    ])

    # JobSet-only settings with the default LeaderWorkerSet rollout template.
    for jobset_key in (
        "fail_fast=true",
        "teardown_gang_on_exit=true",
        "use_dynamic_slicing=true",
    ):
      with self.subTest(jobset_key=jobset_key):
        with self.assertRaisesRegex(
            ValueError,
            rf"cluster_config\.k8s\.{jobset_key.split('=')[0]} need JobSet"
            r" worker templates \(jobset\.\*\.yaml\), got"
            r" cluster_config\.k8s\.rollout\.jobset_yaml="
            r"leaderworkerset\.mcjax\.ray\.yaml",
        ):
          resolve_config.initialize([*k8s, f"cluster_config.k8s.{jobset_key}"])

    # Shared scheduling settings succeed with the default rollout.
    resolve_config.initialize([
        *k8s,
        "cluster_config.k8s.kueue_queue_name=q",
        "cluster_config.k8s.preemptible=true",
        "cluster_config.k8s.priority_class=p",
        "cluster_config.k8s.service_account=sa",
        "cluster_config.k8s.termination_grace_seconds=60",
    ])

    # `local.sh` deploys no JobSets.
    resolve_config.initialize(["cluster_config.k8s.fail_fast=true"])

    exports = resolve_config.render_bash_exports(
        resolve_config.initialize([
            *k8s,
            "cluster_config.k8s.rollout.jobset_yaml=jobset.mcjax.ray.yaml",
            "cluster_config.k8s.fail_fast=true",
            "cluster_config.k8s.startup_retries=5",
            "cluster_config.k8s.use_dynamic_slicing=true",
            "cluster_config.k8s.head_nodepool=head-np",
        ])
    )
    self.assertIn("export K8S_FAIL_FAST=true\n", exports)
    self.assertIn("export K8S_STARTUP_RETRIES=5\n", exports)
    self.assertIn("export K8S_USE_DYNAMIC_SLICING=true\n", exports)
    self.assertIn("export K8S_HEAD_NODEPOOL=head-np\n", exports)
    self.assertIn("export K8S_HEAD_EXCLUDED_NODEPOOLS=''\n", exports)
    self.assertIn("export K8S_OTEL_SERVICE_ACCOUNT=''\n", exports)
    self.assertIn("export K8S_OTEL_KUEUE_QUEUE_NAME=''\n", exports)
    # `k8s.sh` omits the flag, so each template keeps its own default.
    self.assertIn("export K8S_TERMINATION_GRACE_SECONDS=''\n", exports)
    exports = resolve_config.render_bash_exports(
        resolve_config.initialize([
            *k8s,
            "cluster_config.k8s.head_excluded_nodepools=[cpu-np,sandbox-pool]",
            "cluster_config.k8s.otel_service_account=otel-collector",
            "cluster_config.k8s.otel_kueue_queue_name=default",
        ])
    )
    self.assertIn(
        "export K8S_HEAD_EXCLUDED_NODEPOOLS=cpu-np,sandbox-pool\n", exports
    )
    self.assertIn("export K8S_OTEL_SERVICE_ACCOUNT=otel-collector\n", exports)
    self.assertIn("export K8S_OTEL_KUEUE_QUEUE_NAME=default\n", exports)

  def test_orchestrator_choices_fail_loud(self):
    hp = resolve_config.initialize([
        "agentic_grpo_config.trajectory_group_order=prompt_arrival",
        "weight_sync_config.mode=in_memory",
    ])
    self.assertEqual(
        hp.config["agentic_grpo_config"]["trajectory_group_order"],
        "prompt_arrival",
    )
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "in_memory")
    with self.assertRaisesRegex(
        ValueError, "agentic_grpo_config.trajectory_group_order must be one of"
    ):
      resolve_config.initialize(
          ["agentic_grpo_config.trajectory_group_order=random"]
      )
    with self.assertRaisesRegex(
        ValueError, "weight_sync_config.mode must be one of"
    ):
      resolve_config.initialize(["weight_sync_config.mode=gloo"])
    with self.assertRaisesRegex(
        ValueError, "agentic_grpo_config.max_version_span must be non-negative"
    ):
      resolve_config.initialize(["agentic_grpo_config.max_version_span=-1"])
    with self.assertRaisesRegex(
        ValueError, "agentic_grpo_config.max_version_span is only supported"
    ):
      resolve_config.initialize([
          "agentic_grpo_config.max_version_span=2",
          "agentic_grpo_config.trajectory_group_order=prompt_arrival",
      ])
    with self.assertRaisesRegex(
        ValueError,
        "agentic_grpo_config.drop_zero_variance_groups is only supported",
    ):
      resolve_config.initialize([
          "agentic_grpo_config.drop_zero_variance_groups=true",
          "agentic_grpo_config.trajectory_group_order=prompt_arrival",
      ])
    with self.assertRaisesRegex(
        TypeError,
        "agentic_grpo_config.drop_zero_variance_groups must be a bool",
    ):
      resolve_config.initialize(
          ["agentic_grpo_config.drop_zero_variance_groups='false'"]
      )
    with self.assertRaisesRegex(
        ValueError,
        "agentic_grpo_config.drop_zero_variance_groups requires a"
        " group-relative advantage_estimator",
    ):
      resolve_config.initialize([
          "agentic_grpo_config.drop_zero_variance_groups=true",
          "agentic_grpo_config.advantage_estimator=gae",
      ])
    with self.assertRaisesRegex(
        ValueError,
        "agentic_grpo_config.drop_zero_variance_groups requires"
        " num_generations >= 2",
    ):
      resolve_config.initialize([
          "agentic_grpo_config.drop_zero_variance_groups=true",
          "agentic_grpo_config.num_generations=1",
      ])
    for bad_limit, exc_type in (
        ("agentic_grpo_config.max_consecutive_filtered_groups=true", TypeError),
        ("agentic_grpo_config.max_consecutive_filtered_groups='4'", TypeError),
        ("agentic_grpo_config.max_consecutive_filtered_groups=0", ValueError),
        ("agentic_grpo_config.max_consecutive_filtered_groups=-2", ValueError),
    ):
      with self.subTest(bad_limit=bad_limit):
        with self.assertRaisesRegex(
            exc_type, "agentic_grpo_config.max_consecutive_filtered_groups"
        ):
          resolve_config.initialize([bad_limit])

    hp = resolve_config.initialize([
        "agentic_grpo_config.drop_zero_variance_groups=true",
        "agentic_grpo_config.max_consecutive_filtered_groups=32",
    ])
    self.assertTrue(
        hp.config["agentic_grpo_config"]["drop_zero_variance_groups"]
    )
    self.assertEqual(
        hp.config["agentic_grpo_config"]["max_consecutive_filtered_groups"],
        32,
    )

  def test_max_seq_tokens_per_device_syncs_with_legacy_tpu_field(self):
    hp = resolve_config.initialize([
        "batch_size=6",
        "rl_training_config.max_seq_tokens_per_device=4096",
        "rl_training_config.mini_batch_size=3",
        "rl_training_config.train_micro_batch_size=4",
    ])
    self.assertEqual(
        hp.config["rl_training_config"]["max_seq_token_per_tpu"], 4096
    )
    self.assertEqual(
        hp.config["rl_training_config"]["max_seq_tokens_per_device"], 4096
    )

    # Setting max_seq_tokens_per_device=0 disables packing, so MaxText
    # micro-batch FSDP divisibility validation still fires.
    with self.assertRaisesRegex(
        ValueError, "must be divisible by actor_model_config.mesh fsdp"
    ):
      resolve_config.initialize([
          "actor_model_config.model_source=maxtext",
          "actor_model_config.model_path=/ckpt/qwen3-1.7b/0/items",
          "actor_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
          "actor_model_config.mesh.shape=(2,1)",
          "rl_training_config.max_seq_tokens_per_device=0",
          "rl_training_config.train_micro_batch_size=1",
      ])

    with self.assertRaisesRegex(ValueError, "must match when both are set"):
      resolve_config.initialize([
          "rl_training_config.max_seq_tokens_per_device=4096",
          "rl_training_config.max_seq_token_per_tpu=8192",
      ])

  def test_fs_weight_sync_staging_dir_and_preconditions(self):
    hp = resolve_config.initialize([
        "weight_sync_config.mode=fs",
        "weight_sync_config.staging_dir=gs://bucket/ws",
    ])
    self.assertEqual(
        hp.config_mapping("weight_sync_config")["staging_dir"],
        "gs://bucket/ws",
    )
    for argv in (
        ["weight_sync_config.mode=fs"],
        ["weight_sync_config.mode=fs", "weight_sync_config.staging_dir= "],
        ["weight_sync_config.mode=fs", "weight_sync_config.staging_dir=null"],
        [
            "weight_sync_config.mode=raiden",
            "weight_sync_config.staging_dir=gs://bucket/ws",
        ],
    ):
      with self.subTest(argv=argv):
        with self.assertRaisesRegex(
            ValueError, "staging_dir must be set exactly when"
        ):
          resolve_config.initialize(argv)

    for bad_dir in ("123", "true"):
      with self.subTest(bad_dir=bad_dir):
        with self.assertRaisesRegex(TypeError, "staging_dir must be a string"):
          resolve_config.initialize([
              "weight_sync_config.mode=fs",
              f"weight_sync_config.staging_dir={bad_dir}",
          ])

    base_fs = [
        "weight_sync_config.mode=fs",
        "weight_sync_config.staging_dir=gs://bucket/ws",
    ]
    for extra, pattern in (
        (["rollout_engine=vllm"], "requires rollout_engine='inprocess_vllm'"),
        (
            ["rollout_engine=vanilla"],
            "requires rollout_engine='inprocess_vllm'",
        ),
        (
            [
                "model_config.model_source=maxtext",
                "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
                "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
            ],
            "not supported with actor_model_config.model_source='maxtext'",
        ),
        (
            ["vllm_config.tpu_backend_type=torchax"],
            "requires vllm_config.tpu_backend_type='jax'",
        ),
        (
            ["actor_model_config.lora_config={'rank': 8, 'alpha': 16.0}"],
            "does not support LoRA",
        ),
        (
            ["rollout_model_config.lora_config={'rank': 8, 'alpha': 16.0}"],
            "does not support LoRA",
        ),
        (
            ["rollout_model_config.model_name=Qwen3-0.6B"],
            "requires matching actor_model_config.model_name",
        ),
        (
            ["cluster_config.roles.rollout.env.TPU_MULTIHOST_BACKEND=ray"],
            "TPU_MULTIHOST_BACKEND",
        ),
        (
            ["cluster_config.target=k8s"],
            "does not support Ray rollout template",
        ),
        (
            [
                "cluster_config.target=k8s",
                "cluster_config.k8s.rollout.jobset_yaml=jobset.mcjax.ray.yaml",
            ],
            "does not support Ray rollout template",
        ),
        (
            ["vllm_config.dtype=auto"],
            "explicit floating vllm_config.dtype",
        ),
        (
            ["vllm_config.dtype=null"],
            "explicit floating vllm_config.dtype",
        ),
        (
            ["vllm_config.dtype=int32"],
            "explicit floating vllm_config.dtype",
        ),
        (
            ["vllm_config.dtype=bf16"],
            "explicit floating vllm_config.dtype",
        ),
        (
            ["vllm_config.dtype=BFLOAT16"],
            "explicit floating vllm_config.dtype",
        ),
        (
            ["vllm_config.dtype=float8_e4m3fn"],
            "explicit floating vllm_config.dtype",
        ),
        (
            ["vllm_config.dtype=fp16"],
            "explicit floating vllm_config.dtype",
        ),
        (
            ["vllm_config.dtype=fp32"],
            "explicit floating vllm_config.dtype",
        ),
    ):
      with self.subTest(extra=extra):
        with self.assertRaisesRegex(ValueError, pattern):
          resolve_config.initialize([*base_fs, *extra])

    # Non-Ray K8s rollout templates are accepted for mode=fs.
    hp_k8s = resolve_config.initialize([
        *base_fs,
        "cluster_config.target=k8s",
        "cluster_config.k8s.rollout.jobset_yaml=jobset.mcjax.yaml",
    ])
    self.assertEqual(
        hp_k8s.config_mapping("cluster_config")["k8s"]["rollout"][
            "jobset_yaml"
        ],
        "jobset.mcjax.yaml",
    )

  def test_weight_sync_requires_matching_maxtext_sources(self):
    maxtext_actor = [
        "actor_model_config.model_source=maxtext",
        "actor_model_config.model_path=/ckpt/qwen3-1.7b/0/items",
        "actor_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
    ]
    with self.assertRaisesRegex(
        ValueError,
        "must both be 'maxtext' or both not; got 'maxtext' and 'huggingface'",
    ):
      resolve_config.initialize(
          ["weight_sync_config.mode=raiden", *maxtext_actor]
      )
    with self.assertRaisesRegex(ValueError, "got 'huggingface' and 'maxtext'"):
      resolve_config.initialize([
          "weight_sync_config.mode=in_memory",
          "rollout_model_config.model_source=maxtext",
          "rollout_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
      ])
    # Without weight sync the two sources are independent.
    hp = resolve_config.initialize(maxtext_actor)
    self.assertEqual(
        hp.config["rollout_model_config"]["model_source"], "huggingface"
    )
    # `model_config.model_source` sets both roles.
    hp = resolve_config.initialize([
        "weight_sync_config.mode=raiden",
        "model_config.model_source=maxtext",
        "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
        "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
    ])
    self.assertEqual(hp.config["actor_model_config"]["model_source"], "maxtext")
    self.assertEqual(
        hp.config["rollout_model_config"]["model_source"], "maxtext"
    )

  def test_null_sampler_is_resolves_to_none(self):
    grpo = resolve_config.initialize([]).config["agentic_grpo_config"]
    self.assertEqual(grpo["sampler_is"], "token")
    # YAML null on a string key resolves to "" in `tunix.cli.config`.
    grpo = resolve_config.initialize(
        ["agentic_grpo_config.sampler_is=null"]
    ).config["agentic_grpo_config"]
    self.assertIsNone(grpo["sampler_is"])

  def test_reward_fn_mode_requires_reward_functions(self):
    # The base config scores with the environment rewards and sets no reward
    # functions.
    hp = resolve_config.initialize([])
    self.assertEqual(hp.config["agentic_grpo_config"]["reward_mode"], "env")
    self.assertEqual(hp.config["reward_functions"], [])
    with self.assertRaisesRegex(ValueError, "needs at least one entry"):
      resolve_config.initialize(["agentic_grpo_config.reward_mode=reward_fn"])
    hp = resolve_config.initialize([
        "agentic_grpo_config.reward_mode=reward_fn",
        "reward_functions=['tunix/cli/reward_fn/gsm8k.py']",
    ])
    self.assertEqual(
        hp.config["reward_functions"], ["tunix/cli/reward_fn/gsm8k.py"]
    )

  def test_warmup_steps_derived_from_warmup_ratio(self):
    opt_key = "rl_training_config.actor_optimizer_config"

    def warmup_steps(*overrides: str) -> int:
      hp = resolve_config.initialize(list(overrides))
      return hp.config_mapping("rl_training_config")["actor_optimizer_config"][
          "warmup_steps"
      ]

    # The default ratio (0.1) matches the previous ceil(decay_steps / 10).
    for decay_steps in (1, 9, 10, 11, 500, 1001):
      self.assertEqual(
          warmup_steps(f"{opt_key}.decay_steps={decay_steps}"),
          (decay_steps + 9) // 10,
      )
    self.assertEqual(
        warmup_steps(
            f"{opt_key}.decay_steps=10", f"{opt_key}.warmup_ratio=0.25"
        ),
        3,
    )
    self.assertEqual(
        warmup_steps(
            f"{opt_key}.decay_steps=10",
            f"{opt_key}.warmup_ratio=0.25",
            f"{opt_key}.warmup_steps=7",
        ),
        7,
    )
    with self.assertRaisesRegex(ValueError, "warmup_ratio must be in"):
      warmup_steps(f"{opt_key}.decay_steps=10", f"{opt_key}.warmup_ratio=1.5")

  def test_typed_vllm_rollout_settings(self):
    vllm = resolve_config.initialize([]).config["vllm_config"]
    self.assertFalse(vllm["return_routed_experts"])
    self.assertEqual(vllm["routed_experts_encode_mode"], "auto")
    self.assertIsNone(vllm["routed_experts_num_experts"])
    self.assertTrue(vllm["detokenize"])

    vllm = resolve_config.initialize([
        "vllm_config.return_routed_experts=true",
        "vllm_config.routed_experts_encode_mode=uint10",
        "vllm_config.routed_experts_num_experts=256",
        "vllm_config.detokenize=false",
    ]).config["vllm_config"]
    self.assertIs(vllm["return_routed_experts"], True)
    self.assertEqual(vllm["routed_experts_encode_mode"], "uint10")
    self.assertEqual(vllm["routed_experts_num_experts"], 256)
    self.assertIs(vllm["detokenize"], False)

  def test_invalid_vllm_rollout_settings_fail_loud(self):
    with self.assertRaisesRegex(ValueError, "routed_experts_encode_mode"):
      resolve_config.initialize(["vllm_config.routed_experts_encode_mode=int8"])
    with self.assertRaisesRegex(ValueError, "routed_experts_num_experts"):
      resolve_config.initialize(["vllm_config.routed_experts_num_experts=0"])
    with self.assertRaisesRegex(ValueError, "needs a vLLM rollout_engine"):
      resolve_config.initialize([
          "rollout_engine=vanilla",
          "vllm_config.return_routed_experts=true",
      ])
    with self.assertRaisesRegex(TypeError, "vllm_config.detokenize"):
      resolve_config.initialize(["vllm_config.detokenize=yes_please"])
    for bad_ft in ("yes_please", "0", "null"):
      with self.assertRaisesRegex(
          TypeError, r"cluster_config\.fault_tolerance\.enabled"
      ):
        resolve_config.initialize(
            [f"cluster_config.fault_tolerance.enabled={bad_ft}"]
        )

  def test_maxtext_skip_step_kwargs_validation(self):
    with self.assertRaisesRegex(
        ValueError, "require actor_model_config.model_source='maxtext'"
    ):
      resolve_config.initialize(
          ["actor_model_config.kwargs.skip_step_on_nan=false"]
      )
    maxtext_base = [
        "actor_model_config.model_source=maxtext",
        "actor_model_config.model_path=/ckpt/qwen3-0.6b/0/items",
        "actor_model_config.kwargs.maxtext_model_name=qwen3-0.6b",
        "rollout_model_config.model_source=maxtext",
        "rollout_model_config.kwargs.maxtext_model_name=qwen3-0.6b",
        "weight_sync_config.mode=raiden",
    ]
    with self.assertRaisesRegex(ValueError, "must be a bool"):
      resolve_config.initialize(
          [*maxtext_base, 'actor_model_config.kwargs.skip_step_on_nan="false"']
      )
    with self.assertRaisesRegex(ValueError, "must be a positive int"):
      resolve_config.initialize(
          [*maxtext_base, "actor_model_config.kwargs.skip_step_interval=0"]
      )
    with self.assertRaisesRegex(ValueError, "must be a positive finite number"):
      resolve_config.initialize([
          *maxtext_base,
          "actor_model_config.kwargs.skip_step_scaling_factor=-1.0",
      ])

  def test_tunix_skip_step_on_nan_validation(self):
    hp = resolve_config.initialize(["rl_training_config.skip_step_on_nan=true"])
    self.assertTrue(
        hp.config_mapping("rl_training_config")["skip_step_on_nan"]
    )
    for bad_override in (
        'rl_training_config.skip_step_on_nan="false"',
        "rl_training_config.skip_step_on_nan=1",
        "rl_training_config.skip_step_on_nan=null",
    ):
      with self.subTest(override=bad_override):
        with self.assertRaisesRegex(ValueError, "must be a bool"):
          resolve_config.initialize([bad_override])
    with self.assertRaisesRegex(
        ValueError,
        "not supported when actor_model_config.model_source='maxtext'",
    ):
      resolve_config.initialize([
          "actor_model_config.model_source=maxtext",
          "actor_model_config.model_path=/ckpt/qwen3-0.6b/0/items",
          "actor_model_config.kwargs.maxtext_model_name=qwen3-0.6b",
          "rollout_model_config.model_source=maxtext",
          "rollout_model_config.kwargs.maxtext_model_name=qwen3-0.6b",
          "weight_sync_config.mode=raiden",
          "rl_training_config.skip_step_on_nan=true",
      ])

  def test_rollout_fault_tolerance_settings_and_validation(self):
    def ft_values(*overrides: str) -> dict[str, object]:
      cluster = resolve_config.initialize(list(overrides)).config_mapping(
          "cluster_config"
      )
      return dict(cluster["fault_tolerance"])

    self.assertEqual(
        ft_values(),
        {
            "enabled": True,
            "max_task_retries": 1,
            "poll_retry_budget_s": None,
            "min_active_rollout_workers": 1,
            "min_active_rollout_grace_s": 900.0,
        },
    )
    self.assertEqual(
        ft_values(
            "cluster_config.fault_tolerance.enabled=false",
            "cluster_config.fault_tolerance.max_task_retries=3",
            "cluster_config.fault_tolerance.poll_retry_budget_s=45.5",
            "cluster_config.fault_tolerance.min_active_rollout_workers=0",
            "cluster_config.fault_tolerance.min_active_rollout_grace_s=0",
        ),
        {
            "enabled": False,
            "max_task_retries": 3,
            "poll_retry_budget_s": 45.5,
            "min_active_rollout_workers": 0,
            "min_active_rollout_grace_s": 0,
        },
    )
    self.assertEqual(
        ft_values(
            "cluster_config.fault_tolerance.max_task_retries=0",
            "cluster_config.fault_tolerance.poll_retry_budget_s=0",
            "cluster_config.fault_tolerance.min_active_rollout_workers=1",
        ),
        {
            "enabled": True,
            "max_task_retries": 0,
            "poll_retry_budget_s": 0,
            "min_active_rollout_workers": 1,
            "min_active_rollout_grace_s": 900.0,
        },
    )
    # Static auto-derive: min(ceil(0.5 * rollout_replicas),
    # startup_min_rollout_replicas or rollout_replicas).
    k8s = ("cluster_config.target=k8s", "agentic_grpo_config.beta=0.0")
    for replicas, startup_min, expected in (
        (2, None, 1),
        (3, None, 2),
        (4, None, 2),
        (4, 1, 1),
        (4, 3, 2),
    ):
      with self.subTest(replicas=replicas, startup_min=startup_min):
        overrides = [
            *k8s,
            f"cluster_config.rollout_replicas={replicas}",
            "cluster_config.startup_min_rollout_replicas="
            + ("null" if startup_min is None else str(startup_min)),
        ]
        self.assertEqual(
            ft_values(*overrides)["min_active_rollout_workers"], expected
        )

    # Idempotency: feeding a resolved fault_tolerance block back preserves both
    # auto-derived counts (2 -> 2) and explicit 0-disable (0 -> 0).
    for initial_overrides in (
        (*k8s, "cluster_config.rollout_replicas=4"),
        (
            *k8s,
            "cluster_config.rollout_replicas=4",
            "cluster_config.fault_tolerance.min_active_rollout_workers=0",
        ),
    ):
      with self.subTest(idempotent_for=initial_overrides):
        first = ft_values(*initial_overrides)
        reapplied = [
            *k8s,
            "cluster_config.rollout_replicas=4",
            *(
                f"cluster_config.fault_tolerance.{k}={json.dumps(v)}"
                for k, v in first.items()
            ),
        ]
        self.assertEqual(ft_values(*reapplied), first)

    for arg in (
        "cluster_config.fault_tolerance.max_task_retries=true",
        "cluster_config.fault_tolerance.max_task_retries=1.5",
        "cluster_config.fault_tolerance.max_task_retries=null",
        "cluster_config.fault_tolerance.max_task_retries=abc",
        "cluster_config.fault_tolerance.poll_retry_budget_s=true",
        "cluster_config.fault_tolerance.poll_retry_budget_s=abc",
        "cluster_config.fault_tolerance.min_active_rollout_workers=false",
        "cluster_config.fault_tolerance.min_active_rollout_workers=0.5",
        "cluster_config.fault_tolerance.min_active_rollout_workers=abc",
        "cluster_config.fault_tolerance.min_active_rollout_grace_s=true",
        "cluster_config.fault_tolerance.min_active_rollout_grace_s=null",
        "cluster_config.fault_tolerance.min_active_rollout_grace_s=abc",
    ):
      key = arg.split("=", 1)[0]
      with self.subTest(arg=arg):
        with self.assertRaisesRegex(TypeError, re.escape(key)):
          resolve_config.initialize([arg])

    for arg in (
        "cluster_config.fault_tolerance.max_task_retries=-1",
        "cluster_config.fault_tolerance.poll_retry_budget_s=-0.1",
        "cluster_config.fault_tolerance.poll_retry_budget_s=.inf",
        "cluster_config.fault_tolerance.poll_retry_budget_s=-.inf",
        "cluster_config.fault_tolerance.poll_retry_budget_s=.nan",
        "cluster_config.fault_tolerance.min_active_rollout_workers=-1",
        "cluster_config.fault_tolerance.min_active_rollout_workers=2",
        "cluster_config.fault_tolerance.min_active_rollout_grace_s=-1.0",
        "cluster_config.fault_tolerance.min_active_rollout_grace_s=.inf",
        "cluster_config.fault_tolerance.min_active_rollout_grace_s=-.inf",
        "cluster_config.fault_tolerance.min_active_rollout_grace_s=.nan",
    ):
      key = arg.split("=", 1)[0]
      with self.subTest(arg=arg):
        with self.assertRaisesRegex(ValueError, re.escape(key)):
          resolve_config.initialize([arg])

    # Explicit min_active_rollout_workers may exceed
    # startup_min_rollout_replicas up to rollout_replicas.
    self.assertEqual(
        ft_values(
            *k8s,
            "cluster_config.rollout_replicas=4",
            "cluster_config.startup_min_rollout_replicas=1",
            "cluster_config.fault_tolerance.min_active_rollout_workers=3",
        )["min_active_rollout_workers"],
        3,
    )
    self.assertEqual(
        ft_values(
            *k8s,
            "cluster_config.rollout_replicas=4",
            "cluster_config.startup_min_rollout_replicas=1",
            "cluster_config.fault_tolerance.min_active_rollout_workers=4",
        )["min_active_rollout_workers"],
        4,
    )
    with self.assertRaisesRegex(
        ValueError,
        r"min_active_rollout_workers \(5\) must be <="
        r" cluster_config\.rollout_replicas \(4\)",
    ):
      resolve_config.initialize([
          *k8s,
          "cluster_config.rollout_replicas=4",
          "cluster_config.startup_min_rollout_replicas=2",
          "cluster_config.fault_tolerance.min_active_rollout_workers=5",
      ])
    with self.assertRaisesRegex(
        ValueError,
        r"min_active_rollout_ratio.*removed; use"
        r" cluster_config\.fault_tolerance\.min_active_rollout_workers",
    ):
      resolve_config.initialize(
          ["cluster_config.fault_tolerance.min_active_rollout_ratio=0.5"]
      )

  def test_vllm_config_kwargs_is_removed(self):
    # Nothing read it; vLLM engine arguments go in `vllm_config.engine_kwargs`.
    with self.assertRaisesRegex(
        ValueError, "Unknown configuration key 'vllm_config.kwargs'"
    ):
      resolve_config.initialize(["vllm_config.kwargs.attention=flash"])

  def test_maxtext_roles_require_one_maxtext_model_name(self):
    maxtext = [
        "model_config.model_source=maxtext",
        "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
    ]
    for argv in (
        (),
        ("model_config.kwargs.maxtext_model_name=null",),
        ("model_config.kwargs.maxtext_model_name=",),
    ):
      with self.subTest(argv=argv):
        with self.assertRaisesRegex(
            ValueError, "actor_model_config.kwargs.maxtext_model_name"
        ):
          resolve_config.initialize([*maxtext, *argv])
    # The rollout needs it too: there is no fallback to `model_name`.
    with self.assertRaisesRegex(
        ValueError, "rollout_model_config.kwargs.maxtext_model_name"
    ):
      resolve_config.initialize(["rollout_model_config.model_source=maxtext"])
    with self.assertRaisesRegex(ValueError, "must match"):
      resolve_config.initialize([
          *maxtext,
          "weight_sync_config.mode=raiden",
          "actor_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
          "rollout_model_config.kwargs.maxtext_model_name=qwen3-0.6b",
      ])
    # Without weight sync the names may differ, but the MaxText rollout then
    # never gets real weights.
    with self.assertRaisesRegex(ValueError, "needs weight_sync_config.mode"):
      resolve_config.initialize([
          *maxtext,
          "weight_sync_config.mode=none",
          "actor_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
          "rollout_model_config.kwargs.maxtext_model_name=qwen3-0.6b",
      ])
    # A null kwargs (how merge mode clears a mapping) fails with context.
    with self.assertRaisesRegex(
        TypeError, "actor_model_config.kwargs must be a mapping"
    ):
      resolve_config.initialize([*maxtext, "model_config.kwargs=null"])
    # Non-string and untrimmed names fail here, not later in MaxText.
    for name in ("true", "' qwen3-0.6b '"):
      with self.subTest(name=name):
        with self.assertRaisesRegex(ValueError, "non-empty string"):
          resolve_config.initialize(
              [*maxtext, f"model_config.kwargs.maxtext_model_name={name}"]
          )
    # `local.sh` converts the checkpoint with the exported name.
    hp = resolve_config.initialize([
        *maxtext,
        "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
        "weight_sync_config.mode=raiden",
    ])
    self.assertIn(
        "export ACTOR_MAXTEXT_MODEL_NAME=qwen3-1.7b\n",
        resolve_config.render_bash_exports(hp),
    )
    self.assertIn(
        "export ACTOR_MAXTEXT_MODEL_NAME=''\n",
        resolve_config.render_bash_exports(resolve_config.initialize([])),
    )

  _MAXTEXT_TRAINER = (
      "model_config.model_source=maxtext",
      "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
      "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
      "weight_sync_config.mode=raiden",
  )
  _EXTRA = "dist_training_config.maxtext_extra_config"

  def test_maxtext_extra_config_needs_a_maxtext_trainer(self):
    entries = (
        f"{self._EXTRA}.remat_policy=custom",
        f"{self._EXTRA}.sa_block_q=1024",
        f"{self._EXTRA}.packing=true",
    )
    # A Tunix trainer would silently ignore them.
    with self.assertRaisesRegex(
        ValueError, "maxtext_extra_config configures a MaxText trainer"
    ):
      resolve_config.initialize(list(entries))
    hp = resolve_config.initialize([*self._MAXTEXT_TRAINER, *entries])
    # The values keep their YAML types.
    self.assertEqual(
        hp.config_mapping("dist_training_config")["maxtext_extra_config"],
        {"remat_policy": "custom", "sa_block_q": 1024, "packing": True},
    )

  def test_maxtext_extra_config_rejects_non_scalar_values(self):
    with self.assertRaisesRegex(TypeError, "must be a mapping"):
      resolve_config.initialize([*self._MAXTEXT_TRAINER, f"{self._EXTRA}=3"])
    # Each value becomes one MaxText `key=value` argument.
    for entry in (
        f"{self._EXTRA}.remat_policy=null",
        f"{self._EXTRA}.remat_policy=[full]",
        f"{self._EXTRA}.remat_policy.decoder=full",
    ):
      with self.subTest(entry=entry):
        with self.assertRaisesRegex(
            TypeError, "values must be a str, int, float or bool"
        ):
          resolve_config.initialize([*self._MAXTEXT_TRAINER, entry])

  def test_maxtext_extra_config_rejects_keys_that_are_not_config_names(self):
    # "learning_rate=1e-6" would reach MaxText as `learning_rate=1e-6=1`.
    for key in ("learning_rate=1e-6", "remat policy", ""):
      with self.subTest(key=key):
        with self.assertRaisesRegex(
            ValueError, "keys must be MaxText config names"
        ):
          resolve_config.initialize([
              *self._MAXTEXT_TRAINER,
              f"{self._EXTRA}={{{json.dumps(key)}: 1}}",
          ])

  def test_maxtext_extra_flags_is_removed(self):
    with self.assertRaisesRegex(
        ValueError,
        "Unknown configuration key 'dist_training_config.maxtext_extra_flags'",
    ):
      resolve_config.initialize([
          *self._MAXTEXT_TRAINER,
          "dist_training_config.maxtext_extra_flags=remat_policy=custom",
      ])

  def test_maxtext_extra_config_rejects_keys_built_from_the_config(self):
    # Appended last, these would silently override the config values.
    with self.assertRaisesRegex(
        ValueError,
        r"maxtext_extra_config must not set MaxText keys that the trainer"
        r" builds from the config: learning_rate \(set"
        r" rl_training_config\.actor_optimizer_config\.learning_rate instead\),"
        r" ici_fsdp_parallelism \(set the 'fsdp' axis of"
        r" actor_model_config\.mesh instead\)\.",
    ):
      resolve_config.initialize([
          *self._MAXTEXT_TRAINER,
          f"{self._EXTRA}.remat_policy=custom",
          f"{self._EXTRA}.learning_rate=1e-6",
          f"{self._EXTRA}.ici_fsdp_parallelism=4",
      ])
    # Fixed builder settings, which have no config key, stay overridable.
    hp = resolve_config.initialize([
        *self._MAXTEXT_TRAINER,
        f"{self._EXTRA}.use_tokamax_gmm=true",
        f"{self._EXTRA}.grad_dtype=float32",
        f"{self._EXTRA}.context_parallel_load_balance=false",
    ])
    self.assertEqual(
        hp.config_mapping("dist_training_config")["maxtext_extra_config"],
        {
            "use_tokamax_gmm": True,
            "grad_dtype": "float32",
            "context_parallel_load_balance": False,
        },
    )

  def test_freeze_router_validation(self):
    cfg = lambda *a: resolve_config.initialize(list(a)).config_mapping(
        "actor_model_config"
    )
    self.assertIs(cfg()["freeze_router"], False)
    self.assertIs(
        cfg("actor_model_config.freeze_router=true")["freeze_router"], True
    )
    with self.assertRaisesRegex(ValueError, "Unknown configuration key"):
      cfg("model_config.freeze_router=true")
    with self.assertRaisesRegex(TypeError, "freeze_router must be a bool"):
      cfg("actor_model_config.freeze_router=1")
    with self.assertRaisesRegex(ValueError, "not supported by the MaxText"):
      cfg(
          "model_config.model_source=maxtext",
          "model_config.model_path=/ckpt",
          "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
          "weight_sync_config.mode=raiden",
          "actor_model_config.freeze_router=true",
      )

  def test_library_settings(self):
    hp = resolve_config.initialize([])
    vllm = hp.config_mapping("vllm_config")
    self.assertIs(vllm["skip_jax_precompile"], True)
    dist_training = hp.config_mapping("dist_training_config")
    # null keeps the backend's own D2H cap (MaxText's 8 GB, none for Tunix).
    self.assertIsNone(dist_training["ckpt_d2h_concurrent_gb"])
    ws = hp.config_mapping("weight_sync_config")
    self.assertIs(ws["verify_weights"], False)
    # As the earlier launchers did.
    self.assertEqual(ws["raiden"]["data_nics"], "eth0")

    hp = resolve_config.initialize([
        "vllm_config.skip_jax_precompile=false",
        "actor_model_config.model_source=maxtext",
        "actor_model_config.model_path=/ckpt",
        "actor_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
        "dist_training_config.ckpt_d2h_concurrent_gb=16",
        "weight_sync_config.raiden.data_nics=eth0,eth1",
    ])
    vllm = hp.config_mapping("vllm_config")
    self.assertIs(vllm["skip_jax_precompile"], False)
    dist_training = hp.config_mapping("dist_training_config")
    self.assertEqual(dist_training["ckpt_d2h_concurrent_gb"], 16)
    self.assertEqual(
        hp.config_mapping("weight_sync_config")["raiden"]["data_nics"],
        "eth0,eth1",
    )

  def test_invalid_library_settings_fail_loud(self):
    # The nodes turn them into environment variables; a wrong type would be
    # misread there, after the jobs started.
    d2h = "dist_training_config.ckpt_d2h_concurrent_gb"
    for override, error in (
        ("vllm_config.skip_jax_precompile=1", "skip_jax_precompile must be a"),
        ("weight_sync_config.verify_weights=1", "verify_weights must be a"),
        ("weight_sync_config.raiden.data_nics=1", "must be a string"),
        (f"{d2h}=8.5", "must be an int or null"),
        (f"{d2h}=true", "must be an int or null"),
    ):
      with self.subTest(override=override):
        with self.assertRaisesRegex(TypeError, error):
          resolve_config.initialize([override])
    with self.assertRaisesRegex(ValueError, "must be positive"):
      resolve_config.initialize([f"{d2h}=0"])
    # The Tunix trainer has no D2H cap yet.
    with self.assertRaisesRegex(
        ValueError, "only applies to the MaxText trainer"
    ):
      resolve_config.initialize([f"{d2h}=8"])

  def test_moved_library_settings_fail_as_unknown_keys(self):
    for override in (
        "cluster_config.k8s.jax_cache.rollout_skip_jax_precompile=0",
        "cluster_config.k8s.jax_cache.skip_jax_precompile=0",
    ):
      with self.subTest(override=override):
        with self.assertRaisesRegex(
            ValueError, f"Unknown configuration key '{override.split('=')[0]}'"
        ):
          resolve_config.initialize([override])

  def test_library_settings_are_not_exported_to_the_drivers(self):
    # The nodes take them from the config (`node_utils.apply_library_env`,
    # `maxtext_utils.build_maxtext_config`); the drivers pass config only.
    exports = resolve_config.render_bash_exports(resolve_config.initialize([]))
    for name in (
        "WEIGHT_SYNC_VERIFY_WEIGHTS",
        "CKPT_D2H_CONCURRENT_GB",
        "MAXTEXT_EXTRA_FLAGS",
        "K8S_ROLLOUT_SKIP_JAX_PRECOMPILE",
    ):
      with self.subTest(name=name):
        self.assertNotIn(f"export {name}=", exports)

  def test_plain_config_and_fingerprint(self):
    overrides = ["cluster_config.run_id=run_1", "batch_size=8"]
    hp = resolve_config.initialize(overrides)
    plain = resolve_config.plain_config(hp)
    self.assertEqual(plain["batch_size"], 8)
    # Top-level lists are OmegaConf `ListConfig`s in `hp.config`.
    self.assertIs(type(plain["reward_functions"]), list)
    cluster = plain["cluster_config"]
    assert isinstance(cluster, dict)  # Narrows the type for pytype.
    self.assertEqual(cluster["run_id"], "run_1")
    # A detached copy that serializes to JSON.
    cluster["run_id"] = "changed"
    self.assertEqual(hp.config_mapping("cluster_config")["run_id"], "run_1")
    json.dumps(plain)

    fingerprint = resolve_config.config_fingerprint(hp)
    self.assertRegex(fingerprint, r"^[0-9a-f]{64}$")
    # The same config resolved again (e.g. by another node) matches, ...
    self.assertEqual(
        resolve_config.config_fingerprint(
            resolve_config.initialize(list(reversed(overrides)))
        ),
        fingerprint,
    )
    # ... and any difference changes it, including the run id.
    for changed in (
        ["cluster_config.run_id=run_1", "batch_size=4"],
        ["cluster_config.run_id=run_2", "batch_size=8"],
    ):
      with self.subTest(changed=changed):
        self.assertNotEqual(
            resolve_config.config_fingerprint(
                resolve_config.initialize(changed)
            ),
            fingerprint,
        )

  def test_plain_config_normalizes_omegaconf_containers(self):
    hp = resolve_config.initialize(["cluster_config.run_id=run_1"])
    # An open section can hold an OmegaConf container with non-string keys.
    hp.config["env_kwargs"] = omegaconf.OmegaConf.create({1: "a", "b": [2]})
    self.assertEqual(
        resolve_config.plain_config(hp)["env_kwargs"], {"1": "a", "b": [2]}
    )
    # Mixed key types would otherwise break the sorted canonical JSON.
    resolve_config.config_fingerprint(hp)
    # A mandatory value that was never set fails instead of logging "???".
    hp.config["env_kwargs"] = omegaconf.OmegaConf.create({"m": "???"})
    with self.assertRaises(omegaconf.MissingMandatoryValue):
      resolve_config.plain_config(hp)

  def test_rollout_cache_params_follow_config(self):
    hp = resolve_config.initialize([
        "agentic_grpo_config.beta=0.0",
        "rollout_engine=vllm",
        "rollout_model_config.mesh.shape=(2,4,2)",
        "rollout_model_config.mesh.axis_names=('fsdp','tp','expert')",
        "rollout_model_config.lora_config={'rank': 16, 'alpha': 32.0}",
        "rollout_config.max_prompt_length=256",
        "rollout_config.total_generation_steps=128",
        "vllm_config.max_model_len=512",
        "vllm_config.enable_prefix_caching=true",
        "vllm_config.async_scheduling=true",
        "cluster_config.k8s.rollout.tpu_slice=tpuv5:2x2x2",
    ])
    self.assertEqual(
        resolve_config.rollout_cache_params(hp),
        gcs_cache.RolloutCacheKeyParams(
            tpu_slice="tpuv5:2x2x2",
            model_name="Qwen3-1.7B",
            sampler="vllm",
            max_prompt_length=256,
            max_response_length=128,
            vllm_max_model_len=512,
            mesh_tp=4,
            mesh_fsdp=2,
            mesh_expert=2,
            use_lora=True,
            lora_rank=16,
            enable_prefix_caching=True,
            vllm_async_scheduling=True,
        ),
    )
    # Without a model name, the model id names it; a MaxText rollout goes by
    # its MaxText model name.
    for overrides, model_name in (
        (("rollout_model_config.model_name=",), "Qwen/Qwen3-1.7B"),
        (
            (
                "model_config.model_source=maxtext",
                "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
                "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
                "weight_sync_config.mode=raiden",
            ),
            "qwen3-1.7b",
        ),
    ):
      with self.subTest(model_name=model_name):
        hp = resolve_config.initialize(
            ["agentic_grpo_config.beta=0.0", *overrides]
        )
        self.assertEqual(
            resolve_config.rollout_cache_params(hp).model_name, model_name
        )
    # In-flight weight updates turn on vLLM's prefix caching, and so the key's.
    hp = resolve_config.initialize([
        "agentic_grpo_config.beta=0.0",
        "vllm_config.enable_prefix_caching=false",
        "weight_sync_config.in_flight_weight_updates=true",
    ])
    self.assertTrue(
        resolve_config.rollout_cache_params(hp).enable_prefix_caching
    )

  def test_rollout_seed_defaults_to_42_and_validates_type(self):
    default_hp = resolve_config.initialize(["agentic_grpo_config.beta=0.0"])
    self.assertEqual(default_hp.config["rollout_config"]["seed"], 42)

    zero_hp = resolve_config.initialize(
        ["agentic_grpo_config.beta=0.0", "rollout_config.seed=0"]
    )
    self.assertEqual(zero_hp.config["rollout_config"]["seed"], 0)
    # Changing the rollout seed does not split the JAX compilation cache key.
    self.assertEqual(
        resolve_config.rollout_cache_params(default_hp),
        resolve_config.rollout_cache_params(zero_hp),
    )

    for bad_seed in ("null", "true", "false", "1.5", "'abc'"):
      with self.subTest(bad_seed=bad_seed):
        with self.assertRaisesRegex(
            TypeError, r"rollout_config\.seed must be a non-negative int"
        ):
          resolve_config.initialize([
              "agentic_grpo_config.beta=0.0",
              f"rollout_config.seed={bad_seed}",
          ])

    for neg_seed in ("-1", "-42"):
      with self.subTest(neg_seed=neg_seed):
        with self.assertRaisesRegex(
            ValueError, r"rollout_config\.seed must be non-negative"
        ):
          resolve_config.initialize([
              "agentic_grpo_config.beta=0.0",
              f"rollout_config.seed={neg_seed}",
          ])

  def test_rollout_cache_settings_fail_loud(self):
    # `k8s.sh` and the URI derivation must read `disable` the same way.
    with self.assertRaisesRegex(TypeError, "jax_cache.disable must be a bool"):
      resolve_config.initialize([
          "agentic_grpo_config.beta=0.0",
          "cluster_config.k8s.jax_cache.disable=y",
      ])
    # `k8s.sh` would save with `save: null`.
    for save in ("null", "'false'"):
      with self.subTest(save=save):
        with self.assertRaisesRegex(TypeError, "jax_cache.save must be a bool"):
          resolve_config.initialize([
              "agentic_grpo_config.beta=0.0",
              f"cluster_config.k8s.jax_cache.save={save}",
          ])
    for local_dir in ("''", "jax_cache", "null"):
      with self.subTest(local_dir=local_dir):
        with self.assertRaisesRegex(
            ValueError, "local_dir must be a non-empty absolute path"
        ):
          resolve_config.initialize([
              "agentic_grpo_config.beta=0.0",
              f"cluster_config.k8s.jax_cache.local_dir={local_dir}",
          ])
    for key in ("rollout_gcs_dir", "gcs_dir", "bucket"):
      for bad_type in ("123", "true", "[a]"):
        with self.subTest(key=key, bad_type=bad_type):
          with self.assertRaisesRegex(
              TypeError, f"jax_cache.{key} must be a str"
          ):
            resolve_config.initialize([
                "agentic_grpo_config.beta=0.0",
                f"cluster_config.k8s.jax_cache.{key}={bad_type}",
            ])
      with self.subTest(key=key, bad_type=None):
        hp = resolve_config.initialize(["agentic_grpo_config.beta=0.0"])
        hp.config["cluster_config"]["k8s"]["jax_cache"][key] = None
        with self.assertRaisesRegex(
            TypeError, f"jax_cache.{key} must be a str"
        ):
          resolve_config.finalize_dist_config(hp)
    for key in ("rollout_gcs_dir", "gcs_dir"):
      for bad_uri in (
          "my-bucket/cache",
          "s3://my-bucket/cache",
          "-bad",
          "gs://",
          "gs:///p",
          "' gs://r '",
      ):
        with self.subTest(key=key, bad_uri=bad_uri):
          with self.assertRaisesRegex(
              ValueError, f"jax_cache.{key} must start with 'gs://<bucket>'"
          ):
            resolve_config.initialize([
                "agentic_grpo_config.beta=0.0",
                f"cluster_config.k8s.jax_cache.{key}={bad_uri}",
            ])
    for bad_bucket in (
        "gs://",
        "gs:///p",
        "gs:/my-bucket",
        "s3://my-bucket",
        "/bad",
        "-bad",
        "' my-bucket '",
    ):
      with self.subTest(bad_bucket=bad_bucket):
        with self.assertRaisesRegex(
            ValueError,
            "jax_cache.bucket must be a GCS bucket name or 'gs://<bucket>' URI",
        ):
          resolve_config.initialize([
              "agentic_grpo_config.beta=0.0",
              f"cluster_config.k8s.jax_cache.bucket={bad_bucket}",
          ])
    with self.assertRaisesRegex(ValueError, "lora_config is missing 'rank'"):
      resolve_config.initialize([
          "agentic_grpo_config.beta=0.0",
          "rollout_model_config.lora_config={'alpha': 32.0}",
      ])

  def test_k8s_rollout_cache_uri_comes_from_the_config_only(self):
    base = ["agentic_grpo_config.beta=0.0"]
    digest = resolve_config.rollout_cache_params(
        resolve_config.initialize(base)
    ).cache_fingerprint()
    # Hardware, model, rollout slice topology and mesh, and the key's digest.
    derived = f"v5e/qwen3-1.7b/rollout_4x4_ep1_tp2_{digest}"
    bucket = "cluster_config.k8s.jax_cache.bucket=my-bucket"
    gcs_dir = "cluster_config.k8s.jax_cache.gcs_dir=gs://my-cache"
    rollout_gcs_dir = "cluster_config.k8s.jax_cache.rollout_gcs_dir=gs://r/"
    disable = "cluster_config.k8s.jax_cache.disable=true"
    cases = (
        ((), "''"),
        ((bucket,), f"gs://my-bucket/jax_cache/{derived}"),
        (
            ("cluster_config.k8s.jax_cache.bucket=gs://my-bucket",),
            f"gs://my-bucket/jax_cache/{derived}",
        ),
        ((bucket, "cluster_config.k8s.jax_cache.bucket=null"), "''"),
        ((bucket, gcs_dir), f"gs://my-cache/{derived}"),
        ((gcs_dir, rollout_gcs_dir), "gs://r"),
        ((bucket, disable), "''"),
        ((rollout_gcs_dir, disable), "''"),
    )
    # The settings the rollout node reads from its environment, set in the
    # launcher's: none of them may change the URI.
    stray_env = {
        "BUCKET": "stray",
        "DISABLE_JAX_CACHE": "1",
        "JAX_CACHE_BUCKET": "stray",
        "JAX_CACHE_GCS_DIR": "gs://stray",
        "ROLLOUT_JAX_CACHE_GCS_DIR": "gs://stray/rollout",
    }
    with mock.patch.dict(os.environ, stray_env):
      for overrides, uri in cases:
        with self.subTest(overrides=overrides):
          self.assertIn(
              f"\nexport K8S_JAX_CACHE_ROLLOUT_GCS_DIR={uri}\n",
              resolve_config.render_bash_exports(
                  resolve_config.initialize([*base, *overrides])
              ),
          )

  def test_role_env(self):
    hp = resolve_config.initialize([
        "cluster_config.roles.orchestrator.env.ORCH_FLAG=x",
        "cluster_config.roles.trainer.env.XLA_FLAGS='--xla_a --xla_b'",
        "cluster_config.roles.trainer.env.TPU_STDERR_LOG_LEVEL='0'",
        "cluster_config.roles.rollout.env.VLLM_LOGGING_LEVEL=DEBUG",
        "agentic_grpo_config.beta=0.0",
    ])
    self.assertEqual(
        resolve_config.role_env(hp),
        {
            "orchestrator": {"ORCH_FLAG": "x"},
            "trainer": {
                "XLA_FLAGS": "--xla_a --xla_b",
                "TPU_STDERR_LOG_LEVEL": "0",
            },
            "rollout": {"VLLM_LOGGING_LEVEL": "DEBUG"},
            "inference": {},
        },
    )
    proc = subprocess.run(
        [
            "bash",
            "-c",
            resolve_config.render_bash_exports(hp)
            + 'eval "w=(${ROLE_ENV_TRAINER})"; printf "%s\\n" "${w[@]}"',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertEqual(
        proc.stdout.splitlines(),
        ["XLA_FLAGS=--xla_a --xla_b", "TPU_STDERR_LOG_LEVEL=0"],
    )

    trainer = "cluster_config.roles.trainer.env"
    with self.assertRaisesRegex(TypeError, "keys and values must be strings"):
      resolve_config.initialize([f"{trainer}.FOO=1"])
    with self.assertRaisesRegex(TypeError, f"{trainer} must be a mapping"):
      resolve_config.initialize([f"{trainer}=null"])
    with self.assertRaisesRegex(
        ValueError, "run_inference_node resolved to false"
    ):
      resolve_config.initialize([
          "agentic_grpo_config.beta=0.0",
          "cluster_config.roles.inference.env.FOO=x",
      ])
    with self.assertRaisesRegex(
        ValueError, "target=external runs the processes"
    ):
      resolve_config.initialize([
          "cluster_config.target=external",
          "cluster_config.artifact_root=/artifacts/run",
          f"{trainer}.FOO=x",
      ])

  def test_role_env_rejects_credentials(self):
    trainer = "cluster_config.roles.trainer.env"
    for name in (
        "HF_TOKEN",
        "WANDB_API_KEY",
        "CUSTOM_SECRET",
        "DB_PASSWORD",
        "MY_CREDENTIAL",
        "DB_CREDENTIALS",
        "AWS_SECRET_ACCESS_KEY",
        "SSH_PRIVATE_KEY",
        "KAGGLE_KEY",
        "SECRET_KEY",
        "SERVICE_AUTH_KEY",
        "SANDBOX_SESSION_KEY",
        "SIGNING_KEY",
        "VLLM_ENCRYPTION_KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "API_KEY",
        "my_api_token",
    ):
      with self.subTest(name=name):
        with self.assertRaisesRegex(
            ValueError, f"{trainer}.*credential variable"
        ):
          resolve_config.initialize([f"{trainer}.{name}=x"])
    # Non-secret W&B/HF settings and mounted GCP key-file paths stay allowed.
    hp_allowed = resolve_config.initialize([
        "agentic_grpo_config.beta=0.0",
        "cluster_config.roles.orchestrator.env.WANDB_ENTITY=team",
        "cluster_config.roles.trainer.env.HF_HOME=/dev/shm/hf",
        (
            "cluster_config.roles.trainer.env.GOOGLE_APPLICATION_CREDENTIALS="
            "/var/secrets/gcp/key.json"
        ),
    ])
    self.assertEqual(
        resolve_config.role_env(hp_allowed)["trainer"][
            "GOOGLE_APPLICATION_CREDENTIALS"
        ],
        "/var/secrets/gcp/key.json",
    )

  def test_role_env_rejects_launcher_vars(self):
    trainer = "cluster_config.roles.trainer.env"
    for name, error in (
        ("T_BATCH_SIZE", "Tunix config override"),
        ("M_REMAT_POLICY", "MaxText config override"),
        ("OTEL_EXPORTER_OTLP_ENDPOINT", "otel_config.enable=true"),
        ("VERIFY_WEIGHTS", "weight_sync_config.verify_weights"),
        ("RAIDEN_USE_FFI", "weight_sync_config.raiden.use_ffi"),
        ("USE_RAIDEN_FFI", "weight_sync_config.raiden.use_ffi"),
        ("RAIDEN_BROADCAST_K", "weight_sync_config.raiden.broadcast_k"),
        ("ENABLE_MULTI_NUMA", "weight_sync_config.raiden.multi_numa"),
        (
            "IFRT_PROXY_GRPC_LARGE_TRANSFER_OPTIMIZATION_THRESHOLD_BYTES",
            "ifrt_proxy_large_transfer_threshold_bytes",
        ),
        ("WEIGHT_SYNC_PARALLEL_H2H", "weight_sync_config.raiden.auto_h2d"),
        ("SAVE_JAX_CACHE", r"on k8s.*cluster_config\.k8s\.jax_cache"),
        (
            "VLLM_DISABLE_COMPILE_CACHE",
            r"on k8s.*cluster_config\.k8s\.jax_cache",
        ),
        ("JAX_CACHE_SYNC_TIMEOUT_S", "not configurable on k8s"),
        *(
            (local_var, "accelerator/Pathways")
            for local_var in sorted(resolve_config.LOCAL_WORKER_ENV_VARS)
        ),
        ("TUNIX_WORKER_PORT", "launcher-managed"),
    ):
      with self.subTest(name=name):
        with self.assertRaisesRegex(ValueError, f"{trainer}.*{error}"):
          resolve_config.initialize([f"{trainer}.{name}=x"])
    for name in ("JAX_COMPILATION_CACHE_DIR", "VLLM_XLA_CACHE_PATH"):
      with self.subTest(rollout_cache_var=name):
        with self.assertRaisesRegex(
            ValueError,
            r"cluster_config\.roles\.rollout\.env.*on k8s.*"
            r"cluster_config\.k8s\.jax_cache",
        ):
          resolve_config.initialize([
              "agentic_grpo_config.beta=0.0",
              f"cluster_config.roles.rollout.env.{name}=/tmp/cache",
          ])
    for role in ("orchestrator", "rollout"):
      for name, error in (
          ("ORCHESTRATOR_ID", "sandbox run identity"),
          ("NAMESPACE", "kubernetes_config.namespace"),
          ("NODE_SELECTOR_KEY", "kubernetes_config.node_selector_key"),
          ("NODE_SELECTOR_VAL", "kubernetes_config.node_selector_val"),
      ):
        with self.subTest(role=role, name=name):
          with self.assertRaisesRegex(
              ValueError, f"cluster_config.roles.{role}.env.*{error}"
          ):
            resolve_config.initialize([
                "agentic_grpo_config.beta=0.0",
                f"cluster_config.roles.{role}.env.{name}=x",
            ])
    # LIBTPU_INIT_ARGS and trainer-side sandbox or compilation-cache path
    # overrides stay allowed.
    hp_allowed = resolve_config.initialize([
        "agentic_grpo_config.beta=0.0",
        f"{trainer}.LIBTPU_INIT_ARGS='--xla_tpu_scoped_vmem_limit_kib=65536'",
        f"{trainer}.ORCHESTRATOR_ID=custom-orch",
        f"{trainer}.NAMESPACE=custom-ns",
        f"{trainer}.NODE_SELECTOR_KEY=pool",
        f"{trainer}.NODE_SELECTOR_VAL=tpu",
        f"{trainer}.JAX_COMPILATION_CACHE_DIR=/tmp/trainer_jax_cache",
        f"{trainer}.VLLM_XLA_CACHE_PATH=/tmp/trainer_xla_cache",
    ])
    self.assertEqual(
        resolve_config.role_env(hp_allowed)["trainer"]["LIBTPU_INIT_ARGS"],
        "--xla_tpu_scoped_vmem_limit_kib=65536",
    )
    self.assertEqual(
        resolve_config.role_env(hp_allowed)["trainer"]["NAMESPACE"],
        "custom-ns",
    )
    self.assertEqual(
        resolve_config.role_env(hp_allowed)["trainer"][
            "JAX_COMPILATION_CACHE_DIR"
        ],
        "/tmp/trainer_jax_cache",
    )

  def test_render_bash_exports_evaluates_in_bash(self):
    hp = resolve_config.initialize([
        "model_config.model_name=Qwen3-0.6B",
        "model_config.model_source=maxtext",
        "model_config.model_path=/ckpt/qwen3-0.6b/0/items",
        "model_config.kwargs.maxtext_model_name=qwen3-0.6b",
        "weight_sync_config.mode=raiden",
        "kubernetes_config.namespace=swe-ns",
    ])
    exports_str = resolve_config.render_bash_exports(hp)
    proc = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            exports_str
            + '\necho "$CLUSTER_TARGET|$ACTOR_MAXTEXT_MODEL_NAME|'
            '$WEIGHT_SYNC_MODE|$SANDBOX_NAMESPACE|$TRAINER_MAIN|$DRY_RUN"',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    self.assertEqual(
        proc.stdout.strip(),
        "local|qwen3-0.6b|raiden|swe-ns|"
        "tunix.deployment.nodes.trainer.main|false",
    )

  def test_execution_targets_default_and_per_role_overrides(self):
    hp = resolve_config.initialize([])
    self.assertEqual(
        hp.cluster_targets,
        execution_target.ClusterTargets(
            trainer=execution_target.JAX_TPU,
            rollout=execution_target.JAX_TPU,
            inference=execution_target.JAX_TPU,
            placement=execution_target.Placement.DISAGGREGATED,
        ),
    )

    hp_override = resolve_config.initialize([
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run",
        "execution_targets.target=jax:gpu",
        "execution_targets.trainer=torch:tpu",
        "execution_targets.placement=disaggregated",
    ])
    self.assertEqual(
        hp_override.cluster_targets.trainer, execution_target.TORCH_TPU
    )
    self.assertEqual(
        hp_override.cluster_targets.rollout, execution_target.JAX_GPU
    )
    self.assertEqual(
        hp_override.cluster_targets.inference, execution_target.JAX_GPU
    )
    self.assertEqual(
        hp_override.config["cluster_config"]["local"]["trainer_devices"], "0,1"
    )
    self.assertEqual(
        hp_override.config["cluster_config"]["local"]["rollout_devices"], "2,3"
    )
    self.assertEqual(
        hp_override.config["cluster_config"]["local"]["inference_devices"], ""
    )

    hp_colocated = resolve_config.initialize([
        "execution_targets.target=jax:gpu",
        "execution_targets.placement=colocated",
        "cluster_config.local.trainer_devices=0,1,2,3",
    ])
    self.assertEqual(
        hp_colocated.config["cluster_config"]["local"]["rollout_devices"],
        "0,1,2,3",
    )
    self.assertEqual(
        hp_colocated.config["cluster_config"]["local"]["inference_devices"],
        "0,1,2,3",
    )

    hp_single_zero = resolve_config.initialize([
        "execution_targets.target=jax:gpu",
        "execution_targets.placement=colocated",
        "cluster_config.local.trainer_devices=0",
    ])
    self.assertEqual(
        hp_single_zero.config["cluster_config"]["local"]["trainer_devices"], "0"
    )
    self.assertEqual(
        hp_single_zero.config["cluster_config"]["local"]["rollout_devices"], "0"
    )
    self.assertEqual(
        hp_single_zero.config["cluster_config"]["local"]["inference_devices"],
        "0",
    )

    hp_disagg_ints = resolve_config.initialize([
        "execution_targets.target=jax:gpu",
        "cluster_config.local.trainer_devices=0",
        "cluster_config.local.rollout_devices=1",
        "cluster_config.local.inference_devices=0",
    ])
    self.assertEqual(
        hp_disagg_ints.config["cluster_config"]["local"]["trainer_devices"], "0"
    )
    self.assertEqual(
        hp_disagg_ints.config["cluster_config"]["local"]["rollout_devices"], "1"
    )
    self.assertEqual(
        hp_disagg_ints.config["cluster_config"]["local"]["inference_devices"],
        "0",
    )

  def test_local_auto_detect_devices_and_device_validation(self):
    hp_default = resolve_config.initialize([])
    self.assertFalse(
        hp_default.config["cluster_config"]["local"]["auto_detect_devices"]
    )
    self.assertIn(
        "export LOCAL_AUTO_DETECT_DEVICES=false\n",
        resolve_config.render_bash_exports(hp_default),
    )

    hp = resolve_config.initialize([
        "cluster_config.local.auto_detect_devices=true",
        "cluster_config.local.trainer_devices= 0,1 ",
        "cluster_config.local.inference_devices=   ",
    ])
    local = hp.config["cluster_config"]["local"]
    self.assertTrue(local["auto_detect_devices"])
    self.assertEqual(local["trainer_devices"], "0,1")
    self.assertEqual(local["inference_devices"], "")
    exports = resolve_config.render_bash_exports(hp)
    self.assertIn("export LOCAL_AUTO_DETECT_DEVICES=true\n", exports)
    self.assertIn("export LOCAL_TRAINER_DEVICES=0,1\n", exports)
    self.assertIn("export LOCAL_ROLLOUT_DEVICES=2,3\n", exports)
    self.assertIn("export LOCAL_INFERENCE_DEVICES=''\n", exports)

    with self.assertRaisesRegex(
        TypeError, r"cluster_config\.local\.auto_detect_devices must be a bool"
    ):
      resolve_config.initialize(
          ["cluster_config.local.auto_detect_devices=maybe"]
      )
    with self.assertRaisesRegex(
        TypeError, r"cluster_config\.local\.trainer_pathways must be a bool"
    ):
      resolve_config.initialize(
          ["cluster_config.local.trainer_pathways='false'"]
      )
    with self.assertRaisesRegex(
        TypeError,
        r"cluster_config\.local\.trainer_devices must be a str or non-negative"
        r" int",
    ):
      resolve_config.initialize(["cluster_config.local.trainer_devices=true"])
    with self.assertRaisesRegex(
        ValueError,
        r"cluster_config\.local\.trainer_devices must be non-negative",
    ):
      resolve_config.initialize(["cluster_config.local.trainer_devices=-1"])

  def test_execution_targets_validation_errors(self):
    for overrides, exc_type, pattern in (
        (
            ["execution_targets.target=123"],
            TypeError,
            "execution_targets.target must be a str",
        ),
        (
            ["execution_targets.placement=invalid_mode"],
            ValueError,
            "execution_targets.placement must be one of",
        ),
        (
            ["execution_targets.trainer=torch:gpu"],
            ValueError,
            "Unsupported execution target 'torch:gpu'",
        ),
        (
            [
                "cluster_config.target=external",
                "cluster_config.artifact_root=/artifacts/run",
                "execution_targets.trainer=jax:tpu",
                "execution_targets.rollout=jax:gpu",
                "execution_targets.placement=colocated",
            ],
            ValueError,
            "Placement 'colocated' requires identical execution targets",
        ),
        (
            [
                "execution_targets.trainer=torch:tpu",
                "execution_targets.rollout=jax:tpu",
                "execution_targets.placement=colocated",
            ],
            ValueError,
            "Placement 'colocated' requires identical execution targets",
        ),
        (
            ["weight_sync_config.mode=nccl"],
            ValueError,
            "weight_sync_mode='nccl' requires GPU accelerators on both trainer"
            " and rollout",
        ),
    ):
      with self.subTest(overrides=overrides):
        with self.assertRaisesRegex(exc_type, pattern):
          resolve_config.initialize(overrides)

  def test_otel_config_derivation_validation_and_env_invariant_fingerprint(
      self,
  ):
    defaults = resolve_config.initialize([])
    self.assertEqual(
        resolve_config.plain_config(defaults)["otel_config"],
        {
            "enable": False,
            "googlecloud": True,
            "export_jsonl": True,
            "endpoint": "",
            "export_dir": "",
            "export_interval_ms": 10000,
            "jsonl_flush_interval_ms": 60000,
            "export_timeout_s": 5.0,
            "dashboard_id": "",
            "dashboard_project": "",
        },
    )
    # `otel_config.googlecloud=false` works standalone for `launch.sh otel`
    # without requiring `otel_config.enable=true`.
    no_gc = resolve_config.initialize(["otel_config.googlecloud=false"])
    self.assertFalse(no_gc.config["otel_config"]["googlecloud"])
    exports = resolve_config.render_bash_exports(no_gc)
    self.assertIn("export OTEL_ENABLE=false\n", exports)
    self.assertIn("export OTEL_GOOGLECLOUD=false\n", exports)
    self.assertIn("export OTEL_DASHBOARD_ID=''\n", exports)
    self.assertIn("export OTEL_DASHBOARD_PROJECT=''\n", exports)

    local_hp = resolve_config.initialize(
        ["otel_config.enable=true", "cluster_config.ports.otel=4318"]
    )
    self.assertEqual(
        local_hp.config["otel_config"]["endpoint"], "http://localhost:4318"
    )

    k8s_hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.k8s.otel_id=alice-otel",
        "cluster_config.ports.otel=4319",
        "otel_config.enable=true",
        "otel_config.dashboard_id=dash-1",
        "otel_config.dashboard_project=proj-1",
    ])
    self.assertEqual(
        k8s_hp.config["otel_config"]["endpoint"], "http://alice-otel:4319"
    )
    self.assertEqual(k8s_hp.config["otel_config"]["dashboard_id"], "dash-1")
    self.assertEqual(
        k8s_hp.config["otel_config"]["dashboard_project"], "proj-1"
    )
    self.assertEqual(k8s_hp.config["otel_config"]["export_dir"], "")

    # Co-location with file-backed TrajectoryStore (`gs://` URI) and standalone
    # JSONL export on `target=external`.
    gcs_colocated = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.run_id=run_gcs_1",
        "trajectory_store_config.enable=true",
        "trajectory_store_config.backend=file",
        "trajectory_store_config.dir=gs://my-bucket/traj_store/",
        "otel_config.enable=true",
    ])
    self.assertEqual(
        gcs_colocated.config["otel_config"]["export_dir"],
        "gs://my-bucket/traj_store/run_gcs_1/otel",
    )
    # `otel_config.export_jsonl=false` opts out of auto-colocated JSONL writes.
    k8s_no_jsonl = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.k8s.otel_id=alice-otel",
        "cluster_config.run_id=run_gcs_1",
        "trajectory_store_config.enable=true",
        "trajectory_store_config.backend=file",
        "trajectory_store_config.dir=gs://my-bucket/traj_store/",
        "otel_config.enable=true",
        "otel_config.export_jsonl=false",
    ])
    self.assertEqual(k8s_no_jsonl.config["otel_config"]["export_dir"], "")
    self.assertEqual(
        k8s_no_jsonl.config["otel_config"]["endpoint"], "http://alice-otel:4317"
    )
    explicit_override = resolve_config.initialize([
        "cluster_config.run_id=run_gcs_1",
        "trajectory_store_config.enable=true",
        "trajectory_store_config.backend=file",
        "trajectory_store_config.dir=gs://my-bucket/traj_store/",
        "otel_config.enable=true",
        "otel_config.export_dir=gs://my-bucket/explicit_otel",
    ])
    self.assertEqual(
        explicit_override.config["otel_config"]["export_dir"],
        "gs://my-bucket/explicit_otel",
    )
    # Default relative `artifact_root` on `k8s` skips the colocated default
    # rather than failing on an implicit relative `otel_config.export_dir`.
    k8s_rel_traj = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.k8s.otel_id=alice-otel",
        "trajectory_store_config.enable=true",
        "otel_config.enable=true",
    ])
    self.assertEqual(k8s_rel_traj.config["otel_config"]["export_dir"], "")
    self.assertEqual(
        k8s_rel_traj.config["otel_config"]["endpoint"], "http://alice-otel:4317"
    )
    # Whitespace-only or bare-scheme `trajectory_store_config.dir` skips
    # derivation rather than writing to `/<run_id>/otel`.
    for bad_dir in ("'   '", "gs://"):
      hp_blank = resolve_config.initialize([
          "trajectory_store_config.enable=true",
          "trajectory_store_config.backend=file",
          f"trajectory_store_config.dir={bad_dir}",
          "otel_config.enable=true",
      ])
      self.assertEqual(hp_blank.config["otel_config"]["export_dir"], "")

    ext_jsonl = resolve_config.initialize([
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run",
        "otel_config.enable=true",
        "otel_config.export_dir=gs://my-bucket/custom_otel",
    ])
    self.assertEqual(ext_jsonl.config["otel_config"]["endpoint"], "")
    self.assertEqual(
        ext_jsonl.config["otel_config"]["export_dir"],
        "gs://my-bucket/custom_otel",
    )
    ext_colocated = resolve_config.initialize([
        "cluster_config.target=external",
        "cluster_config.artifact_root=/artifacts/run",
        "cluster_config.run_id=run_ext_1",
        "trajectory_store_config.enable=true",
        "otel_config.enable=true",
    ])
    self.assertEqual(
        ext_colocated.config["otel_config"]["export_dir"],
        "/artifacts/run/trajectory_store/run_ext_1/otel",
    )

    # Pod environments never leak into `otel_config` or `config_sha256`.
    common_args = [
        "cluster_config.target=k8s",
        "cluster_config.run_id=run_1",
        "cluster_config.k8s.orchestrator_id=u-orch",
        "cluster_config.k8s.trainer_id=u-train",
        "cluster_config.k8s.rollout_id=u-roll",
        "cluster_config.k8s.inference_id=u-inf",
        "cluster_config.k8s.otel_id=u-otel",
        "otel_config.enable=true",
    ]
    with mock.patch.dict(
        os.environ,
        {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://other:9999",
            "OTEL_METRIC_EXPORT_INTERVAL": "1234",
            "GOOGLE_CLOUD_PROJECT": "proj-a",
        },
    ):
      fp_a = resolve_config.config_fingerprint(
          resolve_config.initialize(common_args)
      )
    with mock.patch.dict(
        os.environ,
        {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "",
            "GOOGLE_CLOUD_PROJECT": "proj-b",
        },
    ):
      fp_b = resolve_config.config_fingerprint(
          resolve_config.initialize(common_args)
      )
    self.assertEqual(fp_a, fp_b)

    for overrides, exc_type, pattern in (
        (
            ["otel_config.enable=yes_please"],
            TypeError,
            "otel_config.enable must be a bool",
        ),
        (
            ["otel_config.googlecloud=yes_please"],
            TypeError,
            "otel_config.googlecloud must be a bool",
        ),
        (
            ["otel_config.export_jsonl=yes_please"],
            TypeError,
            "otel_config.export_jsonl must be a bool",
        ),
        (
            [
                "otel_config.enable=true",
                "otel_config.export_jsonl=false",
                "otel_config.export_dir=gs://my-bucket/otel",
            ],
            ValueError,
            "require otel_config.export_jsonl=true",
        ),
        (
            [
                "otel_config.enable=true",
                "otel_config.export_jsonl=false",
                "otel_config.jsonl_flush_interval_ms=30000",
            ],
            ValueError,
            "require otel_config.export_jsonl=true",
        ),
        (
            ["otel_config.endpoint=123"],
            TypeError,
            "otel_config.endpoint must be a str",
        ),
        (
            ["otel_config.export_interval_ms=true"],
            TypeError,
            "otel_config.export_interval_ms must be an int",
        ),
        (
            ["otel_config.export_interval_ms=0"],
            ValueError,
            "otel_config.export_interval_ms must be > 0",
        ),
        (
            ["otel_config.export_timeout_s=slow"],
            TypeError,
            "otel_config.export_timeout_s must be a number",
        ),
        (
            ["otel_config.export_timeout_s=0"],
            ValueError,
            "otel_config.export_timeout_s must be finite and > 0",
        ),
        (
            ["otel_config.endpoint=http://localhost:4317"],
            ValueError,
            "only take effect with otel_config.enable=true",
        ),
        (
            ["otel_config.dashboard_id=dash-1"],
            ValueError,
            "only take effect with otel_config.enable=true",
        ),
        (
            ["otel_config.dashboard_project=proj-1"],
            ValueError,
            "only take effect with otel_config.enable=true",
        ),
        (
            ["otel_config.export_interval_ms=5000"],
            ValueError,
            "only take effect with otel_config.enable=true",
        ),
        (
            ["otel_config.export_timeout_s=2.0"],
            ValueError,
            "only take effect with otel_config.enable=true",
        ),
        (
            ["otel_config.export_dir=/tmp/otel"],
            ValueError,
            "only take effect with otel_config.enable=true",
        ),
        (
            ["otel_config.export_dir=123"],
            TypeError,
            "otel_config.export_dir must be a str",
        ),
        (
            ["otel_config.jsonl_flush_interval_ms=0"],
            ValueError,
            "otel_config.jsonl_flush_interval_ms must be > 0",
        ),
        (
            ["otel_config.jsonl_flush_interval_ms=30000"],
            ValueError,
            "only take effect with otel_config.enable=true",
        ),
        (
            [
                "otel_config.enable=true",
                "otel_config.jsonl_flush_interval_ms=30000",
            ],
            ValueError,
            "only takes effect when otel_config.export_dir is set",
        ),
        (
            [
                "cluster_config.target=k8s",
                "otel_config.enable=true",
                "otel_config.export_dir=relative/otel",
            ],
            ValueError,
            "must be a URI or absolute path",
        ),
        (
            [
                "cluster_config.target=external",
                "cluster_config.artifact_root=/artifacts/run",
                "otel_config.enable=true",
                "otel_config.export_dir=relative/otel",
            ],
            ValueError,
            "must be a URI or absolute path",
        ),
        (
            [
                "cluster_config.run_id=run_1/../escape",
                "trajectory_store_config.enable=true",
                "trajectory_store_config.backend=file",
                "trajectory_store_config.dir=gs://my-bucket/traj",
                "otel_config.enable=true",
            ],
            ValueError,
            r"cluster_config\.run_id must match",
        ),
        (
            [
                "cluster_config.run_id='   '",
                "trajectory_store_config.enable=true",
                "trajectory_store_config.backend=file",
                "trajectory_store_config.dir=gs://my-bucket/traj",
                "otel_config.enable=true",
            ],
            ValueError,
            r"cluster_config\.run_id must match",
        ),
        (
            [
                "cluster_config.roles.rollout.env."
                "OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317"
            ],
            ValueError,
            r"set otel_config\.enable=true",
        ),
        (
            ["cluster_config.ports.otel=true"],
            TypeError,
            r"cluster_config\.ports\.otel must be an int",
        ),
        (
            ["cluster_config.ports.otel=4317.5"],
            TypeError,
            r"cluster_config\.ports\.otel must be an int",
        ),
        (
            ["cluster_config.ports.otel=0"],
            ValueError,
            r"cluster_config\.ports\.otel must be in 1\.\.65535",
        ),
        (
            ["cluster_config.ports.otel=70000"],
            ValueError,
            r"cluster_config\.ports\.otel must be in 1\.\.65535",
        ),
        (
            [
                "cluster_config.target=k8s",
                "cluster_config.k8s.otel_id=true",
            ],
            TypeError,
            r"cluster_config\.k8s\.otel_id must be a str",
        ),
        (
            [
                "cluster_config.target=k8s",
                "cluster_config.k8s.otel_id='   '",
            ],
            ValueError,
            (
                r"cluster_config\.k8s\.otel_id must be non-empty without"
                r" whitespace"
            ),
        ),
        (
            [
                "cluster_config.target=k8s",
                "cluster_config.k8s.otel_id=bad id",
            ],
            ValueError,
            (
                r"cluster_config\.k8s\.otel_id must be non-empty without"
                r" whitespace"
            ),
        ),
        (
            ["otel_config.enable=true", "otel_config.dashboard_id=dash-1"],
            ValueError,
            "dashboard_id and otel_config.dashboard_project must both be set",
        ),
        (
            [
                "cluster_config.target=external",
                "cluster_config.artifact_root=/artifacts/run",
                "otel_config.enable=true",
            ],
            ValueError,
            "requires an explicit otel_config.endpoint",
        ),
        (
            ["otel_config.enable=true", "otel_config.endpoint=http://no-port"],
            ValueError,
            "OTLP endpoint must include a valid host and explicit port",
        ),
    ):
      with self.subTest(overrides=overrides):
        with self.assertRaisesRegex(exc_type, pattern):
          resolve_config.initialize(overrides)

  def test_maxtext_pairing_with_torch_tpu_rollout(self):
    # `torch:tpu` rollout cannot load MaxTextForCausalLM.
    with self.assertRaisesRegex(
        ValueError,
        "execution_targets.rollout='torch:tpu' cannot use"
        " rollout_model_config.model_source='maxtext'",
    ):
      resolve_config.initialize([
          "execution_targets.trainer=jax:tpu",
          "execution_targets.rollout=torch:tpu",
          "rollout_model_config.model_source=maxtext",
          "rollout_model_config.kwargs.maxtext_model_name=qwen3.8-2.4t-a95b",
          "weight_sync_config.mode=none",
      ])

    base_pairing = [
        "execution_targets.trainer=jax:tpu",
        "execution_targets.rollout=torch:tpu",
        "actor_model_config.model_source=maxtext",
        "actor_model_config.model_path=gs://bucket/ckpt/0/items",
        "actor_model_config.kwargs.maxtext_model_name=qwen3.8-2.4t-a95b",
        "rollout_model_config.model_source=huggingface",
    ]
    # MaxText actor + HF torch:tpu rollout passes with converter on or sync off.
    for mode, use_converter in (("raiden", "true"), ("none", "false")):
      with self.subTest(mode=mode, use_converter=use_converter):
        hp = resolve_config.initialize([
            *base_pairing,
            f"weight_sync_config.mode={mode}",
            f"weight_sync_config.use_weight_converter={use_converter}",
        ])
        self.assertEqual(
            hp.config_mapping("actor_model_config")["model_source"], "maxtext"
        )
        self.assertEqual(
            hp.config_mapping("rollout_model_config")["model_source"],
            "huggingface",
        )

    # Active weight sync from MaxText actor to torch:tpu rollout requires
    # `use_weight_converter=true`.
    with self.assertRaisesRegex(
        ValueError,
        "requires weight_sync_config.use_weight_converter=true",
    ):
      resolve_config.initialize([
          *base_pairing,
          "weight_sync_config.mode=raiden",
          "weight_sync_config.use_weight_converter=false",
      ])
    with self.assertRaisesRegex(
        TypeError,
        r"weight_sync_config\.use_weight_converter must be a bool",
    ):
      resolve_config.initialize([
          *base_pairing,
          "weight_sync_config.mode=raiden",
          "weight_sync_config.use_weight_converter=disabled",
      ])

  def test_score_centering_auto_derives_and_validates_num_logprobs(self):
    for top_k, expected in ((64, 64), (1, 2)):
      hp = resolve_config.initialize([
          "agentic_grpo_config.score_centering=true",
          f"agentic_grpo_config.score_centering_top_k={top_k}",
      ])
      self.assertEqual(hp.config["rollout_config"]["num_logprobs"], expected)

    for packing_flag in (
        "rl_training_config.max_seq_tokens_per_device=4096",
        "rl_training_config.max_seq_token_per_tpu=4096",
    ):
      hp = resolve_config.initialize([
          "agentic_grpo_config.score_centering=true",
          "agentic_grpo_config.score_centering_top_k=8",
          packing_flag,
      ])
      self.assertEqual(hp.config["rollout_config"]["num_logprobs"], 8)
      self.assertEqual(
          hp.config["rl_training_config"]["max_seq_tokens_per_device"], 4096
      )

    sc = ["agentic_grpo_config.score_centering=true"]
    for bad_overrides, msg in (
        ([*sc, "rollout_config.num_logprobs=16"], "num_logprobs"),
        ([*sc, "rollout_engine=vanilla"], "vLLM rollout_engine"),
        (
            [*sc, "batch_size=8", "rl_training_config.mini_batch_size=4"],
            "mini_batch_size == batch_size",
        ),
    ):
      with self.subTest(overrides=bad_overrides):
        with self.assertRaisesRegex(ValueError, msg):
          resolve_config.initialize(bad_overrides)

    for bad_types in (
        ["rollout_config.num_logprobs=true"],
        [*sc, "rollout_config.num_logprobs=true"],
        ["agentic_grpo_config.score_centering_eps=null"],
    ):
      with self.subTest(overrides=bad_types):
        with self.assertRaisesRegex(TypeError, "must be an? "):
          resolve_config.initialize(bad_types)

  def test_basic_weight_sync_mode_validation(self):
    hp = resolve_config.initialize(["weight_sync_config.mode=basic"])
    self.assertEqual(hp.config_mapping("weight_sync_config")["mode"], "basic")
    self.assertIs(resolve_config.rollout_init_with_random_weights(hp), True)

    with self.assertRaisesRegex(
        ValueError,
        r"weight_sync_config\.mode='basic' requires"
        r" rollout_engine='inprocess_vllm'",
    ):
      resolve_config.initialize([
          "weight_sync_config.mode=basic",
          "rollout_engine=vanilla",
      ])

    with self.assertRaisesRegex(
        ValueError,
        r"A MaxText inprocess_vllm rollout.* needs"
        r" weight_sync_config\.mode=raiden, got 'basic'",
    ):
      resolve_config.initialize([
          "model_config.model_source=maxtext",
          "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
          "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
          "weight_sync_config.mode=basic",
      ])

def _has_key(config: object, dotted_key: str) -> bool:
  """Returns whether the nested mapping `config` has `dotted_key`."""
  node = config
  for part in dotted_key.split("."):
    if not isinstance(node, dict) or part not in node:
      return False
    node = node[part]
  return True


class RetiredKeysTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="key_no_node_reads",
          override="model_config.model_display=true",
          message=(
              "model_config.model_display is no longer a config key: the"
              " distributed RL nodes never read it, so remove it"
          ),
      ),
      dict(
          testcase_name="key_of_a_role_mesh",
          override="actor_model_config.mesh.allocation_policy=COMPACT",
          message=(
              "actor_model_config.mesh.allocation_policy is no longer a"
              " config key"
          ),
      ),
      dict(
          testcase_name="key_of_a_removed_section",
          override="training_config.max_steps=5",
          message=(
              "training_config is no longer a config key: .* set"
              " rl_training_config instead"
          ),
      ),
      dict(
          testcase_name="key_with_one_legal_value",
          override="vllm_config.server_mode=true",
          message=(
              "vllm_config.server_mode is no longer a config key: the vLLM"
              " rollout engines always run in server mode"
          ),
      ),
      dict(
          testcase_name="key_derived_from_use_rollout_logps",
          override="rollout_config.return_logprobs=true",
          message=(
              "rollout_config.return_logprobs is no longer a config key:"
              " derived from agentic_grpo_config.use_rollout_logps"
          ),
      ),
      dict(
          testcase_name="key_derived_from_the_mesh",
          override="vllm_config.tensor_parallel_size=2",
          message="it is the 'tp' axis of rollout_model_config.mesh",
      ),
      dict(
          testcase_name="moved_key",
          override="cluster_config.ports.trainer=20050",
          message=(
              "cluster_config.ports.trainer is no longer a config key: moved"
              " to cluster_config.roles.trainer.port"
          ),
      ),
      dict(
          testcase_name="key_of_a_moved_section",
          override="cluster_config.role_env.trainer.HF_HOME=/dev/shm/hf",
          message=(
              "cluster_config.role_env is no longer a config key: moved to"
              " cluster_config.roles.<role>.env"
          ),
      ),
      dict(
          testcase_name="key_split_per_role",
          override="cluster_config.k8s.user_container_memory=56G",
          message=(
              "moved to cluster_config.roles.trainer.memory.request and"
              " cluster_config.roles.rollout.memory.request"
          ),
      ),
      dict(
          testcase_name="limit_split_per_role",
          override="cluster_config.k8s.user_container_memory_limit=80G",
          message=(
              "moved to cluster_config.roles.trainer.memory.limit and"
              " cluster_config.roles.rollout.memory.limit"
          ),
      ),
      dict(
          testcase_name="renamed_pathways_memory",
          override="cluster_config.k8s.pathways_worker_memory=120G",
          message=(
              "cluster_config.k8s.pathways_worker_memory is no longer a config"
              " key: moved to cluster_config.pathways.server_memory.request"
          ),
      ),
  )
  def test_override_fails_with_what_to_do_instead(
      self, override: str, message: str
  ):
    with self.assertRaisesRegex(ValueError, message):
      resolve_config.initialize([override])

  def test_override_file_fails_the_same_way(self):
    task_yaml = self.create_tempfile(
        "task.yaml", "rl_training_config:\n  max_inflight_computations: 2\n"
    )
    with self.assertRaisesRegex(
        ValueError,
        "rl_training_config.max_inflight_computations is no longer a config"
        " key: the distributed RL nodes never read it",
    ):
      resolve_config.initialize([f"override_config_file={task_yaml.full_path}"])

  def test_every_retired_key_fails_with_its_hint(self):
    for key, hint in resolve_config._RETIRED_KEYS.items():
      with self.subTest(key=key):
        with self.assertRaises(ValueError) as raised:
          resolve_config.initialize([f"{key}=1"])
        self.assertEqual(
            str(raised.exception), f"{key} is no longer a config key: {hint}."
        )

  def test_other_unknown_keys_keep_the_unknown_key_error(self):
    with self.assertRaisesRegex(
        cli_config.UnknownConfigKeyError,
        "Unknown configuration key 'rollout_config.not_a_key'",
    ):
      resolve_config.initialize(["rollout_config.not_a_key=1"])

  def test_no_retired_key_is_in_the_base_config(self):
    base = omegaconf.OmegaConf.to_container(
        omegaconf.OmegaConf.load(resolve_config.DEFAULT_BASE_CONFIG_PATH)
    )
    still_in_base = [
        key for key in resolve_config._RETIRED_KEYS if _has_key(base, key)
    ]
    self.assertEmpty(still_in_base)


class UnimplementedKeysTest(parameterized.TestCase):
  """Keys kept with a TODO; any value but the accepted one fails."""

  def test_base_config_accepts_the_defaults(self):
    hp = resolve_config.initialize([])
    for key, (accepted, _) in resolve_config._UNIMPLEMENTED_KEYS.items():
      section, _, name = key.rpartition(".")
      value = hp.config_mapping(section)[name] if section else hp.config[name]
      with self.subTest(key=key):
        self.assertEqual(value, accepted)

  def test_every_key_rejects_another_value(self):
    for key, (accepted, _) in resolve_config._UNIMPLEMENTED_KEYS.items():
      value = 2 if accepted is not None else 3
      with self.subTest(key=key):
        with self.assertRaisesRegex(
            NotImplementedError,
            rf"{re.escape(key)}={value} is not supported yet .*; leave it at"
            rf" {accepted!r}\.",
        ):
          resolve_config.initialize([f"{key}={value}"])

  @parameterized.named_parameters(
      dict(
          testcase_name="rng_seed",
          override="actor_model_config.rng_seed=0",
          message="LoRA always initializes with seed 0",
      ),
      dict(
          testcase_name="epochs",
          override="num_train_epochs=1",
          message="rl_training_config.max_steps sets the training length",
      ),
      dict(
          testcase_name="evaluation",
          override="rl_training_config.eval_every_n_steps=10",
          message="runs no evaluation yet",
      ),
      dict(
          testcase_name="bool_is_not_one",
          override="agentic_grpo_config.num_iterations=true",
          message="each rollout batch gets one optimizer pass",
      ),
      dict(
          testcase_name="float_is_not_one",
          override="agentic_grpo_config.num_iterations=1.0",
          message="each rollout batch gets one optimizer pass",
      ),
  )
  def test_message_says_why(self, override: str, message: str):
    with self.assertRaisesRegex(NotImplementedError, message):
      resolve_config.initialize([override])

  def test_no_unimplemented_key_is_retired(self):
    self.assertEmpty(
        set(resolve_config._UNIMPLEMENTED_KEYS)
        & set(resolve_config._RETIRED_KEYS)
    )


class RolesTest(absltest.TestCase):

  def test_each_role_has_its_own_memory(self):
    exports = resolve_config.render_bash_exports(
        resolve_config.initialize([
            "cluster_config.roles.orchestrator.memory.request=64G",
            "cluster_config.roles.orchestrator.memory.limit=96G",
            "cluster_config.roles.trainer.memory.request=260G",
            "cluster_config.roles.trainer.memory.limit=340G",
        ])
    )
    for line in (
        "export K8S_CPU_MEMORY=64G",
        "export K8S_CPU_MEMORY_LIMIT=96G",
        "export K8S_TRAINER_MEMORY=260G",
        "export K8S_TRAINER_MEMORY_LIMIT=340G",
        "export K8S_ROLLOUT_MEMORY=48G",
        "export K8S_ROLLOUT_MEMORY_LIMIT=70G",
    ):
      self.assertIn(f"{line}\n", exports)

  def test_empty_memory_exports_empty(self):
    exports = resolve_config.render_bash_exports(
        resolve_config.initialize([
            "cluster_config.roles.trainer.memory.request=''",
            "cluster_config.roles.trainer.memory.limit=''",
        ])
    )
    self.assertIn("export K8S_TRAINER_MEMORY=''\n", exports)
    self.assertIn("export K8S_TRAINER_MEMORY_LIMIT=''\n", exports)

  def test_memory_fields_must_be_strings(self):
    for role in ("orchestrator", "trainer", "rollout"):
      for field in ("request", "limit"):
        with self.subTest(role=role, field=field):
          with self.assertRaisesRegex(
              TypeError,
              rf"cluster_config\.roles\.{role}\.memory\.{field} must be a"
              r" str",
          ):
            resolve_config.initialize(
                [f"cluster_config.roles.{role}.memory.{field}=64"]
            )

  def test_memory_must_be_a_request_and_limit_mapping(self):
    with self.assertRaisesRegex(
        TypeError,
        r"cluster_config\.roles\.trainer\.memory must be a mapping of"
        r" `request` and `limit`",
    ):
      resolve_config.initialize(["cluster_config.roles.trainer.memory=64G"])

  def test_roles_are_the_four_processes(self):
    roles = resolve_config.initialize([]).config_mapping("cluster_config")[
        "roles"
    ]
    self.assertEqual(tuple(roles), resolve_config.PROCESS_ROLES)
    self.assertNotIn("memory", roles["inference"])


class LauncherSettingsTest(absltest.TestCase):
  """The Pathways, Raiden and reservation settings `k8s.sh` passes on."""

  def _exports(self, *overrides: str) -> str:
    return resolve_config.render_bash_exports(
        resolve_config.initialize(list(overrides))
    )

  def test_defaults_match_the_former_environment_defaults(self):
    exports = self._exports()
    for line in (
        "export WEIGHT_SYNC_RAIDEN_USE_FFI=''",
        "export WEIGHT_SYNC_RAIDEN_DATA_NICS=eth0",
        "export WEIGHT_SYNC_RAIDEN_BROADCAST_K=64",
        "export WEIGHT_SYNC_RAIDEN_MULTI_NUMA=false",
        "export K8S_TPU_RESERVATION=''",
        "export K8S_PATHWAYS_IFRT_THRESHOLD_BYTES=''",
        "export K8S_PATHWAYS_WORKER_ENV_JSON='{}'",
        "export K8S_PATHWAYS_PROXY_EXTRA_ARGS=''",
        "export K8S_PATHWAYS_SIDECAR_IMAGE=''",
        "export K8S_PATHWAYS_SIDECAR_MEMORY=16Gi",
        "export K8S_PATHWAYS_SIDECAR_MEMORY_LIMIT=''",
        "export K8S_PATHWAYS_SIDECAR_SHM=true",
        "export K8S_PATHWAYS_CKPT_GCSFUSE_BUCKET=''",
        "export K8S_PATHWAYS_CKPT_GCSFUSE_MOUNT_PATH=/gcs/ckpt",
        (
            "export K8S_PATHWAYS_CKPT_GCSFUSE_MOUNT_OPTIONS="
            "implicit-dirs,metadata-cache:negative-ttl-secs:0"
        ),
        "export K8S_ENABLE_PATHWAYS_PERSISTENCE=false",
        "export K8S_TRAINER_SIDECAR_IMAGE=''",
        "export K8S_TRAINER_SIDECAR_COMMAND=''",
        "export K8S_TRAINER_TERMINATION_GRACE_SECONDS=''",
        "export K8S_ROLLOUT_ENABLE_PATHWAYS_PERSISTENCE=false",
        "export K8S_PATHWAYS_PROXY_MEMORY=16G",
        "export K8S_PATHWAYS_PROXY_MEMORY_LIMIT=190G",
        "export K8S_PATHWAYS_RM_MEMORY=4G",
        "export K8S_PATHWAYS_RM_MEMORY_LIMIT=32G",
        "export K8S_PATHWAYS_SERVER_MEMORY=100G",
        "export K8S_PATHWAYS_SERVER_MEMORY_LIMIT=''",
    ):
      self.assertIn(f"{line}\n", exports)

  def test_overrides_reach_the_exports(self):
    exports = self._exports(
        "weight_sync_config.raiden.use_ffi=false",
        "weight_sync_config.raiden.data_nics=",
        "weight_sync_config.raiden.multi_numa=true",
        "cluster_config.k8s.tpu_reservation=my-res",
        (
            "cluster_config.pathways.trainer.ifrt_proxy_large_transfer_threshold"
            "_bytes=16777216"
        ),
        "cluster_config.pathways.worker_env.LIBTPU_INIT_ARGS=--a=1 --b=2",
        # As in a role's `env`, a value that parses as a bool or a number
        # needs quotes.
        "cluster_config.pathways.worker_env.SKIP_X='true'",
        "cluster_config.pathways.proxy_extra_args=--xla_a=1 --xla_b=2",
        "cluster_config.pathways.sidecar.image=sidecar:v1",
        "cluster_config.pathways.sidecar.shm=false",
        "cluster_config.pathways.sidecar.memory.limit=20Gi",
        (
            "cluster_config.pathways.trainer.checkpoint_gcsfuse.bucket="
            "gs://my-bucket/"
        ),
        (
            "cluster_config.pathways.trainer.checkpoint_gcsfuse.mount_path="
            "/mnt/ckpt"
        ),
        (
            "cluster_config.pathways.trainer.checkpoint_gcsfuse.mount_options="
            "only-dir=a"
        ),
        "cluster_config.target=k8s",
        "cluster_config.k8s.tunix_image=tunix:v1",
        "cluster_config.pathways.trainer.checkpoint_backend=pathways_persistence",
        "cluster_config.pathways.rollout.persistence=true",
        "cluster_config.pathways.rm_memory.limit=''",
        "cluster_config.pathways.server_memory.limit=120G",
    )
    for line in (
        "export WEIGHT_SYNC_RAIDEN_USE_FFI=false",
        "export WEIGHT_SYNC_RAIDEN_DATA_NICS=''",
        "export WEIGHT_SYNC_RAIDEN_MULTI_NUMA=true",
        "export K8S_TPU_RESERVATION=my-res",
        "export K8S_PATHWAYS_IFRT_THRESHOLD_BYTES=16777216",
        (
            "export K8S_PATHWAYS_WORKER_ENV_JSON="
            """'{"LIBTPU_INIT_ARGS": "--a=1 --b=2", "SKIP_X": "true"}'"""
        ),
        "export K8S_PATHWAYS_PROXY_EXTRA_ARGS='--xla_a=1 --xla_b=2'",
        "export K8S_PATHWAYS_SIDECAR_IMAGE=sidecar:v1",
        "export K8S_PATHWAYS_SIDECAR_SHM=false",
        "export K8S_PATHWAYS_SIDECAR_MEMORY_LIMIT=20Gi",
        "export K8S_PATHWAYS_CKPT_GCSFUSE_BUCKET=gs://my-bucket/",
        "export K8S_PATHWAYS_CKPT_GCSFUSE_MOUNT_PATH=/mnt/ckpt",
        "export K8S_PATHWAYS_CKPT_GCSFUSE_MOUNT_OPTIONS=only-dir=a",
        "export K8S_ENABLE_PATHWAYS_PERSISTENCE=true",
        "export K8S_ROLLOUT_ENABLE_PATHWAYS_PERSISTENCE=true",
        "export K8S_PATHWAYS_RM_MEMORY_LIMIT=''",
        "export K8S_PATHWAYS_SERVER_MEMORY_LIMIT=120G",
    ):
      self.assertIn(f"{line}\n", exports)

  def test_malformed_settings_fail(self):
    for override, error, message in (
        (
            "weight_sync_config.raiden.use_ffi=1",
            TypeError,
            "raiden.use_ffi must be a bool or null",
        ),
        (
            "weight_sync_config.raiden.multi_numa=1",
            TypeError,
            "raiden.multi_numa must be a bool",
        ),
        (
            "weight_sync_config.raiden.auto_h2d=1",
            TypeError,
            "raiden.auto_h2d must be a bool",
        ),
        (
            "weight_sync_config.raiden.broadcast_k=0",
            ValueError,
            "raiden.broadcast_k must be a positive int",
        ),
        (
            "weight_sync_config.raiden.broadcast_k=true",
            ValueError,
            "raiden.broadcast_k must be a positive int",
        ),
        (
            (
                "cluster_config.pathways.trainer.ifrt_proxy_large_transfer_threshold"
                "_bytes=0"
            ),
            ValueError,
            r"must be null or an int in \[1, 2\*\*63 - 1\]",
        ),
        (
            "cluster_config.pathways.trainer.checkpoint_backend=true",
            ValueError,
            "pathways.trainer.checkpoint_backend must be one of",
        ),
        (
            "cluster_config.pathways.rollout.persistence=1",
            TypeError,
            "pathways.rollout.persistence must be a bool",
        ),
        (
            "cluster_config.pathways.sidecar.shm=1",
            TypeError,
            "pathways.sidecar.shm must be a bool",
        ),
        (
            "cluster_config.pathways.trainer.checkpoint_gcsfuse.bucket=7",
            TypeError,
            r"trainer\.checkpoint_gcsfuse\.bucket must be a str",
        ),
        (
            (
                "cluster_config.pathways.trainer.checkpoint_gcsfuse.bucket="
                "gs://b/prefix"
            ),
            ValueError,
            r"trainer\.checkpoint_gcsfuse: invalid checkpoint GCSFuse bucket",
        ),
        (
            # Checked with no bucket set too.
            (
                "cluster_config.pathways.trainer.checkpoint_gcsfuse.mount_path="
                "gcs/ckpt"
            ),
            ValueError,
            r"trainer\.checkpoint_gcsfuse: .* must be an absolute path",
        ),
        (
            "cluster_config.pathways.proxy_extra_args=7",
            TypeError,
            "pathways.proxy_extra_args must be a str",
        ),
        (
            "cluster_config.pathways.rm_memory.limit=7",
            TypeError,
            r"pathways\.rm_memory\.limit must be a str",
        ),
        (
            "cluster_config.pathways.sidecar.memory=16Gi",
            TypeError,
            (
                r"pathways\.sidecar\.memory must be a mapping of `request`"
                r" and `limit`"
            ),
        ),
        (
            "cluster_config.k8s.tpu_reservation=7",
            TypeError,
            "k8s.tpu_reservation must be a str",
        ),
        (
            "cluster_config.pathways.worker_env.SOME_VAR=7",
            TypeError,
            "worker_env.SOME_VAR must be a string",
        ),
        (
            # The Pathways template sets it; it has its own key.
            "cluster_config.pathways.worker_env.RAIDEN_BROADCAST_K='128'",
            ValueError,
            (
                "worker_env: Pathways worker environment variable"
                " 'RAIDEN_BROADCAST_K' is set by the template"
            ),
        ),
        (
            "cluster_config.pathways.worker_env.HF_TOKEN='secret'",
            ValueError,
            "worker_env rejects 'HF_TOKEN'.*credential variable",
        ),
        (
            "cluster_config.pathways.worker_env.SECRET='secret'",
            ValueError,
            "worker_env rejects 'SECRET'.*credential variable",
        ),
        (
            "cluster_config.pathways.worker_env.AWS_SECRET_ACCESS_KEY='secret'",
            ValueError,
            "worker_env rejects 'AWS_SECRET_ACCESS_KEY'.*credential variable",
        ),
        (
            "cluster_config.pathways.worker_env.KAGGLE_KEY='secret'",
            ValueError,
            "worker_env rejects 'KAGGLE_KEY'.*credential variable",
        ),
        (
            "cluster_config.pathways.worker_env.SANDBOX_SESSION_KEY='secret'",
            ValueError,
            "worker_env rejects 'SANDBOX_SESSION_KEY'.*credential variable",
        ),
    ):
      with self.subTest(override=override):
        with self.assertRaisesRegex(error, message):
          resolve_config.initialize([override])

  def test_checkpoint_backend_applies_to_a_k8s_pathways_training_trainer(self):
    k8s = ("cluster_config.target=k8s", "cluster_config.k8s.tunix_image=tunix:v1")
    key = "cluster_config.pathways.trainer.checkpoint_backend"
    for overrides, expected in (
        ((*k8s,), None),
        ((*k8s, f"{key}=pathways_persistence"), "pathways_persistence"),
        (
            (
                *k8s,
                *_MAXTEXT_TRAINING_OVERRIDES,
                "cluster_config.pathways.server_image=server:v1",
                "cluster_config.pathways.proxy_image=proxy_server:v1",
                f"{key}=colocated_python",
            ),
            "colocated_python",
        ),
        ((f"{key}=pathways_persistence",), None),
        ((*k8s, f"{key}=pathways_persistence", "run_mode=eval"), None),
        (
            (
                *k8s,
                f"{key}=pathways_persistence",
                "cluster_config.k8s.trainer.jobset_yaml=jobset.tpu.yaml",
            ),
            None,
        ),
    ):
      with self.subTest(overrides=overrides):
        hp = resolve_config.initialize(list(overrides))
        self.assertEqual(
            resolve_config.effective_trainer_checkpoint_backend(hp), expected
        )
        self.assertIn(
            "export K8S_ENABLE_PATHWAYS_PERSISTENCE="
            f"{'true' if expected == 'pathways_persistence' else 'false'}\n",
            resolve_config.render_bash_exports(hp),
        )

  def test_colocated_python_embeds_the_sidecar_unless_an_image_is_set(self):
    colocated = (
        "cluster_config.target=k8s",
        "cluster_config.k8s.tunix_image=tunix:v1",
        *_MAXTEXT_TRAINING_OVERRIDES,
        "cluster_config.pathways.server_image=server:v1",
        "cluster_config.pathways.proxy_image=proxy_server:v1",
        "cluster_config.pathways.trainer.checkpoint_backend=colocated_python",
    )
    embedded = (
        "export K8S_TRAINER_SIDECAR_IMAGE=tunix:v1\n"
        "export K8S_TRAINER_SIDECAR_COMMAND=/usr/local/bin/"
        "pathways-colocated-sidecar\n"
        "export K8S_TRAINER_TERMINATION_GRACE_SECONDS=120\n"
    )
    self.assertIn(embedded, self._exports(*colocated))
    # The manifest generator treats a blank image as no image.
    self.assertIn(
        embedded,
        self._exports(*colocated, "cluster_config.pathways.sidecar.image=' '"),
    )
    # A grace period from the config wins, and leaves the other roles' export.
    grace = self._exports(
        *colocated, "cluster_config.k8s.termination_grace_seconds=45"
    )
    self.assertIn("export K8S_TRAINER_TERMINATION_GRACE_SECONDS=45\n", grace)
    self.assertIn("export K8S_TERMINATION_GRACE_SECONDS=45\n", grace)
    self.assertIn(
        "export K8S_TERMINATION_GRACE_SECONDS=''\n", self._exports(*colocated)
    )
    # A user's sidecar image runs its own entrypoint, under any backend, and
    # its Pathways worker pods get the same time to stop.
    own = (
        "export K8S_TRAINER_SIDECAR_IMAGE=s:v1\n"
        "export K8S_TRAINER_SIDECAR_COMMAND=''\n"
        "export K8S_TRAINER_TERMINATION_GRACE_SECONDS=120\n"
    )
    own_image = "cluster_config.pathways.sidecar.image=s:v1"
    for overrides in (colocated, colocated[:2]):
      self.assertIn(own, self._exports(*overrides, own_image))
    # A trainer on another template runs no sidecar.
    self.assertIn(
        "export K8S_TRAINER_TERMINATION_GRACE_SECONDS=''\n",
        self._exports(
            *colocated[:2],
            own_image,
            "cluster_config.k8s.trainer.jobset_yaml=jobset.tpu.yaml",
        ),
    )

  def test_colocated_python_needs_pathways_images_pinned_to_one_tag(self):
    colocated = (
        "cluster_config.target=k8s",
        "cluster_config.k8s.tunix_image=tunix:v1",
        *_MAXTEXT_TRAINING_OVERRIDES,
        "cluster_config.pathways.trainer.checkpoint_backend=colocated_python",
    )
    server = "cluster_config.pathways.server_image"
    proxy = "cluster_config.pathways.proxy_image"
    for images in (
        (),  # The base config's `:latest`.
        (f"{server}=reg:5000/server:v1", f"{proxy}=reg:5000/proxy_server:v2"),
        (f"{server}=reg:5000/server:v1", f"{proxy}=reg:5000/proxy_server"),
        (f"{server}=server:latest", f"{proxy}=proxy_server:latest"),
        (f"{server}=server@sha256:ab", f"{proxy}=proxy_server@sha256:cd"),
    ):
      with self.subTest(images=images):
        with self.assertRaisesRegex(ValueError, "pinned to the same tag"):
          resolve_config.initialize([*colocated, *images])
    overlay = self.create_tempfile(
        content=(
            'cluster_config:\n  pathways:\n    server_image: "a\\n/server:v1"\n'
            '    proxy_image: "proxy_server:v1"\n'
        )
    )
    with self.assertRaisesRegex(
        ValueError, "server_image must not contain whitespace"
    ):
      resolve_config.initialize(
          [*colocated, f"override_config_file={overlay.full_path}"]
      )
    resolve_config.initialize([
        *colocated,
        f"{server}=reg:5000/server:v1",
        f"{proxy}=reg:5000/proxy_server:v1@sha256:ab",
    ])
    # Other backends take any images.
    resolve_config.initialize([*colocated[:-1], f"{server}=server:v1"])

  def test_checkpoint_backend_rejects_settings_it_cannot_run(self):
    k8s = ("cluster_config.target=k8s", "cluster_config.k8s.tunix_image=tunix:v1")
    key = "cluster_config.pathways.trainer.checkpoint_backend"
    extra = "dist_training_config.maxtext_extra_config"
    maxtext = (
        *k8s,
        *_MAXTEXT_TRAINING_OVERRIDES,
        "cluster_config.pathways.server_image=server:v1",
        "cluster_config.pathways.proxy_image=proxy_server:v1",
    )
    for overrides, message in (
        ((*k8s, f"{key}=colocated_python"), "needs the MaxText trainer"),
        (
            (
                *maxtext,
                f"{key}=colocated_python",
                f"{extra}.enable_single_controller=false",
            ),
            "enable_single_controller must stay true",
        ),
        (
            # A quoted "false" is a truthy string that MaxText parses as false.
            (
                *maxtext,
                f"{key}=colocated_python",
                f"{extra}.enable_single_controller='false'",
            ),
            "enable_single_controller must stay true",
        ),
        (
            (
                *maxtext,
                f"{key}=pathways_persistence",
                f"{extra}.checkpoint_storage_use_ocdbt=true",
            ),
            "writes plain Zarr2 only; drop or set false .*use_ocdbt",
        ),
        (
            (
                *maxtext,
                f"{key}=pathways_persistence",
                f"{extra}.checkpoint_storage_use_zarr3=true",
            ),
            "writes plain Zarr2 only; drop or set false .*use_zarr3",
        ),
        (
            (*maxtext, f"{extra}.colocated_python_checkpointing=true"),
            "colocated_python_checkpointing .set cluster_config.pathways"
            ".trainer.checkpoint_backend instead",
        ),
        (
            (*k8s, "cluster_config.pathways.trainer.persistence=true"),
            "moved to cluster_config.pathways.trainer.checkpoint_backend",
        ),
    ):
      with self.subTest(overrides=overrides):
        with self.assertRaisesRegex(ValueError, message):
          resolve_config.initialize(list(overrides))
    # What each backend accepts: OCDBT off under persistence, on otherwise.
    resolve_config.initialize([
        *maxtext,
        f"{key}=pathways_persistence",
        f"{extra}.checkpoint_storage_use_ocdbt=false",
    ])
    resolve_config.initialize([
        *maxtext,
        f"{key}=colocated_python",
        f"{extra}.checkpoint_storage_use_zarr3=true",
        f"{extra}.enable_single_controller=true",
        # A cap is allowed: it trades asynchronous saves for less host memory.
        "dist_training_config.ckpt_d2h_concurrent_gb=32",
    ])

  def test_worker_env_values_pass_through_unchanged(self):
    # `k8s.sh` passes the variables to the manifest generator as JSON, so any
    # string value survives.
    env = {"A": "x\ry=z", "B": "a\nb", "C": " padded", "D": '"quoted"'}
    overlay = self.create_tempfile(
        content=(
            "cluster_config:\n  pathways:\n    worker_env: "
            + json.dumps(env)
            + "\n"
        )
    )
    hp = resolve_config.initialize(
        [f"override_config_file={overlay.full_path}"]
    )
    self.assertEqual(
        json.loads(resolve_config.pathways_worker_env_json(hp)), env
    )

  def test_raiden_auto_h2d_requires_raiden_mode(self):
    deferred_hp = resolve_config.initialize([
        "weight_sync_config.mode=raiden",
        "weight_sync_config.raiden.auto_h2d=false",
    ])
    self.assertIs(
        deferred_hp.config_mapping("weight_sync_config")["raiden"]["auto_h2d"],
        False,
    )

    for non_raiden_mode in ("none", "in_memory", "fs"):
      with self.subTest(mode=non_raiden_mode):
        with self.assertRaisesRegex(
            ValueError,
            "weight_sync_config.raiden.auto_h2d=false requires"
            " weight_sync_config.mode='raiden'",
        ):
          resolve_config.initialize([
              f"weight_sync_config.mode={non_raiden_mode}",
              "weight_sync_config.raiden.auto_h2d=false",
          ])


_MAXTEXT_VLLM_RAIDEN_OVERRIDES = (
    "model_config.model_source=maxtext",
    "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
    "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
    "rollout_engine=vllm",
    "weight_sync_config.mode=raiden",
)
_VALID_DELTA_OVERRIDES = (
    *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
    "cluster_config.local.trainer_pathways=true",
)


class RaidenDeltaAndAlignTest(parameterized.TestCase):

  def test_raiden_delta_defaults_off_and_accepts_valid_overrides(self):
    hp = resolve_config.initialize([])
    delta = hp.config_mapping("weight_sync_config")["raiden"]["delta"]
    self.assertIsNone(delta["full_round_interval"])
    self.assertEqual(delta["capacity_fraction"], 0.02)
    self.assertEqual(delta["bf16_capacity_fraction"], 0.0)
    self.assertIsNone(resolve_config.raiden_delta_config(hp))

    enabled = resolve_config.initialize([
        *_VALID_DELTA_OVERRIDES,
        "weight_sync_config.raiden.delta.full_round_interval=10",
        "weight_sync_config.raiden.delta.capacity_fraction=0.05",
        "weight_sync_config.raiden.delta.bf16_capacity_fraction=0.05",
    ])
    self.assertEqual(
        resolve_config.raiden_delta_config(enabled),
        resolve_config.RaidenDeltaConfig(
            full_round_interval=10,
            capacity_fraction=0.05,
            bf16_capacity_fraction=0.05,
        ),
    )

    upper_bounds = resolve_config.initialize([
        *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "cluster_config.k8s.trainer.jobset_yaml=jobset.tpu.yaml",
        "weight_sync_config.raiden.use_ffi=true",
        "weight_sync_config.raiden.delta.full_round_interval=1",
        "weight_sync_config.raiden.delta.capacity_fraction=1",
        "weight_sync_config.raiden.delta.bf16_capacity_fraction=1.0",
    ])
    self.assertEqual(
        resolve_config.raiden_delta_config(upper_bounds),
        resolve_config.RaidenDeltaConfig(
            full_round_interval=1,
            capacity_fraction=1.0,
            bf16_capacity_fraction=1.0,
        ),
    )

    k8s_pathways = resolve_config.initialize([
        *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "weight_sync_config.raiden.delta.full_round_interval=4",
    ])
    self.assertEqual(
        resolve_config.raiden_delta_config(k8s_pathways),
        resolve_config.RaidenDeltaConfig(
            full_round_interval=4,
            capacity_fraction=0.02,
            bf16_capacity_fraction=0.0,
        ),
    )

  def test_raiden_align_defaults_off_and_accepts_valid_overrides(self):
    hp = resolve_config.initialize([])
    raiden = hp.config_mapping("weight_sync_config")["raiden"]
    self.assertFalse(raiden["align_trainer_sharding_to_rollout"])

    enabled = resolve_config.initialize([
        *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
        "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
    ])
    en_raiden = enabled.config_mapping("weight_sync_config")["raiden"]
    self.assertTrue(en_raiden["align_trainer_sharding_to_rollout"])

  @parameterized.named_parameters(
      (
          "delta_with_mode_none",
          [
              "weight_sync_config.mode=none",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"full_round_interval requires weight_sync_config\.mode='raiden'",
      ),
      (
          "delta_with_mode_in_memory",
          [
              "weight_sync_config.mode=in_memory",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"full_round_interval requires weight_sync_config\.mode='raiden'",
      ),
      (
          "delta_with_mode_fs",
          [
              "weight_sync_config.mode=fs",
              "weight_sync_config.staging_dir=gs://bucket/ws",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"full_round_interval requires weight_sync_config\.mode='raiden'",
      ),
      (
          "delta_with_mode_basic",
          [
              "weight_sync_config.mode=basic",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"full_round_interval requires weight_sync_config\.mode='raiden'",
      ),
      (
          "delta_requires_maxtext_actor",
          [
              "rollout_engine=vllm",
              "weight_sync_config.mode=raiden",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          (
              r"full_round_interval requires"
              r" actor_model_config\.model_source='maxtext'"
          ),
      ),
      (
          "delta_requires_vllm_rollout_inprocess",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "rollout_engine=inprocess_vllm",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"full_round_interval requires rollout_engine='vllm'",
      ),
      (
          "delta_requires_vllm_rollout_vanilla",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "rollout_engine=vanilla",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"full_round_interval requires rollout_engine='vllm'",
      ),
      (
          "delta_rejects_use_ffi_false",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "weight_sync_config.raiden.use_ffi=false",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"weight_sync_config\.raiden\.use_ffi=false",
      ),
      (
          "delta_rejects_local_without_trainer_pathways",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"cluster_config\.local\.trainer_pathways=true",
      ),
      (
          "delta_rejects_local_non_bool_trainer_pathways",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "cluster_config.local.trainer_pathways='false'",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          TypeError,
          r"cluster_config\.local\.trainer_pathways must be a bool",
      ),
      (
          "delta_rejects_k8s_non_pathways_trainer_with_null_use_ffi",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "cluster_config.target=k8s",
              "agentic_grpo_config.beta=0.0",
              "cluster_config.k8s.trainer.jobset_yaml=jobset.tpu.yaml",
              "weight_sync_config.raiden.delta.full_round_interval=10",
          ],
          ValueError,
          r"jobset_yaml='jobset\.tpu\.yaml' with use_ffi=null",
      ),
      (
          "interval_zero",
          ["weight_sync_config.raiden.delta.full_round_interval=0"],
          ValueError,
          "full_round_interval must be >= 1",
      ),
      (
          "interval_bool",
          ["weight_sync_config.raiden.delta.full_round_interval=true"],
          TypeError,
          "full_round_interval must be an int or null",
      ),
      (
          "interval_float",
          ["weight_sync_config.raiden.delta.full_round_interval=1.5"],
          TypeError,
          "full_round_interval must be an int or null",
      ),
      (
          "capacity_fraction_zero",
          ["weight_sync_config.raiden.delta.capacity_fraction=0.0"],
          ValueError,
          r"capacity_fraction must be in \(0, 1\]",
      ),
      (
          "capacity_fraction_gt_one",
          ["weight_sync_config.raiden.delta.capacity_fraction=1.5"],
          ValueError,
          r"capacity_fraction must be in \(0, 1\]",
      ),
      (
          "capacity_fraction_nan",
          ["weight_sync_config.raiden.delta.capacity_fraction=.nan"],
          ValueError,
          r"capacity_fraction must be in \(0, 1\]",
      ),
      (
          "capacity_fraction_inf",
          ["weight_sync_config.raiden.delta.capacity_fraction=.inf"],
          ValueError,
          r"capacity_fraction must be in \(0, 1\]",
      ),
      (
          "capacity_fraction_neg_inf",
          ["weight_sync_config.raiden.delta.capacity_fraction=-.inf"],
          ValueError,
          r"capacity_fraction must be in \(0, 1\]",
      ),
      (
          "capacity_fraction_bool",
          ["weight_sync_config.raiden.delta.capacity_fraction=true"],
          TypeError,
          r"capacity_fraction must be a float in \(0, 1\]",
      ),
      (
          "capacity_fraction_str",
          ["weight_sync_config.raiden.delta.capacity_fraction='0.05'"],
          TypeError,
          r"capacity_fraction must be a float in \(0, 1\]",
      ),
      (
          "bf16_fraction_without_interval",
          ["weight_sync_config.raiden.delta.bf16_capacity_fraction=0.05"],
          ValueError,
          "bf16_capacity_fraction > 0 requires",
      ),
      (
          "bf16_fraction_negative",
          ["weight_sync_config.raiden.delta.bf16_capacity_fraction=-0.1"],
          ValueError,
          r"bf16_capacity_fraction must be in \[0, 1\]",
      ),
      (
          "bf16_fraction_gt_one",
          ["weight_sync_config.raiden.delta.bf16_capacity_fraction=1.5"],
          ValueError,
          r"bf16_capacity_fraction must be in \[0, 1\]",
      ),
      (
          "bf16_fraction_nan",
          ["weight_sync_config.raiden.delta.bf16_capacity_fraction=.nan"],
          ValueError,
          r"bf16_capacity_fraction must be in \[0, 1\]",
      ),
      (
          "bf16_fraction_inf",
          ["weight_sync_config.raiden.delta.bf16_capacity_fraction=.inf"],
          ValueError,
          r"bf16_capacity_fraction must be in \[0, 1\]",
      ),
      (
          "bf16_fraction_bool",
          ["weight_sync_config.raiden.delta.bf16_capacity_fraction=true"],
          TypeError,
          r"bf16_capacity_fraction must be a float in \[0, 1\]",
      ),
      (
          "bf16_fraction_str",
          ["weight_sync_config.raiden.delta.bf16_capacity_fraction='0.05'"],
          TypeError,
          r"bf16_capacity_fraction must be a float in \[0, 1\]",
      ),
      (
          "align_with_mode_none",
          [
              "weight_sync_config.mode=none",
              "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
          ],
          ValueError,
          (
              r"align_trainer_sharding_to_rollout requires"
              r" weight_sync_config\.mode='raiden'"
          ),
      ),
      (
          "align_requires_maxtext_actor",
          [
              "rollout_engine=vllm",
              "weight_sync_config.mode=raiden",
              "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
          ],
          ValueError,
          (
              r"align_trainer_sharding_to_rollout requires"
              r" actor_model_config\.model_source='maxtext'"
          ),
      ),
      (
          "align_requires_vllm_rollout_inprocess",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "rollout_engine=inprocess_vllm",
              "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
          ],
          ValueError,
          r"align_trainer_sharding_to_rollout requires rollout_engine='vllm'",
      ),
      (
          "align_requires_vllm_rollout_vanilla",
          [
              *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
              "rollout_engine=vanilla",
              "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
          ],
          ValueError,
          r"align_trainer_sharding_to_rollout requires rollout_engine='vllm'",
      ),
      (
          "align_non_bool",
          ["weight_sync_config.raiden.align_trainer_sharding_to_rollout=1"],
          TypeError,
          "align_trainer_sharding_to_rollout must be a bool",
      ),
      (
          "delta_non_mapping",
          ["weight_sync_config.raiden.delta=123"],
          TypeError,
          r"weight_sync_config\.raiden\.delta must be a mapping",
      ),
  )
  def test_rejects_invalid_raiden_delta_and_align_settings(
      self, overrides, exc_type, pattern
  ):
    with self.assertRaisesRegex(exc_type, pattern):
      resolve_config.initialize(overrides)

  def test_raiden_delta_rejects_truthy_trainer_direct_device_buffer_env(self):
    k8s_base = [
        *_MAXTEXT_VLLM_RAIDEN_OVERRIDES,
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "weight_sync_config.raiden.delta.full_round_interval=10",
    ]
    local_base = [
        *_VALID_DELTA_OVERRIDES,
        "weight_sync_config.raiden.delta.full_round_interval=10",
    ]
    for target_name, base in (("k8s", k8s_base), ("local", local_base)):
      for val in ("1", "true", "YES", " on "):
        with self.subTest(target=target_name, value=val):
          with self.assertRaisesRegex(
              ValueError,
              r"cluster_config\.roles\.trainer\.env\."
              r"RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER=.*cannot be enabled",
          ):
            resolve_config.initialize([
                *base,
                (
                    "cluster_config.roles.trainer.env."
                    f"RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER='{val}'"
                ),
            ])

    # Falsy trainer values and rollout-only truthy values remain allowed.
    for label, extra in (
        (
            "k8s_falsy",
            [
                *k8s_base,
                (
                    "cluster_config.roles.trainer.env."
                    "RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER='0'"
                ),
            ],
        ),
        (
            "local_falsy",
            [
                *local_base,
                (
                    "cluster_config.roles.trainer.env."
                    "RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER='false'"
                ),
            ],
        ),
        (
            "rollout_only",
            [
                *k8s_base,
                (
                    "cluster_config.roles.rollout.env."
                    "RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER='1'"
                ),
            ],
        ),
    ):
      with self.subTest(allowed=label):
        hp = resolve_config.initialize(extra)
        self.assertIsNotNone(resolve_config.raiden_delta_config(hp))


_TASK_OVERRIDES = (
    "data_module=my_task.data",
    "env_class_path=my_env",
    "agent_class_path=my_agent",
    "registry_module=my_task.registry",
)


class TaskConfigTest(absltest.TestCase):

  def test_base_config_names_no_task(self):
    hp = resolve_config.initialize([])
    with self.assertRaisesRegex(
        ValueError,
        "The config names no task: data_module, env_class_path,"
        " agent_class_path, registry_module must be set",
    ):
      resolve_config.validate_task(hp)

  def test_error_names_only_the_empty_keys(self):
    hp = resolve_config.initialize(list(_TASK_OVERRIDES[:2]))
    self.assertStartsWith(
        resolve_config.task_config_error(hp),
        "The config names no task: agent_class_path,"
        " registry_module must be set.",
    )

  def test_config_with_every_task_key_passes(self):
    hp = resolve_config.initialize(list(_TASK_OVERRIDES))
    self.assertEqual(resolve_config.task_config_error(hp), "")
    resolve_config.validate_task(hp)

  def test_bash_exports_carry_the_error_for_the_launcher(self):
    self.assertIn(
        "export TASK_CONFIG_ERROR='The config names no task:",
        resolve_config.render_bash_exports(resolve_config.initialize([])),
    )
    self.assertIn(
        "export TASK_CONFIG_ERROR=''\n",
        resolve_config.render_bash_exports(
            resolve_config.initialize(list(_TASK_OVERRIDES))
        ),
    )


class K8sOrchestratorPlacementTest(parameterized.TestCase):

  def test_defaults_and_tpu_orchestrator_exports(self):
    k8s = ["cluster_config.target=k8s", "agentic_grpo_config.beta=0.0"]
    hp_default = resolve_config.initialize(k8s)
    orch_default = hp_default.config_mapping("cluster_config")["k8s"][
        "orchestrator"
    ]
    self.assertEqual(orch_default["jobset_yaml"], "jobset.cpu.yaml")
    self.assertEqual(orch_default["tpu_slice"], "")
    default_exports = resolve_config.render_bash_exports(hp_default)
    self.assertIn(
        "export K8S_ORCHESTRATOR_JOBSET_YAML=jobset.cpu.yaml\n",
        default_exports,
    )
    self.assertIn("export K8S_ORCHESTRATOR_TPU_SLICE=''\n", default_exports)

    hp_tpu = resolve_config.initialize([
        *k8s,
        "cluster_config.k8s.rollout.jobset_yaml=jobset.mcjax.ray.yaml",
        (
            "cluster_config.k8s.orchestrator.jobset_yaml="
            "jobset.tpu.orchestrator.yaml"
        ),
        "cluster_config.k8s.orchestrator.tpu_slice=tpu7x:2x2x1",
        "cluster_config.k8s.use_dynamic_slicing=true",
        "cluster_config.k8s.teardown_gang_on_exit=true",
        "cluster_config.k8s.tpu_reservation=my-v7x-res",
    ])
    tpu_exports = resolve_config.render_bash_exports(hp_tpu)
    self.assertIn(
        "export K8S_ORCHESTRATOR_JOBSET_YAML=jobset.tpu.orchestrator.yaml\n",
        tpu_exports,
    )
    self.assertIn(
        "export K8S_ORCHESTRATOR_TPU_SLICE=tpu7x:2x2x1\n",
        tpu_exports,
    )

  @parameterized.named_parameters(
      (
          "invalid_template",
          ["cluster_config.k8s.orchestrator.jobset_yaml=jobset.tpu.yaml"],
          ValueError,
          r"cluster_config\.k8s\.orchestrator\.jobset_yaml must be one of",
      ),
      (
          "slice_with_cpu_template",
          ["cluster_config.k8s.orchestrator.tpu_slice=tpu7x:2x2x1"],
          ValueError,
          r"orchestrator\.tpu_slice requires .*jobset\.tpu\.orchestrator\.yaml",
      ),
      (
          "missing_slice_with_tpu_template",
          [
              "cluster_config.k8s.orchestrator.jobset_yaml="
              "jobset.tpu.orchestrator.yaml"
          ],
          ValueError,
          (
              r"orchestrator\.tpu_slice='' is invalid: requires a single-host"
              r" 4-chip TPU slice"
          ),
      ),
      (
          "invalid_slice_propagates",
          [
              (
                  "cluster_config.k8s.orchestrator.jobset_yaml="
                  "jobset.tpu.orchestrator.yaml"
              ),
              "cluster_config.k8s.orchestrator.tpu_slice=tpu7x:2x2x2",
          ],
          ValueError,
          r"orchestrator\.tpu_slice='tpu7x:2x2x2' is invalid",
      ),
      (
          "cpu_nodepool_with_tpu_template",
          [
              (
                  "cluster_config.k8s.orchestrator.jobset_yaml="
                  "jobset.tpu.orchestrator.yaml"
              ),
              "cluster_config.k8s.orchestrator.tpu_slice=tpu7x:2x2x1",
              "cluster_config.k8s.cpu_nodepool=cpu-np",
          ],
          ValueError,
          r"cluster_config\.k8s\.cpu_nodepool only applies when",
      ),
      (
          "non_str_tpu_slice",
          ["cluster_config.k8s.orchestrator.tpu_slice=123"],
          TypeError,
          r"cluster_config\.k8s\.orchestrator\.tpu_slice must be a str",
      ),
      (
          "torch_tpu_default_rollout_template",
          ["execution_targets.rollout=torch:tpu", "weight_sync_config.mode=fs"],
          ValueError,
          r"execution_targets\.rollout='torch:tpu'.*jobset\.mcjax\.ray\.yaml",
      ),
      (
          "torch_tpu_jax_rollout_template",
          [
              "execution_targets.rollout=torch:tpu",
              "weight_sync_config.mode=fs",
              "cluster_config.k8s.rollout.jobset_yaml=jobset.tpu.yaml",
          ],
          ValueError,
          r"execution_targets\.rollout='torch:tpu'.*jobset\.mcjax\.ray\.yaml",
      ),
  )
  def test_invalid_orchestrator_placement_fails_loud(
      self, extra_overrides, exc_type, pattern
  ):
    with self.assertRaisesRegex(exc_type, pattern):
      resolve_config.initialize([
          "cluster_config.target=k8s",
          "agentic_grpo_config.beta=0.0",
          *extra_overrides,
      ])


class ChatParserReasoningEffortTest(parameterized.TestCase):

  def test_defaults_to_none(self):
    hp = resolve_config.initialize([])
    self.assertIsNone(
        hp.config_mapping("chat_parser_config")["reasoning_effort"]
    )

  @parameterized.parameters(None, "xhigh", "medium", "low")
  def test_accepts_valid_reasoning_effort_with_auto_parser(self, effort):
    effort_arg = "null" if effort is None else effort
    overrides = [
        "rollout_model_config.model_id=Qwen/Qwen3.8-2.4T-A95B",
        "chat_parser_config.type=auto",
        f"chat_parser_config.reasoning_effort={effort_arg}",
    ]
    if effort is not None:
      overrides.append("chat_parser_config.enable_thinking=true")
    hp = resolve_config.initialize(overrides)
    self.assertEqual(
        hp.config_mapping("chat_parser_config")["reasoning_effort"], effort
    )

  @parameterized.parameters(
      ("Qwen/Qwen3-1.7B", "QwenChatTemplateParser"),
      ("Qwen/Qwen3-32B", "QwenChatTemplateParser"),
      ("google/gemma-4-E2B-it", "Gemma4ChatTemplateParser"),
      ("mistralai/Mistral-7B", "DefaultChatTemplateParser"),
  )
  def test_rejects_reasoning_effort_on_unsupported_model(
      self, model_id, parser_name
  ):
    with self.assertRaisesRegex(ValueError, parser_name):
      resolve_config.initialize([
          f"rollout_model_config.model_id={model_id}",
          "chat_parser_config.type=auto",
          "chat_parser_config.enable_thinking=true",
          "chat_parser_config.reasoning_effort=low",
      ])

  @parameterized.parameters("high", "none", "auto", "LOW")
  def test_rejects_unsupported_reasoning_effort(self, bad_effort):
    with self.assertRaisesRegex(
        ValueError, r"chat_parser_config\.reasoning_effort"
    ):
      resolve_config.initialize([
          "rollout_model_config.model_id=Qwen/Qwen3.8-2.4T-A95B",
          "chat_parser_config.type=auto",
          "chat_parser_config.enable_thinking=true",
          f"chat_parser_config.reasoning_effort={bad_effort}",
      ])

  @parameterized.parameters("123", "true")
  def test_rejects_non_string_reasoning_effort(self, bad_effort):
    with self.assertRaisesRegex(
        TypeError, r"chat_parser_config\.reasoning_effort"
    ):
      resolve_config.initialize([
          "rollout_model_config.model_id=Qwen/Qwen3.8-2.4T-A95B",
          "chat_parser_config.type=auto",
          "chat_parser_config.enable_thinking=true",
          f"chat_parser_config.reasoning_effort={bad_effort}",
      ])

  def test_rejects_reasoning_effort_with_raw_parser(self):
    with self.assertRaisesRegex(
        ValueError, r"chat_parser_config\.reasoning_effort requires"
    ):
      resolve_config.initialize([
          "rollout_model_config.model_id=Qwen/Qwen3.8-2.4T-A95B",
          "chat_parser_config.type=raw",
          "chat_parser_config.enable_thinking=true",
          "chat_parser_config.reasoning_effort=low",
      ])

  def test_rejects_reasoning_effort_when_thinking_disabled(self):
    with self.assertRaisesRegex(
        ValueError, r"chat_parser_config\.enable_thinking=true"
    ):
      resolve_config.initialize([
          "rollout_model_config.model_id=Qwen/Qwen3.8-2.4T-A95B",
          "chat_parser_config.type=auto",
          "chat_parser_config.enable_thinking=false",
          "chat_parser_config.reasoning_effort=low",
      ])

  def test_rejects_non_bool_enable_thinking(self):
    with self.assertRaisesRegex(
        TypeError, r"chat_parser_config\.enable_thinking must be a bool"
    ):
      resolve_config.initialize([
          "chat_parser_config.type=auto",
          "chat_parser_config.enable_thinking='false'",
      ])

  def test_rejects_invalid_chat_parser_type(self):
    with self.assertRaisesRegex(ValueError, r"chat_parser_config\.type"):
      resolve_config.initialize(["chat_parser_config.type=bogus"])


_MAXTEXT_TRAINING_OVERRIDES = (
    "model_config.model_source=maxtext",
    "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
    "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
    "rollout_engine=inprocess_vllm",
    "weight_sync_config.mode=raiden",
)
_CHECKPOINT = (
    "eval_config.checkpoint_dir=/runs/1/checkpoints",
    "eval_config.checkpoint_step=20",
)


class EvalRunTest(parameterized.TestCase):

  def test_training_is_the_default_run_mode(self):
    hp = resolve_config.initialize([])

    self.assertEqual(hp.config["run_mode"], "train")
    self.assertIsNone(resolve_config.eval_checkpoint_path(hp))
    self.assertIn(
        "export RUN_MODE=train\n", resolve_config.render_bash_exports(hp)
    )

  def test_rejects_an_unknown_run_mode(self):
    with self.assertRaisesRegex(ValueError, "run_mode must be one of"):
      resolve_config.initialize(["run_mode=test"])

  def test_eval_of_the_starting_weights_needs_no_trainer(self):
    hp = resolve_config.initialize([
        "run_mode=eval",
        # A training config with weight sync and a reference worker.
        "weight_sync_config.mode=fs",
        "weight_sync_config.staging_dir=gs://bucket/ws",
        "agentic_grpo_config.beta=0.04",
    ])

    self.assertIsNone(resolve_config.eval_checkpoint_path(hp))
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "none")
    self.assertFalse(hp.config["cluster_config"]["run_inference_node"])
    # The rollout loads the model itself instead of waiting for a sync.
    self.assertFalse(resolve_config.rollout_init_with_random_weights(hp))
    self.assertIn(
        "export RUN_MODE=eval\n", resolve_config.render_bash_exports(hp)
    )

  def test_eval_cluster_targets_carry_no_weight_sync(self):
    # Nodes and launchers read the sync mode from `cluster_targets`: an eval
    # run must not preload Raiden or open weight-sync ports.
    training = resolve_config.initialize(list(_MAXTEXT_TRAINING_OVERRIDES))
    evaluation = resolve_config.initialize(
        [*_MAXTEXT_TRAINING_OVERRIDES, "run_mode=eval", *_CHECKPOINT]
    )

    self.assertEqual(
        training.cluster_targets.weight_sync_mode,
        common_datatypes.WeightSyncMode.RAIDEN,
    )
    self.assertEqual(
        evaluation.cluster_targets.weight_sync_mode,
        common_datatypes.WeightSyncMode.NONE,
    )

  def test_eval_resets_the_raiden_only_auto_h2d(self):
    hp = resolve_config.initialize([
        *_MAXTEXT_TRAINING_OVERRIDES,
        "weight_sync_config.raiden.auto_h2d=false",
        "run_mode=eval",
        *_CHECKPOINT,
    ])

    self.assertTrue(hp.config["weight_sync_config"]["raiden"]["auto_h2d"])

  def test_eval_resets_raiden_delta_and_alignment_settings(self):
    hp = resolve_config.initialize([
        *_MAXTEXT_TRAINING_OVERRIDES,
        "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
        "weight_sync_config.raiden.delta.full_round_interval=10",
        "weight_sync_config.raiden.delta.bf16_capacity_fraction=0.05",
        "run_mode=eval",
        *_CHECKPOINT,
    ])

    ws = hp.config_mapping("weight_sync_config")
    self.assertEqual(ws["mode"], "none")
    self.assertFalse(ws["raiden"]["align_trainer_sharding_to_rollout"])
    self.assertIsNone(ws["raiden"]["delta"]["full_round_interval"])
    self.assertEqual(ws["raiden"]["delta"]["bf16_capacity_fraction"], 0.0)
    self.assertIsNone(resolve_config.raiden_delta_config(hp))

  @parameterized.named_parameters(
      ("delta", "weight_sync_config.raiden.delta.full_round_interval=10"),
      (
          "align",
          "weight_sync_config.raiden.align_trainer_sharding_to_rollout=true",
      ),
  )
  def test_eval_with_explicit_mode_none_still_rejects_raiden_delta_and_align(
      self, extra
  ):
    with self.assertRaisesRegex(
        ValueError, r"requires weight_sync_config\.mode='raiden'"
    ):
      resolve_config.initialize([
          *_MAXTEXT_TRAINING_OVERRIDES,
          "weight_sync_config.mode=none",
          extra,
          "run_mode=eval",
          *_CHECKPOINT,
      ])

  def test_eval_turns_off_training_only_rollout_settings(self):
    overrides = [
        *_MAXTEXT_TRAINING_OVERRIDES,
        "vllm_config.return_routed_experts=true",
        "agentic_grpo_config.overlong_filter=true",
        "weight_sync_config.in_flight_weight_updates=true",
    ]

    training = resolve_config.initialize(overrides)
    evaluation = resolve_config.initialize(
        [*overrides, "run_mode=eval", *_CHECKPOINT]
    )

    self.assertTrue(training.config["vllm_config"]["return_routed_experts"])
    self.assertTrue(training.config["agentic_grpo_config"]["overlong_filter"])
    self.assertTrue(
        training.config["weight_sync_config"]["in_flight_weight_updates"]
    )
    self.assertFalse(evaluation.config["vllm_config"]["return_routed_experts"])
    self.assertFalse(
        evaluation.config["agentic_grpo_config"]["overlong_filter"]
    )
    self.assertFalse(
        evaluation.config["weight_sync_config"]["in_flight_weight_updates"]
    )

  @parameterized.product(
      rollout_engine=("inprocess_vllm", "vllm"),
      overrides=(
          ("cluster_config.roles.rollout.env.TPU_MULTIHOST_BACKEND=ray",),
          (
              "cluster_config.target=k8s",
              (
                  "cluster_config.k8s.rollout.jobset_yaml="
                  "leaderworkerset.mcjax.ray.yaml"
              ),
          ),
          (
              "cluster_config.target=k8s",
              "cluster_config.k8s.rollout.jobset_yaml=jobset.mcjax.ray.yaml",
          ),
      ),
  )
  def test_checkpoint_eval_accepts_a_ray_multihost_rollout(
      self, rollout_engine, overrides
  ):
    hp = resolve_config.initialize([
        *_MAXTEXT_TRAINING_OVERRIDES,
        f"rollout_engine={rollout_engine}",
        *overrides,
        "run_mode=eval",
        *_CHECKPOINT,
    ])
    self.assertEqual(
        resolve_config.eval_checkpoint_path(hp), "/runs/1/checkpoints/20"
    )
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "none")
    self.assertIs(hp.config["vllm_config"]["init_with_random_weights"], False)

  def test_eval_rollouts_sample_at_the_eval_temperature(self):
    overrides = [
        "rollout_config.temperature=1.0",
        "eval_config.attempts_per_prompt=4",
        "eval_config.temperature=0.7",
    ]

    training = resolve_config.initialize(overrides)
    evaluation = resolve_config.initialize([*overrides, "run_mode=eval"])

    self.assertEqual(training.config["rollout_config"]["temperature"], 1.0)
    self.assertEqual(evaluation.config["rollout_config"]["temperature"], 0.7)

  def test_eval_is_greedy_by_default(self):
    hp = resolve_config.initialize(
        ["rollout_config.temperature=1.0", "run_mode=eval"]
    )

    self.assertEqual(hp.config["rollout_config"]["temperature"], 0.0)

  def test_eval_config_does_not_change_a_training_run(self):
    hp = resolve_config.initialize([
        "weight_sync_config.mode=fs",
        "weight_sync_config.staging_dir=gs://bucket/ws",
        "eval_config.attempts_per_prompt=4",
        "eval_config.temperature=0.7",
        *_CHECKPOINT,
    ])

    self.assertEqual(hp.config["weight_sync_config"]["mode"], "fs")
    self.assertIsNone(resolve_config.eval_checkpoint_path(hp))

  def test_eval_data_config_overrides_are_kept(self):
    hp = resolve_config.initialize(
        ["run_mode=eval", "eval_config.data_config.split=test"]
    )

    self.assertEqual(hp.config["eval_config"]["data_config"]["split"], "test")

  def test_maxtext_checkpoint_eval(self):
    hp = resolve_config.initialize(
        [*_MAXTEXT_TRAINING_OVERRIDES, "run_mode=eval", *_CHECKPOINT]
    )

    self.assertEqual(
        resolve_config.eval_checkpoint_path(hp), "/runs/1/checkpoints/20"
    )
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "none")
    # `MaxTextForCausalLM.load_weights` loads the checkpoint during startup.
    self.assertIs(hp.config["vllm_config"]["init_with_random_weights"], False)

  @parameterized.named_parameters(
      ("step_20", "inprocess_vllm", 20, []),
      ("step_0", "inprocess_vllm", 0, []),
      ("vllm_step_20", "vllm", 20, []),
      (
          "re_resolved_random_init_false",
          "inprocess_vllm",
          20,
          ["vllm_config.init_with_random_weights=false"],
      ),
      (
          "vllm_re_resolved_random_init_false",
          "vllm",
          20,
          ["vllm_config.init_with_random_weights=false"],
      ),
  )
  def test_eval_accepts_scanned_checkpoint_with_mode_none_rollout_only_maxtext(
      self, rollout_engine, step, extra_overrides
  ):
    hp = resolve_config.initialize([
        "run_mode=eval",
        "weight_sync_config.mode=none",
        f"rollout_engine={rollout_engine}",
        "rollout_model_config.model_source=maxtext",
        "rollout_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
        "eval_config.checkpoint_dir=/runs/1/checkpoints",
        f"eval_config.checkpoint_step={step}",
        *extra_overrides,
    ])

    self.assertEqual(
        resolve_config.eval_checkpoint_path(hp), f"/runs/1/checkpoints/{step}"
    )
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "none")
    self.assertEqual(
        hp.config["actor_model_config"]["model_source"], "huggingface"
    )
    self.assertEqual(hp.config["actor_model_config"]["model_path"], "")
    self.assertIs(hp.config["vllm_config"]["init_with_random_weights"], False)

  @parameterized.named_parameters(
      (
          "train_mode_with_eval_checkpoint",
          ["run_mode=train", *_CHECKPOINT],
          ValueError,
          r"eval_config\.checkpoint_dir and eval_config\.checkpoint_step",
      ),
      (
          "eval_mode_without_checkpoint",
          ["run_mode=eval"],
          ValueError,
          r"eval_config\.checkpoint_dir and eval_config\.checkpoint_step",
      ),
      (
          "eval_mode_step_without_dir",
          ["run_mode=eval", "eval_config.checkpoint_step=20"],
          ValueError,
          "must be set together",
      ),
      (
          "eval_mode_vanilla_engine",
          ["run_mode=eval", "rollout_engine=vanilla", *_CHECKPOINT],
          NotImplementedError,
          "inprocess_vllm or vllm",
      ),
      (
          "eval_mode_noop_weight_sync",
          ["run_mode=eval", "weight_sync_config.mode=noop", *_CHECKPOINT],
          ValueError,
          r"eval_config\.checkpoint_dir and eval_config\.checkpoint_step",
      ),
      (
          "eval_mode_random_init_unscanned_checkpoint",
          [
              "run_mode=eval",
              "vllm_config.init_with_random_weights=true",
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config':"
                  " {'load_parameters_path': '/ckpt/unscanned/0/items'}}}"
              ),
          ],
          ValueError,
          "would evaluate random weights",
      ),
      (
          "train_mode_random_init_unscanned_checkpoint",
          [
              "run_mode=train",
              "vllm_config.init_with_random_weights=true",
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config':"
                  " {'load_parameters_path': '/ckpt/unscanned/0/items'}}}"
              ),
          ],
          ValueError,
          "mode='none' never loads",
      ),
  )
  def test_mode_none_rollout_only_maxtext_checkpoint_rejects(
      self, overrides, exc_type, error
  ):
    with self.assertRaisesRegex(exc_type, error):
      resolve_config.initialize([
          "weight_sync_config.mode=none",
          "rollout_model_config.model_source=maxtext",
          "rollout_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
          *overrides,
      ])

  @parameterized.named_parameters(
      ("inprocess_vllm", "inprocess_vllm"),
      ("vllm", "vllm"),
  )
  def test_maxtext_unscanned_checkpoint_eval(self, rollout_engine):
    hp = resolve_config.initialize([
        *_MAXTEXT_TRAINING_OVERRIDES,
        f"rollout_engine={rollout_engine}",
        "run_mode=eval",
        (
            "vllm_config.engine_kwargs={'additional_config': {'maxtext_config':"
            " {'load_parameters_path': '/ckpt/unscanned/0/items'}}}"
        ),
    ])

    self.assertIsNone(resolve_config.eval_checkpoint_path(hp))
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "none")
    self.assertFalse(resolve_config.rollout_init_with_random_weights(hp))

  @parameterized.named_parameters(
      ("inprocess_vllm", "inprocess_vllm"),
      ("vllm", "vllm"),
  )
  def test_eval_rejects_both_eval_checkpoint_and_load_parameters_path(
      self, rollout_engine
  ):
    with self.assertRaisesRegex(ValueError, "set only one checkpoint source"):
      resolve_config.initialize([
          *_MAXTEXT_TRAINING_OVERRIDES,
          f"rollout_engine={rollout_engine}",
          "run_mode=eval",
          *_CHECKPOINT,
          (
              "vllm_config.engine_kwargs={'additional_config':"
              " {'maxtext_config':"
              " {'load_parameters_path': '/ckpt/unscanned/0/items'}}}"
          ),
      ])

  @parameterized.product(
      (
          dict(
              bad_override="vllm_config.init_with_random_weights=true",
              pattern="would evaluate random weights",
          ),
          dict(
              bad_override="vllm_config.engine_kwargs.load_format=dummy",
              pattern=r"load_format='dummy' would evaluate random weights",
          ),
          dict(
              bad_override="vllm_config.engine_kwargs.load_format=DUMMY",
              pattern=r"load_format='DUMMY' would evaluate random weights",
          ),
          dict(
              bad_override="vllm_config.engine_kwargs.load_format=jax_dummy",
              pattern=r"load_format='jax_dummy' would evaluate random weights",
          ),
          dict(
              bad_override=(
                  "vllm_config.engine_kwargs.load_format=pathways_dummy"
              ),
              pattern=(
                  r"load_format='pathways_dummy' would evaluate random weights"
              ),
          ),
      ),
      base_overrides=(
          (*_MAXTEXT_TRAINING_OVERRIDES, *_CHECKPOINT),
          (
              "weight_sync_config.mode=none",
              "rollout_model_config.model_source=maxtext",
              "rollout_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              *_CHECKPOINT,
          ),
          (
              *_MAXTEXT_TRAINING_OVERRIDES,
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config':"
                  " {'load_parameters_path': '/ckpt/unscanned/0/items'}}}"
              ),
          ),
          (
              "weight_sync_config.mode=none",
              "rollout_model_config.model_source=maxtext",
              "rollout_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              (
                  "vllm_config.engine_kwargs={'additional_config':"
                  " {'maxtext_config':"
                  " {'load_parameters_path': '/ckpt/unscanned/0/items'}}}"
              ),
          ),
          ("weight_sync_config.mode=none",),
      ),
      rollout_engine=("inprocess_vllm", "vllm"),
  )
  def test_eval_rejects_random_init_and_dummy_load_format(
      self, base_overrides, rollout_engine, bad_override, pattern
  ):
    with self.assertRaisesRegex(ValueError, pattern):
      resolve_config.initialize([
          *base_overrides,
          f"rollout_engine={rollout_engine}",
          "run_mode=eval",
          bad_override,
      ])

  def test_eval_allows_non_dummy_load_format_with_scanned_checkpoint(self):
    hp = resolve_config.initialize([
        *_MAXTEXT_TRAINING_OVERRIDES,
        "rollout_engine=vllm",
        "run_mode=eval",
        *_CHECKPOINT,
        "vllm_config.engine_kwargs.load_format=auto",
    ])
    self.assertEqual(
        hp.config["vllm_config"]["engine_kwargs"]["load_format"], "auto"
    )

  @parameterized.named_parameters(
      (
          "dir_without_step",
          ["eval_config.checkpoint_dir=/runs/1/checkpoints"],
          "must be set together",
      ),
      (
          "step_without_dir",
          ["eval_config.checkpoint_step=20"],
          "must be set together",
      ),
      (
          "blank_dir_with_step",
          [
              "eval_config.checkpoint_dir=' '",
              "eval_config.checkpoint_step=20",
          ],
          "must not start or end with whitespace",
      ),
      (
          "padded_dir",
          [
              "eval_config.checkpoint_dir='/runs/1 '",
              "eval_config.checkpoint_step=20",
          ],
          "must not start or end with whitespace",
      ),
      (
          "negative_step",
          [
              "eval_config.checkpoint_dir=/runs/1/checkpoints",
              "eval_config.checkpoint_step=-1",
          ],
          "checkpoint_step must be null or an int >= 0",
      ),
      (
          "keyword_step",
          [
              "eval_config.checkpoint_dir=/runs/1/checkpoints",
              "eval_config.checkpoint_step=latest",
          ],
          "checkpoint_step must be null or an int >= 0",
      ),
  )
  def test_rejects_checkpoint_settings(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      resolve_config.initialize(overrides)

  def test_eval_accepts_vllm_scanned_checkpoint(self):
    hp = resolve_config.initialize([
        *_MAXTEXT_TRAINING_OVERRIDES,
        "rollout_engine=vllm",
        "run_mode=eval",
        *_CHECKPOINT,
    ])
    self.assertEqual(hp.config["rollout_engine"], "vllm")
    self.assertEqual(hp.config["weight_sync_config"]["mode"], "none")
    self.assertIs(hp.config["vllm_config"]["init_with_random_weights"], False)

  @parameterized.named_parameters(
      ("tunix_trainer_checkpoint", []),
      (
          "vanilla_rollout_engine",
          [
              "model_config.model_source=maxtext",
              "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
              "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
              "rollout_engine=vanilla",
              "weight_sync_config.mode=raiden",
          ],
      ),
      (
          "lora_rollout",
          [
              *_MAXTEXT_TRAINING_OVERRIDES,
              "rollout_engine=vllm",
              "rollout_model_config.lora_config={'rank': 8, 'alpha': 8.0}",
          ],
      ),
  )
  def test_checkpoints_these_rollouts_cannot_load_yet(self, training):
    with self.assertRaisesRegex(
        NotImplementedError,
        "can only load a MaxText training checkpoint into a MaxText"
        " inprocess_vllm or vllm rollout",
    ):
      resolve_config.initialize([*training, "run_mode=eval", *_CHECKPOINT])

  def test_maxtext_rollout_cannot_evaluate_its_random_starting_weights(self):
    with self.assertRaisesRegex(ValueError, "would evaluate random weights"):
      resolve_config.initialize(
          [*_MAXTEXT_TRAINING_OVERRIDES, "run_mode=eval"]
      )

  def test_random_starting_weights_cannot_be_evaluated(self):
    with self.assertRaisesRegex(ValueError, "would evaluate random weights"):
      resolve_config.initialize([
          "run_mode=eval",
          "weight_sync_config.mode=fs",
          "weight_sync_config.staging_dir=gs://bucket/ws",
          "vllm_config.init_with_random_weights=true",
      ])

  @parameterized.named_parameters(
      ("zero_attempts", "eval_config.attempts_per_prompt=0", ValueError),
      ("negative_temperature", "eval_config.temperature=-1", ValueError),
      ("fail_flag", "eval_config.fail_on_failed_attempts=3", TypeError),
  )
  def test_rejects_eval_config(self, override, error):
    with self.assertRaises(error):
      resolve_config.initialize([override])

  def test_repeated_attempts_need_sampling(self):
    with self.assertRaisesRegex(ValueError, "needs eval_config.temperature"):
      resolve_config.initialize(["eval_config.attempts_per_prompt=2"])

  def test_rollout_pools_validation_and_pool_view(self):
    judge_yaml = self.create_tempfile(
        "judge_pool.yaml",
        content="""
rollout_model_config:
  model_name: Qwen3-32B
  model_id: Qwen/Qwen3-32B
registry_module: my_pkg.judge_reg
env_class_path: judge_env
agent_class_path: judge_agent
env_kwargs:
  timeout_s: 30
""",
    )
    recipe = self.create_tempfile(
        "multi_pool.yaml",
        content=f"""
cluster_config:
  target: k8s
  run_id: run_pools
  k8s:
    tunix_image: test-img
    rollout_id: user-roll
    rollout:
      jobset_yaml: jobset.mcjax.ray.yaml
      tpu_slice: tpuv5e:2x4
weight_sync_config:
  mode: raiden
rollout_pools:
  critic:
    - cluster_config.rollout_replicas=2
    - cluster_config.startup_min_rollout_replicas=1
    - cluster_config.k8s.rollout.tpu_slice=tpuv5e:2x2
  judge:
    - override_config_file={judge_yaml.full_path}
    - cluster_config.rollout_replicas=2
    - cluster_config.k8s.rollout.tpu_slice=tpuv5e:4x4
""",
    )
    hp = resolve_config.initialize([f"override_config_file={recipe.full_path}"])
    self.assertEqual(resolve_config.rollout_pool_names(hp), ("critic", "judge"))

    root_sha_before = resolve_config.config_fingerprint(hp)
    critic_view = resolve_config.pool_view(hp, "critic")
    judge_view = resolve_config.pool_view(hp, "judge")
    self.assertEqual(resolve_config.config_fingerprint(hp), root_sha_before)
    self.assertEqual(critic_view.config["weight_sync_config"]["mode"], "none")
    self.assertFalse(
        resolve_config.rollout_init_with_random_weights(critic_view)
    )
    self.assertEqual(
        critic_view.config["cluster_config"]["startup_min_rollout_replicas"], 1
    )
    self.assertEqual(
        judge_view.config["rollout_model_config"]["model_id"], "Qwen/Qwen3-32B"
    )
    self.assertEqual(
        judge_view.config["tokenizer_config"]["tokenizer_path"],
        "Qwen/Qwen3-32B",
    )
    self.assertEqual(judge_view.config["env_class_path"], "judge_env")
    self.assertEqual(judge_view.config["env_kwargs"], {"timeout_s": 30})
    self.assertEqual(
        judge_view.config["cluster_config"]["k8s"]["rollout_id"],
        "user-roll-judge",
    )

    id_only_recipe = self.create_tempfile(
        "model_id_only_pool.yaml",
        content="""
cluster_config:
  target: k8s
rollout_pools:
  judge:
    - rollout_model_config.model_id=Qwen/Qwen3-32B
""",
    )
    id_only_hp = resolve_config.initialize(
        [f"override_config_file={id_only_recipe.full_path}"]
    )
    id_only_view = resolve_config.pool_view(id_only_hp, "judge")
    self.assertTrue(
        id_only_view.config["rollout_model_config"][
            "model_download_path"
        ].endswith("/models/pool_judge")
    )

    cleared_name_recipe = self.create_tempfile(
        "cleared_name_pools.yaml",
        content="""
cluster_config:
  target: k8s
rollout_model_config:
  model_name: Qwen3-0.6B
rollout_pools:
  judge:
    - rollout_model_config.model_name=
    - rollout_model_config.model_id=Qwen/Qwen3-32B
  verifier:
    - rollout_model_config.model_name=
    - rollout_model_config.model_id=Qwen/Qwen3-14B
""",
    )
    cleared_name_hp = resolve_config.initialize(
        [f"override_config_file={cleared_name_recipe.full_path}"]
    )
    self.assertTrue(
        resolve_config.pool_view(cleared_name_hp, "judge")
        .config["rollout_model_config"]["model_download_path"]
        .endswith("/models/pool_judge")
    )
    self.assertTrue(
        resolve_config.pool_view(cleared_name_hp, "verifier")
        .config["rollout_model_config"]["model_download_path"]
        .endswith("/models/pool_verifier")
    )

    self.assertIn(
        "export AUX_ROLLOUT_POOLS='critic judge'\n",
        resolve_config.render_bash_exports(hp),
    )

    hf_recipe = self.create_tempfile(
        "hf_mapping_pool.yaml",
        content="""
cluster_config:
  target: k8s
  k8s:
    rollout:
      jobset_yaml: jobset.mcjax.yaml
      tpu_slice: tpuv5e:2x4
weight_sync_config:
  mode: raiden
  use_hf_mapping: true
rollout_pools:
  judge:
    - cluster_config.k8s.rollout.tpu_slice=tpuv5e:2x2
""",
    )
    hf_hp = resolve_config.initialize(
        [f"override_config_file={hf_recipe.full_path}"]
    )
    hf_view = resolve_config.pool_view(hf_hp, "judge")
    self.assertEqual(hf_view.config["weight_sync_config"]["mode"], "none")
    self.assertFalse(hf_view.config["weight_sync_config"]["use_hf_mapping"])

  @parameterized.named_parameters(
      (
          "reserved_name",
          "rollout_pools:\n  rollout: []\n",
          ValueError,
          "cannot reserve 'rollout'",
      ),
      (
          "uppercase_name",
          "cluster_config:\n  target: k8s\nrollout_pools:\n  Judge: []\n",
          ValueError,
          "Invalid rollout_pools name",
      ),
      (
          "trailing_newline_name",
          'cluster_config:\n  target: k8s\nrollout_pools:\n  "judge\\n": []\n',
          ValueError,
          "Invalid rollout_pools name",
      ),
      (
          "non_list_pool_value",
          "cluster_config:\n  target: k8s\nrollout_pools:\n  judge: {}\n",
          TypeError,
          "list of override strings",
      ),
      (
          "local_missing_devices",
          "rollout_pools:\n  judge: []\n",
          ValueError,
          r"cluster_config\.local\.rollout_devices",
      ),
      (
          "unknown_override_key",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " vllm_config.bogus_vllm_flag=true\n"
          ),
          ValueError,
          "bogus_vllm_flag",
      ),
      (
          "weight_sync_enabled_rejected",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " weight_sync_config.mode=raiden\n"
          ),
          ValueError,
          "must remain frozen",
      ),
      (
          "use_hf_mapping_enabled_rejected",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " weight_sync_config.use_hf_mapping=true\n"
          ),
          ValueError,
          "use_hf_mapping=true",
      ),
      (
          "k8s_id_collides_with_primary_replica",
          (
              "cluster_config:\n  target: k8s\n  rollout_replicas: 2\n  k8s:\n "
              "   rollout_id: my-roll\nrollout_pools:\n  '0': []\n"
          ),
          ValueError,
          "collides with existing k8s resource",
      ),
      (
          "k8s_id_collides_with_otel_id",
          (
              "cluster_config:\n  target: k8s\n  k8s:\n    otel_id:"
              " shared-otel\nrollout_pools:\n  judge:\n    -"
              " cluster_config.k8s.rollout_id=shared-otel\n"
          ),
          ValueError,
          "collides with existing k8s resource",
      ),
      (
          "random_weights_rejected",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " vllm_config.init_with_random_weights=true\n"
          ),
          ValueError,
          "init_with_random_weights=true",
      ),
      (
          "invalid_k8s_id_label",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " cluster_config.k8s.rollout_id=Bad_ID\n"
          ),
          ValueError,
          "RFC-1123",
      ),
      (
          "trailing_newline_k8s_id",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n"
              '    - "cluster_config.k8s.rollout_id=good-id\\n"\n'
          ),
          ValueError,
          "RFC-1123",
      ),
      (
          "jobset_yaml_path_separator",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " cluster_config.k8s.rollout.jobset_yaml=../other.yaml\n"
          ),
          ValueError,
          r"plain \.yaml filename",
      ),
      (
          "trailing_newline_jobset_yaml",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n"
              '    - "cluster_config.k8s.rollout.jobset_yaml='
              'jobset.mcjax.yaml\\n"\n'
          ),
          ValueError,
          r"plain \.yaml filename",
      ),
      (
          "nested_rollout_pools_rejected",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " 'rollout_pools={\"sub\": []}'\n"
          ),
          ValueError,
          "Nested rollout_pools",
      ),
      (
          "maxtext_pool_missing_load_parameters_path",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n    -"
              " rollout_model_config.model_source=maxtext\n    -"
              " rollout_model_config.kwargs.maxtext_model_name=qwen3-0.6b\n"
          ),
          ValueError,
          "load_parameters_path",
      ),
      (
          "maxtext_pool_missing_model_name",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n"
              "    - rollout_model_config.model_source=maxtext\n"
          ),
          ValueError,
          r"rollout_pools\.judge: .*maxtext_model_name",
      ),
      (
          "vanilla_pool_with_routed_experts",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n"
              "    - rollout_engine=vanilla\n"
              "    - vllm_config.return_routed_experts=true\n"
          ),
          ValueError,
          "return_routed_experts needs a vLLM rollout_engine",
      ),
      (
          "pool_lora_missing_rank",
          (
              "cluster_config:\n  target: k8s\nrollout_pools:\n  judge:\n"
              "    - rollout_model_config.lora_config.alpha=8\n"
          ),
          ValueError,
          "lora_config is missing 'rank'",
      ),
  )
  def test_rollout_pools_rejects_invalid_configurations(
      self, content, exc_type, pattern
  ):
    f = self.create_tempfile("bad_pool.yaml", content=content)
    with self.assertRaisesRegex(exc_type, pattern):
      resolve_config.initialize([f"override_config_file={f.full_path}"])

  def test_root_maxtext_error_not_misattributed_to_rollout_pool(self):
    recipe = self.create_tempfile(
        "root_maxtext_with_pool.yaml",
        content="""
cluster_config:
  target: k8s
actor_model_config:
  model_source: maxtext
  model_path: /ckpt/qwen3-1.7b/0/items
rollout_pools:
  judge: []
""",
    )
    with self.assertRaisesRegex(
        ValueError, r"^actor_model_config\.model_source='maxtext' requires"
    ):
      resolve_config.initialize([f"override_config_file={recipe.full_path}"])

  def test_colocated_auto_detect_defers_aux_pool_local_devices(self):
    recipe = self.create_tempfile(
        "colocated_auto.yaml",
        content="""
cluster_config:
  target: local
  local:
    auto_detect_devices: true
    trainer_devices: "0,1"
execution_targets:
  placement: colocated
rollout_pools:
  judge: []
""",
    )
    hp = resolve_config.initialize([f"override_config_file={recipe.full_path}"])
    view = resolve_config.pool_view(hp, "judge")
    self.assertEqual(
        view.config["cluster_config"]["local"]["rollout_devices"], ""
    )

  def test_aux_pool_skips_eval_run_and_clears_fs_staging_and_preserves_tokenizer(
      self,
  ):
    eval_recipe = self.create_tempfile(
        "eval_with_aux_pool.yaml",
        content="""
run_mode: eval
cluster_config:
  target: k8s
  k8s:
    rollout:
      jobset_yaml: jobset.mcjax.yaml
actor_model_config:
  model_source: maxtext
  model_path: /ckpt/actor
  kwargs:
    maxtext_model_name: qwen3-0.6b
rollout_model_config:
  model_source: maxtext
  model_path: /ckpt/actor
  kwargs:
    maxtext_model_name: qwen3-0.6b
rl_training_config:
  max_seq_tokens_per_device: 1024
eval_config:
  checkpoint_dir: /ckpt/eval
  checkpoint_step: 10
  temperature: 0.0
rollout_pools:
  judge:
    - rollout_model_config.model_source=huggingface
    - rollout_config.temperature=0.7
""",
    )
    eval_hp = resolve_config.initialize(
        [f"override_config_file={eval_recipe.full_path}"]
    )
    judge_eval = resolve_config.pool_view(eval_hp, "judge")
    self.assertEqual(judge_eval.config["rollout_config"]["temperature"], 0.7)
    self.assertEqual(judge_eval.config["eval_config"]["checkpoint_dir"], "")
    self.assertIsNone(judge_eval.config["eval_config"]["checkpoint_step"])

    fs_recipe = self.create_tempfile(
        "fs_sync_and_blank_model_id.yaml",
        content="""
cluster_config:
  target: k8s
  k8s:
    rollout:
      jobset_yaml: jobset.mcjax.yaml
weight_sync_config:
  mode: fs
  staging_dir: /tmp/stage
tokenizer_config:
  tokenizer_path: /models/shared_tok
rollout_pools:
  judge:
    - rollout_model_config.model_id=""
""",
    )
    fs_hp = resolve_config.initialize(
        [f"override_config_file={fs_recipe.full_path}"]
    )
    judge_fs = resolve_config.pool_view(fs_hp, "judge")
    self.assertEqual(judge_fs.config["weight_sync_config"]["staging_dir"], "")
    self.assertEqual(
        judge_fs.config["tokenizer_config"]["tokenizer_path"],
        "/models/shared_tok",
    )

  def test_aux_pool_disables_inherited_opd_and_rejects_pool_opd_enable(self):
    opd_recipe = self.create_tempfile(
        "opd_with_aux_pool.yaml",
        content="""
cluster_config:
  target: k8s
  k8s:
    rollout:
      jobset_yaml: jobset.mcjax.yaml
weight_sync_config:
  mode: raiden
opd_config:
  enabled: true
  teacher_urls:
    default: http://teacher:8000
  teacher_tokenizer_path: /models/teacher
rollout_pools:
  judge:
    - rollout_engine=vanilla
    - rollout_config.top_p=0.9
""",
    )
    opd_hp = resolve_config.initialize(
        [f"override_config_file={opd_recipe.full_path}"]
    )
    self.assertTrue(opd_hp.config["opd_config"]["enabled"])
    judge_view = resolve_config.pool_view(opd_hp, "judge")
    self.assertFalse(judge_view.config["opd_config"]["enabled"])
    self.assertEqual(judge_view.config["rollout_engine"], "vanilla")
    self.assertEqual(judge_view.config["rollout_config"]["top_p"], 0.9)

    bad_pool_recipe = self.create_tempfile(
        "opd_reenabled_in_pool.yaml",
        content="""
cluster_config:
  target: k8s
opd_config:
  enabled: true
  coefficient: 0.0
rollout_pools:
  judge:
    - opd_config.enabled=true
""",
    )
    with self.assertRaisesRegex(ValueError, r"opd_config\.enabled=true"):
      resolve_config.initialize(
          [f"override_config_file={bad_pool_recipe.full_path}"]
      )

  def test_aux_pool_resets_training_flags_open_mappings_and_eval_invariants(
      self,
  ):
    pool_file = self.create_tempfile(
        "pool_override.yaml",
        content="agent_kwargs:\n  role: grader\n",
    )
    recipe = self.create_tempfile(
        "aux_pool_resets.yaml",
        content=f"""
cluster_config:
  target: k8s
  run_inference_node: true
  roles:
    inference:
      env:
        INF_ONLY: "1"
vllm_config:
  return_routed_experts: true
  engine_kwargs:
    base_opt: 1
agentic_grpo_config:
  score_centering: true
  score_centering_top_k: 4
  overlong_filter: true
env_class_path: pkg.ActorEnv
env_kwargs:
  a: 1
  b: 2
agent_kwargs:
  base_agent: true
rollout_pools:
  additive:
    - env_kwargs.c=3
  cleared:
    - 'env_kwargs={{}}'
    - 'agent_kwargs={{only: 9}}'
  swapped:
    - env_class_path=pkg.JudgeEnv
    - env_kwargs.j=7
    - rollout_engine=vanilla
    - override_config_file={pool_file.full_path}
""",
    )
    hp = resolve_config.initialize([f"override_config_file={recipe.full_path}"])
    self.assertEqual(hp.config["rollout_config"]["num_logprobs"], 4)

    additive = resolve_config.pool_view(hp, "additive")
    self.assertFalse(additive.config["vllm_config"]["return_routed_experts"])
    self.assertFalse(additive.config["agentic_grpo_config"]["score_centering"])
    self.assertFalse(additive.config["agentic_grpo_config"]["overlong_filter"])
    self.assertEqual(additive.config["rollout_config"]["num_logprobs"], 1)
    self.assertEqual(additive.config["env_kwargs"], {"a": 1, "b": 2, "c": 3})
    self.assertEqual(
        additive.config["vllm_config"]["engine_kwargs"], {"base_opt": 1}
    )
    self.assertEqual(
        additive.config["cluster_config"]["roles"]["inference"]["env"], {}
    )

    cleared = resolve_config.pool_view(hp, "cleared")
    self.assertEqual(cleared.config["env_kwargs"], {})
    self.assertEqual(cleared.config["agent_kwargs"], {"only": 9})

    swapped = resolve_config.pool_view(hp, "swapped")
    self.assertEqual(swapped.config["env_kwargs"], {"j": 7})
    self.assertEqual(swapped.config["agent_kwargs"], {"role": "grader"})
    self.assertEqual(swapped.config["vllm_config"]["engine_kwargs"], {})

    # Eval finalization runs before pool validation; inherited temperature
    # reflects finalized eval_config.temperature and inference.env is cleared.
    eval_recipe = self.create_tempfile(
        "eval_inherited_temp.yaml",
        content="""
run_mode: eval
cluster_config:
  target: k8s
  run_inference_node: true
  roles:
    inference:
      env:
        INF_ONLY: "1"
rollout_config:
  temperature: 0.9
eval_config:
  temperature: 0.2
  attempts_per_prompt: 1
rollout_pools:
  judge:
    - rollout_engine=vanilla
""",
    )
    eval_hp = resolve_config.initialize(
        [f"override_config_file={eval_recipe.full_path}"]
    )
    self.assertEqual(
        resolve_config.pool_view(eval_hp, "judge").config["rollout_config"][
            "temperature"
        ],
        0.2,
    )

    # Root multi-replica fault_tolerance.min_active_rollout_workers reset
    # lets default 1-replica auxiliary pools validate cleanly.
    ft_recipe = self.create_tempfile(
        "aux_pool_fault_tolerance_reset.yaml",
        content="""
cluster_config:
  target: k8s
  rollout_replicas: 3
rollout_pools:
  judge: []
  scaled:
    - cluster_config.rollout_replicas=3
""",
    )
    ft_hp = resolve_config.initialize(
        [f"override_config_file={ft_recipe.full_path}"]
    )
    self.assertEqual(
        ft_hp.config["cluster_config"]["fault_tolerance"][
            "min_active_rollout_workers"
        ],
        2,
    )
    ft_judge = resolve_config.pool_view(ft_hp, "judge")
    self.assertEqual(ft_judge.config["cluster_config"]["rollout_replicas"], 1)
    self.assertEqual(
        ft_judge.config["cluster_config"]["fault_tolerance"][
            "min_active_rollout_workers"
        ],
        1,
    )
    ft_scaled = resolve_config.pool_view(ft_hp, "scaled")
    self.assertEqual(
        ft_scaled.config["cluster_config"]["fault_tolerance"][
            "min_active_rollout_workers"
        ],
        2,
    )

    # Shared cluster-wide sections may not be overridden by a pool.
    for key, val in (
        ("trajectory_store_config.dir", "/tmp/other_store"),
        ("cluster_config.target", "external"),
        ("cluster_config.run_id", "other_run"),
        ("cluster_config.dry_run", "true"),
        ("cluster_config.roles.orchestrator.port", "29999"),
        ("cluster_config.k8s.orchestrator_id", "other-orch"),
        ("cluster_config.k8s.namespace", "other-ns"),
    ):
      with self.subTest(key=key):
        bad = self.create_tempfile(
            f"bad_{key.replace('.', '_')}.yaml",
            content=f"""
cluster_config:
  target: k8s
  artifact_root: /tmp/artifacts
rollout_pools:
  judge:
    - {key}={val}
""",
        )
        with self.assertRaisesRegex(ValueError, "must not override"):
          resolve_config.initialize([f"override_config_file={bad.full_path}"])

  def test_aux_pool_resets_raiden_align_delta_and_propagates_model_config(
      self,
  ):
    pool_model_recipe = self.create_tempfile(
        "pool_model_recipe.yaml",
        content="""
model_config:
  model_source: huggingface
  model_name: Qwen3-32B
  model_id: Qwen/Qwen3-32B
  dtype: float16
""",
    )
    raiden_recipe = self.create_tempfile(
        "raiden_align_delta_pool.yaml",
        content=f"""
cluster_config:
  target: k8s
  k8s:
    trainer:
      jobset_yaml: jobset.pathways.yaml
model_config:
  model_source: maxtext
  model_path: /ckpt/qwen3-1.7b/0/items
  kwargs:
    maxtext_model_name: qwen3-1.7b
rollout_engine: vllm
weight_sync_config:
  mode: raiden
  raiden:
    auto_h2d: false
    align_trainer_sharding_to_rollout: true
    delta:
      full_round_interval: 4
      bf16_capacity_fraction: 0.5
vllm_config:
  engine_kwargs:
    maxtext_opt: 1
rollout_pools:
  judge:
    - override_config_file={pool_model_recipe.full_path}
    - rollout_model_config.dtype=bfloat16
""",
    )
    hp = resolve_config.initialize(
        [f"override_config_file={raiden_recipe.full_path}"]
    )
    judge = resolve_config.pool_view(hp, "judge")
    raiden = judge.config["weight_sync_config"]["raiden"]
    self.assertTrue(raiden["auto_h2d"])
    self.assertFalse(raiden["align_trainer_sharding_to_rollout"])
    self.assertIsNone(raiden["delta"]["full_round_interval"])
    self.assertEqual(raiden["delta"]["bf16_capacity_fraction"], 0.0)
    self.assertEqual(
        judge.config["rollout_model_config"]["model_source"], "huggingface"
    )
    self.assertEqual(
        judge.config["rollout_model_config"]["model_id"], "Qwen/Qwen3-32B"
    )
    self.assertEqual(judge.config["rollout_model_config"]["dtype"], "bfloat16")
    self.assertEqual(judge.config["vllm_config"]["engine_kwargs"], {})

    # Verify interpolation, flow-style engine_kwargs reset, mesh pairing,
    # nested kwargs merging, and explicit rollout_model_config assignments.
    rich_recipe = self.create_tempfile(
        "pool_rich_model_config.yaml",
        content="""
cluster_config:
  target: k8s
  run_id: shared_run
model_config:
  model_source: maxtext
  model_path: /ckpt/qwen3-1.7b/0/items
  mesh:
    shape: "(1,2)"
    axis_names: "('fsdp','tp')"
  kwargs:
    maxtext_model_name: qwen3-1.7b
    shared_opt: keep
rollout_model_config:
  mesh:
    shape: "(1,2)"
    axis_names: "('dp','tp')"
rollout_engine: vllm
weight_sync_config:
  mode: raiden
vllm_config:
  engine_kwargs:
    maxtext_opt: 1
rollout_pools:
  flow_and_mesh:
    - 'model_config={model_source: huggingface, model_name: Qwen3-32B, model_id: "${cluster_config.run_id}-model"}'
    - model_config.mesh.shape=(1,4)
    - model_config.kwargs.pool_opt=2
    - rollout_model_config.kwargs.role_opt=3
  mesh_blocked_by_rollout:
    - model_config.model_source=huggingface
    - model_config.mesh.shape=(1,8)
    - rollout_model_config.mesh.axis_names=('tp','dp')
  assigned_kwargs_blocked:
    - model_config.model_source=huggingface
    - model_config.kwargs.pool_opt=9
    - 'rollout_model_config.kwargs={}'
  flow_vllm_kwargs:
    - 'vllm_config={engine_kwargs: {additional_config: {maxtext_config: {load_parameters_path: /ckpt/judge/0/items}}}}'
  assigned_section_blocked:
    - model_config.model_id=Qwen/Other
    - model_config.dtype=bfloat16
    - 'rollout_model_config={model_source: huggingface, model_id: Qwen/Explicit}'
""",
    )
    rich_hp = resolve_config.initialize(
        [f"override_config_file={rich_recipe.full_path}"]
    )
    flow_view = resolve_config.pool_view(rich_hp, "flow_and_mesh")
    self.assertEqual(
        flow_view.config["rollout_model_config"]["model_source"], "huggingface"
    )
    self.assertEqual(
        flow_view.config["rollout_model_config"]["model_id"], "shared_run-model"
    )
    self.assertEqual(flow_view.config["vllm_config"]["engine_kwargs"], {})
    self.assertEqual(
        flow_view.config["rollout_model_config"]["mesh"],
        {"shape": "(1,4)", "axis_names": "('fsdp','tp')"},
    )
    self.assertEqual(
        flow_view.config["rollout_model_config"]["kwargs"]["pool_opt"], 2
    )
    self.assertEqual(
        flow_view.config["rollout_model_config"]["kwargs"]["role_opt"], 3
    )

    flow_vllm = resolve_config.pool_view(rich_hp, "flow_vllm_kwargs")
    self.assertEqual(
        flow_vllm.config["vllm_config"]["engine_kwargs"],
        {
            "additional_config": {
                "maxtext_config": {
                    "load_parameters_path": "/ckpt/judge/0/items"
                }
            }
        },
    )

    blocked_mesh = resolve_config.pool_view(rich_hp, "mesh_blocked_by_rollout")
    self.assertEqual(
        blocked_mesh.config["rollout_model_config"]["mesh"],
        {"shape": "(1,2)", "axis_names": "('tp','dp')"},
    )

    blocked_kwargs = resolve_config.pool_view(
        rich_hp, "assigned_kwargs_blocked"
    )
    self.assertNotIn(
        "pool_opt", blocked_kwargs.config["rollout_model_config"]["kwargs"]
    )

    blocked_section = resolve_config.pool_view(
        rich_hp, "assigned_section_blocked"
    )
    self.assertEqual(
        blocked_section.config["rollout_model_config"]["model_id"],
        "Qwen/Explicit",
    )
    self.assertEqual(
        blocked_section.config["rollout_model_config"]["dtype"],
        "bfloat16",
    )

    # Pool overrides cannot re-enable eval checkpoint loading.
    for run_mode in ("train", "eval"):
      with self.subTest(run_mode=run_mode):
        if run_mode == "eval":
          root_eval = (
              "eval_config:\n"
              "  checkpoint_dir: /runs/1/checkpoints\n"
              "  checkpoint_step: 20\n"
          )
          pool_model = ""
        else:
          root_eval = ""
          pool_model = (
              "    - model_config.model_source=huggingface\n"
              "    - model_config.model_name=Qwen3-1.7B\n"
              "    - model_config.model_id=Qwen/Qwen3-1.7B\n"
          )
        bad_eval = self.create_tempfile(
            f"bad_pool_eval_{run_mode}.yaml",
            content=f"""
run_mode: {run_mode}
cluster_config:
  target: k8s
  k8s:
    rollout:
      jobset_yaml: jobset.mcjax.yaml
model_config:
  model_source: maxtext
  model_path: /ckpt/qwen3-1.7b/0/items
  kwargs:
    maxtext_model_name: qwen3-1.7b
weight_sync_config:
  mode: raiden
{root_eval}rollout_pools:
  judge:
{pool_model}    - eval_config.checkpoint_dir=/runs/1/checkpoints
    - eval_config.checkpoint_step=20
""",
        )
        with self.assertRaisesRegex(
            ValueError, "must not set eval_config.checkpoint_dir"
        ):
          resolve_config.initialize(
              [f"override_config_file={bad_eval.full_path}"]
          )

    # Per-pool placement controls local rollout_devices requirements.
    coloc_root_disagg_pool = self.create_tempfile(
        "coloc_root_disagg_pool.yaml",
        content="""
cluster_config:
  target: local
  local:
    trainer_devices: "0,1"
execution_targets:
  placement: colocated
rollout_pools:
  judge:
    - execution_targets.placement=disaggregated
""",
    )
    with self.assertRaisesRegex(
        ValueError, r"cluster_config\.local\.rollout_devices"
    ):
      resolve_config.initialize(
          [f"override_config_file={coloc_root_disagg_pool.full_path}"]
      )

    disagg_root_coloc_pool = self.create_tempfile(
        "disagg_root_coloc_pool.yaml",
        content="""
cluster_config:
  target: local
  local:
    auto_detect_devices: true
    rollout_devices: "2,3"
execution_targets:
  placement: disaggregated
rollout_pools:
  judge:
    - execution_targets.placement=colocated
""",
    )
    disagg_hp = resolve_config.initialize(
        [f"override_config_file={disagg_root_coloc_pool.full_path}"]
    )
    self.assertEqual(
        resolve_config.pool_view(disagg_hp, "judge").config["cluster_config"][
            "local"
        ]["rollout_devices"],
        "",
    )


# The minimal enabled OPD run: a teacher and Raiden weight sync.
_OPD = (
    "opd_config.enabled=true",
    "opd_config.teacher_urls.default=http://teacher:8000",
    "opd_config.teacher_tokenizer_path=/models/teacher",
    "weight_sync_config.mode=raiden",
)


class OnPolicyDistillationConfigTest(absltest.TestCase):

  def test_supported_and_disabled_settings_resolve(self):
    for argv in (
        # Disabled: filtered sampling and off-policy steps remain allowed.
        (
            "rollout_config.temperature=0.7",
            "agentic_grpo_config.off_policy_steps=1",
        ),
        _OPD,
        (*_OPD, "opd_config.teacher_engine=vllm"),
        (
            *_OPD,
            "rollout_config.top_k=0",
            "agentic_grpo_config.beta=0.04",
            "vllm_config.engine_kwargs.generation_config=vllm",
        ),
        # A zero coefficient needs neither a teacher, weight sync, nor
        # tied-group retention.
        (
            "opd_config.enabled=true",
            "opd_config.coefficient=0.0",
            "agentic_grpo_config.drop_zero_variance_groups=true",
        ),
    ):
      with self.subTest(argv=argv):
        resolve_config.initialize(list(argv))

  def test_rejects_settings_opd_does_not_support(self):
    for override, message in (
        ("rollout_config.temperature=0.7", "temperature=1.0"),
        ("rollout_config.temperature=true", "temperature=1.0"),
        ("rollout_config.top_p=0.9", "top_p=1.0"),
        ("rollout_config.top_p=true", "top_p=1.0"),
        ("rollout_config.top_k=10", "top_p=1.0"),
        ("rollout_config.top_k=false", "top_p=1.0"),
        ("agentic_grpo_config.loss_algo=gspo-token", "loss_algo='grpo'"),
        (
            "agentic_grpo_config.score_centering=true",
            "score_centering=False",
        ),
        (
            "agentic_grpo_config.drop_zero_variance_groups=true",
            "drop_zero_variance_groups",
        ),
        (
            "vllm_config.engine_kwargs.generation_config=auto",
            "generation_config",
        ),
        (
            "vllm_config.engine_kwargs.override_generation_config.min_p=0.1",
            "generation_config",
        ),
        ("rollout_engine=vllm", "inprocess_vllm"),
        ("rollout_engine=vanilla", "inprocess_vllm"),
        ("agentic_grpo_config.use_rollout_logps=false", "use_rollout_logps"),
        ("agentic_grpo_config.off_policy_steps=1", "off_policy_steps"),
        ("rl_training_config.mini_batch_size=2", "mini_batch_size=batch_size"),
        (
            "weight_sync_config.in_flight_weight_updates=true",
            "in_flight_weight_updates",
        ),
        ("weight_sync_config.mode=none", "raiden"),
        ("opd_config.teacher_urls.default=''", "teacher_urls.default"),
        ("opd_config.teacher_urls.default=not-a-url", "teacher_urls.default"),
        (
            "opd_config.teacher_urls.default=ftp://teacher:8000",
            "teacher_urls.default",
        ),
        ("opd_config.teacher_urls.default=http://[bad", "teacher_urls.default"),
        (
            "opd_config.teacher_urls.default=http://teacher:abc",
            "teacher_urls.default",
        ),
        (
            "opd_config.teacher_urls.default=http://user:secret@teacher:8000",
            "must not embed credentials",
        ),
        (
            "opd_config.teacher_engine=unknown",
            "teacher_engine must be one of",
        ),
        ("opd_config.teacher_tokenizer_path='   '", "teacher_tokenizer_path"),
        ("opd_config.coefficient=-0.1", "coefficient"),
        ("opd_config.coefficient=.inf", "coefficient"),
        ("opd_config.coefficient=.nan", "coefficient"),
        ("opd_config.task_reward_coefficient=-0.1", "task_reward_coefficient"),
        ("opd_config.task_reward_coefficient=.inf", "task_reward_coefficient"),
        ("opd_config.task_reward_coefficient=.nan", "task_reward_coefficient"),
        ("opd_config.timeout_seconds=0", "timeout_seconds"),
        ("opd_config.timeout_seconds=.inf", "timeout_seconds"),
        ("opd_config.timeout_seconds=.nan", "timeout_seconds"),
        ("opd_config.max_concurrency=-1", "max_concurrency"),
    ):
      with self.subTest(override=override):
        with self.assertRaisesRegex(ValueError, message):
          resolve_config.initialize([*_OPD, override])

  def test_rejects_teacher_url_credentials_query_or_fragment_even_when_off(
      self,
  ):
    for url, message in (
        (
            "opd_config.teacher_urls.default=http://user:secret@teacher:8000",
            "must not embed credentials",
        ),
        (
            "opd_config.teacher_urls.default=http://teacher:8000?token=secret",
            "query string or fragment",
        ),
        (
            "opd_config.teacher_urls.default=http://teacher:8000#secret",
            "query string or fragment",
        ),
    ):
      for argv in (
          # OPD is disabled by default.
          (url,),
          (*_OPD, url, "opd_config.coefficient=0.0"),
          # An evaluation run turns OPD off but still logs the config.
          (*_OPD, url, "run_mode=eval"),
      ):
        with self.subTest(argv=argv):
          with self.assertRaisesRegex(ValueError, message) as cm:
            resolve_config.initialize(list(argv))
          self.assertNotIn("secret", str(cm.exception))

  def test_rejects_non_string_teacher_url_and_tokenizer_path_even_when_off(
      self,
  ):
    for override, field in (
        (
            "opd_config.teacher_urls.default=[http://user:secret@teacher:8000]",
            "teacher_urls.default",
        ),
        ("opd_config.teacher_urls.default=123", "teacher_urls.default"),
        ("opd_config.teacher_urls.default=true", "teacher_urls.default"),
        ("opd_config.teacher_tokenizer_path=[a]", "teacher_tokenizer_path"),
        ("opd_config.teacher_tokenizer_path=123", "teacher_tokenizer_path"),
        ("opd_config.teacher_tokenizer_path=true", "teacher_tokenizer_path"),
    ):
      for prefix in (
          (),
          ("opd_config.enabled=true", "opd_config.coefficient=0.0"),
      ):
        with self.subTest(prefix=prefix, override=override):
          with self.assertRaisesRegex(TypeError, field) as cm:
            resolve_config.initialize([*prefix, override])
          self.assertNotIn("secret", str(cm.exception))

  def test_teacher_urls_resolve_with_and_without_default(self):
    math = "opd_config.teacher_urls.math=http://math:8000"
    no_default = [arg for arg in _OPD if "teacher_urls" not in arg]
    for argv in (
        [
            *_OPD,
            math,
            "opd_config.teacher_urls.code-v2=https://code.test/v1",
        ],
        [*no_default, math],
    ):
      hp = resolve_config.initialize(argv)
      self.assertEqual(
          hp.config_mapping("opd_config")["teacher_urls"]["math"],
          "http://math:8000",
      )

  def test_rejects_invalid_teacher_urls_even_when_off(self):
    cases = (
        (
            "opd_config.teacher_urls=[http://u:secret@h:8000]",
            TypeError,
            "mapping",
        ),
        (
            "opd_config.teacher_urls.m.v2=http://u:secret@h:8000",
            TypeError,
            "dots",
        ),
        (
            'opd_config.teacher_urls={"http://u:secret@h:8000": "m"}',
            ValueError,
            "no dots",
        ),
        (
            "opd_config.teacher_urls.m=http://u:secret@h:8000",
            ValueError,
            "credentials",
        ),
    )
    enabled = [arg for arg in _OPD if "teacher_urls" not in arg]
    for override, error, message in cases:
      for prefix in ((), enabled):
        with self.assertRaisesRegex(error, message) as cm:
          resolve_config.initialize([*prefix, override])
        self.assertNotIn("secret", str(cm.exception))

  def test_eval_run_turns_off_opd(self):
    training = resolve_config.initialize(list(_OPD))
    evaluation = resolve_config.initialize([*_OPD, "run_mode=eval"])

    self.assertTrue(training.config["opd_config"]["enabled"])
    self.assertFalse(evaluation.config["opd_config"]["enabled"])

  def test_eval_run_needs_no_teacher_url(self):
    # A recipe sets everything but the teacher URL, which training takes on the
    # command line; an evaluation contacts no teacher.
    recipe = [arg for arg in _OPD if "teacher_urls" not in arg]

    with self.assertRaisesRegex(ValueError, "opd_config.teacher_urls"):
      resolve_config.initialize(recipe)
    evaluation = resolve_config.initialize([*recipe, "run_mode=eval"])
    self.assertFalse(evaluation.config["opd_config"]["enabled"])
    # The rest of the OPD config still has to be valid for training.
    with self.assertRaisesRegex(ValueError, "teacher_tokenizer_path"):
      resolve_config.initialize([
          *recipe,
          "run_mode=eval",
          "opd_config.teacher_tokenizer_path=",
      ])

  def test_rejects_invalid_timeout_and_concurrency_even_with_zero_coefficient(
      self,
  ):
    for override, exc_type, message in (
        ("opd_config.coefficient=nan", TypeError, "coefficient"),
        ("opd_config.coefficient=true", TypeError, "coefficient"),
        (
            "opd_config.task_reward_coefficient=true",
            TypeError,
            "task_reward_coefficient",
        ),
        ("opd_config.timeout_seconds=nan", TypeError, "timeout_seconds"),
        ("opd_config.timeout_seconds=true", TypeError, "timeout_seconds"),
        ("opd_config.timeout_seconds=-1", ValueError, "timeout_seconds"),
        ("opd_config.max_concurrency=0", ValueError, "max_concurrency"),
        ("opd_config.max_concurrency=1.5", TypeError, "max_concurrency"),
        ("opd_config.max_concurrency=true", TypeError, "max_concurrency"),
        ("opd_config.enabled=1", TypeError, "enabled"),
        (
            "agentic_grpo_config.off_policy_steps=false",
            TypeError,
            "off_policy_steps",
        ),
        (
            "agentic_grpo_config.off_policy_steps=0.5",
            TypeError,
            "off_policy_steps",
        ),
    ):
      with self.subTest(override=override):
        with self.assertRaisesRegex(exc_type, message):
          resolve_config.initialize([
              "opd_config.enabled=true",
              "opd_config.coefficient=0.0",
              override,
          ])


class HfMappingWeightSyncTest(parameterized.TestCase):
  """Tests for `weight_sync_config.use_hf_mapping` resolution and guards."""

  def test_defaults_off_and_accepts_raiden_and_noop(self):
    default_hp = resolve_config.initialize([])
    self.assertIs(
        default_hp.config_mapping("weight_sync_config")["use_hf_mapping"],
        False,
    )
    for mode, engine in (
        ("raiden", "inprocess_vllm"),
        ("noop", "inprocess_vllm"),
        ("raiden", "vanilla"),
        ("noop", "vanilla"),
        ("raiden", "vllm"),
    ):
      with self.subTest(mode=mode, engine=engine):
        hp = resolve_config.initialize([
            f"weight_sync_config.mode={mode}",
            f"rollout_engine={engine}",
            "weight_sync_config.use_hf_mapping=true",
        ])
        self.assertIs(
            hp.config_mapping("weight_sync_config")["use_hf_mapping"], True
        )

  def test_eval_run_resets_use_hf_mapping_to_false(self):
    hp = resolve_config.initialize([
        "weight_sync_config.mode=raiden",
        "weight_sync_config.use_hf_mapping=true",
        "run_mode=eval",
    ])
    self.assertIs(
        hp.config_mapping("weight_sync_config")["use_hf_mapping"], False
    )

  def test_does_not_blacklist_maxtext_model_source(self):
    hp = resolve_config.initialize([
        "model_config.model_source=maxtext",
        "model_config.model_path=/ckpt/qwen3-1.7b/0/items",
        "model_config.kwargs.maxtext_model_name=qwen3-1.7b",
        "rollout_engine=inprocess_vllm",
        "weight_sync_config.mode=raiden",
        "weight_sync_config.use_hf_mapping=true",
    ])
    self.assertIs(
        hp.config_mapping("weight_sync_config")["use_hf_mapping"], True
    )

  @parameterized.named_parameters(
      (
          "non_bool_str",
          ["weight_sync_config.use_hf_mapping='false'"],
          TypeError,
          r"weight_sync_config\.use_hf_mapping must be a bool",
      ),
      (
          "mode_none",
          [
              "weight_sync_config.mode=none",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"requires weight_sync_config\.mode in \('raiden', 'noop'\)",
      ),
      (
          "mode_fs",
          [
              "weight_sync_config.mode=fs",
              "weight_sync_config.staging_dir=gs://bucket/ws",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"requires weight_sync_config\.mode in \('raiden', 'noop'\)",
      ),
      (
          "mode_basic",
          [
              "weight_sync_config.mode=basic",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"requires weight_sync_config\.mode in \('raiden', 'noop'\)",
      ),
      (
          "rollout_engine_vllm_noop",
          [
              "weight_sync_config.mode=noop",
              "rollout_engine=vllm",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"rollout_engine='vllm' requires weight_sync_config\.mode='raiden'",
      ),
      (
          "rollout_engine_vllm_torch_tpu",
          [
              "weight_sync_config.mode=raiden",
              "rollout_engine=vllm",
              "execution_targets.trainer=jax:tpu",
              "execution_targets.rollout=torch:tpu",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"not supported on torch:tpu",
      ),
      (
          "rollout_engine_vllm_torchax",
          [
              "weight_sync_config.mode=raiden",
              "rollout_engine=vllm",
              "vllm_config.tpu_backend_type=torchax",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"rollout_engine='vllm' requires vllm_config\.tpu_backend_type='jax'",
      ),
      (
          "actor_lora",
          [
              "weight_sync_config.mode=raiden",
              "weight_sync_config.use_hf_mapping=true",
              "actor_model_config.lora_config.rank=8",
          ],
          ValueError,
          r"does not support LoRA \(actor_model_config\.lora_config",
      ),
      (
          "rollout_lora",
          [
              "weight_sync_config.mode=raiden",
              "weight_sync_config.use_hf_mapping=true",
              "rollout_model_config.lora_config.rank=8",
          ],
          ValueError,
          r"does not support LoRA \(rollout_model_config\.lora_config",
      ),
      (
          "inprocess_vllm_torchax",
          [
              "weight_sync_config.mode=raiden",
              "rollout_engine=inprocess_vllm",
              "vllm_config.tpu_backend_type=torchax",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"requires vllm_config\.tpu_backend_type='jax'",
      ),
      (
          "inprocess_vllm_ray_multihost_env",
          [
              "weight_sync_config.mode=raiden",
              "rollout_engine=inprocess_vllm",
              "cluster_config.roles.rollout.env.TPU_MULTIHOST_BACKEND=ray",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"TPU_MULTIHOST_BACKEND='ray'",
      ),
      (
          "inprocess_vllm_ray_k8s_template",
          [
              "weight_sync_config.mode=raiden",
              "rollout_engine=inprocess_vllm",
              "cluster_config.target=k8s",
              "cluster_config.k8s.rollout.jobset_yaml=jobset.mcjax.ray.yaml",
              "weight_sync_config.use_hf_mapping=true",
          ],
          ValueError,
          r"does not support Ray rollout template",
      ),
  )
  def test_rejects_invalid_hf_mapping_settings(
      self, overrides, exc_type, pattern
  ):
    with self.assertRaisesRegex(exc_type, pattern):
      resolve_config.initialize(overrides)


if __name__ == "__main__":
  absltest.main()
