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

"""Dry-runs every distributed RL recipe script."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
from tunix.deployment.launch import launcher_testing
from tunix.deployment.launch import resolve_config
import yaml

_CI_SMOKE = launcher_testing.Expected(
    name="ci_smoke_gsm8k_qwen3_0p6b",
    script="../../recipes/rl/math_gsm8k/ci_smoke_gsm8k_qwen3_0p6b.sh",
    example="math_gsm8k",
    module="gsm8k",
    target="local",
    batch_size=2,
    mini_batch_size=2,
    num_generations=2,
    max_steps=2,
    actor_mesh=(1, 4),
    rollout_mesh=(1, 4),
    model_id="Qwen/Qwen3-0.6B",
)
_CI_SMOKE_MAXTEXT = launcher_testing.Expected(
    name="ci_smoke_gsm8k_qwen3_0p6b_maxtext",
    script="../../recipes/rl/math_gsm8k/ci_smoke_gsm8k_qwen3_0p6b_maxtext.sh",
    example="math_gsm8k",
    module="gsm8k",
    target="local",
    batch_size=2,
    mini_batch_size=2,
    num_generations=2,
    max_steps=2,
    actor_mesh=(1, 4),
    rollout_mesh=(1, 4),
    model_id="Qwen/Qwen3-0.6B",
)
_BENCHMARK_FROZENLAKE_GEMMA4 = launcher_testing.Expected(
    name="benchmark_frozenlake_gemma4_e2b",
    script="../../recipes/rl/frozenlake/benchmark_frozenlake_gemma4_e2b.sh",
    example="frozenlake",
    module="frozenlake",
    target="local",
    batch_size=64,
    mini_batch_size=64,
    num_generations=8,
    max_steps=450,
    actor_mesh=(2, 1),
    rollout_mesh=(1, 2),
    model_id="google/gemma-4-E2B-it",
)
_FROZENLAKE_QWEN3P5 = launcher_testing.Expected(
    name="frozenlake_qwen3p5_0p8b",
    script="../../recipes/rl/frozenlake/frozenlake_qwen3p5_0p8b.sh",
    example="frozenlake",
    module="frozenlake",
    target="local",
    batch_size=64,
    mini_batch_size=64,
    num_generations=8,
    max_steps=450,
    actor_mesh=(1, 1),
    rollout_mesh=(1, 1),
    model_id="Qwen/Qwen3.5-0.8B",
)
# Copybara replaces `k8s_launcher.sh`'s internal default image with
# `$TUNIX_IMAGE` (`copy.bara.sky`), so the GKE dry runs set one.
_K8S_IMAGE = "cluster_config.k8s.tunix_image=test-image"
_TRELLIS = launcher_testing.Expected(
    name="trellis_gsm8k_qwen3p5_35b",
    script="../../recipes/rl/math_gsm8k/trellis_gsm8k_qwen3p5_35b.sh",
    example="math_gsm8k",
    module="gsm8k",
    target="k8s",
    batch_size=4,
    mini_batch_size=4,
    num_generations=2,
    max_steps=2,
    actor_mesh=(4, 2, 1),
    rollout_mesh=(1, 8),
    model_id="Qwen/Qwen3.5-35B-A3B",
    extra_args=(_K8S_IMAGE,),
)
_V5P_OPENMATH = launcher_testing.Expected(
    name="v5p_openmath_qwen3_0p6b",
    script="../../recipes/rl/openmath/v5p_openmath_qwen3_0p6b.sh",
    example="openmath",
    module="openmath",
    target="k8s",
    batch_size=256,
    mini_batch_size=256,
    num_generations=8,
    max_steps=20,
    actor_mesh=(16, 1, 1),
    rollout_mesh=(4, 1),
    model_id="Qwen/Qwen3-0.6B",
    extra_args=(
        _K8S_IMAGE,
        "actor_model_config.model_path=gs://test-bucket/qwen3-0.6b/0/items",
    ),
)
_V7X_OPENMATH = launcher_testing.Expected(
    name="v7x_openmath_qwen3_0p6b",
    script="../../recipes/rl/openmath/v7x_openmath_qwen3_0p6b.sh",
    example="openmath",
    module="openmath",
    target="k8s",
    batch_size=256,
    mini_batch_size=256,
    num_generations=8,
    max_steps=20,
    actor_mesh=(16, 2, 1),
    rollout_mesh=(4, 2),
    model_id="Qwen/Qwen3-0.6B",
    extra_args=(
        _K8S_IMAGE,
        "actor_model_config.model_path=gs://test-bucket/qwen3-0.6b/0/items",
    ),
)


class RecipesTest(launcher_testing.LauncherTestCase):

  @parameterized.named_parameters(
      (expected.name, expected)
      for expected in (
          _CI_SMOKE,
          _CI_SMOKE_MAXTEXT,
          _BENCHMARK_FROZENLAKE_GEMMA4,
          _FROZENLAKE_QWEN3P5,
          _TRELLIS,
          _V5P_OPENMATH,
          _V7X_OPENMATH,
      )
  )
  def test_recipe_contract(self, expected: launcher_testing.Expected):
    self.assert_launcher(expected)

  def test_ci_smoke(self):
    _, hp = self.assert_launcher(_CI_SMOKE)
    config = hp.config
    self.assertEqual(config["rollout_engine"], "inprocess_vllm")
    self.assertEqual(config["rollout_config"]["max_prompt_length"], 512)
    self.assertEqual(config["rollout_config"]["total_generation_steps"], 512)
    self.assertEqual(config["weight_sync_config"]["mode"], "raiden")
    self.assertEqual(config["data_config"]["split"], "train[:16]")
    self.assertFalse(config["data_config"]["shuffle"])
    self.assertEqual(config["agentic_grpo_config"]["beta"], 0.0)
    rl_train = config["rl_training_config"]
    self.assertEqual(rl_train["checkpointing_options"]["max_to_keep"], 2)
    self.assertEqual(
        rl_train["metrics_logging_options"]["project_name"], "ci-smoke-gsm8k"
    )
    cluster = hp.config_mapping("cluster_config")
    self.assertEqual(cluster["local"]["wait_timeout_secs"], 900)
    expected_local = {
        "auto_detect_devices": True,
        "trainer_devices": "0,1,2,3",
        "rollout_devices": "4,5,6,7",
        "tpu_chips_per_host_bounds": "2,2,1",
        "tpu_host_bounds": "1,1,1",
        "allow_multiple_libtpu_load": True,
    }
    self.assertEqual(
        {key: cluster["local"][key] for key in expected_local}, expected_local
    )
    # `model_download_path` derives from `cluster_config.artifact_root`.
    self.assertTrue(
        cluster["artifact_root"].endswith("artifacts/qwen3_dist_gsm8k")
    )
    for role in ("actor_model_config", "rollout_model_config"):
      self.assertTrue(
          config[role]["model_download_path"].endswith(
              "artifacts/qwen3_dist_gsm8k/models/Qwen3-0.6B"
          ),
          msg=role,
      )

  def test_ci_smoke_maxtext_uses_maxtext_actor_and_rollout(self):
    _, hp = self.assert_launcher(_CI_SMOKE_MAXTEXT)
    config = hp.config
    self.assertTrue(
        config["cluster_config"]["artifact_root"].endswith(
            "artifacts/qwen3_dist_gsm8k"
        )
    )
    actor = config["actor_model_config"]
    self.assertEqual(actor["model_source"], "maxtext")
    self.assertTrue(
        actor["model_path"].endswith(
            "artifacts/qwen3_dist_gsm8k/maxtext_models/qwen3-0.6b/0/items"
        )
    )
    self.assertEqual(actor["kwargs"]["maxtext_model_name"], "qwen3-0.6b")
    # Raiden syncs MaxText weights into a MaxText (`MaxTextForCausalLM`)
    # rollout.
    rollout = config["rollout_model_config"]
    self.assertEqual(rollout["model_source"], "maxtext")
    self.assertEqual(rollout["kwargs"]["maxtext_model_name"], "qwen3-0.6b")
    self.assertEqual(config["rollout_engine"], "vllm")
    # Only the orchestrator skips the logprob check; the rollout still returns
    # logprobs.
    self.assertFalse(config["agentic_grpo_config"]["use_rollout_logps"])
    weight_sync_cfg = config["weight_sync_config"]
    self.assertEqual(weight_sync_cfg["mode"], "raiden")
    self.assertTrue(weight_sync_cfg["use_weight_converter"])
    self.assertTrue(weight_sync_cfg["verify_weights"])
    self.assertTrue(
        config["rl_training_config"]["checkpoint_root_directory"].endswith(
            "artifacts/qwen3_dist_gsm8k/checkpoints_maxtext"
        )
    )

  def test_ci_smoke_maxtext_evaluates_a_trainer_checkpoint(self):
    run = self.dry_run(
        _CI_SMOKE_MAXTEXT.script,
        "run_mode=eval",
        "rollout_engine=inprocess_vllm",
        "eval_config.checkpoint_dir=/runs/1/maxtext/trainer-0/checkpoints",
        "eval_config.checkpoint_step=2",
        "eval_config.data_config.split=test[:64]",
    )
    self.assertNotIn("Trainer command:", run.stdout)
    self.assertIn("Rollout command:", run.stdout)
    config = run.resolve().config
    self.assertEqual(config["rollout_engine"], "inprocess_vllm")
    self.assertEqual(config["weight_sync_config"]["mode"], "none")
    self.assertEqual(
        config["eval_config"]["data_config"]["split"], "test[:64]"
    )

  def test_benchmark_frozenlake_gemma4_e2b(self):
    _, hp = self.assert_launcher(_BENCHMARK_FROZENLAKE_GEMMA4)
    for role in ("actor_model_config", "rollout_model_config"):
      self.assertEqual(hp.config_mapping(role)["model_name"], "gemma-4-e2b")
    # The trainer's FSDP 2 shards each batch two ways (the orchestrator's
    # `num_data_shards` is `fsdp * dp * expert`).
    self.assertEqual(
        hp.mesh_axes("actor_model_config"),
        {"fsdp": 2, "tp": 1, "expert": 1, "dp": 1},
    )
    rl_train = hp.config_mapping("rl_training_config")
    self.assertEqual(rl_train["train_micro_batch_size"], 2)
    self.assertEqual(rl_train["compute_logps_micro_batch_size"], 2)
    self.assertEqual(rl_train["compute_logps_chunk_size"], 2048)
    self.assertEqual(
        hp.config_mapping("agentic_grpo_config")["max_concurrency"], 512
    )
    cluster = hp.config_mapping("cluster_config")
    self.assertTrue(
        cluster["artifact_root"].endswith(
            "/artifacts/gemma4_e2b_dist_frozenlake"
        )
    )
    local = cluster["local"]
    self.assertEqual(local["trainer_devices"], "0,1")
    self.assertEqual(local["rollout_devices"], "2,3")
    self.assertEqual(local["tpu_chips_per_host_bounds"], "1,2,1")
    # The rest comes from `frozenlake.yaml` (see `examples/rl/frozenlake/README.md`).
    actor = hp.config_mapping("actor_model_config")
    self.assertEqual((actor["dtype"], actor["load_dtype"]), ("float32",) * 2)
    self.assertEqual(actor["remat_config"], "decoder")
    self.assertTrue(actor["use_flash_attention"])
    self.assertEqual(actor["flash_attention_block_size"], 256)
    # The tokenizer's EOS token stops a turn.
    self.assertEqual(hp.config_mapping("rollout_config")["eos_tokens"], "")
    self.assertEqual(
        hp.config_mapping("chat_parser_config"),
        {
            "type": "auto",
            "enable_thinking": False,
            "reasoning_effort": None,
        },
    )
    vllm = hp.config_mapping("vllm_config")
    self.assertEqual(
        (vllm["max_num_seqs"], vllm["max_num_batched_tokens"]), (512, 32768)
    )

  def test_frozenlake_qwen3p5_0p8b(self):
    _, hp = self.assert_launcher(_FROZENLAKE_QWEN3P5)
    for role in ("actor_model_config", "rollout_model_config"):
      role_cfg = hp.config_mapping(role)
      self.assertEqual(role_cfg["model_name"], "Qwen3.5-0.8B")
      self.assertEqual(
          (role_cfg["dtype"], role_cfg["load_dtype"]),
          ("bfloat16", "float32"),
      )
      self.assertEqual(
          hp.mesh_axes(role),
          {"fsdp": 1, "tp": 1, "expert": 1, "dp": 1},
      )
    self.assertEqual(hp.config["rollout_engine"], "inprocess_vllm")
    self.assertEqual(hp.config_mapping("weight_sync_config")["mode"], "raiden")
    self.assertEqual(hp.config_mapping("vllm_config")["hbm_utilization"], 0.5)
    rl_train = hp.config_mapping("rl_training_config")
    self.assertEqual(rl_train["train_micro_batch_size"], 2)
    self.assertEqual(rl_train["compute_logps_micro_batch_size"], 2)
    self.assertEqual(rl_train["compute_logps_chunk_size"], 2048)
    self.assertEqual(
        rl_train["actor_optimizer_config"]["chain_kwargs"]["max_norm"], 1.0
    )
    self.assertEqual(
        hp.config_mapping("chat_parser_config"),
        {
            "type": "auto",
            "enable_thinking": False,
            "reasoning_effort": None,
        },
    )
    cluster = hp.config_mapping("cluster_config")
    self.assertTrue(
        cluster["artifact_root"].endswith(
            "/artifacts/qwen3p5_0p8b_dist_frozenlake"
        )
    )
    local = cluster["local"]
    self.assertEqual(local["trainer_devices"], "0")
    self.assertEqual(local["rollout_devices"], "1")
    self.assertEqual(local["tpu_chips_per_host_bounds"], "1,1,1")

  def test_trellis(self):
    run, hp = self.assert_launcher(_TRELLIS)
    config = hp.config
    self.assertEqual(config["rl_training_config"]["train_micro_batch_size"], 8)
    self.assertEqual(config["rollout_engine"], "vllm")
    self.assertFalse(config["vllm_config"]["enable_prefix_caching"])
    actor = config["actor_model_config"]
    self.assertEqual(actor["model_source"], "maxtext")
    self.assertEqual(
        actor["model_path"],
        "/app/artifacts/math_gsm8k_dist/checkpoints/qwen3.5-35b-a3b/0/items",
    )
    self.assertEqual(config["rollout_model_config"]["model_source"], "maxtext")
    self.assertEqual(
        config["model_config"]["kwargs"],
        {
            "maxtext_model_name": "qwen3.5-35b-a3b",
            "maxtext_output_dir": "/app/artifacts/math_gsm8k_dist/maxtext",
        },
    )
    weight_sync_cfg = config["weight_sync_config"]
    self.assertIs(weight_sync_cfg["raiden"]["use_ffi"], True)
    self.assertTrue(weight_sync_cfg["prefuse_moe_weights"])
    self.assertTrue(weight_sync_cfg["verify_weights"])
    k8s = config["cluster_config"]["k8s"]
    self.assertEqual(k8s["trainer"]["jobset_yaml"], "jobset.pathways.yaml")
    self.assertEqual(k8s["trainer"]["tpu_slice"], "tpuv5:2x2x2")
    self.assertEqual(k8s["rollout"]["jobset_yaml"], "jobset.tpu.yaml")
    self.assertEqual(k8s["rollout"]["tpu_slice"], "tpuv5:2x2x2")
    self.assertEqual(config["cluster_config"]["rollout_replicas"], 2)
    # Ports come from `examples/rl/math_gsm8k/k8s_launcher.sh`; sequence lengths from
    # `examples/rl/math_gsm8k/gsm8k.yaml`.
    self.assertEqual(
        config["cluster_config"]["roles"]["trainer"]["port"], 20002
    )
    self.assertEqual(config["rollout_config"]["max_prompt_length"], 1024)
    self.assertEqual(config["rollout_config"]["total_generation_steps"], 1024)
    self.assertIn("RAIDEN_USE_FFI=1", run.stdout)
    self.assertIn("RAIDEN_USE_FFI=0", run.stdout)
    self.assertIn("testuser-roll-1", run.stdout)

  def test_v5p_openmath_qwen3_0p6b(self):
    run, hp = self.assert_launcher(_V5P_OPENMATH)
    config = hp.config
    self.assertEqual(config["actor_model_config"]["model_source"], "maxtext")
    self.assertEqual(config["rollout_model_config"]["model_source"], "maxtext")
    self.assertEqual(
        config["actor_model_config"]["model_download_path"],
        "/dev/shm/models/Qwen3-0.6B",
    )
    extra_cfg = config["dist_training_config"]["maxtext_extra_config"]
    self.assertEqual(extra_cfg["steps"], 20)
    self.assertEqual(extra_cfg["learning_rate_schedule_steps"], 20)
    self.assertEqual(extra_cfg["learning_rate_final_fraction"], 0.0)
    k8s = config["cluster_config"]["k8s"]
    self.assertEqual(k8s["service_account"], "xpk-sa")
    self.assertEqual(k8s["priority_class"], "medium")
    self.assertEqual(k8s["cpu_machine"], "n2-standard-64")
    roles = config["cluster_config"]["roles"]
    rollout_env = roles["rollout"]["env"]
    self.assertEqual(roles["orchestrator"]["memory"]["request"], "240G")
    self.assertEqual(roles["trainer"]["memory"]["request"], "120G")
    self.assertEqual(roles["trainer"]["memory"]["limit"], "160G")
    self.assertEqual(k8s["trainer"]["jobset_yaml"], "jobset.pathways.yaml")
    self.assertEqual(k8s["trainer"]["tpu_slice"], "tpuv5:2x2x4")
    self.assertEqual(k8s["rollout"]["jobset_yaml"], "jobset.tpu.yaml")
    self.assertEqual(k8s["rollout"]["tpu_slice"], "tpuv5:2x2x1")
    self.assertEqual(config["cluster_config"]["rollout_replicas"], 12)
    # The Tunix image's embedded sidecars write the trainer's checkpoints.
    self.assertEqual(
        config["cluster_config"]["pathways"]["trainer"]["checkpoint_backend"],
        "colocated_python",
    )
    self.assertIn("/usr/local/bin/pathways-colocated-sidecar", run.stdout)
    self.assertIn("cloud-pathways/server:20261209-jax_0.11.2", run.stdout)
    self.assertEqual(
        roles["trainer"]["env"]["RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"], "0"
    )
    self.assertEqual(rollout_env["RAIDEN_DEVICES_PER_HOST"], "4")
    self.assertEqual(rollout_env["DP_SCHED_ROUTING"], "round_robin")
    self.assertEqual(rollout_env["CONTINUE_DECODE_EOS_CHECK_INTERVAL"], "0")
    self.assertIn("testuser-roll-11", run.stdout)

  def test_v7x_openmath_qwen3_0p6b(self):
    run, hp = self.assert_launcher(_V7X_OPENMATH)
    config = hp.config
    self.assertEqual(config["actor_model_config"]["model_source"], "maxtext")
    self.assertEqual(config["rollout_model_config"]["model_source"], "maxtext")
    rl_train = config["rl_training_config"]
    self.assertEqual(rl_train["train_micro_batch_size"], 16)
    self.assertEqual(rl_train["max_seq_token_per_tpu"], 26624)
    self.assertEqual(rl_train["profiler_options"]["profiler_steps"], 0)
    vllm = config["vllm_config"]
    self.assertFalse(vllm["skip_jax_precompile"])
    self.assertEqual(vllm["max_num_seqs"], 48)
    self.assertEqual(vllm["max_num_batched_tokens"], 8192)
    self.assertEqual(
        vllm["engine_kwargs"]["additional_config"]["max_decode_steps"], 256
    )
    extra_cfg = config["dist_training_config"]["maxtext_extra_config"]
    self.assertTrue(extra_cfg["use_tokamax_splash"])
    self.assertTrue(extra_cfg["sa_qk_diag_skip"])
    self.assertTrue(extra_cfg["sa_sv_diag_skip"])
    self.assertTrue(extra_cfg["sa_use_base2_exp"])
    self.assertEqual(extra_cfg["remat_policy"], "none")
    self.assertEqual(extra_cfg["decoder_layer_input"], "device")
    self.assertEqual(extra_cfg["query_proj"], "device")
    self.assertEqual(extra_cfg["key_proj"], "device")
    self.assertEqual(extra_cfg["value_proj"], "device")
    self.assertEqual(extra_cfg["sa_block_q"], 1024)
    self.assertEqual(extra_cfg["sa_block_kv"], 1024)
    k8s = config["cluster_config"]["k8s"]
    self.assertEqual(k8s["service_account"], "xpk-sa")
    self.assertEqual(k8s["priority_class"], "high")
    self.assertTrue(k8s["use_dynamic_slicing"])
    self.assertEqual(k8s["cpu_machine"], "c3d-standard-60")
    roles = config["cluster_config"]["roles"]
    rollout_env = roles["rollout"]["env"]
    self.assertEqual(roles["orchestrator"]["memory"]["request"], "200G")
    self.assertEqual(k8s["trainer"]["jobset_yaml"], "jobset.pathways.yaml")
    self.assertEqual(k8s["trainer"]["tpu_slice"], "tpu7x:2x2x4")
    self.assertEqual(k8s["rollout"]["jobset_yaml"], "jobset.tpu.yaml")
    self.assertEqual(k8s["rollout"]["tpu_slice"], "tpu7x:2x2x1")
    self.assertEqual(config["cluster_config"]["rollout_replicas"], 12)
    self.assertEqual(
        roles["orchestrator"]["env"]["TPU_RAIDEN_CONTROL_PLANE_BACKEND"], "tcp"
    )
    self.assertEqual(
        roles["trainer"]["env"]["RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"], "0"
    )
    self.assertEqual(rollout_env["RAIDEN_DEVICES_PER_HOST"], "8")
    self.assertEqual(rollout_env["DP_SCHED_ROUTING"], "least_loaded")
    self.assertEqual(rollout_env["NUM_PRECOMPILE_WORKERS"], "4")
    self.assertEqual(rollout_env["ENABLE_TOPK_PREFILTER"], "1")
    self.assertEqual(rollout_env["USE_BATCHED_RPA_KERNEL"], "1")
    self.assertEqual(rollout_env["CONTINUE_DECODE_EOS_CHECK_INTERVAL"], "0")
    self.assertIn("testuser-roll-11", run.stdout)

  def test_user_args_override_recipe_values(self):
    run = self.dry_run(
        "../../recipes/rl/math_gsm8k/trellis_gsm8k_qwen3p5_35b.sh",
        _K8S_IMAGE,
        "rl_training_config.max_steps=7",
        "cluster_config.rollout_replicas=3",
    )
    config = run.resolve().config
    self.assertEqual(config["rl_training_config"]["max_steps"], 7)
    self.assertEqual(config["cluster_config"]["rollout_replicas"], 3)
    self.assertIn("testuser-roll-2", run.stdout)

  def test_eval_deepswe_qwen3p5_397b_v7x_scanned_checkpoint(self):
    run = self.dry_run(
        "../../recipes/rl/deepswe/eval_deepswe_qwen3p5_397b_v7x.sh",
        "start",
        _K8S_IMAGE,
        "eval_config.checkpoint_dir=gs://test-bucket/checkpoints",
        "eval_config.checkpoint_step=10",
    )
    self.assertIn("kubectl delete jobset testuser-train -n default", run.stdout)
    self.assertNotIn("nodes.trainer.main", run.stdout)

    jobset_commands: dict[str, str] = {}
    for section in run.stdout.split("\n---\n")[1:]:
      for doc in yaml.safe_load_all(section):
        if doc and doc["kind"] == "JobSet":
          commands = []
          for job in doc["spec"]["replicatedJobs"]:
            containers = job["template"]["spec"]["template"]["spec"][
                "containers"
            ]
            for container in containers:
              if "command" in container:
                commands.append(" ".join(container["command"]))
          jobset_commands[doc["metadata"]["name"]] = "\n".join(commands)
    expected_jobsets = [
        "testuser-orch",
        *(f"testuser-roll-{i}" for i in range(16)),
    ]
    self.assertCountEqual(jobset_commands, expected_jobsets)
    self.assertIn("nodes.orchestrator.main", jobset_commands["testuser-orch"])
    for index in range(16):
      rollout_cmd = jobset_commands[f"testuser-roll-{index}"]
      self.assertIn("nodes.rollout.main", rollout_cmd)
      self.assertNotIn("ENABLE_PATHWAYS_PERSISTENCE=1", rollout_cmd)
      self.assertNotIn("VLLM_TPU_USING_PATHWAYS=1", rollout_cmd)

    hp = run.resolve()
    config = hp.config
    self.assertEqual(config["run_mode"], "eval")
    self.assertEqual(config["weight_sync_config"]["mode"], "none")
    self.assertFalse(config["weight_sync_config"]["in_flight_weight_updates"])
    self.assertEqual(config["rollout_engine"], "vllm")
    self.assertEqual(config["actor_model_config"]["model_path"], "")
    self.assertEqual(
        resolve_config.eval_checkpoint_path(hp),
        "gs://test-bucket/checkpoints/10",
    )
    self.assertFalse(resolve_config.rollout_init_with_random_weights(hp))
    self.assertEqual(config["eval_config"]["attempts_per_prompt"], 4)
    self.assertEqual(config["eval_config"]["temperature"], 0.1)
    self.assertEqual(config["rollout_config"]["temperature"], 0.1)
    self.assertEqual(config["vllm_config"]["hbm_utilization"], 0.9)
    engine_kwargs = config["vllm_config"]["engine_kwargs"]
    self.assertIs(engine_kwargs["language_model_only"], True)
    strategy = engine_kwargs["additional_config"]["sharding"][
        "sharding_strategy"
    ]
    self.assertEqual(strategy["expert_parallelism"], 8)
    self.assertIs(strategy["enable_dp_attention"], False)
    maxtext_cfg = engine_kwargs["additional_config"]["maxtext_config"]
    self.assertIs(maxtext_cfg["fp8_moe"], True)
    self.assertIs(maxtext_cfg["use_multimodal"], False)
    self.assertTrue(config["env_kwargs"]["use_agent_sandbox"])
    self.assertEqual(config["cluster_config"]["rollout_replicas"], 16)
    self.assertFalse(
        config["cluster_config"]["pathways"]["rollout"]["persistence"]
    )
    self.assertEqual(
        config["cluster_config"]["k8s"]["rollout"]["jobset_yaml"],
        "jobset.tpu.yaml",
    )
    self.assertEqual(
        config["cluster_config"]["k8s"]["rollout"]["tpu_slice"],
        "tpu7x:2x2x1",
    )
    self.assertEqual(
        hp.mesh_axes("rollout_model_config"),
        {"fsdp": 1, "tp": 1, "expert": 8, "dp": 1},
    )

  def test_eval_deepswe_qwen3p5_397b_v7x_unscanned_checkpoint(self):
    ckpt_path = "gs://test-bucket/unscanned/0/items"
    run = self.dry_run(
        "../../recipes/rl/deepswe/eval_deepswe_qwen3p5_397b_v7x.sh",
        "start",
        _K8S_IMAGE,
        "vllm_config.engine_kwargs.additional_config.maxtext_config."
        f"load_parameters_path={ckpt_path}",
    )
    hp = run.resolve()
    config = hp.config
    self.assertIsNone(resolve_config.eval_checkpoint_path(hp))
    self.assertFalse(resolve_config.rollout_init_with_random_weights(hp))
    self.assertEqual(config["weight_sync_config"]["mode"], "none")
    engine_kwargs = config["vllm_config"]["engine_kwargs"]
    self.assertEqual(engine_kwargs["mamba_cache_mode"], "align")
    self.assertEqual(engine_kwargs["block_size"], 256)
    additional = engine_kwargs["additional_config"]
    self.assertEqual(additional["custom_mamba_cache_multiplier"], 16)
    self.assertEqual(
        additional["sharding"]["sharding_strategy"]["expert_parallelism"], 8
    )
    maxtext_cfg = additional["maxtext_config"]
    self.assertEqual(maxtext_cfg["checkpoint_storage_concurrent_gb"], 64)
    self.assertEqual(maxtext_cfg["load_parameters_path"], ckpt_path)

  def test_eval_deepswe_qwen3p5_397b_v7x_stop(self):
    run = self.dry_run(
        "../../recipes/rl/deepswe/eval_deepswe_qwen3p5_397b_v7x.sh",
        "stop",
        _K8S_IMAGE,
        "eval_config.checkpoint_dir=gs://test-bucket/checkpoints",
        "eval_config.checkpoint_step=10",
    )
    self.assertIn("kubectl delete jobset testuser-orch -n default", run.stdout)
    self.assertIn("kubectl delete jobset testuser-train -n default", run.stdout)
    expected_rollouts = " ".join(f"testuser-roll-{i}" for i in range(16))
    self.assertIn(
        f"kubectl delete jobset {expected_rollouts} -n default", run.stdout
    )
    self.assertNotIn("apiVersion:", run.stdout)

  def test_eval_deepswe_qwen3p5_397b_v7x_rejects_trainer(self):
    run = self.run_launcher(
        "../../recipes/rl/deepswe/eval_deepswe_qwen3p5_397b_v7x.sh",
        "trainer",
        _K8S_IMAGE,
        "eval_config.checkpoint_dir=gs://test-bucket/checkpoints",
        "eval_config.checkpoint_step=10",
    )
    self.assertNotEqual(run.returncode, 0)
    self.assertIn("run_mode=eval starts no trainer", run.stderr)
    self.assertNotIn("apiVersion:", run.stdout)


if __name__ == "__main__":
  absltest.main()
