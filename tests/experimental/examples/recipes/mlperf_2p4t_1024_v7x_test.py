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

"""Dry-run tests for `experimental/examples/recipes/mlperf_2p4t_1024_v7x.sh`."""

from __future__ import annotations

import pathlib
from typing import Any

from absl.testing import absltest
from tunix.deployment.launch import launcher_testing
from tunix.deployment.launch import resolve_config
import yaml

_RECIPE = (
    pathlib.Path(resolve_config.__file__).parents[2]
    / "experimental/examples/recipes/mlperf_2p4t_1024_v7x.sh"
)


def _parse_jobsets(stdout: str) -> dict[str, dict[str, Any]]:
  jobsets: dict[str, dict[str, Any]] = {}
  for section in stdout.split("\n---\n")[1:]:
    for doc in yaml.safe_load_all(section):
      if isinstance(doc, dict) and doc["kind"] == "JobSet":
        jobsets[doc["metadata"]["name"]] = doc
  return jobsets


class Mlperf2p4tRecipeTest(launcher_testing.LauncherTestCase):

  def test_resolves_and_renders_18_jobsets(self):
    run = self.dry_run(
        str(_RECIPE),
        "cluster_config.k8s.tunix_image=test-image",
        "actor_model_config.model_path=gs://test-bucket/ckpt-2p4t",
        "data_config.dataset_path=gs://test-bucket/data",
    )
    hp = run.resolve()
    cfg = hp.config

    self.assertEqual(cfg["execution_targets"]["trainer"], "jax:tpu")
    self.assertEqual(cfg["execution_targets"]["rollout"], "torch:tpu")
    self.assertEqual(cfg["execution_targets"]["placement"], "disaggregated")
    self.assertEqual(cfg["model_config"]["model_name"], "Qwen3.8-2.4T-A95B")
    self.assertEqual(
        cfg["model_config"]["model_id"], "Qwen/Qwen3.8-2.4T-A95B-FP8"
    )
    self.assertEqual(
        cfg["tokenizer_config"]["tokenizer_path"],
        "Qwen/Qwen3.8-2.4T-A95B-FP8",
    )
    self.assertEqual(
        cfg["model_config"]["model_download_path"],
        "/dev/shm/models/Qwen3.8-2.4T-A95B-FP8",
    )
    self.assertEqual(cfg["model_config"]["model_source"], "huggingface")
    self.assertEqual(cfg["actor_model_config"]["model_source"], "maxtext")
    self.assertEqual(cfg["rollout_model_config"]["model_source"], "huggingface")
    self.assertEqual(
        cfg["actor_model_config"]["kwargs"]["maxtext_model_name"],
        "qwen3.8-2.4t-a95b",
    )
    self.assertEqual(cfg["actor_model_config"]["kwargs"]["mesh_context"], 16)
    self.assertEqual(
        cfg["actor_model_config"]["kwargs"]["base_num_kv_heads"], 4
    )
    self.assertEqual(hp.parse_mesh_config("actor_model_config")[0], (32, 1, 2))
    self.assertEqual(hp.parse_mesh_config("rollout_model_config")[0], (8, 8))
    self.assertTrue(cfg["chat_parser_config"]["enable_thinking"])
    self.assertEqual(cfg["chat_parser_config"]["reasoning_effort"], "low")
    self.assertEqual(cfg["rollout_config"]["eos_tokens"], "248046,248044")
    self.assertEqual(cfg["weight_sync_config"]["mode"], "raiden")
    self.assertTrue(cfg["weight_sync_config"]["use_weight_converter"])
    self.assertFalse(cfg["weight_sync_config"]["raiden"]["auto_h2d"])

    vllm_cfg = cfg["vllm_config"]
    self.assertEqual(vllm_cfg["routed_experts_num_experts"], 512)
    self.assertTrue(vllm_cfg["return_routed_experts"])
    self.assertEqual(vllm_cfg["max_num_seqs"], 64)
    self.assertEqual(vllm_cfg["max_num_batched_tokens"], 4096)
    engine_kwargs = vllm_cfg["engine_kwargs"]
    self.assertTrue(engine_kwargs["enable_expert_parallel"])
    self.assertEqual(engine_kwargs["data_parallel_backend"], "ray")
    self.assertEqual(engine_kwargs["data_parallel_size_local"], 1)
    self.assertIn("prefix_cache_retention_interval", engine_kwargs)
    self.assertIsNone(engine_kwargs["prefix_cache_retention_interval"])
    self.assertEqual(engine_kwargs["quantization"], "fp8")
    self.assertEqual(engine_kwargs["load_format"], "dummy")
    self.assertEqual(engine_kwargs["attention_backend"], "CUSTOM")
    self.assertNotIn("mamba_cache_mode", engine_kwargs)
    self.assertTrue(
        engine_kwargs["additional_config"]["tpu_moe_topk_weights_float32"]
    )
    self.assertNotIn("enable_dp_attention", engine_kwargs)
    self.assertNotIn("attn_dp_size", engine_kwargs)
    self.assertNotIn("language_model_only", engine_kwargs)
    self.assertNotIn("sharding", engine_kwargs["additional_config"])
    self.assertNotIn("maxtext_config", engine_kwargs["additional_config"])

    self.assertEqual(cfg["dist_training_config"]["pack_pad_position"], "start")
    mt_extra = cfg["dist_training_config"]["maxtext_extra_config"]
    self.assertNotIn("cast_grads_after_all_reduce", mt_extra)
    self.assertEqual(mt_extra["custom_mesh_and_rule"], "cp-as-ep-dense-no-cp")
    self.assertEqual(mt_extra["decoder_layer_input"], "device")
    self.assertTrue(mt_extra["use_tokamax_gdn"])
    self.assertTrue(mt_extra["gdn_out_proj_token_minor"])
    self.assertEqual(mt_extra["gdn_gated_norm_layout"], "token_minor")
    self.assertTrue(mt_extra["gdn_in_proj_kernel_order"])
    self.assertTrue(mt_extra["moe_transpose_wo_drhs"])
    self.assertTrue(mt_extra["moe_exclude_padding_from_routing"])
    self.assertEqual(mt_extra["moe_fallback_topk_capacity"], 128)
    self.assertTrue(mt_extra["moe_topk_before_ep_all_gather"])
    self.assertTrue(mt_extra["moe_roe_packed_routing_gather"])
    self.assertTrue(mt_extra["moe_unsliced_prefused_wi"])
    self.assertTrue(mt_extra["ring_of_experts_row_major_reduce_scatter"])
    self.assertEqual(mt_extra["moe_routing_index_math"], "count")
    self.assertEqual(mt_extra["moe_ring_pipeline_mode"], "software_pipeline")
    self.assertEqual(
        mt_extra["moe_quantize_combine_bwd_method"], "rowwise@e4m3"
    )
    self.assertTrue(mt_extra["context_parallel_attention_load_balance"])
    self.assertTrue(
        mt_extra["context_parallel_attention_load_balance_hoist_ids"]
    )
    self.assertEqual(
        mt_extra["context_parallel_attention_load_balance_order"],
        "dual_chunk_swap_local_self",
    )
    self.assertTrue(mt_extra["query_proj_kernel_gather_once"])
    self.assertIn(
        "--xla_tpu_aggressive_opt_barrier_removal=false",
        cfg["cluster_config"]["roles"]["trainer"]["env"]["LIBTPU_INIT_ARGS"],
    )
    self.assertNotIn(
        "--xla_tpu_aggressive_opt_barrier_removal=true",
        cfg["cluster_config"]["roles"]["trainer"]["env"]["LIBTPU_INIT_ARGS"],
    )
    self.assertTrue(mt_extra["fp8_moe_fake_quant"])
    self.assertTrue(mt_extra["rollout_fp8_moe"])
    self.assertEqual(mt_extra["rollout_backend"], "vllm_torch")
    self.assertEqual(mt_extra["kv_tp_size"], 1)
    # The Tunix image's embedded sidecars write the trainer's checkpoints.
    self.assertNotIn("checkpoint_storage_use_ocdbt", mt_extra)
    self.assertEqual(
        resolve_config.effective_trainer_checkpoint_backend(hp),
        "colocated_python",
    )
    self.assertNotIn("ENABLE_PATHWAYS_PERSISTENCE=1", run.stdout)
    self.assertIn("/usr/local/bin/pathways-colocated-sidecar", run.stdout)
    self.assertIn("cloud-pathways/server:20261209-jax_0.11.2", run.stdout)

    self.assertEqual(cfg["batch_size"], 8)
    self.assertEqual(cfg["rl_training_config"]["max_steps"], 30)
    self.assertEqual(cfg["cluster_config"]["rollout_replicas"], 16)
    self.assertNotIn(
        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
        cfg["cluster_config"]["roles"]["rollout"]["env"],
    )
    grpo = cfg["agentic_grpo_config"]
    self.assertEqual(grpo["max_concurrency"], 256)
    self.assertEqual(grpo["episode_timeout"], 3600)
    self.assertEqual(grpo["sampler_is"], "token")
    self.assertAlmostEqual(grpo["sampler_is_threshold"], 2.0)
    self.assertEqual(grpo["sampler_rs"], "geometric")
    self.assertAlmostEqual(grpo["sampler_rs_min"], 0.97)
    self.assertAlmostEqual(grpo["sampler_rs_max"], 1.03)

    # 1 orchestrator + 1 trainer + 16 rollout replicas = 18 JobSets.
    jobsets = _parse_jobsets(run.stdout)
    self.assertLen(jobsets, 18)
    self.assertContainsSubset(
        {
            "testuser-orch",
            "testuser-train",
            "testuser-roll-0",
            "testuser-roll-15",
        },
        jobsets,
    )

    # Orchestrator: 1-host tpu7x:2x2x1 CPU-only + gang teardown on exit.
    orch = jobsets["testuser-orch"]
    self.assertEqual(orch["spec"]["failurePolicy"]["maxRestarts"], 0)
    orch_pod_template = orch["spec"]["replicatedJobs"][0]["template"]["spec"][
        "template"
    ]
    orch_pod = orch_pod_template["spec"]
    orch_ann = orch_pod_template["metadata"]["annotations"]
    self.assertEqual(orch_pod["restartPolicy"], "Never")
    self.assertEqual(
        orch_pod["nodeSelector"]["cloud.google.com/gke-tpu-accelerator"],
        "tpu7x",
    )
    self.assertNotIn(
        "cloud.google.com/gke-tpu-topology", orch_pod["nodeSelector"]
    )
    self.assertEqual(
        orch_ann["cloud.google.com/gke-tpu-slice-topology"], "2x2x1"
    )
    orch_container = orch_pod["containers"][0]
    self.assertEqual(
        orch_container["resources"]["limits"]["google.com/tpu"], "4"
    )
    self.assertIn(
        {"name": "JAX_PLATFORMS", "value": "cpu"}, orch_container["env"]
    )
    self.assertIn(
        "kubectl delete jobsets.jobset.x-k8s.io", orch_container["command"][-1]
    )

    # Trainer: 512c (tpu7x:4x8x16 = 128 hosts) Pathways with 320G worker / 256G
    # proxy limit on `cpu-highmem-np` and v7x scoped VMEM cap (65472 KiB).
    trainer_jobs = {
        job["name"]: job["template"]["spec"]
        for job in jobsets["testuser-train"]["spec"]["replicatedJobs"]
    }
    self.assertEqual(trainer_jobs["pw-node"]["completions"], 128)
    self.assertEqual(trainer_jobs["pw-node"]["parallelism"], 128)
    pw_pod = trainer_jobs["pw-node"]["template"]["spec"]
    (worker,) = [
        c for c in pw_pod["containers"] if c["name"] == "pathways-worker"
    ]
    self.assertEqual(worker["resources"]["requests"]["memory"], "320G")
    self.assertIn(
        "--temporary_flags_for_debugging="
        "temporary_flag_for_debugging_pipe_unreachable_timeout=60s",
        worker["args"],
    )
    worker_env = {e["name"]: e["value"] for e in worker["env"] if "value" in e}
    self.assertIn(
        "--xla_tpu_scoped_vmem_limit_kib=65472", worker_env["LIBTPU_INIT_ARGS"]
    )
    self.assertIn(
        "--xla_tpu_max_hbm_size_mib=84992", worker_env["LIBTPU_INIT_ARGS"]
    )
    self.assertIn(
        "--xla_tpu_aggressive_opt_barrier_removal=false",
        worker_env["LIBTPU_INIT_ARGS"],
    )
    self.assertEqual(worker_env["TPU_RAIDEN_CONTROL_PLANE_BACKEND"], "tcp")

    proc_pod = trainer_jobs["proc"]["template"]["spec"]
    self.assertEqual(
        proc_pod["nodeSelector"]["cloud.google.com/gke-nodepool"],
        "cpu-highmem-np",
    )
    (rm,) = [
        c for c in proc_pod["initContainers"] if c["name"] == "pathways-rm"
    ]
    self.assertIn(
        "--temporary_flags_for_debugging="
        "temporary_flag_for_debugging_pipe_unreachable_timeout=60s",
        rm["args"],
    )
    (proxy,) = [
        c for c in proc_pod["initContainers"] if c["name"] == "pathways-proxy"
    ]
    self.assertEqual(proxy["resources"]["limits"]["memory"], "256G")
    self.assertIn(
        "--temporary_flags_for_debugging="
        "temporary_flag_for_debugging_test_only_hold_death_ref=false;;;"
        "temporary_flag_for_debugging_pipe_unreachable_timeout=60s",
        proxy["args"],
    )
    self.assertIn("--xla_tpu_scoped_vmem_limit_kib=65472", proxy["args"])
    self.assertIn(
        "--xla_tpu_aggressive_opt_barrier_removal=false", proxy["args"]
    )
    self.assertEqual(
        [a for a in proxy["args"] if "temporary_flags_for_debugging" in a][-1],
        "--temporary_flags_for_debugging="
        "temporary_flag_for_debugging_test_only_hold_death_ref=false;;;"
        "temporary_flag_for_debugging_pipe_unreachable_timeout=60s;;;"
        "temporary_flag_for_debugging_executable_verify_input_devices=false",
    )
    self.assertNotIn(
        "--DANGEROUS_tpu_runtime_abi_verification_disabled=true", proxy["args"]
    )
    (main_c,) = [c for c in proc_pod["containers"] if c["name"] == "main"]
    self.assertEqual(main_c["resources"]["limits"]["memory"], "128G")

    # Rollout: 32c (tpu7x:2x4x4 = 8 hosts) TorchTPU Ray with 8 TPU/host (64
    # total), `ray.io/tpu-worker-id`, and required env propagation.
    roll0_job = jobsets["testuser-roll-0"]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]
    self.assertEqual(roll0_job["completions"], 8)
    self.assertEqual(roll0_job["parallelism"], 8)
    self.assertNotIn("backoffLimit", roll0_job)
    self.assertEqual(roll0_job["backoffLimitPerIndex"], 3)
    self.assertEqual(roll0_job["maxFailedIndexes"], 0)
    self.assertEqual(
        roll0_job["podFailurePolicy"],
        {
            "rules": [{
                "action": "FailJob",
                "onExitCodes": {
                    "containerName": "main",
                    "operator": "NotIn",
                    "values": [0],
                },
            }]
        },
    )
    roll0_ann = roll0_job["template"]["metadata"]["annotations"]
    self.assertEqual(
        roll0_ann["cloud.google.com/gke-tpu-slice-topology"], "2x4x4"
    )
    self.assertEqual(
        roll0_ann["kueue.x-k8s.io/podset-slice-required-topology"],
        "cloud.google.com/gke-tpu-partition-2x4x4-id",
    )
    roll0_cmd = roll0_job["template"]["spec"]["containers"][0]["command"][-1]
    self.assertIn("unset TPU_VISIBLE_CHIPS", roll0_cmd)
    self.assertIn("--resources='{\"TPU\": 8}'", roll0_cmd)
    self.assertIn('--labels="ray.io/tpu-worker-id=${POD_INDEX}"', roll0_cmd)
    self.assertIn("/64(\\.0)? TPU", roll0_cmd)
    self.assertIn("TPU_DP_VOCAB_PARALLEL=1", roll0_cmd)
    self.assertIn("TPU_PARALLEL_PRECOMPILE=1", roll0_cmd)
    self.assertIn(
        "export RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS="
        '"${RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS:-1}"',
        roll0_cmd,
    )
    self.assertIn("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY=", roll0_cmd)
    ray_copy = cfg["cluster_config"]["roles"]["rollout"]["env"][
        "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"
    ].split(",")
    self.assertIn("TPU_PARALLEL_PRECOMPILE", ray_copy)
    self.assertIn("VLLM_CACHE_ROOT", ray_copy)
    self.assertNotIn("prefix_cache_retention_interval=None", run.stdout)
    # Rollout mounts uncapped memory-backed `/dev/shm` (~480 GiB on 960 GiB
    # `tpu7x-standard-4t`, exceeding the >= 128 GiB Stage 1B requirement).
    roll0_spec = roll0_job["template"]["spec"]
    (dshm_vol,) = [v for v in roll0_spec["volumes"] if v["name"] == "dshm"]
    self.assertEqual(dshm_vol["emptyDir"], {"medium": "Memory"})
    (dshm_mnt,) = [
        m
        for m in roll0_spec["containers"][0]["volumeMounts"]
        if m["name"] == "dshm"
    ]
    self.assertEqual(dshm_mnt["mountPath"], "/dev/shm")

  def test_scaling_and_reservation_overrides(self):
    run = self.dry_run(
        str(_RECIPE),
        "cluster_config.k8s.tunix_image=test-image",
        "actor_model_config.model_path=gs://test-bucket/ckpt-2p4t",
        "data_config.dataset_path=gs://test-bucket/data",
        "cluster_config.k8s.namespace=priority-dev",
        "cluster_config.k8s.kueue_queue_name=multislice-queue",
        "cluster_config.k8s.tpu_reservation=my-tpu7x-res",
        "cluster_config.rollout_replicas=24",
        "batch_size=32",
        "weight_sync_config.raiden.data_nics=eth0,eth1",
    )
    cfg = run.resolve().config
    self.assertEqual(cfg["batch_size"], 32)
    self.assertEqual(cfg["rl_training_config"]["mini_batch_size"], 32)
    self.assertEqual(cfg["cluster_config"]["rollout_replicas"], 24)
    self.assertEqual(
        cfg["weight_sync_config"]["raiden"]["data_nics"], "eth0,eth1"
    )

    jobsets = _parse_jobsets(run.stdout)
    self.assertLen(jobsets, 26)
    self.assertIn("testuser-roll-23", jobsets)
    for name in ("testuser-orch", "testuser-train", "testuser-roll-0"):
      self.assertEqual(jobsets[name]["metadata"]["namespace"], "priority-dev")
      self.assertEqual(
          jobsets[name]["metadata"]["labels"]["kueue.x-k8s.io/queue-name"],
          "multislice-queue",
      )
    orch_sel = jobsets["testuser-orch"]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]["template"]["spec"]["nodeSelector"]
    self.assertEqual(
        orch_sel["cloud.google.com/reservation-name"], "my-tpu7x-res"
    )

  def test_stop(self):
    run = self.dry_run(
        str(_RECIPE),
        "stop",
        "actor_model_config.model_path=gs://test-bucket/ckpt-2p4t",
    )
    self.assertIn("kubectl delete jobset testuser-orch", run.stdout)
    self.assertIn("kubectl delete jobset testuser-train", run.stdout)
    self.assertIn("testuser-roll-15", run.stdout)


if __name__ == "__main__":
  absltest.main()
