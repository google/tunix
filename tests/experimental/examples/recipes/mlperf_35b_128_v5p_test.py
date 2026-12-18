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

"""Dry-run tests for `experimental/examples/recipes/mlperf_35b_128_v5p.sh`."""

from __future__ import annotations

import pathlib

from absl.testing import absltest
from tunix.deployment.launch import launcher_testing
from tunix.deployment.launch import resolve_config
import yaml

_RECIPE = (
    pathlib.Path(resolve_config.__file__).parents[2]
    / "experimental/examples/recipes/mlperf_35b_128_v5p.sh"
)
_ADAPTIVE_RECIPE = _RECIPE.parent / "mlperf_35b_128_v5p_adaptive_sampling.sh"


class Mlperf35bRecipeTest(launcher_testing.LauncherTestCase):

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
    self.assertEqual(
        cfg["actor_model_config"]["model_path"], "gs://test-bucket/ckpt"
    )
    self.assertEqual(
        cfg["data_config"]["dataset_path"], "gs://test-bucket/data"
    )
    self.assertEqual(
        cfg["data_module"], "tunix.experimental.examples.deepswe_dist.prewarm"
    )
    self.assertIn(
        "--xla_tpu_scoped_vmem_limit_kib=65536",
        cfg["cluster_config"]["roles"]["trainer"]["env"]["LIBTPU_INIT_ARGS"],
    )
    self.assertEqual(
        cfg["rl_training_config"]["max_seq_tokens_per_device"], 65536
    )
    self.assertEqual(cfg["dist_training_config"]["pack_pad_position"], "start")
    mt_extra = cfg["dist_training_config"]["maxtext_extra_config"]
    self.assertNotIn("use_gdn_kernel", mt_extra)
    self.assertNotIn("gdn_conv", mt_extra)
    self.assertNotIn("use_tokamax_gdn", mt_extra)
    self.assertNotIn("gdn_out_proj_token_minor", mt_extra)
    self.assertNotIn("gdn_gated_norm_layout", mt_extra)
    self.assertEqual(mt_extra["decoder_layer_input"], "device")
    self.assertTrue(mt_extra["moe_exclude_padding_from_routing"])
    self.assertEqual(mt_extra["moe_fallback_topk_capacity"], 128)
    self.assertTrue(mt_extra["moe_unsliced_prefused_wi"])
    self.assertTrue(
        mt_extra["context_parallel_attention_load_balance_hoist_ids"]
    )
    self.assertEqual(
        mt_extra["context_parallel_attention_load_balance_order"],
        "dual_chunk_swap_local_self",
    )
    self.assertTrue(mt_extra["query_proj_kernel_gather_once"])
    self.assertIn("ORCHESTRATOR_ID=testuser-orch", run.stdout)

    jobsets = {}
    for section in run.stdout.split("\n---\n")[1:]:
      for doc in yaml.safe_load_all(section):
        if doc and doc.get("kind") == "JobSet":
          jobsets[doc["metadata"]["name"]] = doc
    self.assertLen(jobsets, 18)
    self.assertContainsSubset(
        {"testuser-orch", "testuser-train", "testuser-roll-15"}, jobsets
    )

    # The Pathways settings of the trainer: the libtpu flags from the script,
    # the rest from the YAML.
    trainer = {
        job["name"]: job["template"]["spec"]["template"]["spec"]
        for job in jobsets["testuser-train"]["spec"]["replicatedJobs"]
    }
    (worker,) = [
        c for c in trainer["pw-node"]["containers"]
        if c["name"] == "pathways-worker"
    ]
    worker_env = {e["name"]: e["value"] for e in worker["env"] if "value" in e}
    self.assertIn(
        "--xla_tpu_scoped_vmem_limit_kib=65536", worker_env["LIBTPU_INIT_ARGS"]
    )
    self.assertEndsWith(
        worker_env["LIBTPU_INIT_ARGS"],
        " --megascale_port=-1 --xprof_compress_jftrace=true",
    )
    self.assertEqual(worker_env["SKIP_MEGASCALE_PJRT_CLIENT"], "true")
    self.assertEqual(worker_env["RAIDEN_BROADCAST_HOST_RATIO"], "1.0")
    self.assertEqual(worker_env["RAIDEN_BROADCAST_PIPELINE_STAGES"], "4")
    self.assertEqual(worker_env["ENABLE_MULTI_NUMA"], "0")
    self.assertEqual(worker_env["TPU_RAIDEN_DATA_NICS"], "eth0")
    (proxy,) = [
        c for c in trainer["proc"]["initContainers"]
        if c["name"] == "pathways-proxy"
    ]
    self.assertIn("--xla_tpu_scoped_vmem_limit_kib=65536", proxy["args"])
    # Only the `--xla_*` flags go to the proxy.
    self.assertNotIn(
        "--DANGEROUS_tpu_runtime_abi_verification_disabled=true", proxy["args"]
    )
    (main,) = [c for c in trainer["proc"]["containers"] if c["name"] == "main"]
    threshold = "IFRT_PROXY_GRPC_LARGE_TRANSFER_OPTIMIZATION_THRESHOLD_BYTES"
    self.assertIn(
        {"name": threshold, "value": "16777216"},
        main["env"],
    )

  def test_overrides_max_seq_tokens_per_device(self):
    run = self.dry_run(
        str(_RECIPE),
        "cluster_config.k8s.tunix_image=test-image",
        "actor_model_config.model_path=gs://test-bucket/ckpt",
        "data_config.dataset_path=gs://test-bucket/data",
        "rl_training_config.max_seq_tokens_per_device=32768",
    )
    cfg = run.resolve().config
    self.assertEqual(
        cfg["rl_training_config"]["max_seq_tokens_per_device"], 32768
    )

  def test_stop(self):
    run = self.dry_run(
        str(_RECIPE),
        "stop",
        "actor_model_config.model_path=gs://test-bucket/ckpt",
    )
    self.assertIn("kubectl delete jobset testuser-orch", run.stdout)

  def test_adaptive_sampling_recipe_defaults_and_overrides(self):
    run = self.dry_run(
        str(_ADAPTIVE_RECIPE),
        "cluster_config.k8s.tunix_image=test-image",
        "actor_model_config.model_path=gs://test-bucket/ckpt",
        "data_config.dataset_path=gs://test-bucket/data",
    )
    grpo = run.resolve().config["agentic_grpo_config"]
    self.assertTrue(grpo["drop_zero_variance_groups"])
    self.assertEqual(grpo["num_generations"], 16)
    self.assertEqual(grpo["adaptive_sampling_round_sizes"], [8, 8, 16])
    self.assertEqual(grpo["adaptive_sampling_min_per_class"], 1)

    jobset_count = 0
    for section in run.stdout.split("\n---\n")[1:]:
      for doc in yaml.safe_load_all(section):
        if doc and doc.get("kind") == "JobSet":
          jobset_count += 1
    self.assertEqual(jobset_count, 18)

    override_run = self.dry_run(
        str(_ADAPTIVE_RECIPE),
        "cluster_config.k8s.tunix_image=test-image",
        "actor_model_config.model_path=gs://test-bucket/ckpt",
        "data_config.dataset_path=gs://test-bucket/data",
        "agentic_grpo_config.adaptive_sampling_round_sizes=[16,16]",
        "agentic_grpo_config.adaptive_sampling_min_per_class=8",
    )
    override_grpo = override_run.resolve().config["agentic_grpo_config"]
    self.assertEqual(override_grpo["adaptive_sampling_round_sizes"], [16, 16])
    self.assertEqual(override_grpo["adaptive_sampling_min_per_class"], 8)

    stop_run = self.dry_run(
        str(_ADAPTIVE_RECIPE),
        "stop",
        "actor_model_config.model_path=gs://test-bucket/ckpt",
    )
    self.assertIn("kubectl delete jobset testuser-orch", stop_run.stdout)


if __name__ == "__main__":
  absltest.main()
