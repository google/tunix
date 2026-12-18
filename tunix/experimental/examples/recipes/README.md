# MLPerf 35B DeepSWE Recipe

`mlperf_35b_128_v5p.sh` runs the MLPerf DeepSWE recipe (Qwen3.5-35B-A3B MoE,
OpenHands CodeAct agent, 128 TPU v5p chips) on GKE through the shared launcher
(`tunix/deployment/`). `mlperf_35b_128_v5p.yaml` holds the recipe; the
script adds the libtpu flags of the trainer, the Pathways workers and the
Pathways proxy, and passes its arguments to `launch.sh`. Pass the per-run
settings as `section.key=value` arguments:

```bash
B=gs://<bucket>
bash tunix/experimental/examples/recipes/mlperf_35b_128_v5p.sh start \
  cluster_config.k8s.tunix_image=<IMAGE> \
  actor_model_config.model_path=<MaxText checkpoint gs:// path> \
  data_config.dataset_path=<dataset gs:// path> \
  rl_training_config.metrics_logging_options.run_name="${USER}-mlperf-35b" \
  rl_training_config.metrics_logging_options.log_dir="${B}/logs/${USER}" \
  rl_training_config.checkpoint_root_directory="${B}/checkpoints/${USER}" \
  actor_model_config.kwargs.maxtext_output_dir="${B}/maxtext/${USER}" \
  trajectory_store_config.enable=true trajectory_store_config.backend=file \
  trajectory_store_config.dir="${B}/trajectories/${USER}/store" \
  cluster_config.pathways.gcs_scratch_location="${B}/pathways-staging/${USER}" \
  cluster_config.k8s.jax_cache.rollout_gcs_dir="${B}/jax_cache/v5p/qwen3.5-35b-a3b/rollout_2x2x1_ep4_tp1_8fb2c88823" \
  cluster_config.k8s.jax_cache.save=true
```

The JobSets are named `${USER}-orch`, `${USER}-train`, and `${USER}-roll-*`;
set `cluster_config.k8s.{orchestrator,trainer,rollout}_id` to run several
experiments at once. Pass `--dry-run` to print the resolved config and JobSets
without deploying, and `stop` with the same arguments to tear the run down.

### Adaptive Sampling (Reinforce-Ada)

To enable multi-round Reinforce-Ada adaptive sampling on top of the 35B recipe,
use the `mlperf_35b_128_v5p_adaptive_sampling.sh` wrapper with the same per-run
arguments (or pass the three overrides directly to `mlperf_35b_128_v5p.sh`):

```bash
bash tunix/experimental/examples/recipes/mlperf_35b_128_v5p_adaptive_sampling.sh start \
  cluster_config.k8s.tunix_image=<IMAGE> \
  actor_model_config.model_path=<MaxText checkpoint gs:// path> \
  data_config.dataset_path=<dataset gs:// path> \
  ...
```

The wrapper defaults to `agentic_grpo_config.drop_zero_variance_groups=true`,
`agentic_grpo_config.adaptive_sampling_round_sizes=[8,8,16]` (probing with 8
rollouts, dropping all-positive prompts early, and expanding hard prompts up to
32 before balanced-downsampling back to trained `num_generations=16`), and
`agentic_grpo_config.adaptive_sampling_min_per_class=1` (Reinforce-Ada-pos).
Trailing arguments override these defaults:

- Early in training when most tied drops are all-negative, pass
  `agentic_grpo_config.adaptive_sampling_round_sizes="[16,16]"` to skip the
  round-0-to-1 barrier on prompts that already mix within 16 rollouts while
  still giving all-negative prompts a second round of 16.
- For Reinforce-Ada-balance, pass
  `agentic_grpo_config.adaptive_sampling_min_per_class=8` (`num_generations / 2`).
- Use `agentic_grpo_config.adaptive_sampling_reward_threshold` and
  `agentic_grpo_config.adaptive_sampling_seed` to customize the positive-reward
  cutoff and downsampling RNG seed.

## MLPerf 397B DeepSWE Recipe

`mlperf_397b_256_v7x.sh` runs the MLPerf 397B DeepSWE recipe
(Qwen3.5-397B-A17B MoE, 512 routed experts, OpenHands CodeAct agent, 256 TPU
v7x chips: 128-chip Pathways trainer + 32 single-host FP8 MoE `tpu7x:2x2x1`
rollout workers) on GKE through `tunix/deployment/`:

```bash
B=gs://<bucket>
bash tunix/experimental/examples/recipes/mlperf_397b_256_v7x.sh start \
  cluster_config.k8s.tunix_image=<IMAGE> \
  cluster_config.k8s.tpu_reservation=<reservation-name> \
  actor_model_config.model_path=<MaxText checkpoint gs:// path> \
  data_config.dataset_path=<dataset gs:// path> \
  rl_training_config.metrics_logging_options.run_name="${USER}-mlperf-397b" \
  rl_training_config.metrics_logging_options.log_dir="${B}/logs/${USER}" \
  rl_training_config.checkpoint_root_directory="${B}/checkpoints/${USER}" \
  actor_model_config.kwargs.maxtext_output_dir="${B}/maxtext/${USER}" \
  trajectory_store_config.enable=true trajectory_store_config.backend=file \
  trajectory_store_config.dir="${B}/trajectories/${USER}/store" \
  cluster_config.pathways.gcs_scratch_location="${B}/pathways-staging/${USER}" \
  cluster_config.k8s.jax_cache.rollout_gcs_dir="${B}/jax_cache/v7x/qwen3.5-397b-a17b/rollout_2x2x1_ep8_fp8" \
  cluster_config.k8s.jax_cache.save=true
```

To scale rollout throughput to 512 rollout chips (`128` single-host replicas,
`GBS=512` or `GBS=1024`), pass `cluster_config.rollout_replicas=128`,
`batch_size=32` (or `64`), scaled `learning_rate` / `max_norm`,
`agentic_grpo_config.max_concurrency=2048` (or `4096`), and
`cluster_config.roles.trainer.memory.request=96G` (or `160G`).

## MLPerf 2.4T DeepSWE Recipe (TPU v7x)

`mlperf_2p4t_1024_v7x.sh` runs the MLPerf DeepSWE recipe for
**Qwen3.8-2.4T-A95B MoE** (92 layers, 512 experts, top-10, pure text) across
**1,024 compute TPU v7x chips** (512c trainer + 16 × 32c rollout) plus a **4c
CPU-only orchestrator** (**1,028 physical chips total**):

- **Orchestrator (4c, `tpu7x:2x2x1`)**: Dedicated single-host `tpu7x` node via
  `jobset.tpu.orchestrator.yaml` running CPU-only (`JAX_PLATFORMS=cpu`) for
  224 vCPU / 960 GiB RAM / 2×200G NICs.
- **Trainer (512c, `tpu7x:4x8x16`)**: `jax:tpu` MaxText (`FSDP=32, EP=2, CP=16`,
  `cp-as-ep-dense-no-cp`, BF16 + `fp8_moe_fake_quant`, `kv_tp_size=1`,
  `decoder_layer_input=device`, `pathways.server_memory.request=320G`,
  `pathways.proxy_memory.limit=256G`) under Pathways dynamic slicing on
  `head_nodepool: cpu-highmem-np` (512 GiB RAM).
- **Rollout (16 × 32c = 512c, `tpu7x:2x4x4`)**: `torch:tpu` multi-host
  `vllm-torchtpu` over Ray (`jobset.mcjax.ray.yaml`, 8 hosts / 64 ranks per
  replica, 128 DP ranks total, `ATTN_HEAD=8, ATTN_DP=8, EP=64` via
  `mesh=(8,8)`, `data_parallel_size_local=1`, `max_num_batched_tokens=4096`,
  `prefix_cache_retention_interval=null`, FP8 MoE,
  `tpu_moe_topk_weights_float32: true`, `TPU_DP_VOCAB_PARALLEL=1`,
  `TPU_PARALLEL_PRECOMPILE=1`).
- **Training Defaults**: `batch_size=8`, `num_generations=16`,
  `off_policy_steps=1`, `max_version_span=2`, `max_concurrency=256` (`2`
  req/DP), `max_steps=30`, `episode_timeout=3600`,
  `chat_parser_config.reasoning_effort="low"`, `sampler_is_threshold=2.0`,
  `sampler_rs=[0.97, 1.03]`.
- **Weight Sync**: Raiden cross-framework Pathways FFI (JAX) → TorchTPU FP8 MoE.

```bash
B=gs://<bucket>
bash tunix/experimental/examples/recipes/mlperf_2p4t_1024_v7x.sh start \
  cluster_config.k8s.tunix_image=<IMAGE> \
  cluster_config.k8s.tpu_reservation=<reservation-name> \
  actor_model_config.model_path=<MaxText plain Zarr2 checkpoint gs:// path> \
  data_config.dataset_path=<dataset gs:// path> \
  rl_training_config.metrics_logging_options.run_name="${USER}-mlperf-2p4t" \
  rl_training_config.metrics_logging_options.log_dir="${B}/logs/${USER}" \
  rl_training_config.checkpoint_root_directory="${B}/checkpoints/${USER}" \
  actor_model_config.kwargs.maxtext_output_dir="${B}/maxtext/${USER}" \
  trajectory_store_config.enable=true trajectory_store_config.backend=file \
  trajectory_store_config.dir="${B}/trajectories/${USER}/store" \
  cluster_config.pathways.gcs_scratch_location="${B}/pathways-staging/${USER}"
```

### Configuration & Scaling Notes

- **Plain Zarr2 512c Checkpoint (`ENABLE_PATHWAYS_PERSISTENCE=1`)**: Point
  `actor_model_config.model_path` to a **plain Zarr2** (`use_ocdbt=False,
  use_zarr3=False`) 512c checkpoint so Pathways restores all shards across 128
  worker hosts via `CloudPathwaysArrayHandler`. OCDBT+Zarr3 checkpoints fall
  back to controller-side `ArrayHandler` restore under Pathways persistence and
  OOMKill the 128 GiB trainer head pod.
- **Model Config & Tokenizer Assets**: `model_config.model_id` and
  `tokenizer_config.tokenizer_path` default to `"Qwen/Qwen3.8-2.4T-A95B-FP8"`,
  with `model_config.model_download_path` set to
  `"/dev/shm/models/Qwen3.8-2.4T-A95B-FP8"`. Because
  `AutoTokenizer.from_pretrained` and `vLLM` reject raw `gs://` URIs, for
  air-gapped or GCS-backed runs stage or mount `config.json`,
  `generation_config.json`, `tokenizer*`, and `chat_template.jinja` into
  `/dev/shm/models/Qwen3.8-2.4T-A95B-FP8` (or another local directory) and
  override `model_config.model_id`, `tokenizer_config.tokenizer_path`, and (if
  staging elsewhere) `model_config.model_download_path` to that directory.
  (`rollout._vllm_model()` loads from `model_download_path` whenever it is a
  non-empty directory before checking `model_id`.)
- **Rollout `/dev/shm` (>= 128 GiB)**: `jobset.mcjax.ray.yaml` mounts an
  uncapped memory-backed `emptyDir` (`dshm`, `medium: Memory`) at `/dev/shm`,
  providing ~480 GiB (50% of 960 GiB host RAM) on `tpu7x-standard-4t` hosts for
  Ray RPC buffers, `HF_HOME`, and `TORCHINDUCTOR_CACHE_DIR`. If customizing the
  volume with an explicit `sizeLimit`, keep it `>= 128Gi`.
- **Trainer Head RAM**: `cpu-np` (`c3d-standard-60`, 240 GiB RAM) is too small
  for `proxy_memory.limit=256G` + `trainer.memory.limit=128G`. The recipe
  defaults `head_nodepool=cpu-highmem-np` (`n2-highmem-64`, 512 GiB).
- **Rollout Prefill HBM & `mesh=(8,8)`**: At `TP=8` (`mesh=(8,8)`), ~10.2 GiB
  lower per-rank baseline HBM (`46.10` vs `56.34 GiB` at `TP=4`) compiles
  `max_num_batched_tokens=4096` cleanly and unlocks mid-chunk GDN prefill
  checkpointing. If overriding back to `mesh=(16,4)` (`TP=4`), also lower
  `vllm_config.max_num_batched_tokens=2048` and set
  `vllm_config.engine_kwargs.data_parallel_size_local=2` (`TP=4` hits
  deterministic XLA `CompileTimeHbmOom` at `3072` and `4096`).
- **Prefix Cache Retention**: `prefix_cache_retention_interval: null` retains
  decoded GDN/Mamba block hashes across turns (if passed on the CLI, use
  `=null`, not `=None`).
- **JobSet ID Lengths (`cluster_config.k8s.{trainer,rollout}_id`)**:
  `cluster_config.run_id` only sets `scheduling.x-k8s.io/gang-id` (up to 63
  bytes). JobSet names and labels come from
  `cluster_config.k8s.{trainer,rollout}_id`: `jobset.pathways.yaml` emits
  `jobset.sigs.k8s.io/coordinator` as `<trainer_id>-proc-0-0.<trainer_id>`,
  limiting `trainer_id` to at most 26 characters, while `jobset.mcjax.ray.yaml`
  has no coordinator label and derives Job/Pod labels from
  `<rollout_id>-<replica>-proc-0` (keep `rollout_id` well under 50 characters
  with 2-digit replicas).
- **Runtime Prerequisites**: Live runs require companion MaxText
  `rollout_backend="vllm_torch"` support so the trainer accepts the
  `vllm_torch` guard used by `maxtext_utils.build_maxtext_config()`.
- **Pathways Pipe Timeout (`60s`)**: `jobset.pathways.yaml` passes
  `--temporary_flags_for_debugging=...pipe_unreachable_timeout=60s` on
  `pathways-rm`, `pathways-proxy` (paired via `;;;` with
  `hold_death_ref=false`), and `pathways-worker` so 512c offloaded AdamW init
  (`140.9 GiB/host`) never trips Pathways' 10s default pipe timeout.
- **Gang Teardown (`kubectl` in image)**: `teardown_gang_on_exit: true` runs
  `kubectl delete jobsets.jobset.x-k8s.io` from the orchestrator container on
  exit. Ensure `kubectl` is installed in `cluster_config.k8s.tunix_image` with
  JobSet delete RBAC on `service_account` (or set
  `cluster_config.k8s.teardown_gang_on_exit=false` and clean up with `stop`).
- **Scale-out (1k–2.5k chips)**: Override `cluster_config.rollout_replicas=24`,
  `32`, or `64` (plus `weight_sync_config.raiden.data_nics=eth0,eth1` on
  dual-NIC clusters) and scale `batch_size` /
  `agentic_grpo_config.max_concurrency` (and optionally
  `cluster_config.roles.rollout.env.VLLM_CACHE_ROOT` to a shared GCS path).
