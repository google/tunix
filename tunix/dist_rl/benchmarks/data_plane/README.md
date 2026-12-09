# Multi-Worker MoE Routed-Experts Data-Plane Benchmark

Measures end-to-end Distributed RL data-plane throughput and CPU Orchestrator /
Rollout / Trainer memory footprint (`VmRSS` and `VmHWM`) for MoE router-replay
tensors (`routed_experts`) without model weight loading or XLA compilation.

## Architecture

- **Orchestrator**: Runs the unmodified stock
  `tunix.dist_rl.launch.nodes.orchestrator.main` (`StandardRLProgram` +
  `SequencePackedBatchAssembler` + gRPC Bulk TCP + LZ4 transport).
- **Rollout Workers**: Run `mock_rollout.rollout_main` (`RolloutWorker` backed
  by `MockBaseSamplerImpl`), slicing deterministic `int16` MoE routing tensors
  from a pre-allocated slab (default Kimi-K3 geometry: 61 layers, top-8, 384
  experts -> `uint10` = 610 bytes/token).
- **Trainer Worker**: Runs `mock_trainer.trainer_main` (`TrainerWorker` backed
  by `FakeTrainer`) with `actor_model_config.mesh` emulating multi-way FSDP
  packed-row shapes on CPU.

## Local Single-Host Run

```bash
bash tunix/dist_rl/benchmarks/data_plane/launcher.sh \
  batch_size=2 \
  rl_training_config.mini_batch_size=2 \
  rl_training_config.max_seq_tokens_per_device=4096 \
  rollout_config.total_generation_steps=2048
```

## Multi-Worker GKE TPU v5p Run

Build and push a container image from a commit containing this package, then
launch with `cluster_config.k8s.tunix_image=<IMAGE>`:

```bash
bash tunix/dist_rl/benchmarks/data_plane/k8s_launcher.sh start \
  cluster_config.k8s.tunix_image=<IMAGE> \
  cluster_config.run_id=dp_bench_s2 \
  cluster_config.rollout_replicas=4 \
  agentic_grpo_config.off_policy_steps=2
```

## Qwen3.8-2.4T-A95B (92-Layer, TPU v7x Orchestrator) Stage 1C Preset

`qwen3p8_2p4t_benchmark.yaml` + `qwen3p8_2p4t_k8s_launcher.sh` model
Qwen3.8-2.4T-A95B router-replay traffic (**92 layers, top-10, 512 experts**;
1,150 B/tok unpadded, `uint10` `(1, 13)` = **1,196 B/tok** on the wire, or
74.75 MiB per 64k trajectory and 149.50 MiB per 128k trajectory) with the
**Orchestrator placed CPU-only on a single-host `tpu7x:2x2x1` node**
(`jobset.tpu.orchestrator.yaml`, `JAX_PLATFORMS=cpu`, 224 vCPU / 960 GiB RAM /
2×200G NICs):

```bash
# 64k default (16 mock rollout replicas)
bash tunix/dist_rl/benchmarks/data_plane/qwen3p8_2p4t_k8s_launcher.sh start \
  cluster_config.k8s.tunix_image=<IMAGE> \
  cluster_config.run_id=dp_2p4t_64k

# 128k context sweep (32 or 64 mock rollout replicas, off_policy_steps=1..2)
bash tunix/dist_rl/benchmarks/data_plane/qwen3p8_2p4t_k8s_launcher.sh start \
  cluster_config.k8s.tunix_image=<IMAGE> \
  cluster_config.run_id=dp_2p4t_128k \
  rollout_config.total_generation_steps=122880 \
  rl_training_config.max_seq_tokens_per_device=131072 \
  cluster_config.rollout_replicas=32 \
  agentic_grpo_config.off_policy_steps=2
```

For a quick local single-host CPU smoke run with the 92-layer preset:

```bash
bash tunix/dist_rl/launch/common/launch.sh \
  override_config_file=tunix/dist_rl/benchmarks/data_plane/qwen3p8_2p4t_benchmark.yaml \
  batch_size=2 \
  rl_training_config.max_steps=2 \
  rl_training_config.max_seq_tokens_per_device=2048 \
  rollout_config.max_prompt_length=256 \
  rollout_config.total_generation_steps=512 \
  data_config.prompt_tokens=64 \
  agentic_grpo_config.num_generations=2 \
  model_config.kwargs.mock_decode_sleep_s=0.0 \
  model_config.kwargs.mock_fwd_bwd_sleep_s=0.0
```

## Telemetry & A/B Comparison

Inspect pod logs for `[DataPlaneBench]` markers:

- `[DataPlaneBench][Orchestrator] VmRSS=... MiB VmHWM=... MiB batch_items=...`
  and `Final summary: VmRSS=... MiB VmHWM=... MiB`: emitted per reward batch
  and at Orchestrator exit (capturing trailing `train_stage` `VmHWM`).
- `[DataPlaneBench][Rollout <id>] Initialized / Draining VmRSS=... VmHWM=...`:
  emitted at startup and graceful drain on each Rollout pod.
- `[DataPlaneBench][Trainer <id>] Final summary: ...`: emitted on Trainer
  shutdown with `fwd_bwd_calls`, `total_tokens` (valid non-padded tokens),
  `total_token_slots` (total packed-row slots), `total_routed_GiB`,
  `last_routed_shape`, `VmRSS`, and `VmHWM`.

To run a controlled Eager vs. Orchestrator Relay A/B comparison, build one
container image on the baseline commit and one on the Relay commit, then run
identical `batch_size`, `rollout_replicas`, and `off_policy_steps` sweeps while
comparing Orchestrator step wall-time and `[DataPlaneBench]` `VmHWM` peaks.
