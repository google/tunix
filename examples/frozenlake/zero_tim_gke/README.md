# Zero-TIM Qwen3 (Dense & MoE) FrozenLake POC on GKE TPU v5p

Reproduces the 1:1 Agentic FrozenLake GRPO benchmarks comparing **Zero-TIM
(`Qwen3Canon` + Batched RPA + Opt1 trainer optimizations + Zero-TIM MoE Pallas
kernels)** against **Stock Tunix (`Qwen3`)** using a single lightweight
container image:

- **Dense (`--preset qwen3_0p6b`, default)**: `Qwen3-0.6B` on single-host
  **4× TPU v5p** (`2x2x1`, `fsdp=1, tp=4`, pure JAX, `ROLLOUT_ENGINE=vanilla_v2`).
- **MoE (`--preset qwen3_30b_a3b`)**: `Qwen3-30B-A3B-Instruct-2507` (48 layers,
  128 experts top-8, full `fp32` AdamW) on multi-host **16× TPU v5p** (`2x2x4`,
  `fsdp=4, tp=4`, full-mesh `EP=16` for Zero-TIM, **Pathways on Cloud**,
  `ROLLOUT_ENGINE=vanilla_v2`).

> **Why 16× v5p MoE uses Pathways on Cloud**: Full `fp32` AdamW training state
> for `Qwen3-30B-A3B` is ~366 GiB (exceeding a single 4-chip host's 380 GiB HBM),
> and `vanilla_v2` is single-controller, so multi-host execution runs through
> Pathways (`pathways-head` + 4× TPU `worker` pods).

## Reference Results

### 1. Dense `Qwen3-0.6B` (4× TPU v5p `2x2x1`, Steady-State Steps 3–19)

| Metric | Stock Tunix (`--model stock`) | Zero-TIM Opt1 (`--model zero_tim`) | Delta |
| :--- | :---: | :---: | :---: |
| `sampler_trainer/exact_frac` *(steps 1–20 min)* | `0.2542` (`0.2141`) | **`1.0000`** (`1.0000`) | **100% bit-exact** |
| `sampler_trainer/logp_diff_max` *(global max)* | `0.6476` (`0.9932`) | **`0.0000`** (`0.0000`) | **Zero drift** |
| `perf/wall/peft_train_s` | `37.65 s` | **`30.11 s`** | **`-20.0%`** |
| `perf/global_step_time` *(excl. sync)* | `93.28 s` | **`87.22 s`** | **`-6.5%`** |
| Rollout throughput (`512 × mean_raw / rollout_s`) | `7,543 tok/s` | **`7,445 tok/s`** | `-1.3%` (parity) |

### 2. MoE `Qwen3-30B-A3B-Instruct-2507` (16× TPU v5p `2x2x4` Pathways, Steady-State Steps 2–4)

| Metric | Stock MoE (`--model stock`, `EP=4, TP=4, SWAPPED, mbs=1`) | Zero-TIM MoE (`--model zero_tim`, `EP=16, SHARED, mbs=8`) | Speedup / Delta |
| :--- | :---: | :---: | :---: |
| `sampler_trainer/exact_frac` *(all 5 steps)* | `0.8476` (`0.8309–0.8647`) | **`1.0000`** (`1.0000`) | **100% bit-exact (0% vs 15.2% drift)** |
| `sampler_trainer/logp_diff_max` | `1.97–5.33 nats` | **`0.0000`** | **Zero drift (vs 206× prob ratio)** |
| Rollout HBM / chip *(95.73 GiB cap)* | `83.2 GiB` (`86.9%`) | **`46.2 GiB`** (`48.3%`) | **`-37.0 GiB` (`-44.5%`)** |
| Max feasible train `micro_batch_size` | `1` *(OOM at `mbs>=4`)* | **`8`** | **`8×`** |
| `perf/wall/rollout_s` *(assistant tok/s)* | `673.0 s` (`561 tok/s`) | **`285.9 s`** (`1,386 tok/s`) | **`2.35×` faster (`2.47×` tok/s)** |
| `perf/wall/peft_train_s` | `211.76 s` | **`33.60 s`** | **`6.30×` faster** |
| `perf/wall/weight_sync_s` | `9.20 s` | **`0.00 s`** | **Eliminated (`SHARED`)** |
| `perf/global_step_time` | `881.1 s` | **`315.9 s`** | **`2.79×` faster (-9.4 min/step)** |

## Quickstart

### Step 1: Build & Push the Single Container Image (~4 min)

```bash
git clone https://github.com/google/tunix.git
cd tunix
git checkout zero_tim_qwen3_frozenlake_poc

export IMAGE="<REGION>-docker.pkg.dev/<PROJECT>/<REPO>/tunix-zero-tim-fl:poc"
examples/frozenlake/zero_tim_gke/launch.sh build --image "$IMAGE"
# Or via Cloud Build:
# examples/frozenlake/zero_tim_gke/launch.sh build --image "$IMAGE" --cloud-build --project <PROJECT>

# Point kubectl at your GKE TPU v5p cluster and (optionally) create a W&B Secret
gcloud container clusters get-credentials <CLUSTER> --region <REGION> --project <PROJECT>
kubectl create secret generic wandb-api-key --from-literal=api-key="<YOUR_WANDB_KEY>"
```

### Step 2A: Dense `Qwen3-0.6B` on 4× TPU v5p (Default Preset)

```bash
# Optional 3-step smoke run:
examples/frozenlake/zero_tim_gke/launch.sh up --image "$IMAGE" --wandb-secret wandb-api-key --smoke
examples/frozenlake/zero_tim_gke/launch.sh logs --smoke
examples/frozenlake/zero_tim_gke/launch.sh down --smoke

# Full 20-step Zero-TIM run (~35-45 min including compile):
examples/frozenlake/zero_tim_gke/launch.sh up --image "$IMAGE" --wandb-secret wandb-api-key
examples/frozenlake/zero_tim_gke/launch.sh logs

# Optional Stock control arm with identical flags:
examples/frozenlake/zero_tim_gke/launch.sh up --image "$IMAGE" --model stock --wandb-secret wandb-api-key

# Clean up TPUs after completion:
examples/frozenlake/zero_tim_gke/launch.sh down
```

### Step 2B: MoE `Qwen3-30B-A3B` on 16× TPU v5p via Pathways

```bash
# Requires a GCS scratch prefix accessible to your GKE service account for Pathways:
export GCS_SCRATCH="gs://<BUCKET>/pathways-scratch"

# Optional 2-step smoke run:
examples/frozenlake/zero_tim_gke/launch.sh up \
  --preset qwen3_30b_a3b \
  --image "$IMAGE" \
  --gcs-scratch "$GCS_SCRATCH" \
  --wandb-secret wandb-api-key \
  --smoke
examples/frozenlake/zero_tim_gke/launch.sh logs --preset qwen3_30b_a3b --smoke
examples/frozenlake/zero_tim_gke/launch.sh down --preset qwen3_30b_a3b --smoke

# Full 5-step Zero-TIM MoE run (EP=16, SHARED, mbs=8, rollout_hbm_utilization=0.40):
examples/frozenlake/zero_tim_gke/launch.sh up \
  --preset qwen3_30b_a3b \
  --image "$IMAGE" \
  --gcs-scratch "$GCS_SCRATCH" \
  --wandb-secret wandb-api-key
examples/frozenlake/zero_tim_gke/launch.sh logs --preset qwen3_30b_a3b

# Optional 5-step Stock MoE control arm (EP=4, TP=4, SWAPPED, mbs=1, rollout_hbm_utilization=0.80):
examples/frozenlake/zero_tim_gke/launch.sh up \
  --preset qwen3_30b_a3b \
  --model stock \
  --image "$IMAGE" \
  --gcs-scratch "$GCS_SCRATCH" \
  --wandb-secret wandb-api-key
examples/frozenlake/zero_tim_gke/launch.sh logs --preset qwen3_30b_a3b --model stock

# Clean up TPUs after completion:
examples/frozenlake/zero_tim_gke/launch.sh down --preset qwen3_30b_a3b
```

### Optional Overrides
- `--queue <KUEUE_QUEUE>`: Kueue local queue name (e.g. `multislice-queue` for multi-host Pathways).
- `--cpu-nodepool <NODEPOOL>`: pin the Pathways `pathways-head` CPU coordinator pod (needs ~24 vCPU / 170G RAM + 96Gi tmpfs for 30B checkpoint staging) to a dedicated CPU nodepool.
- `--pathways-tag <TAG>`: Pathways proxy/server image tag (default `20260911-jax_0.11.0`, matching `JAX_VERSION=0.11.0`).
- `--reservation <RESERVATION_NAME>`: target a specific TPU reservation (automatically adds matching reservation toleration on Pathways workers).
- `--priority-class <CLASS>`: set `priorityClassName` (e.g. `medium`).
- `--data-gcs gs://<BUCKET>/data/frozenlake/grid5to12`: skip local dataset generation and pull prebuilt `train.parquet`/`test.parquet`.
- `--model-gcs gs://<BUCKET>/models/<MODEL_DIR>`: pull safetensors in parallel (16 threads for 30B) from GCS instead of HuggingFace Hub.
- `--render-only`: render the JobSet YAML to `/tmp/zero_tim_jobset_<NAME>.yaml` without invoking `kubectl`.
- Omit `--wandb-secret` to run with `WANDB_MODE=disabled`; full metrics are printed at the end of the pod log from `metrics.jsonl`.
