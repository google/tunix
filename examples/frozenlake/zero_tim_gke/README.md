# Zero-TIM Qwen3-0.6B FrozenLake POC on GKE (4× TPU v5p)

Reproduces the 1:1 20-step Agentic FrozenLake GRPO benchmark comparing
**Zero-TIM (`Qwen3Canon` + Batched RPA + Opt1 trainer optimizations)** against
**Stock Tunix (`Qwen3`)** on a single-host 4-chip TPU v5p slice (`2x2x1`,
`fsdp=1, tp=4`, `ROLLOUT_ENGINE=vanilla_v2`).

## Reference Results (4× TPU v5p `2x2x1`, Steady-State Steps 3–19)

| Metric | Stock Tunix (`--model stock`) | Zero-TIM Opt1 (`--model zero_tim`) | Delta |
| :--- | :---: | :---: | :---: |
| `sampler_trainer/exact_frac` *(steps 1–20 min)* | `0.2542` (`0.2141`) | **`1.0000`** (`1.0000`) | **100% bit-exact** |
| `sampler_trainer/logp_diff_max` *(global max)* | `0.6476` (`0.9932`) | **`0.0000`** (`0.0000`) | **Zero drift** |
| `perf/wall/peft_train_s` | `37.65 s` | **`30.11 s`** | **`-20.0%`** |
| `perf/global_step_time` *(excl. sync)* | `93.28 s` | **`87.22 s`** | **`-6.5%`** |
| Rollout throughput (`512 × mean_raw / rollout_s`) | `7,543 tok/s` | **`7,445 tok/s`** | `-1.3%` (parity) |

## Quickstart

```bash
# 1. Clone and check out the POC branch
git clone https://github.com/google/tunix.git
cd tunix
git checkout zero_tim_qwen3_frozenlake_poc

# 2. Build and push the lightweight pure-JAX TPU image (~4 min)
export IMAGE="<REGION>-docker.pkg.dev/<PROJECT>/<REPO>/tunix-zero-tim-fl:poc"
examples/frozenlake/zero_tim_gke/launch.sh build --image "$IMAGE"
# Or via Cloud Build:
# examples/frozenlake/zero_tim_gke/launch.sh build --image "$IMAGE" --cloud-build --project <PROJECT>

# 3. Point kubectl at your GKE TPU v5p cluster and (optionally) create a W&B Secret
gcloud container clusters get-credentials <CLUSTER> --region <REGION> --project <PROJECT>
kubectl create secret generic wandb-api-key --from-literal=api-key="<YOUR_WANDB_KEY>"

# 4. Launch a 3-step smoke run first (optional), then the full 20-step Zero-TIM run
examples/frozenlake/zero_tim_gke/launch.sh up --image "$IMAGE" --wandb-secret wandb-api-key --smoke
examples/frozenlake/zero_tim_gke/launch.sh logs --smoke
examples/frozenlake/zero_tim_gke/launch.sh down --smoke

# Full 20-step Zero-TIM run (~35-45 min including compile)
examples/frozenlake/zero_tim_gke/launch.sh up --image "$IMAGE" --wandb-secret wandb-api-key
examples/frozenlake/zero_tim_gke/launch.sh logs

# Optional: launch the Stock control arm with identical flags
examples/frozenlake/zero_tim_gke/launch.sh up --image "$IMAGE" --model stock --wandb-secret wandb-api-key

# 5. Clean up TPUs after completion
examples/frozenlake/zero_tim_gke/launch.sh down
```

### Optional Overrides
- `--reservation <RESERVATION_NAME>`: target a specific TPU reservation.
- `--priority-class <CLASS>`: set `priorityClassName` (e.g. `medium`).
- `--data-gcs gs://<BUCKET>/data/frozenlake/grid5to12`: skip local dataset generation and pull prebuilt `train.parquet`/`test.parquet`.
- `--model-gcs gs://<BUCKET>/models/Qwen3-0.6B`: pull `Qwen3-0.6B` safetensors from GCS instead of HuggingFace Hub.
- Omit `--wandb-secret` to run with `WANDB_MODE=disabled`; full metrics are printed at the end of the pod log from `metrics.jsonl`.
