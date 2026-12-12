# Distributed VLM RL recipes

This example has a native Tunix path for Gemma 3 on TPU and a pinned reference
launcher for the original Miles CUDA recipes. The [design](../../../../docs/vlm_rl_design.md)
describes how media and tokens reach the trainer.

## Reproduce the original Miles recipes

Use a dedicated CUDA 13 Miles container with its own PID namespace. Some of
the upstream launch scripts stop Ray and SGLang processes to clear previous
runs. Build or set up the container using the [Miles installation guide](https://miles.radixark.com/docs/getting-started/installation)
and use the checkout below as its Miles source tree. Mount this Tunix checkout
as well and run the entry point from the Tunix root.

```bash
# Clone first if the container does not already contain /root/miles.
test -d /root/miles/.git || git clone https://github.com/radixark/miles.git /root/miles
git -C /root/miles checkout aa39f1daaf6432b8dfc8c91d1db40d6b83ab7e59

python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles --dry-run geo3k
python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles geo3k
MILES_SCRIPT_TRAIN_BACKEND=fsdp python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles geo3k
python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles geo3k-multi
```

The reference launcher executes the pinned upstream source in the Miles
checkout. The original flags, checkpoints, samplers, optimizers, rollout
budget and evaluation cadence come from those scripts and the same `MILES_SCRIPT_*`
settings. The default single-turn model is Qwen3-VL-8B-Instruct on 8 GPUs.
The default multi-turn model is Qwen3-VL-2B-Instruct on 4 GPUs. The pinned
multi-turn environment implements `calc_score` feedback. The Tunix native
environment below also supports the crop tool described in the Miles docs.

| Entry | Upstream recipe |
| --- | --- |
| `geo3k` | [Qwen3-VL single-turn GRPO](https://miles.radixark.com/docs/examples/geo3k-vlm) |
| `geo3k-token-space` | Qwen3.8-27B single-turn with the token-space image processor |
| `geo3k-multi` | [Qwen3-VL multi-turn GRPO](https://miles.radixark.com/docs/examples/geo3k-vlm/multi-turn) |
| `geo3k-multi-token-space` | Qwen3.5-35B-A3B multi-turn with the token-space image processor |
| `timelens-prepare`, `timelens` | [Qwen3.5 video temporal grounding](https://miles.radixark.com/docs/examples/timelens-video) |

For TimeLens, download and extract the three datasets following the TimeLens
guide before preparing the Parquets. The script arguments after `--` go to Miles.

```bash
python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles timelens-prepare -- /root/datasets/timelens
python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles timelens
python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles timelens -- --model-name Qwen3.5-35B-A3B
```

## Run the native Tunix recipes

Set up the existing distributed TPU runtime (`pip install -e '.[experimental]'`
plus Raiden). Native recipes support both Hugging Face (`model_source=huggingface`)
and GCS Orbax checkpoints (`model_source=gcs`, e.g.
`gs://gemma-data/checkpoints/gemma3-4b-it` and `gemma4-e2b-it` with SentencePiece
`.model` tokenizers). Install PyAV (`pip install av`) for the native TimeLens
variant. The recipes expect an 8-chip host by default, with four trainer and
four rollout chips.

```bash
hf download --repo-type dataset chenhegu/geo3k_imgurl --local-dir /root/datasets/geo3k_imgurl
hf download --repo-type dataset VeraIsHere/geo3k_imgurl_processed --local-dir /root/datasets/geo3k_imgurl_processed

bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k --dry-run
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k-multi
bash tunix/dist_rl/examples/vlm_rl/launcher.sh avqa --dry-run
```

Set `data_config.path` for the training Parquet/JSONL and optional
`data_config.eval_path` + `rl_training_config.eval_every_n_steps` for periodic
held-out evaluation (`Mode.EVAL`). The multi-turn recipe enables cropping with
`env_kwargs.crop=true` and `env_kwargs.max_steps=3`; setting `crop=false`
selects the score-only tool. Sequence packing (`dist_training_config.pack_sequences=true`)
is supported for VLM batches with segment-isolated multimodal attention.
For VLM supervised fine-tuning (SFT), see `tunix.dist_rl.examples.vlm_rl.sft`;
for content-addressed media refs and PNG transport, see `media_refs.py`.

Run a short GEO3K bring-up with two prompt groups and two generations per group:

```bash
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k \
  batch_size=2 rl_training_config.mini_batch_size=2 \
  agentic_grpo_config.num_generations=2 rl_training_config.max_steps=2 \
  rollout_config.total_generation_steps=512
```

For native TimeLens, prepare the same local dataset layout, then launch the
Gemma 3 frame-based variant (configurable `env_kwargs.video_fps` and
`env_kwargs.max_images`):

```bash
python -m tunix.dist_rl.examples.vlm_rl.tasks.prepare_timelens /root/datasets/timelens
bash tunix/dist_rl/examples/vlm_rl/launcher.sh timelens
```

For native AVQA audio RL on Gemma 4 (`gemma-4-e2b-it` multimodal):

```bash
bash tunix/dist_rl/examples/vlm_rl/launcher.sh avqa \
  data_config.path=/path/to/avqa_train.jsonl
```

The native variants implement task rewards, held-out periodic evaluation,
multimodal sequence packing, Gemma 3/Gemma 4 vision+audio support, and fixed
prompt/decode/image XLA bucketing. Use the reference launcher for Qwen3-VL /
Qwen3.5 CUDA recipes.
