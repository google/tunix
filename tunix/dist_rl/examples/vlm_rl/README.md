# Distributed VLM & Audio RL / SFT Recipes (Miles Parity on TPU)

This directory provides native Tunix TPU implementations for all Miles
multimodal RL and SFT recipes across **Qwen3-VL**, **Qwen3.5** (dense + MoE),
**Gemma 3**, and **Gemma 4**, alongside a pinned reference launcher for the
original Miles CUDA scripts. See [vlm_rl_design.md](../../../../docs/vlm_rl_design.md).

## Native Tunix TPU Recipes

All 10 recipes below run natively on TPU via `launcher.sh` (with `--dry-run`
support and arbitrary `section.key=value` overrides):

| Launcher entry | Miles equivalent | Default model | Rollout engine | Highlights |
| --- | --- | --- | --- | --- |
| `geo3k-qwen3-vl` | `run_geo3k_vlm.sh` | `Qwen3-VL-8B-Instruct` | `inprocess_vllm` + Raiden | 3D mRoPE, DeepStack `[5,11,17]`, sequence packing, `eval_interval=20` |
| `geo3k-multi-qwen3-vl` | `run_geo3k_vlm_multi_turn.py` | `Qwen3-VL-2B-Instruct` | `inprocess_vllm` + Raiden | 3-turn `calc_score` + `crop_image`, `temp=1.0`, `eps=0.2/0.28` |
| `geo3k-qwen3.5` | `run_geo3k_qwen3_8_27b.py` | `Qwen3.5-9B` | `inprocess_vllm` + Raiden | Hybrid GDN+GQA, 3D mRoPE `(11,11,10)`, GDN chunk-64 packing |
| `geo3k-multi-qwen3.5` | `run_geo3k_vlm_multi_turn_token_space.py` | `Qwen3.5-9B` / `35B-A3B` | `inprocess_vllm` + Raiden | 3-turn crop + optional R3 MoE routing replay (`return_routed_experts=true`) |
| `timelens-qwen3.5` | `run_timelens_qwen3_5.py` | `Qwen3.5-9B` | `inprocess_vllm` + Raiden | 2 fps up to 448 frames, dynamic pixels, `drgrpo`, token TIS, greedy Charades-600 eval |
| `geo3k-sft` | `run_geo3k_vlm_sft.sh` | `Qwen3-VL-8B-Instruct` | N/A (`sft_train.py`) | Assistant-only CE loss, `lr=1e-5` cosine, 10% warmup, `wd=0.1`, `b2=0.95`, frozen ViT |
| `avqa` | `avqa_audio` | `gemma-4-e2b-it` | `vanilla` + Raiden | 16 kHz mono WAV, thinking-strip GPQA grader, dynamic zero-variance filter, greedy eval |
| `geo3k` | `run_geo3k_vlm.sh` (Gemma 3) | `gemma-3-4b-it` | `vanilla` + Raiden | Native Gemma 3 SigLIP bidirectional image attention |
| `geo3k-multi` | `run_geo3k_vlm_multi_turn.py` (Gemma 3) | `gemma-3-4b-it` | `vanilla` + Raiden | Native Gemma 3 3-turn `calc_score` + `crop_image` |
| `timelens` | `run_timelens_qwen3_5.py` (Gemma 3) | `gemma-3-4b-it` | `vanilla` + Raiden | Native Gemma 3 frame-based temporal grounding |

### Quick Start

```bash
# 1. GEO3K Single-Turn VLM RL (Qwen3-VL-8B / 4B / 2B)
hf download --repo-type dataset chenhegu/geo3k_imgurl --local-dir /root/datasets/geo3k_imgurl
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k-qwen3-vl --dry-run
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k-qwen3-vl

# 2. GEO3K Multi-Turn VLM RL (Qwen3-VL-2B / Qwen3.5-9B / Qwen3.5-35B-A3B)
hf download --repo-type dataset VeraIsHere/geo3k_imgurl_processed --local-dir /root/datasets/geo3k_imgurl_processed
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k-multi-qwen3-vl
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k-multi-qwen3.5

# 3. GEO3K VLM SFT (Qwen3-VL / Qwen3.5 / Gemma 3)
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k-sft --dry-run
bash tunix/dist_rl/examples/vlm_rl/launcher.sh geo3k-sft model_name=Qwen3-VL-2B-Instruct model_id=Qwen/Qwen3-VL-2B-Instruct

# 4. TimeLens Video Temporal Grounding RL (Qwen3.5-9B / 35B-A3B)
python -m tunix.dist_rl.examples.vlm_rl.tasks.prepare_timelens /root/datasets/timelens
bash tunix/dist_rl/examples/vlm_rl/launcher.sh timelens-qwen3.5

# 5. AVQA Audio RL (Gemma 4 E2B-IT / E4B-IT)
hf download --repo-type dataset Joysw909/AVQA --local-dir /root/datasets/avqa
python -m tunix.dist_rl.examples.vlm_rl.tasks.prepare_avqa /root/datasets
bash tunix/dist_rl/examples/vlm_rl/launcher.sh avqa
```

### Reference Miles CUDA Launcher

To reproduce the original upstream CUDA scripts directly:

```bash
test -d /root/miles/.git || git clone https://github.com/radixark/miles.git /root/miles
git -C /root/miles checkout aa39f1daaf6432b8dfc8c91d1db40d6b83ab7e59
python -m tunix.dist_rl.examples.vlm_rl.reference --miles-root /root/miles --dry-run geo3k
```
