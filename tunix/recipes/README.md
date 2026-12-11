# Tunix recipes

Recipes are tuned launch scripts for a specific model, task, and hardware
setup, for use out of the box; run them from the repository root. Each RL
recipe layers `section.key=value` overrides on an example in
`tunix/examples/rl/`.

## RL

| Recipe | What it runs |
| --- | --- |
| [`rl/deepswe/eval_deepswe_qwen3p5_397b_v7x.sh`](rl/deepswe/eval_deepswe_qwen3p5_397b_v7x.sh) | DeepSWE evaluation (no trainer) of Qwen3.5-397B-A17B on 64 TPU v7x chips (GKE). |
| [`rl/frozenlake/benchmark_frozenlake_gemma4_e2b.sh`](rl/frozenlake/benchmark_frozenlake_gemma4_e2b.sh) | FrozenLake GRPO with Gemma4 E2B on one 4-chip TPU host; the RL efficiency benchmark recipe. |
| [`rl/frozenlake/frozenlake_qwen3p5_0p8b.sh`](rl/frozenlake/frozenlake_qwen3p5_0p8b.sh) | FrozenLake GRPO with Qwen3.5-0.8B (TP=1) on a TPU host with at least 2 chips. |
| [`rl/math_gsm8k/ci_smoke_gsm8k_qwen3_0p6b.sh`](rl/math_gsm8k/ci_smoke_gsm8k_qwen3_0p6b.sh) | GSM8K smoke test with Qwen3-0.6B and Raiden weight sync on one TPU v6e-8 host (CI). |
| [`rl/math_gsm8k/ci_smoke_gsm8k_qwen3_0p6b_maxtext.sh`](rl/math_gsm8k/ci_smoke_gsm8k_qwen3_0p6b_maxtext.sh) | The same smoke test with a MaxText trainer (CI). |
| [`rl/math_gsm8k/trellis_gsm8k_qwen3p5_35b.sh`](rl/math_gsm8k/trellis_gsm8k_qwen3p5_35b.sh) | Multi-host GSM8K GRPO with Qwen3.5-35B-A3B on GKE (the Trellis setup). |
| [`rl/openmath/v5p_openmath_qwen3_0p6b.sh`](rl/openmath/v5p_openmath_qwen3_0p6b.sh) | OpenMathInstruct-2 GRPO with Qwen3-0.6B on 64 TPU v5p chips (GKE). |
| [`rl/openmath/v7x_openmath_qwen3_0p6b.sh`](rl/openmath/v7x_openmath_qwen3_0p6b.sh) | OpenMathInstruct-2 GRPO with Qwen3-0.6B on 64 TPU v7x chips (GKE). |

`rl/recipes_test.py` (`tests/recipes/rl/recipes_test.py` on GitHub) dry-runs
every RL recipe.

## SFT

| Recipe | What it runs |
| --- | --- |
| [`sft/mtnt/`](sft/mtnt/) | Fine-tuning launch scripts (`tunix.cli.peft_main`) for the MTNT en-fr translation dataset (Gemma, Gemma2, Llama 3.2, Qwen2.5); its README lists hardware requirements. `run_gemma3_4b.sh` runs GRPO on GSM8K with Gemma3 4B instead. |
