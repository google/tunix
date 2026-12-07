"""Build-time smoke check for the Zero-TIM FrozenLake TPU image."""

import datasets  # noqa: F401
import flax
from google.cloud import storage  # noqa: F401
import grain  # noqa: F401
import gymnasium  # noqa: F401
import jax
import pandas  # noqa: F401
import pyarrow  # noqa: F401
import tokamax  # noqa: F401
import transformers  # noqa: F401
import tunix
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon
from tunix.rl import _packing_ext  # noqa: F401
from tunix.rl import common as rl_common
import wandb  # noqa: F401

assert jax.__version__ == "0.11.0", f"Unexpected jax version: {jax.__version__}"
assert (
    flax.__version__ == "0.12.8"
), f"Unexpected flax version: {flax.__version__}"

src_q = open(qwen3_model_canon.__file__, encoding="utf-8").read()
src_c = open(rl_common.__file__, encoding="utf-8").read()
assert "is_outer_remat" in src_q, "Missing Opt1-A (is_outer_remat)"
assert "block_bwd = 256" in src_q, "Missing Opt1-C (Splash 512/256)"
assert "defer_lm_head" in src_c, "Missing Opt1-B (defer_lm_head)"

print(
    "Zero-TIM FrozenLake image check PASSED:",
    f"jax={jax.__version__}, flax={flax.__version__}, tunix={tunix.__file__}",
)
