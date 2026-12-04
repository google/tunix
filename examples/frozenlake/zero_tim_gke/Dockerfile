# Lightweight standalone TPU image for Zero-TIM FrozenLake (`vanilla_v2`, pure JAX).
# Does not require vLLM, PyTorch, MaxText, Pathways, or Raiden.
#
# Build from the repository root:
#   docker build -f examples/frozenlake/zero_tim_gke/Dockerfile -t <IMAGE> .
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential cmake curl git ninja-build ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN python3 -m pip install --no-cache-dir --upgrade pip uv

WORKDIR /app

# Install Python dependencies first to leverage Docker layer caching.
COPY pyproject.toml README.md CMakeLists.txt /app/
RUN mkdir -p /app/tunix && touch /app/tunix/__init__.py

ARG JAX_VERSION=0.11.0
ARG FLAX_VERSION=0.12.8
ARG GYMNASIUM_VERSION=1.3.0

RUN uv pip install --no-cache \
      --find-links https://storage.googleapis.com/jax-releases/libtpu_releases.html \
      ".[tpu,frozenlake]" \
      "jax[tpu]==${JAX_VERSION}" \
      "jaxlib==${JAX_VERSION}" \
      "flax==${FLAX_VERSION}" \
      "gymnasium==${GYMNASIUM_VERSION}" \
      "numpy==2.3.5" \
      pandas pyarrow wandb gcsfs google-cloud-storage nanobind scikit-build-core

# Copy repository source and install Tunix in editable mode (compiles nanobind C++ extensions).
COPY . /app
RUN uv pip install --no-cache --no-deps --no-build-isolation -e .

# Build-time smoke check on CPU verifying exact pinned versions, C++ extensions, and Zero-TIM Opt1 edits.
RUN JAX_PLATFORMS=cpu python3 - << 'PYEOF'
import jax, flax, gymnasium, tokamax, tunix
from tunix.rl import _packing_ext
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon
from tunix.rl import common as rl_common

assert jax.__version__ == "0.11.0", f"Unexpected jax version: {jax.__version__}"
assert flax.__version__ == "0.12.8", f"Unexpected flax version: {flax.__version__}"
src_q = open(qwen3_model_canon.__file__).read()
src_c = open(rl_common.__file__).read()
assert "is_outer_remat" in src_q, "Missing Opt1-A (is_outer_remat)"
assert "block_bwd = 256" in src_q, "Missing Opt1-C (Splash 512/256)"
assert "defer_lm_head" in src_c, "Missing Opt1-B (defer_lm_head)"
print("Zero-TIM FrozenLake image check PASSED:",
      f"jax={jax.__version__}, flax={flax.__version__}, tunix={tunix.__file__}")
PYEOF

CMD ["bash"]
