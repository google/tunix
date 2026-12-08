# Lightweight standalone TPU image for Zero-TIM FrozenLake (`vanilla_v2`).
# Supports both single-host pure JAX (Qwen3-0.6B on 4x v5p) and multi-host
# Pathways on Cloud (Qwen3-30B-A3B MoE on 16x v5p). Does not require vLLM,
# PyTorch, MaxText, or Raiden.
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
      pandas pyarrow wandb gcsfs google-cloud-storage pathwaysutils nanobind scikit-build-core

# Copy repository source and install Tunix in editable mode (compiles nanobind C++ extensions).
COPY . /app
RUN uv pip install --no-cache --no-deps --no-build-isolation -e .

# Build-time smoke check on CPU verifying exact pinned versions, C++ extensions, Opt1, MoE kernels, and pathwaysutils.
RUN JAX_PLATFORMS=cpu python3 examples/frozenlake/zero_tim_gke/image_check.py

CMD ["bash"]
