# Multi-stage Tunix Dockerfile optimized for fast incremental builds and lean
# runtime images. Compatible with both BuildKit (DOCKER_BUILDKIT=1) and the
# legacy Docker builder (DOCKER_BUILDKIT=0).
#
# Stages:
#   1. deps-builder   : Installs OS build tools, Python/vLLM/JAX/TPU deps, and
#                       Tunix editable metadata into /opt/venv with zero wheel
#                       cache left on disk.
#   2. native-builder : Compiles Tunix's C++ nanobind extensions (.so) into
#                       /native_out on top of deps-builder; rebuilt only when
#                       deps-builder, CMakeLists.txt, pyproject.toml, or one of
#                       the *.cc files changes (skipped on Python/doc/proto edits).
#   3. proto-builder  : Compiles gRPC protobuf definitions in isolation so
#                       grpcio-tools never bloats the runtime image.
#   4. runtime        : Clean python:3.12-slim base with only runtime shared
#                       libs, squashed /opt/venv, Tunix Python sources, and
#                       compiled .so/pb2 artifacts overlaid authoritatively.

# ==============================================================================
# Stage 1: Heavy Python & TPU/vLLM dependency installation
# ==============================================================================
FROM python:3.12-slim AS deps-builder

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1

# Install build-time toolchain only (not copied to the final runtime image).
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      curl \
      git \
      ninja-build && \
    rm -rf /var/lib/apt/lists/*

# Create the virtual environment and bootstrap uv once.
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir uv && \
    uv pip install \
      git+https://github.com/ayaka14732/jax-smi.git \
      gcsfs \
      wandb && \
    rm -rf /root/.cache

WORKDIR /app

# Copy only the vLLM/tpu-inference requirement files (excluding
# maxtext_requirements.txt) so MaxText edits do not bust this heavy layer.
COPY scripts/install_tunix_vllm_requirement.sh scripts/
COPY requirements/requirements.txt requirements/special_requirements.txt requirements/

RUN bash scripts/install_tunix_vllm_requirement.sh && \
    rm -rf /root/.cache

# Freeze core runtime versions installed by tpu-inference so downstream
# unpinned installs cannot silently upgrade them.
RUN python -c 'import importlib.metadata as m; lines = [f"{p}=={m.version(p)}" for p in ("numpy", "numba", "jax", "jaxlib", "libtpu")]; open("/opt/venv/constraints.txt", "w").write("\n".join(lines) + "\n")'
ENV UV_CONSTRAINT=/opt/venv/constraints.txt \
    PIP_CONSTRAINT=/opt/venv/constraints.txt

# Install Tunix [tpu] + unconditional SFT/MaxText dependencies using metadata
# only (no C++ sources yet, so CMakeLists.txt skips extension compilation),
# then register the inplace editable hook pointing at /app so native-builder
# only needs to export the tiny compiled .so files into runtime.
COPY pyproject.toml README.md CMakeLists.txt /app/
RUN mkdir -p /app/tunix && touch /app/tunix/__init__.py && \
    uv pip install ".[tpu]" && \
    uv pip install --upgrade flax && \
    uv pip install torchax aqtp tokamax math_verify drjax && \
    uv pip install --no-deps git+https://github.com/google/maxtext.git && \
    uv pip install --no-deps -e . && \
    rm -rf /app/build /root/.cache

# Conditional DeepSWE evaluation dependencies.
ARG INSTALL_DEEPSWE_DEPS=false
ARG SCAFFOLD=r2egym

RUN if [ "$INSTALL_DEEPSWE_DEPS" = "true" ]; then \
      uv pip install kubernetes gym swebench==3.0.2 && \
      uv pip install --no-deps git+https://github.com/kubernetes-sigs/agent-sandbox.git#subdirectory=clients/python/agentic-sandbox-client && \
      uv pip install --no-deps git+https://github.com/kubernetes-sigs/agent-sandbox.git#subdirectory=examples/agent-sandbox-rl && \
      uv pip install --no-deps git+https://github.com/r2e-gym/r2e-gym.git@0d94c4eb9431cd195c55a7ea3abd54006c9a1735 && \
      sed -i 's/create_repo, upload_folder, HfFolder/create_repo, upload_folder/' /opt/venv/lib/python3.12/site-packages/r2egym/agenthub/utils/utils.py && \
      sed -i 's/self.commit = ParsedCommit(\*\*json.loads(self.commit_json))/self.commit = ParsedCommit(\*\*(json.loads(self.commit_json) if isinstance(self.commit_json, str) else self.commit_json))/' /opt/venv/lib/python3.12/site-packages/r2egym/agenthub/runtime/docker.py; \
    fi && \
    if [ "$SCAFFOLD" = "openhands" ]; then \
      uv pip install git+https://github.com/kubernetes-sigs/agent-sandbox.git@9afee7039342f18fa9ad402929cabf8b66eebaa7#subdirectory=clients/integrations/openhands; \
    fi && \
    rm -rf /root/.cache

# Conditional MaxText dependencies.
ARG INSTALL_MAXTEXT=false
COPY requirements/maxtext_requirements.txt /app/requirements/maxtext_requirements.txt

RUN if [ "$INSTALL_MAXTEXT" = "true" ]; then \
      uv pip install -r /app/requirements/maxtext_requirements.txt --torch-backend=cpu && \
      rm -rf /root/.cache; \
    fi

# Conditional Raiden weight-sync dependencies.
ARG INSTALL_RAIDEN=false
ARG RAIDEN_WHEEL_DIR=/app/raiden_wheels
COPY scripts/install_raiden.sh /app/scripts/install_raiden.sh
COPY raiden_wheels/ ${RAIDEN_WHEEL_DIR}/

RUN if [ "$INSTALL_RAIDEN" = "true" ]; then \
      RAIDEN_WHEEL_DIR="$RAIDEN_WHEEL_DIR" bash /app/scripts/install_raiden.sh && \
      rm -rf /root/.cache; \
    fi

# Record final grpcio/protobuf versions so proto-builder compiles stubs with a
# matching grpcio-tools release and avoids runtime protobuf VersionError.
RUN python -c 'import importlib.metadata as m; lines = [f"{p}=={m.version(p)}" for p in ("grpcio", "protobuf")]; open("/opt/venv/proto_constraints.txt", "w").write("\n".join(lines) + "\n")'

# ==============================================================================
# Stage 2: Native C++ nanobind extensions & editable metadata
# ==============================================================================
FROM deps-builder AS native-builder

# Copy only the C++ extension sources listed in CMakeLists.txt so edits to
# Python files never trigger CMake/Ninja recompilation.
COPY tunix/rl/infra/worker/_compression_ext.cc /app/tunix/rl/infra/worker/_compression_ext.cc
COPY tunix/experimental/delta_sync/_delta_encoder_ext.cc /app/tunix/experimental/delta_sync/_delta_encoder_ext.cc
COPY tunix/rl/common/_packing_ext.cc /app/tunix/rl/common/_packing_ext.cc
COPY tunix/utils/_trajectory_logger_ext.cc /app/tunix/utils/_trajectory_logger_ext.cc

RUN uv pip install --no-deps -e . && \
    mkdir -p /native_out && \
    cd /app && find tunix -name "*.so" -exec cp --parents {} /native_out/ \; && \
    rm -rf /app/build /root/.cache

# ==============================================================================
# Stage 3: Isolated gRPC protobuf compilation
# ==============================================================================
FROM python:3.12-slim AS proto-builder

ENV PIP_NO_CACHE_DIR=1
COPY --from=deps-builder /opt/venv/proto_constraints.txt /tmp/proto_constraints.txt
RUN pip install --no-cache-dir -c /tmp/proto_constraints.txt grpcio-tools && \
    rm -f /tmp/proto_constraints.txt

WORKDIR /app

COPY tunix/deployment/runtime/discovery/discovery_service.proto /app/tunix/deployment/runtime/discovery/discovery_service.proto
COPY tunix/deployment/examples/rl/service.proto /app/tunix/deployment/examples/rl/service.proto

RUN mkdir -p /proto_out && \
    find tunix/deployment -name "*.proto" -exec \
      python -m grpc_tools.protoc -I/app --python_out=/proto_out --grpc_python_out=/proto_out {} +

# ==============================================================================
# Stage 4: Lean production runtime image
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    PATH="/opt/venv/bin:$PATH" \
    UV_CONSTRAINT=/opt/venv/constraints.txt \
    PIP_CONSTRAINT=/opt/venv/constraints.txt \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1

# Install minimal runtime shared libraries and git (required by in-container
# E2E workflows); excludes gcc/cmake/ninja build toolchains.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      libgomp1 \
      libstdc++6 && \
    rm -rf /var/lib/apt/lists/*

# Conditional Kubernetes/GKE CLI tools (installed in runtime stage so binaries
# under /usr persist into the final image).
ARG INSTALL_K8S_TOOLS=false
ARG K9S_VERSION=v0.60.0
RUN if [ "$INSTALL_K8S_TOOLS" = "true" ]; then \
      set -eu && \
      apt-get update && \
      apt-get install -y --no-install-recommends vim lsof procps apt-transport-https ca-certificates gnupg && \
      (echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | tee -a /etc/apt/sources.list.d/google-cloud-sdk.list) && \
      (curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | gpg --batch --yes --no-tty --dearmor -o /usr/share/keyrings/cloud.google.gpg) && \
      apt-get update && apt-get install -y --no-install-recommends google-cloud-cli google-cloud-cli-gke-gcloud-auth-plugin kubectl && \
      arch="$(dpkg --print-architecture)" && \
      case "${arch}" in \
        amd64) k9s_sha="5a85507b091a02d5891c90c2265d94f3ceb87b37bd9104f463fb919e7d71c53d" ;; \
        arm64) k9s_sha="02f77292730706f30448a7ed30024558505b889a8d04d0a33fbb89ee9a1d3acc" ;; \
        *) echo "Unsupported architecture for k9s: ${arch}" >&2; exit 1 ;; \
      esac && \
      curl -fsSL "https://github.com/derailed/k9s/releases/download/${K9S_VERSION}/k9s_Linux_${arch}.tar.gz" -o /tmp/k9s.tar.gz && \
      echo "${k9s_sha}  /tmp/k9s.tar.gz" | sha256sum -c - && \
      tar -xzf /tmp/k9s.tar.gz -C /usr/local/bin k9s && \
      rm -f /tmp/k9s.tar.gz && \
      rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /app

# Copy squashed virtual environment from deps-builder (eliminating all
# overwritten files and download caches, and avoiding a 5 GB re-copy on .cc
# edits), then copy Python sources and overlay freshly compiled .so / pb2
# artifacts last so compiled outputs always remain authoritative.
COPY --from=deps-builder /opt/venv /opt/venv
COPY pyproject.toml README.md LICENSE /app/
COPY scripts/ /app/scripts/
COPY tunix/ /app/tunix/
COPY --from=native-builder /native_out/tunix /app/tunix
COPY --from=proto-builder /proto_out/tunix /app/tunix

# Fail-fast verification (portable across legacy Docker and BuildKit):
#  1. Core runtime versions in constraints.txt remain unchanged.
#  2. Every C++ extension (*.cc) and deployment proto (*.proto) in /app/tunix
#     has its compiled .so / _pb2.py artifact, and every generated proto module
#     imports cleanly against /opt/venv's runtime protobuf/grpcio versions.
RUN python -c '\
import importlib, importlib.metadata as m, pathlib; \
bad = [(p, v, m.version(p)) for p, v in (l.strip().split("==") for l in open("/opt/venv/constraints.txt")) if m.version(p) != v]; \
assert not bad, f"Core runtime constraints drifted: {bad}"; \
root = pathlib.Path("/app/tunix"); \
missing_so = [str(cc.relative_to(root)) for cc in sorted(root.rglob("*.cc")) if not list(cc.parent.glob(f"{cc.stem}*.so"))]; \
assert not missing_so, f"C++ extension(s) missing compiled .so (add to native-builder): {missing_so}"; \
protos = sorted((root / "deployment").rglob("*.proto")); \
missing_pb = [str(p.relative_to(root)) for p in protos if not (p.with_name(f"{p.stem}_pb2.py").exists() and p.with_name(f"{p.stem}_pb2_grpc.py").exists())]; \
assert not missing_pb, f"Proto(s) missing generated _pb2.py (add to proto-builder): {missing_pb}"; \
[importlib.import_module("tunix." + ".".join(p.relative_to(root).with_suffix("").parts) + sfx) for p in protos for sfx in ("_pb2", "_pb2_grpc")]'

CMD ["bash"]
