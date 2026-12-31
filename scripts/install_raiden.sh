#!/bin/bash

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Installs Raiden / TPU Sync, the native TPU weight-synchronization library.
#
# Resolution order:
#   1. A locally built wheel in $RAIDEN_WHEEL_DIR (see build_raiden_wheel.sh).
#   2. The wheel pinned below.
#
# Pinning an immutable direct URL with a SHA-256 checksum (rather than a package
# name in requirements/) is deliberate. A package named `tpu-raiden-jax` exists
# on public PyPI and is malicious: a dependency confusion implant that
# exfiltrates environment variables on import. Resolving by name with
# `--extra-index-url` lets pip prefer that copy whenever it advertises a higher
# version. A direct URL with SHA-256 verification never consults a package index
# at all.
#
# Going forward, pin wheels published to public PyPI
# (https://pypi.org/project/tpu-sync-jax/) via their immutable
# files.pythonhosted.org URL and matching SHA-256 so external contributors and
# CI can install without private GCS credentials. Overriding RAIDEN_WHEEL_URL
# with a GCS URL (`https://storage.googleapis.com/...` or `gs://...`) remains
# supported for internal or pre-release wheels.
#
# Upstream renamed the project: the wheel is `tpu_sync_jax` (imported as
# `tpu_sync`), formerly `tpu_raiden_jax`. See https://github.com/google/tpu-sync
# The wheel is cp312-only and therefore requires Python 3.12.

set -euo pipefail

RAIDEN_WHEEL_URL=${RAIDEN_WHEEL_URL:-"https://files.pythonhosted.org/packages/82/7c/1fcb24025301c5c595141438e8ee135e2ee53ca8ba38f2f1027e4bf34a91/tpu_sync_jax-0.1.2.dev20261223081447-cp312-cp312-manylinux_2_31_x86_64.whl"}
RAIDEN_WHEEL_SHA256=${RAIDEN_WHEEL_SHA256:-"bf08cf95873341745eaa8bde48f8dc94e599eeb2ba328cdfe293b7fa9d03926c"}

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RAIDEN_WHEEL_DIR=${RAIDEN_WHEEL_DIR:-"${ROOT_DIR}/raiden_wheels"}
PYTHON_BIN=$(command -v python3)
# CI and Tunix Dockerfiles provide uv; fall back to pip for local environments without it.
if command -v uv >/dev/null 2>&1; then
  PIP=(uv pip install --python "${PYTHON_BIN}")
else
  PIP=("${PYTHON_BIN}" -m pip install)
fi
PIP_INSTALL=("${PIP[@]}" --force-reinstall --no-deps)

# Raiden is imported at module scope by the trainer, the rollout, and the
# orchestrator. If it is missing, weight sync silently no-ops and only surfaces
# much later as a confusing transfer failure, so assert the import every time.
verify_install() {
  python3 -c "import tpu_sync; from tpu_sync.api.jax.weight_synchronizer import WeightSynchronizer; from tpu_sync.frameworks.jax import weight_synchronizer_ffi as ffi; assert getattr(ffi, 'ENDPOINTS_API_VERSION', None) == 1, 'Incompatible tpu_sync wheel: expected weight_synchronizer_ffi.ENDPOINTS_API_VERSION == 1'; assert hasattr(WeightSynchronizer, 'unbind_weights'), 'Incompatible tpu_sync wheel: expected WeightSynchronizer.unbind_weights'"
  echo "Raiden (tpu_sync) installed."
}

compile_protos() {
  local proto_dir="${ROOT_DIR}/tunix/deployment"
  if [[ ! -d "${proto_dir}" ]]; then
    proto_dir="${ROOT_DIR}/../tunix/deployment"
  fi
  if [[ ! -d "${proto_dir}" ]]; then
    echo "Skipping distributed protobuf compilation (source directory not present yet)."
    return 0
  fi

  echo "Compiling distributed runtime gRPC protobuf definitions..."
  "${PIP[@]}" grpcio-tools
  local base_dir
  base_dir=$(cd "${proto_dir}/../.." && pwd)

  (
    cd "${base_dir}"
    find tunix/deployment -name "*.proto" -exec \
      python3 -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. {} +
  )
  python3 -c "import tunix.deployment.runtime.discovery.discovery_service_pb2"
  echo "Distributed protobuf definitions compiled and verified."
}

# A locally built wheel wins, so the developer workflow never touches the
# network. build_raiden_wheel.sh produces these.
if compgen -G "${RAIDEN_WHEEL_DIR}/*.whl" >/dev/null; then
  echo "Installing locally built Raiden wheel(s) from ${RAIDEN_WHEEL_DIR}:"
  ls -1 "${RAIDEN_WHEEL_DIR}"/*.whl
  "${PIP_INSTALL[@]}" "${RAIDEN_WHEEL_DIR}"/*.whl
  verify_install
  compile_protos
  exit 0
fi

WHEEL_NAME=$(basename "${RAIDEN_WHEEL_URL%%[?#]*}")
DEST_DIR=$(mktemp -d)
trap 'rm -rf "${DEST_DIR}"' EXIT
DEST="${DEST_DIR}/${WHEEL_NAME}"

echo "Installing pinned Raiden wheel:"
echo "  wheel:  ${WHEEL_NAME}"
echo "  sha256: ${RAIDEN_WHEEL_SHA256}"

is_gcs_url() {
  [[ "${1}" == gs://* || "${1}" == https://storage.googleapis.com/* ]]
}

fetch_wheel() {
  if ! is_gcs_url "${RAIDEN_WHEEL_URL}"; then
    echo "Fetching wheel from ${RAIDEN_WHEEL_URL}..."
    curl -fsSL --proto '=https' --proto-redir '=https' -o "${DEST}" -- "${RAIDEN_WHEEL_URL}"
    return $?
  fi

  local gcs_uri="${RAIDEN_WHEEL_URL}"
  if [[ "${gcs_uri}" == https://storage.googleapis.com/* ]]; then
    gcs_uri="gs://${gcs_uri#https://storage.googleapis.com/}"
  fi
  local https_url="https://storage.googleapis.com/${gcs_uri#gs://}"

  if command -v gcloud >/dev/null 2>&1; then
    echo "Fetching with gcloud from ${gcs_uri}..."
    gcloud storage cp "${gcs_uri}" "${DEST}" && return 0
  fi

  if command -v gsutil >/dev/null 2>&1; then
    echo "Fetching with gsutil from ${gcs_uri}..."
    gsutil cp "${gcs_uri}" "${DEST}" && return 0
  fi

  local token sa_email
  sa_email=$(curl -fsS -H "Metadata-Flavor: Google" --max-time 5 \
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email" \
    2>/dev/null) || sa_email="unknown"

  token=$(curl -fsS -H "Metadata-Flavor: Google" --max-time 5 \
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token" \
    2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['access_token'])" \
    2>/dev/null) || token=""

  if [[ -n "${token}" ]]; then
    echo "Fetching with an ambient GCE service-account token (${sa_email})..."
    curl -fsSL --proto '=https' --proto-redir '=https' -H "Authorization: Bearer ${token}" -o "${DEST}" -- "${https_url}" && return 0
  fi

  echo "Fetching unauthenticated..."
  curl -fsSL --proto '=https' --proto-redir '=https' -o "${DEST}" -- "${https_url}"
}

if ! fetch_wheel; then
  if is_gcs_url "${RAIDEN_WHEEL_URL}"; then
    cat >&2 <<EOF

Error: could not download the pinned Raiden wheel.
  ${RAIDEN_WHEEL_URL}

That bucket enforces public access prevention, so the download needs Google
Cloud credentials with read access to it. Either:

  * run 'gcloud auth application-default login' (or use a machine whose
    service account has roles/storage.objectViewer on the bucket), or
  * build the wheel from source and drop it in ${RAIDEN_WHEEL_DIR}:
        bash scripts/build_raiden_wheel.sh
EOF
  else
    cat >&2 <<EOF

Error: could not download the pinned Raiden wheel.
  ${RAIDEN_WHEEL_URL}

Check network connectivity and the URL, or build the wheel from source and
drop it in ${RAIDEN_WHEEL_DIR}:
  bash scripts/build_raiden_wheel.sh
EOF
  fi
  exit 1
fi

echo "${RAIDEN_WHEEL_SHA256}  ${DEST}" | sha256sum -c -

"${PIP_INSTALL[@]}" "${DEST}"
verify_install
compile_protos
