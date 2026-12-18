#!/bin/bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Minimal GKE launcher for the standalone disaggregated RL driver.
# Deploys 2 JobSets: `<RUN_ID>-drv` (driver + Pathways trainer) and
# `<RUN_ID>-roll` (N vLLM rollout replicas), plus a per-run RPC auth Secret.
#
# Required env vars for real `start` (optional under `--dry-run`):
#   TUNIX_IMAGE            Digest-pinned Tunix/vLLM image (@sha256:...)
#   PATHWAYS_SERVER_IMAGE  Digest-pinned Pathways server image (@sha256:...)
#   PATHWAYS_PROXY_IMAGE   Digest-pinned Pathways proxy image (@sha256:...)
#   GCS_BUCKET             GCS bucket URI (gs://...) for staging & overlays
#
# Usage:
#   bash launch.sh start --recipe=qwen3_0.6b_openmath_v5p.yaml --run-id=my-sa-06b [--dry-run] [--set key=val ...]
#   bash launch.sh stop  --run-id=my-sa-06b
#   bash launch.sh status --run-id=my-sa-06b

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ACTION="${1:-}"
shift || true

RECIPE="qwen3_0.6b_openmath_v5p.yaml"
RUN_ID="${USER:-tunix}-sa-rl"
NAMESPACE="${NAMESPACE:-default}"
KUEUE_QUEUE_NAME="${KUEUE_QUEUE_NAME:-multislice-queue}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-xpk-sa}"
PRIORITY_CLASS="${PRIORITY_CLASS:-medium}"
TPU_ACCELERATOR="${TPU_ACCELERATOR:-tpu-v5p-slice}"
PW_INSTANCE_TYPE="${PW_INSTANCE_TYPE:-tpuv5}"
TRAINER_TPU_TOPOLOGY="${TRAINER_TPU_TOPOLOGY:-}"
TRAINER_NUM_HOSTS="${TRAINER_NUM_HOSTS:-}"
ROLLOUT_TPU_TOPOLOGY="${ROLLOUT_TPU_TOPOLOGY:-2x2x1}"
ROLLOUT_REPLICAS="${ROLLOUT_REPLICAS:-}"
ROLLOUT_PORT="${ROLLOUT_PORT:-20001}"
TUNIX_IMAGE="${TUNIX_IMAGE:-}"
PATHWAYS_SERVER_IMAGE="${PATHWAYS_SERVER_IMAGE:-}"
PATHWAYS_PROXY_IMAGE="${PATHWAYS_PROXY_IMAGE:-}"
GCS_BUCKET="${GCS_BUCKET:-}"
DRIVER_MEMORY_REQUEST="${DRIVER_MEMORY_REQUEST:-64G}"
DRIVER_MEMORY_LIMIT="${DRIVER_MEMORY_LIMIT:-200G}"
PATHWAYS_SERVER_MEMORY_REQUEST="${PATHWAYS_SERVER_MEMORY_REQUEST:-100G}"
IMAGE_REWRITE_PREFIX="${IMAGE_REWRITE_PREFIX:-}"
OPENHANDS_SERVER_IMAGE="${OPENHANDS_SERVER_IMAGE:-}"
WANDB_SECRET_NAME="${WANDB_SECRET_NAME:-wandb-api-key}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
RPC_AUTH_SECRET_NAME="${RPC_AUTH_SECRET_NAME:-}"
DRY_RUN=false
EXTRA_SETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --recipe=*) RECIPE="${1#*=}" ;;
    --run-id=*) RUN_ID="${1#*=}" ;;
    --namespace=*) NAMESPACE="${1#*=}" ;;
    --trainer-topology=*) TRAINER_TPU_TOPOLOGY="${1#*=}" ;;
    --trainer-hosts=*) TRAINER_NUM_HOSTS="${1#*=}" ;;
    --rollout-replicas=*) ROLLOUT_REPLICAS="${1#*=}" ;;
    --image=*) TUNIX_IMAGE="${1#*=}" ;;
    --gcs-bucket=*) GCS_BUCKET="${1#*=}" ;;
    --dry-run) DRY_RUN=true ;;
    --set=*) EXTRA_SETS+=("--set=${1#*=}") ;;
    --set) shift; EXTRA_SETS+=("--set=$1") ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
  shift
done

_validate_k8s_name() {
  local label="$1"
  local value="$2"
  if [[ ! "${value}" =~ ^[a-z0-9]([a-z0-9.-]*[a-z0-9])?$ ]]; then
    echo "Invalid Kubernetes name for ${label}: '${value}'" >&2
    exit 1
  fi
}

_validate_uint() {
  local label="$1"
  local value="$2"
  if [[ ! "${value}" =~ ^[0-9]+$ ]] || (( value <= 0 )); then
    echo "Invalid positive integer for ${label}: '${value}'" >&2
    exit 1
  fi
}

_validate_topology() {
  local label="$1"
  local value="$2"
  if [[ ! "${value}" =~ ^[0-9]+x[0-9]+x[0-9]+$ ]]; then
    echo "Invalid TPU topology for ${label}: '${value}'" >&2
    exit 1
  fi
}

_validate_safe_scalar() {
  local label="$1"
  local value="$2"
  if [[ "${value}" == *$'\n'* || "${value}" == *$'\r'* || "${value}" == *'"'* || "${value}" == *'\\'* ]]; then
    echo "Disallowed control/quote character in ${label}." >&2
    exit 1
  fi
}

_validate_k8s_name "RUN_ID" "${RUN_ID}"
_validate_k8s_name "NAMESPACE" "${NAMESPACE}"

DRIVER_JOBSET_NAME="${RUN_ID}-drv"
ROLLOUT_JOBSET_NAME="${RUN_ID}-roll"
: "${RPC_AUTH_SECRET_NAME:=${RUN_ID}-rpc-auth}"

if [[ "${ACTION}" == "stop" ]]; then
  _validate_k8s_name "RPC_AUTH_SECRET_NAME" "${RPC_AUTH_SECRET_NAME}"
  kubectl -n "${NAMESPACE}" delete jobset "${DRIVER_JOBSET_NAME}" "${ROLLOUT_JOBSET_NAME}" --ignore-not-found
  kubectl -n "${NAMESPACE}" delete secret "${RPC_AUTH_SECRET_NAME}" --ignore-not-found
  exit 0
fi

if [[ "${ACTION}" == "status" ]]; then
  kubectl -n "${NAMESPACE}" get jobsets "${DRIVER_JOBSET_NAME}" "${ROLLOUT_JOBSET_NAME}" 2>&1 || true
  kubectl -n "${NAMESPACE}" get pods -l "jobset.sigs.k8s.io/jobset-name in (${DRIVER_JOBSET_NAME},${ROLLOUT_JOBSET_NAME})" -o wide 2>&1 || true
  exit 0
fi

if [[ "${ACTION}" != "start" ]]; then
  echo "Usage: $0 {start|stop|status} [options]" >&2
  exit 1
fi

if [[ "${DRY_RUN}" == "true" ]]; then
  : "${TUNIX_IMAGE:=gcr.io/PROJECT/tunix@sha256:REPLACE_WITH_DIGEST}"
  : "${PATHWAYS_SERVER_IMAGE:=us-docker.pkg.dev/PROJECT/pathways/server@sha256:REPLACE_WITH_DIGEST}"
  : "${PATHWAYS_PROXY_IMAGE:=us-docker.pkg.dev/PROJECT/pathways/proxy@sha256:REPLACE_WITH_DIGEST}"
  : "${GCS_BUCKET:=gs://YOUR_GCS_BUCKET}"
else
  for req_var in TUNIX_IMAGE PATHWAYS_SERVER_IMAGE PATHWAYS_PROXY_IMAGE GCS_BUCKET; do
    if [[ -z "${!req_var}" ]]; then
      echo "Missing required environment variable: ${req_var}" >&2
      exit 1
    fi
  done
fi

RECIPE_PATH="${RECIPE}"
[[ -f "${RECIPE_PATH}" ]] || RECIPE_PATH="${DIR}/recipes/${RECIPE}"
[[ -f "${RECIPE_PATH}" ]] || { echo "Recipe not found: ${RECIPE}" >&2; exit 1; }

# Recipe-specific defaults when not explicitly overridden.
if [[ "$(basename "${RECIPE_PATH}")" == *"35b"* ]]; then
  : "${TRAINER_TPU_TOPOLOGY:=4x4x4}"
  : "${TRAINER_NUM_HOSTS:=16}"
  : "${ROLLOUT_REPLICAS:=16}"
  DRIVER_MEMORY_REQUEST="200G"
  DRIVER_MEMORY_LIMIT="260G"
else
  : "${TRAINER_TPU_TOPOLOGY:=2x2x1}"
  : "${TRAINER_NUM_HOSTS:=1}"
  : "${ROLLOUT_REPLICAS:=1}"
fi

_validate_k8s_name "KUEUE_QUEUE_NAME" "${KUEUE_QUEUE_NAME}"
_validate_k8s_name "SERVICE_ACCOUNT" "${SERVICE_ACCOUNT}"
_validate_k8s_name "PRIORITY_CLASS" "${PRIORITY_CLASS}"
_validate_k8s_name "WANDB_SECRET_NAME" "${WANDB_SECRET_NAME}"
_validate_k8s_name "RPC_AUTH_SECRET_NAME" "${RPC_AUTH_SECRET_NAME}"
_validate_k8s_name "TPU_ACCELERATOR" "${TPU_ACCELERATOR}"
_validate_k8s_name "PW_INSTANCE_TYPE" "${PW_INSTANCE_TYPE}"
_validate_topology "TRAINER_TPU_TOPOLOGY" "${TRAINER_TPU_TOPOLOGY}"
_validate_topology "ROLLOUT_TPU_TOPOLOGY" "${ROLLOUT_TPU_TOPOLOGY}"
_validate_uint "TRAINER_NUM_HOSTS" "${TRAINER_NUM_HOSTS}"
_validate_uint "ROLLOUT_REPLICAS" "${ROLLOUT_REPLICAS}"
_validate_uint "ROLLOUT_PORT" "${ROLLOUT_PORT}"

TRAINER_LIBTPU_FLAGS=(
  --DANGEROUS_tpu_runtime_abi_verification_disabled=true
  --xla_tpu_use_tc_device_shape_on_sc=true
  --xla_sc_disable_megacore_partitioning=true
  --xla_tpu_enable_offloading_gather_to_sparsecore=true
  --xla_tpu_enable_sparse_core_collective_offload_all_gather=true
  --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true
  --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true
  --xla_tpu_enable_sparse_core_reduce_scatter_v2=true
  --xla_tpu_use_single_sparse_core_for_all_gather_offload=true
  --xla_tpu_enable_concurrent_sparse_core_offloading=true
  --xla_tpu_aggressive_opt_barrier_removal=true
  --xla_tpu_scoped_vmem_limit_kib=65536
  --xla_tpu_enable_sublane_major_scaling_bitcast_fusion=false
)
TRAINER_LIBTPU_ARGS="${TRAINER_LIBTPU_FLAGS[*]}"
PATHWAYS_PROXY_EXTRA_ARGS=""
first_xla=true
for flag in "${TRAINER_LIBTPU_FLAGS[@]}"; do
  if [[ "${flag}" == --xla_* ]]; then
    if [[ "${first_xla}" == "true" ]]; then
      PATHWAYS_PROXY_EXTRA_ARGS="- ${flag}"
      first_xla=false
    else
      PATHWAYS_PROXY_EXTRA_ARGS+=$'\n              - '"${flag}"
    fi
  fi
done
ROLLOUT_LIBTPU_ARGS="--xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false --xla_tpu_check_legacy_constraints_in_reduce_scatter_legalizer=false"

GCS_BUCKET="${GCS_BUCKET%/}"
OVERLAY_GCS="${GCS_BUCKET}/code_overlays/standalone_rl/${RUN_ID}/standalone_rl.tar.gz"
GCS_SCRATCH_LOCATION="${GCS_BUCKET}/pathways-staging/${RUN_ID}"
CONFIG_PATH_IN_POD="/tmp/standalone_rl_cfg/$(basename "${RECIPE_PATH}")"

EXTRA_SET_ARGS=""
for s in "${EXTRA_SETS[@]}"; do
  if [[ "${s}" == *$'\n'* || "${s}" == *$'\r'* ]]; then
    echo "Disallowed newline in --set argument." >&2
    exit 1
  fi
  EXTRA_SET_ARGS+=" $(printf '%q' "${s}")"
done

RENDERED_DIR="$(mktemp -d)"
trap 'rm -rf "${RENDERED_DIR}"' EXIT

TARBALL="${RENDERED_DIR}/standalone_rl.tar.gz"
if [[ "${DRY_RUN}" == "true" ]]; then
  OVERLAY_SHA256="0000000000000000000000000000000000000000000000000000000000000000"
else
  tar -czf "${TARBALL}" -C "${DIR}" \
    __init__.py rpc.py config.py weight_sync.py rollout_server.py driver.py recipes
  OVERLAY_SHA256="$(sha256sum "${TARBALL}" | awk '{print $1}')"
fi

for scalar_var in \
    TUNIX_IMAGE PATHWAYS_SERVER_IMAGE PATHWAYS_PROXY_IMAGE \
    GCS_SCRATCH_LOCATION OVERLAY_GCS OVERLAY_SHA256 CONFIG_PATH_IN_POD \
    DRIVER_MEMORY_REQUEST DRIVER_MEMORY_LIMIT PATHWAYS_SERVER_MEMORY_REQUEST \
    TRAINER_LIBTPU_ARGS ROLLOUT_LIBTPU_ARGS WANDB_ENTITY \
    IMAGE_REWRITE_PREFIX OPENHANDS_SERVER_IMAGE; do
  _validate_safe_scalar "${scalar_var}" "${!scalar_var}"
done

PW_NODE_AFFINITY=""
if (( TRAINER_NUM_HOSTS > 1 )); then
  PW_NODE_AFFINITY="affinity:
              podAffinity:
                requiredDuringSchedulingIgnoredDuringExecution:
                - topologyKey: cloud.google.com/gke-nodepool
                  labelSelector:
                    matchExpressions:
                    - key: jobset.sigs.k8s.io/jobset-name
                      operator: In
                      values:
                      - ${DRIVER_JOBSET_NAME}
              podAntiAffinity:
                requiredDuringSchedulingIgnoredDuringExecution:
                - topologyKey: cloud.google.com/gke-nodepool
                  labelSelector:
                    matchExpressions:
                    - key: jobset.sigs.k8s.io/jobset-name
                      operator: Exists
                    - key: jobset.sigs.k8s.io/jobset-name
                      operator: NotIn
                      values:
                      - ${DRIVER_JOBSET_NAME}"
fi

export DRIVER_JOBSET_NAME ROLLOUT_JOBSET_NAME NAMESPACE KUEUE_QUEUE_NAME
export SERVICE_ACCOUNT PRIORITY_CLASS TPU_ACCELERATOR PW_INSTANCE_TYPE
export TRAINER_TPU_TOPOLOGY TRAINER_NUM_HOSTS ROLLOUT_TPU_TOPOLOGY
export ROLLOUT_REPLICAS ROLLOUT_PORT TUNIX_IMAGE PATHWAYS_SERVER_IMAGE
export PATHWAYS_PROXY_IMAGE GCS_SCRATCH_LOCATION DRIVER_MEMORY_REQUEST
export DRIVER_MEMORY_LIMIT PATHWAYS_SERVER_MEMORY_REQUEST PW_NODE_AFFINITY
export TRAINER_LIBTPU_ARGS PATHWAYS_PROXY_EXTRA_ARGS ROLLOUT_LIBTPU_ARGS
export OVERLAY_GCS OVERLAY_SHA256 CONFIG_PATH_IN_POD EXTRA_SET_ARGS
export WANDB_SECRET_NAME WANDB_ENTITY RPC_AUTH_SECRET_NAME
export IMAGE_REWRITE_PREFIX OPENHANDS_SERVER_IMAGE

_render_template() {
  local src="$1"
  local dst="$2"
  awk '
  {
    line = $0
    out = ""
    while (match(line, /\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$\$/)) {
      out = out substr(line, 1, RSTART - 1)
      tok = substr(line, RSTART, RLENGTH)
      if (tok == "$$") {
        out = out "$"
      } else {
        key = substr(tok, 3, length(tok) - 3)
        if (!(key in ENVIRON)) {
          print "Missing template variable: " key > "/dev/stderr"
          exit 1
        }
        out = out ENVIRON[key]
      }
      line = substr(line, RSTART + RLENGTH)
    }
    print out line
  }' "${src}" > "${dst}"
}

_render_template "${DIR}/yamls/driver_pathways.yaml" "${RENDERED_DIR}/driver.yaml"
_render_template "${DIR}/yamls/rollout_tpu.yaml" "${RENDERED_DIR}/rollout.yaml"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "=== ${DRIVER_JOBSET_NAME} ==="
  cat "${RENDERED_DIR}/driver.yaml"
  echo "---"
  echo "=== ${ROLLOUT_JOBSET_NAME} ==="
  cat "${RENDERED_DIR}/rollout.yaml"
  exit 0
fi

RPC_TOKEN="$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')"
kubectl -n "${NAMESPACE}" create secret generic "${RPC_AUTH_SECRET_NAME}" \
  --from-literal="token=${RPC_TOKEN}" --dry-run=client -o yaml | kubectl apply -f -

gcloud storage cp "${TARBALL}" "${OVERLAY_GCS}"

kubectl apply -f "${RENDERED_DIR}/rollout.yaml"
kubectl apply -f "${RENDERED_DIR}/driver.yaml"
echo "Launched ${DRIVER_JOBSET_NAME} and ${ROLLOUT_JOBSET_NAME} in namespace ${NAMESPACE}."
echo "Overlay: ${OVERLAY_GCS} (sha256=${OVERLAY_SHA256})"
