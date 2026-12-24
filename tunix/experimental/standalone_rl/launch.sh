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

# Minimal GKE launcher for standalone RL drivers.
# Modes (`--mode`):
#   raiden (default)       2 JobSets: `<RUN_ID>-drv` (driver + Pathways trainer)
#                          and `<RUN_ID>-roll` (N vLLM rollout replicas), plus a
#                          per-run RPC auth Secret.
#   cerebro-disaggregated  1 JobSet: `<RUN_ID>-drv` (driver + Cerebro controller
#                          + IFRT Proxy sidecar + N uniform TPU worker slices).
#   cerebro-colocated      1 JobSet: `<RUN_ID>-drv` sharing N TPU worker slices
#                          between trainer and rollout with host offload.
#
# Required env vars for real `start` (optional under `--dry-run`):
#   TUNIX_IMAGE            Digest-pinned Tunix/vLLM image (@sha256:...)
#   GCS_BUCKET             GCS bucket URI (gs://...) for staging & overlays
#   Raiden mode:
#     PATHWAYS_SERVER_IMAGE  Digest-pinned Pathways server image (@sha256:...)
#     PATHWAYS_PROXY_IMAGE   Digest-pinned Pathways proxy image (@sha256:...)
#   Cerebro modes:
#     CEREBRO_SERVER_IMAGE   Digest-pinned Cerebro server image (@sha256:...)
#     CEREBRO_PROXY_IMAGE    Digest-pinned Cerebro IFRT Proxy image (@sha256:...)
#
# Usage:
#   bash launch.sh start --recipe=qwen3_0.6b_openmath_v5p.yaml --run-id=my-sa-06b [--mode=raiden|cerebro-disaggregated|cerebro-colocated] [--dry-run] [--set key=val ...]
#   bash launch.sh stop  --run-id=my-sa-06b [--mode=...]
#   bash launch.sh status --run-id=my-sa-06b [--mode=...]

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ACTION="${1:-}"
shift || true

MODE="${MODE:-raiden}"
RECIPE="qwen3_0.6b_openmath_v5p.yaml"
RUN_ID="${USER:-tunix}-sa-rl"
NAMESPACE="${NAMESPACE:-default}"
KUBECTL_CONTEXT="${KUBECTL_CONTEXT:-}"
KUEUE_QUEUE_NAME="${KUEUE_QUEUE_NAME:-multislice-queue}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-xpk-sa}"
PRIORITY_CLASS="${PRIORITY_CLASS:-medium}"
TPU_ACCELERATOR="${TPU_ACCELERATOR:-tpu-v5p-slice}"
TPUS_PER_HOST="${TPUS_PER_HOST:-4}"
PW_INSTANCE_TYPE="${PW_INSTANCE_TYPE:-tpuv5}"
TRAINER_TPU_TOPOLOGY="${TRAINER_TPU_TOPOLOGY:-}"
TRAINER_NUM_HOSTS="${TRAINER_NUM_HOSTS:-}"
ROLLOUT_TPU_TOPOLOGY="${ROLLOUT_TPU_TOPOLOGY:-2x2x1}"
ROLLOUT_NUM_HOSTS="${ROLLOUT_NUM_HOSTS:-1}"
ROLLOUT_REPLICAS="${ROLLOUT_REPLICAS:-}"
ROLLOUT_SLICES="${ROLLOUT_SLICES:-}"
ROLLOUT_PORT="${ROLLOUT_PORT:-20001}"
SLICE_TPU_TOPOLOGY="${SLICE_TPU_TOPOLOGY:-}"
SLICE_NUM_HOSTS="${SLICE_NUM_HOSTS:-}"
NUM_SLICES="${NUM_SLICES:-}"
TRAINER_SLICES="${TRAINER_SLICES:-}"
CEREBRO_EXPECTED_DEVICES="${CEREBRO_EXPECTED_DEVICES:-}"
CEREBRO_ENABLE_XLA_FLAGS="${CEREBRO_ENABLE_XLA_FLAGS:-auto}"
CEREBRO_SERVER_XLA_FLAGS="${CEREBRO_SERVER_XLA_FLAGS:-}"
TUNIX_IMAGE="${TUNIX_IMAGE:-}"
PATHWAYS_SERVER_IMAGE="${PATHWAYS_SERVER_IMAGE:-}"
PATHWAYS_PROXY_IMAGE="${PATHWAYS_PROXY_IMAGE:-}"
CEREBRO_SERVER_IMAGE="${CEREBRO_SERVER_IMAGE:-}"
CEREBRO_PROXY_IMAGE="${CEREBRO_PROXY_IMAGE:-}"
GCS_BUCKET="${GCS_BUCKET:-}"
DRIVER_MEMORY_REQUEST="${DRIVER_MEMORY_REQUEST:-64G}"
DRIVER_MEMORY_LIMIT="${DRIVER_MEMORY_LIMIT:-200G}"
PATHWAYS_SERVER_MEMORY_REQUEST="${PATHWAYS_SERVER_MEMORY_REQUEST:-100G}"
IMAGE_REWRITE_PREFIX="${IMAGE_REWRITE_PREFIX:-}"
OPENHANDS_SERVER_IMAGE="${OPENHANDS_SERVER_IMAGE:-}"
WANDB_SECRET_NAME="${WANDB_SECRET_NAME:-wandb-api-key}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
RPC_AUTH_SECRET_NAME="${RPC_AUTH_SECRET_NAME:-}"
INSECURE_PROXY=false
DRY_RUN=false
EXTRA_SETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode=*) MODE="${1#*=}" ;;
    --recipe=*) RECIPE="${1#*=}" ;;
    --run-id=*) RUN_ID="${1#*=}" ;;
    --namespace=*) NAMESPACE="${1#*=}" ;;
    --trainer-topology=*) TRAINER_TPU_TOPOLOGY="${1#*=}" ;;
    --trainer-hosts=*) TRAINER_NUM_HOSTS="${1#*=}" ;;
    --rollout-topology=*) ROLLOUT_TPU_TOPOLOGY="${1#*=}" ;;
    --rollout-hosts=*) ROLLOUT_NUM_HOSTS="${1#*=}" ;;
    --rollout-replicas=*) ROLLOUT_REPLICAS="${1#*=}" ;;
    --rollout-slices=*) ROLLOUT_SLICES="${1#*=}" ;;
    --slice-topology=*) SLICE_TPU_TOPOLOGY="${1#*=}" ;;
    --slice-hosts=*) SLICE_NUM_HOSTS="${1#*=}" ;;
    --num-slices=*) NUM_SLICES="${1#*=}" ;;
    --trainer-slices=*) TRAINER_SLICES="${1#*=}" ;;
    --image=*) TUNIX_IMAGE="${1#*=}" ;;
    --gcs-bucket=*) GCS_BUCKET="${1#*=}" ;;
    --insecure-proxy) INSECURE_PROXY=true ;;
    --dry-run) DRY_RUN=true ;;
    --set=*) EXTRA_SETS+=("--set=${1#*=}") ;;
    --set) shift; EXTRA_SETS+=("--set=$1") ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
  shift
done

case "${MODE}" in
  raiden|cerebro-disaggregated|cerebro-colocated) ;;
  *)
    echo "Invalid --mode '${MODE}': expected raiden, cerebro-disaggregated, or cerebro-colocated." >&2
    exit 1
    ;;
esac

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

_kubectl() {
  if [[ -n "${KUBECTL_CONTEXT}" ]]; then
    kubectl --context="${KUBECTL_CONTEXT}" -n "${NAMESPACE}" "$@"
  else
    kubectl -n "${NAMESPACE}" "$@"
  fi
}

DRIVER_JOBSET_NAME="${RUN_ID}-drv"
ROLLOUT_JOBSET_NAME="${RUN_ID}-roll"
: "${RPC_AUTH_SECRET_NAME:=${RUN_ID}-rpc-auth}"

if [[ "${ACTION}" == "stop" ]]; then
  if [[ "${MODE}" == "raiden" ]]; then
    _validate_k8s_name "RPC_AUTH_SECRET_NAME" "${RPC_AUTH_SECRET_NAME}"
    _kubectl delete jobset "${DRIVER_JOBSET_NAME}" "${ROLLOUT_JOBSET_NAME}" --ignore-not-found
    _kubectl delete secret "${RPC_AUTH_SECRET_NAME}" --ignore-not-found
  else
    _kubectl delete jobset "${DRIVER_JOBSET_NAME}" --ignore-not-found
  fi
  exit 0
fi

if [[ "${ACTION}" == "status" ]]; then
  if [[ "${MODE}" == "raiden" ]]; then
    _kubectl get jobsets "${DRIVER_JOBSET_NAME}" "${ROLLOUT_JOBSET_NAME}" 2>&1 || true
    _kubectl get pods -l "jobset.sigs.k8s.io/jobset-name in (${DRIVER_JOBSET_NAME},${ROLLOUT_JOBSET_NAME})" -o wide 2>&1 || true
  else
    _kubectl get jobsets "${DRIVER_JOBSET_NAME}" 2>&1 || true
    _kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${DRIVER_JOBSET_NAME}" -o wide 2>&1 || true
  fi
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
  : "${CEREBRO_SERVER_IMAGE:=us-docker.pkg.dev/PROJECT/cerebro/server@sha256:REPLACE_WITH_DIGEST}"
  : "${CEREBRO_PROXY_IMAGE:=us-docker.pkg.dev/PROJECT/cerebro/proxy@sha256:REPLACE_WITH_DIGEST}"
  : "${GCS_BUCKET:=gs://YOUR_GCS_BUCKET}"
else
  if [[ "${MODE}" == "raiden" ]]; then
    REQUIRED_VARS=(TUNIX_IMAGE PATHWAYS_SERVER_IMAGE PATHWAYS_PROXY_IMAGE GCS_BUCKET)
  else
    REQUIRED_VARS=(TUNIX_IMAGE CEREBRO_SERVER_IMAGE CEREBRO_PROXY_IMAGE GCS_BUCKET)
  fi
  for req_var in "${REQUIRED_VARS[@]}"; do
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
_validate_uint "ROLLOUT_NUM_HOSTS" "${ROLLOUT_NUM_HOSTS}"
_validate_uint "ROLLOUT_REPLICAS" "${ROLLOUT_REPLICAS}"
_validate_uint "ROLLOUT_PORT" "${ROLLOUT_PORT}"
_validate_uint "TPUS_PER_HOST" "${TPUS_PER_HOST}"

DRIVER_MODULE=""
DRIVER_MODE_ARGS=""
CEREBRO_HETEROGENEOUS=false
CEREBRO_PROC_TPU_TOPOLOGY=""
CEREBRO_PROC_TARGET_JOB="tpu-node"
CEREBRO_PROXY_XLA_ARGS="              # No extra proxy XLA flags."
CEREBRO_SERVER_XLA_ARGS="              # No extra server XLA flags."
CEREBRO_WORKER_REPLICATED_JOBS=""
CEREBRO_PROXY_INSECURE_ENV="              # ALTS is used by default for IFRT Proxy gRPC."
if [[ "${MODE}" != "raiden" ]]; then
  EXPLICIT_SLICE=false
  if [[ -n "${SLICE_TPU_TOPOLOGY}" || -n "${SLICE_NUM_HOSTS}" || -n "${NUM_SLICES}" ]]; then
    EXPLICIT_SLICE=true
  fi
  if [[ "${MODE}" == "cerebro-disaggregated" && "${EXPLICIT_SLICE}" == "false" ]] \
      && [[ "${TRAINER_TPU_TOPOLOGY}" != "${ROLLOUT_TPU_TOPOLOGY}" || "${TRAINER_NUM_HOSTS}" != "${ROLLOUT_NUM_HOSTS}" ]]; then
    CEREBRO_HETEROGENEOUS=true
    : "${TRAINER_SLICES:=1}"
    : "${ROLLOUT_SLICES:=${ROLLOUT_REPLICAS}}"
    _validate_uint "TRAINER_SLICES" "${TRAINER_SLICES}"
    _validate_uint "ROLLOUT_SLICES" "${ROLLOUT_SLICES}"
    SLICE_TPU_TOPOLOGY="${TRAINER_TPU_TOPOLOGY}"
    SLICE_NUM_HOSTS="${TRAINER_NUM_HOSTS}"
    NUM_SLICES=$((TRAINER_SLICES + ROLLOUT_SLICES))
    CEREBRO_PROC_TPU_TOPOLOGY="${TRAINER_TPU_TOPOLOGY}"
    CEREBRO_PROC_TARGET_JOB="trainer-node"
    DRIVER_MODULE="tunix.experimental.standalone_rl.cerebro_driver"
    DRIVER_MODE_ARGS="--trainer_slices=${TRAINER_SLICES} --set=weight_sync.mode=cerebro"
    : "${CEREBRO_EXPECTED_DEVICES:=$((TRAINER_SLICES * TRAINER_NUM_HOSTS * TPUS_PER_HOST + ROLLOUT_SLICES * ROLLOUT_NUM_HOSTS * TPUS_PER_HOST))}"
  else
    : "${SLICE_TPU_TOPOLOGY:=${TRAINER_TPU_TOPOLOGY}}"
    : "${SLICE_NUM_HOSTS:=${TRAINER_NUM_HOSTS}}"
    _validate_topology "SLICE_TPU_TOPOLOGY" "${SLICE_TPU_TOPOLOGY}"
    _validate_uint "SLICE_NUM_HOSTS" "${SLICE_NUM_HOSTS}"
    if [[ "${MODE}" == "cerebro-disaggregated" ]]; then
      : "${TRAINER_SLICES:=1}"
      : "${NUM_SLICES:=$((TRAINER_SLICES + ROLLOUT_REPLICAS))}"
      _validate_uint "TRAINER_SLICES" "${TRAINER_SLICES}"
      _validate_uint "NUM_SLICES" "${NUM_SLICES}"
      if (( TRAINER_SLICES >= NUM_SLICES )); then
        echo "cerebro-disaggregated requires TRAINER_SLICES (${TRAINER_SLICES}) < NUM_SLICES (${NUM_SLICES})." >&2
        exit 1
      fi
      DRIVER_MODULE="tunix.experimental.standalone_rl.cerebro_driver"
      DRIVER_MODE_ARGS="--trainer_slices=${TRAINER_SLICES} --set=weight_sync.mode=cerebro"
    else
      : "${NUM_SLICES:=1}"
      _validate_uint "NUM_SLICES" "${NUM_SLICES}"
      DRIVER_MODULE="tunix.experimental.standalone_rl.cerebro_colocated_driver"
      DRIVER_MODE_ARGS="--num_slices=${NUM_SLICES} --set=weight_sync.mode=cerebro --set=weight_sync.in_flight_weight_updates=false --set=algo.off_policy_steps=0"
    fi
    CEREBRO_PROC_TPU_TOPOLOGY="${SLICE_TPU_TOPOLOGY}"
    CEREBRO_PROC_TARGET_JOB="tpu-node"
    : "${CEREBRO_EXPECTED_DEVICES:=$((NUM_SLICES * SLICE_NUM_HOSTS * TPUS_PER_HOST))}"
  fi
  _validate_uint "CEREBRO_EXPECTED_DEVICES" "${CEREBRO_EXPECTED_DEVICES}"
  if [[ "${INSECURE_PROXY}" == "true" ]]; then
    CEREBRO_PROXY_INSECURE_ENV="              - name: IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS"$'\n'"                value: \"true\""
  fi
fi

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
    __init__.py rpc.py config.py weight_sync.py rollout_server.py driver.py \
    cerebro_runtime.py cerebro_driver.py cerebro_colocated_driver.py recipes
  OVERLAY_SHA256="$(sha256sum "${TARBALL}" | awk '{print $1}')"
fi

for scalar_var in \
    TUNIX_IMAGE PATHWAYS_SERVER_IMAGE PATHWAYS_PROXY_IMAGE \
    CEREBRO_SERVER_IMAGE CEREBRO_PROXY_IMAGE \
    GCS_SCRATCH_LOCATION OVERLAY_GCS OVERLAY_SHA256 CONFIG_PATH_IN_POD \
    DRIVER_MEMORY_REQUEST DRIVER_MEMORY_LIMIT PATHWAYS_SERVER_MEMORY_REQUEST \
    TRAINER_LIBTPU_ARGS ROLLOUT_LIBTPU_ARGS WANDB_ENTITY \
    IMAGE_REWRITE_PREFIX OPENHANDS_SERVER_IMAGE \
    DRIVER_MODULE DRIVER_MODE_ARGS; do
  _validate_safe_scalar "${scalar_var}" "${!scalar_var}"
done

PW_NODE_AFFINITY=""
AFFINITY_HOSTS="${TRAINER_NUM_HOSTS}"
if [[ "${MODE}" != "raiden" ]]; then
  if (( NUM_SLICES == 1 )); then
    AFFINITY_HOSTS="${SLICE_NUM_HOSTS}"
  else
    AFFINITY_HOSTS=1
  fi
fi
if (( AFFINITY_HOSTS > 1 )); then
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

if [[ "${MODE}" != "raiden" ]]; then
  _enable_xla="${CEREBRO_ENABLE_XLA_FLAGS}"
  if [[ "${_enable_xla}" == "auto" ]]; then
    if [[ "$(basename "${RECIPE_PATH}")" == *"35b"* ]]; then
      _enable_xla="true"
    else
      _enable_xla="false"
    fi
  fi
  if [[ -n "${CEREBRO_SERVER_XLA_FLAGS}" ]]; then
    CEREBRO_SERVER_XLA_ARGS=""
    for flag in ${CEREBRO_SERVER_XLA_FLAGS}; do
      _validate_safe_scalar "CEREBRO_SERVER_XLA_FLAGS" "${flag}"
      CEREBRO_SERVER_XLA_ARGS+="${CEREBRO_SERVER_XLA_ARGS:+$'\n'}              - ${flag}"
    done
  fi
  if [[ "${_enable_xla}" == "true" ]]; then
    _proxy_lines=""
    for flag in "${TRAINER_LIBTPU_FLAGS[@]}"; do
      if [[ "${flag}" == --xla_* ]] && [[ " ${CEREBRO_SERVER_XLA_FLAGS} " != *" ${flag} "* ]]; then
        _proxy_lines+="${_proxy_lines:+$'\n'}              - ${flag}"
      fi
    done
    if [[ -n "${_proxy_lines}" ]]; then
      CEREBRO_PROXY_XLA_ARGS="${_proxy_lines}"
    fi
  fi

  _render_cerebro_worker_job() {
    local job_name="$1"
    local replicas="$2"
    local num_hosts="$3"
    local topology="$4"
    if (( replicas > 1 && num_hosts > 1 )); then
      # Emit one single-replica replicatedJob per multi-host slice with mutual
      # nodepool anti-affinity excluding `proc`. `alpha.jobset.../exclusive-topology`
      # injects an anti-affinity on `job-key` that also blocks `proc` from
      # co-locating on the slice-0 TPU host.
      local s sub_name
      for (( s = 0; s < replicas; s++ )); do
        if (( s == 0 )); then
          sub_name="${job_name}"
        else
          sub_name="${job_name}-${s}"
        fi
        _render_cerebro_worker_job "${sub_name}" 1 "${num_hosts}" "${topology}"
      done
      return
    fi
    local affinity_block="            # Single-host slices; no intra-slice nodepool affinity needed."
    if (( num_hosts > 1 )); then
      affinity_block="            affinity:
              podAffinity:
                requiredDuringSchedulingIgnoredDuringExecution:
                - topologyKey: cloud.google.com/gke-nodepool
                  labelSelector:
                    matchExpressions:
                    - key: jobset.sigs.k8s.io/jobset-name
                      operator: In
                      values:
                      - ${DRIVER_JOBSET_NAME}
                    - key: jobset.sigs.k8s.io/replicatedjob-name
                      operator: In
                      values:
                      - ${job_name}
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
                      - ${DRIVER_JOBSET_NAME}
                - topologyKey: cloud.google.com/gke-nodepool
                  labelSelector:
                    matchExpressions:
                    - key: jobset.sigs.k8s.io/jobset-name
                      operator: In
                      values:
                      - ${DRIVER_JOBSET_NAME}
                    - key: jobset.sigs.k8s.io/replicatedjob-name
                      operator: NotIn
                      values:
                      - ${job_name}
                      - proc"
    fi
    cat <<EOF
  - name: ${job_name}
    replicas: ${replicas}
    template:
      spec:
        backoffLimit: 2048000
        completionMode: Indexed
        completions: ${num_hosts}
        parallelism: ${num_hosts}
        template:
          metadata:
            annotations:
              cluster-autoscaler.kubernetes.io/safe-to-evict: "false"
          spec:
            priorityClassName: ${PRIORITY_CLASS}
            serviceAccountName: ${SERVICE_ACCOUNT}
            dnsPolicy: ClusterFirstWithHostNet
            hostNetwork: true
            restartPolicy: OnFailure
            terminationGracePeriodSeconds: 10
            nodeSelector:
              cloud.google.com/gke-tpu-accelerator: ${TPU_ACCELERATOR}
              cloud.google.com/gke-tpu-topology: ${topology}
${affinity_block}
            containers:
            - name: cerebro-worker
              image: ${CEREBRO_SERVER_IMAGE}
              imagePullPolicy: IfNotPresent
              args:
              - --server_port=29005
              - --resource_manager_address=\$(PATHWAYS_HEAD):29001
              - --gcs_scratch_location=${GCS_SCRATCH_LOCATION}
${CEREBRO_SERVER_XLA_ARGS}
              env:
              - name: XCLOUD_ENVIRONMENT
                value: GCP
              - name: EPATH_LOCAL_BACKEND_OS
                value: "true"
              - name: TPU_STDERR_LOG_LEVEL
                value: "1"
              - name: POD_NAMESPACE
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.namespace
              - name: POD_IP
                valueFrom:
                  fieldRef:
                    fieldPath: status.podIP
              - name: JOBSET_NAME
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.annotations['jobset.sigs.k8s.io/jobset-name']
              - name: REPLICATED_JOB_NAME
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.annotations['jobset.sigs.k8s.io/replicatedjob-name']
              - name: MEGASCALE_NUM_SLICES
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.labels['jobset.sigs.k8s.io/replicatedjob-replicas']
              - name: MEGASCALE_SLICE_ID
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.labels['jobset.sigs.k8s.io/job-index']
              - name: PATHWAYS_HEAD
                valueFrom:
                  fieldRef:
                    fieldPath: metadata.labels['jobset.sigs.k8s.io/coordinator']
              ports:
              - containerPort: 29005
                protocol: TCP
              - containerPort: 29006
                protocol: TCP
              - containerPort: 29007
                protocol: TCP
              - containerPort: 8471
                protocol: TCP
              resources:
                limits:
                  google.com/tpu: "${TPUS_PER_HOST}"
                requests:
                  google.com/tpu: "${TPUS_PER_HOST}"
EOF
  }

  if [[ "${CEREBRO_HETEROGENEOUS}" == "true" ]]; then
    CEREBRO_WORKER_REPLICATED_JOBS="$(_render_cerebro_worker_job trainer-node "${TRAINER_SLICES}" "${TRAINER_NUM_HOSTS}" "${TRAINER_TPU_TOPOLOGY}")"$'\n'"$(_render_cerebro_worker_job rollout-node "${ROLLOUT_SLICES}" "${ROLLOUT_NUM_HOSTS}" "${ROLLOUT_TPU_TOPOLOGY}")"
  else
    CEREBRO_WORKER_REPLICATED_JOBS="$(_render_cerebro_worker_job tpu-node "${NUM_SLICES}" "${SLICE_NUM_HOSTS}" "${SLICE_TPU_TOPOLOGY}")"
  fi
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
export CEREBRO_SERVER_IMAGE CEREBRO_PROXY_IMAGE SLICE_TPU_TOPOLOGY
export SLICE_NUM_HOSTS NUM_SLICES TPUS_PER_HOST CEREBRO_EXPECTED_DEVICES
export CEREBRO_PROXY_INSECURE_ENV DRIVER_MODULE DRIVER_MODE_ARGS
export CEREBRO_PROC_TPU_TOPOLOGY CEREBRO_PROC_TARGET_JOB
export CEREBRO_PROXY_XLA_ARGS CEREBRO_SERVER_XLA_ARGS
export CEREBRO_WORKER_REPLICATED_JOBS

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

if [[ "${MODE}" == "raiden" ]]; then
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
  _kubectl create secret generic "${RPC_AUTH_SECRET_NAME}" \
    --from-literal="token=${RPC_TOKEN}" --dry-run=client -o yaml | _kubectl apply -f -

  gcloud storage cp "${TARBALL}" "${OVERLAY_GCS}"

  _kubectl apply -f "${RENDERED_DIR}/rollout.yaml"
  _kubectl apply -f "${RENDERED_DIR}/driver.yaml"
  echo "Launched ${DRIVER_JOBSET_NAME} and ${ROLLOUT_JOBSET_NAME} in namespace ${NAMESPACE}."
else
  _render_template "${DIR}/yamls/driver_cerebro.yaml" "${RENDERED_DIR}/driver.yaml"

  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "=== ${DRIVER_JOBSET_NAME} (${MODE}) ==="
    cat "${RENDERED_DIR}/driver.yaml"
    exit 0
  fi

  gcloud storage cp "${TARBALL}" "${OVERLAY_GCS}"

  _kubectl apply -f "${RENDERED_DIR}/driver.yaml"
  echo "Launched ${DRIVER_JOBSET_NAME} (${MODE}) in namespace ${NAMESPACE}."
fi
echo "Overlay: ${OVERLAY_GCS} (sha256=${OVERLAY_SHA256})"
