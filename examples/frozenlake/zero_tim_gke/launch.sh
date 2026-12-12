#!/usr/bin/env bash
# Build and launch Zero-TIM (or Stock control) FrozenLake GRPO on GKE TPU v5p.
#
# Supports two model presets using the same container image:
#   --preset qwen3_0p6b    (default) 4x TPU v5p (2x2x1), pure JAX single-host
#   --preset qwen3_30b_a3b 16x TPU v5p (2x2x4), Pathways on Cloud (requires --gcs-scratch)
#
# Usage:
#   # 1. Build & push container image (via Docker or Cloud Build):
#   examples/frozenlake/zero_tim_gke/launch.sh build --image <REGISTRY/IMAGE:TAG> [--cloud-build --project <GCP_PROJECT>]
#
#   # 2a. Launch Dense Qwen3-0.6B (4x v5p, 20 steps; --smoke for 3 steps; --model stock for control):
#   examples/frozenlake/zero_tim_gke/launch.sh up --image <REGISTRY/IMAGE:TAG> [options]
#
#   # 2a-vllm. Launch Dense Qwen3-0.6B with native vLLM-TPU Zero-TIM (no Docker build needed):
#   examples/frozenlake/zero_tim_gke/launch.sh up --rollout-engine vllm [options]
#
#   # 2b. Launch MoE Qwen3-30B-A3B (16x v5p Pathways, 5 steps; --smoke for 2 steps; --model stock for control):
#   examples/frozenlake/zero_tim_gke/launch.sh up --preset qwen3_30b_a3b --image <REGISTRY/IMAGE:TAG> --gcs-scratch gs://<BUCKET>/pathways-scratch [options]
#
#   # 3. Inspect / tail logs / clean up:
#   examples/frozenlake/zero_tim_gke/launch.sh status [--preset <PRESET>] [--model <MODEL>] [--name <JOBSET>]
#   examples/frozenlake/zero_tim_gke/launch.sh logs   [--preset <PRESET>] [--model <MODEL>] [--name <JOBSET>]
#   examples/frozenlake/zero_tim_gke/launch.sh down   [--preset <PRESET>] [--model <MODEL>] [--name <JOBSET>]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"

die() { echo "error: $*" >&2; exit 1; }

SUBCMD="${1:-}"
[[ -n "${SUBCMD}" ]] || die "expected subcommand: build | up | down | status | logs"
shift

IMAGE="${IMAGE:-}"
PRESET="${PRESET:-qwen3_0p6b}"
MODEL_KIND="${MODEL_KIND:-zero_tim}"
ROLLOUT_ENGINE="${ROLLOUT_ENGINE:-vanilla_v2}"
TPU_INFERENCE_REPO="${TPU_INFERENCE_REPO:-https://github.com/lc5211/tpu-inference.git}"
TPU_INFERENCE_REF="${TPU_INFERENCE_REF:-zero-tim-qwen3}"
TUNIX_REPO="${TUNIX_REPO:-https://github.com/google/tunix.git}"
TUNIX_REF="${TUNIX_REF:-zero_tim_qwen3_vllm_tpu}"
NUM_BATCHES="${NUM_BATCHES:-}"
JOBSET_NAME="${JOBSET_NAME:-}"
NAMESPACE="${NAMESPACE:-default}"
QUEUE_NAME="${QUEUE_NAME:-default}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-default}"
ACCELERATOR="${ACCELERATOR:-tpu-v5p-slice}"
TOPOLOGY="${TOPOLOGY:-}"
TPU_COUNT="${TPU_COUNT:-4}"
NUM_WORKERS="${NUM_WORKERS:-}"
PRIORITY_CLASS="${PRIORITY_CLASS:-}"
RESERVATION="${RESERVATION:-}"
MAX_RESTARTS="${MAX_RESTARTS:-}"
WANDB_SECRET="${WANDB_SECRET:-}"
WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_GROUP="${WANDB_GROUP:-zero-tim-frozenlake-poc}"
WANDB_NAME="${WANDB_NAME:-}"
DATA_GCS_URI="${DATA_GCS_URI:-}"
MODEL_GCS_URI="${MODEL_GCS_URI:-}"
GCS_SCRATCH="${GCS_SCRATCH:-}"
CPU_NODEPOOL="${CPU_NODEPOOL:-}"
PATHWAYS_TAG="${PATHWAYS_TAG:-20260911-jax_0.11.0}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"
USE_CLOUD_BUILD=0
GCP_PROJECT="${GCP_PROJECT:-}"
DRY_RUN=0
RENDER_ONLY=0
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --model) MODEL_KIND="$2"; shift 2 ;;
    --rollout-engine) ROLLOUT_ENGINE="$2"; shift 2 ;;
    --tpu-inference-repo) TPU_INFERENCE_REPO="$2"; shift 2 ;;
    --tpu-inference-ref) TPU_INFERENCE_REF="$2"; shift 2 ;;
    --tunix-repo) TUNIX_REPO="$2"; shift 2 ;;
    --tunix-ref) TUNIX_REF="$2"; shift 2 ;;
    --num-batches) NUM_BATCHES="$2"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    --name) JOBSET_NAME="$2"; shift 2 ;;
    --namespace) NAMESPACE="$2"; shift 2 ;;
    --queue) QUEUE_NAME="$2"; shift 2 ;;
    --service-account) SERVICE_ACCOUNT="$2"; shift 2 ;;
    --accelerator) ACCELERATOR="$2"; shift 2 ;;
    --topology) TOPOLOGY="$2"; shift 2 ;;
    --tpu-count) TPU_COUNT="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --priority-class) PRIORITY_CLASS="$2"; shift 2 ;;
    --reservation) RESERVATION="$2"; shift 2 ;;
    --max-restarts) MAX_RESTARTS="$2"; shift 2 ;;
    --wandb-secret) WANDB_SECRET="$2"; WANDB_MODE="online"; shift 2 ;;
    --wandb-mode) WANDB_MODE="$2"; shift 2 ;;
    --wandb-group) WANDB_GROUP="$2"; shift 2 ;;
    --wandb-name) WANDB_NAME="$2"; shift 2 ;;
    --data-gcs) DATA_GCS_URI="$2"; shift 2 ;;
    --model-gcs) MODEL_GCS_URI="$2"; shift 2 ;;
    --gcs-scratch) GCS_SCRATCH="$2"; shift 2 ;;
    --cpu-nodepool) CPU_NODEPOOL="$2"; shift 2 ;;
    --pathways-tag) PATHWAYS_TAG="$2"; shift 2 ;;
    --extra-args) EXTRA_TRAIN_ARGS="$2"; shift 2 ;;
    --cloud-build) USE_CLOUD_BUILD=1; shift ;;
    --project) GCP_PROJECT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --render-only) RENDER_ONLY=1; shift ;;
    -h|--help)
      sed -n '2,21p' "$0"
      exit 0
      ;;
    *) die "unknown option: $1" ;;
  esac
done

case "${PRESET}" in
  qwen3_0p6b|qwen3_30b_a3b) ;;
  *) die "--preset must be 'qwen3_0p6b' or 'qwen3_30b_a3b', got '${PRESET}'" ;;
esac

case "${MODEL_KIND}" in
  zero_tim|stock) ;;
  *) die "--model must be 'zero_tim' or 'stock', got '${MODEL_KIND}'" ;;
esac

case "${ROLLOUT_ENGINE}" in
  vanilla_v2|vllm) ;;
  *) die "--rollout-engine must be 'vanilla_v2' or 'vllm', got '${ROLLOUT_ENGINE}'" ;;
esac

# Apply preset-aware defaults without overriding explicit user flags.
if [[ "${PRESET}" == "qwen3_0p6b" ]]; then
  if [[ "${ROLLOUT_ENGINE}" == "vllm" ]]; then
    TEMPLATE_FILE="${HERE}/jobset_v5p_vllm.yaml"
    IMAGE="${IMAGE:-vllm/vllm-tpu:nightly-20261211-430b4cf-b54e0cc}"
    ZERO_TIM_FLAG=$([[ "${MODEL_KIND}" == "zero_tim" ]] && echo 1 || echo 0)
    MAX_RESTARTS="${MAX_RESTARTS:-2}"
  else
    TEMPLATE_FILE="${HERE}/jobset_v5p.yaml"
    MAX_RESTARTS="${MAX_RESTARTS:-1}"
  fi
  TOPOLOGY="${TOPOLOGY:-2x2x1}"
  if [[ -z "${NUM_BATCHES}" ]]; then
    NUM_BATCHES=$([[ "${SMOKE}" == 1 ]] && echo 3 || echo 20)
  fi
  if [[ -z "${JOBSET_NAME}" ]]; then
    slug="${MODEL_KIND//_/-}"
    if [[ "${ROLLOUT_ENGINE}" == "vllm" ]]; then
      JOBSET_NAME="tunix-${slug}-vllm-fl-v5p"
    else
      JOBSET_NAME="tunix-${slug}-fl-v5p"
    fi
    [[ "${SMOKE}" == 1 ]] && JOBSET_NAME="${JOBSET_NAME}-smoke"
  fi
else
  if [[ "${ROLLOUT_ENGINE}" == "vllm" ]]; then
    TEMPLATE_FILE="${HERE}/jobset_v5p_moe_pathways_vllm.yaml"
    IMAGE="${IMAGE:-vllm/vllm-tpu:nightly-20261211-430b4cf-b54e0cc}"
    ZERO_TIM_FLAG=$([[ "${MODEL_KIND}" == "zero_tim" ]] && echo 1 || echo 0)
    PATHWAYS_PROXY_IMAGE="${PATHWAYS_PROXY_IMAGE:-us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:latest}"
    PATHWAYS_SERVER_IMAGE="${PATHWAYS_SERVER_IMAGE:-us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:latest}"
  else
    TEMPLATE_FILE="${HERE}/jobset_v5p_moe_pathways.yaml"
    PATHWAYS_PROXY_IMAGE="${PATHWAYS_PROXY_IMAGE:-us-docker.pkg.dev/cloud-tpu-v2-images/pathways/proxy_server:${PATHWAYS_TAG}}"
    PATHWAYS_SERVER_IMAGE="${PATHWAYS_SERVER_IMAGE:-us-docker.pkg.dev/cloud-tpu-v2-images/pathways/server:${PATHWAYS_TAG}}"
  fi
  TOPOLOGY="${TOPOLOGY:-2x2x4}"
  NUM_WORKERS="${NUM_WORKERS:-4}"
  MAX_RESTARTS="${MAX_RESTARTS:-2}"
  if [[ -z "${NUM_BATCHES}" ]]; then
    NUM_BATCHES=$([[ "${SMOKE}" == 1 ]] && echo 2 || echo 5)
  fi
  if [[ -z "${JOBSET_NAME}" ]]; then
    slug="${MODEL_KIND//_/-}"
    if [[ "${ROLLOUT_ENGINE}" == "vllm" ]]; then
      # Keep coordinator label `<name>-pathways-head-0-0.<name>` <= 63 bytes.
      short_slug=$([[ "${MODEL_KIND}" == "zero_tim" ]] && echo "ztim" || echo "stk")
      JOBSET_NAME="${short_slug}-vllm-moe"
      [[ "${SMOKE}" == 1 ]] && JOBSET_NAME="${JOBSET_NAME}-smk"
    else
      JOBSET_NAME="tunix-${slug}-moe-fl-v5p16"
      [[ "${SMOKE}" == 1 ]] && JOBSET_NAME="${JOBSET_NAME}-smoke"
    fi
  fi
  NUM_CHIPS=$((NUM_WORKERS * TPU_COUNT))
  FSDP_SIZE=$((NUM_CHIPS / 4))
  if [[ "${FSDP_SIZE}" -lt 1 ]]; then FSDP_SIZE=1; fi
  if [[ "${MODEL_KIND}" == "zero_tim" ]]; then
    TRAIN_MICRO_BATCH_SIZE="${TRAIN_MICRO_BATCH_SIZE:-8}"
    if [[ "${ROLLOUT_ENGINE}" == "vllm" ]]; then
      # vLLM-TPU computes KV blocks against total HBM ceiling (~37 GiB used by
      # actor+rollout weights on 16x v5p); 0.50 (~47.5 GiB) yields ~10.5 GiB/chip
      # KV cache so all 256 concurrent trajectories fit without preemption, and
      # vLLM deletes KV cache before train_step.
      ROLLOUT_HBM_UTIL="${ROLLOUT_HBM_UTIL:-0.50}"
    else
      ROLLOUT_HBM_UTIL="${ROLLOUT_HBM_UTIL:-0.40}"
    fi
  else
    # Stock MoE replicates rollout weights across fsdp and hits compile-time HBM
    # OOM above mbs=1 on 16x v5p (95.73 GiB/chip), so it uses mbs=1 and hbm=0.80.
    TRAIN_MICRO_BATCH_SIZE="${TRAIN_MICRO_BATCH_SIZE:-1}"
    ROLLOUT_HBM_UTIL="${ROLLOUT_HBM_UTIL:-0.80}"
  fi
fi

if [[ -z "${WANDB_NAME}" ]]; then
  WANDB_NAME="${JOBSET_NAME}"
fi

case "${SUBCMD}" in
  build)
    [[ -n "${IMAGE}" ]] || die "build requires --image <REGISTRY/IMAGE:TAG>"
    if [[ "${USE_CLOUD_BUILD}" == 1 ]]; then
      [[ -n "${GCP_PROJECT}" ]] || die "--cloud-build requires --project <GCP_PROJECT>"
      tmp_cb="/tmp/zero_tim_cloudbuild_$$.yaml"
      trap 'rm -f "${tmp_cb}"' EXIT
      cat > "${tmp_cb}" <<EOF
options:
  machineType: E2_HIGHCPU_32
  diskSizeGb: 200
timeout: 3600s
steps:
- name: gcr.io/cloud-builders/docker
  env: ['DOCKER_BUILDKIT=1']
  args: [build, -f, examples/frozenlake/zero_tim_gke/Dockerfile, -t, "${IMAGE}", .]
images:
- "${IMAGE}"
EOF
      echo "Submitting Cloud Build for ${IMAGE} (project=${GCP_PROJECT})..."
      gcloud builds submit "${REPO}" \
        --project="${GCP_PROJECT}" \
        --config="${tmp_cb}"
    else
      echo "Building and pushing ${IMAGE} locally with Docker..."
      DOCKER_BUILDKIT=1 docker build \
        -f "${REPO}/examples/frozenlake/zero_tim_gke/Dockerfile" \
        -t "${IMAGE}" \
        "${REPO}"
      docker push "${IMAGE}"
    fi
    ;;

  up)
    [[ -n "${IMAGE}" ]] || die "up requires --image <REGISTRY/IMAGE:TAG>"
    if [[ "${PRESET}" == "qwen3_30b_a3b" && -z "${GCS_SCRATCH}" ]]; then
      die "--preset qwen3_30b_a3b (Pathways) requires --gcs-scratch gs://<BUCKET>/<PREFIX>"
    fi
    RENDERED="/tmp/zero_tim_jobset_${JOBSET_NAME}.yaml"

    PRIORITY_CLASS_LINE=""
    if [[ -n "${PRIORITY_CLASS}" ]]; then
      PRIORITY_CLASS_LINE="            priorityClassName: ${PRIORITY_CLASS}"
    fi

    RESERVATION_LINE=""
    RESERVATION_TOLERATION_BLOCK=""
    if [[ -n "${RESERVATION}" ]]; then
      RESERVATION_LINE="              cloud.google.com/reservation-name: ${RESERVATION}"
      RESERVATION_TOLERATION_BLOCK=$(cat <<EOF
            - key: cloud.google.com/reservation-name
              operator: Equal
              value: ${RESERVATION}
              effect: NoSchedule
EOF
)
    fi

    CPU_NODEPOOL_BLOCK=""
    if [[ -n "${CPU_NODEPOOL}" ]]; then
      CPU_NODEPOOL_BLOCK=$(cat <<EOF
            nodeSelector:
              cloud.google.com/gke-nodepool: ${CPU_NODEPOOL}
            tolerations:
            - key: cloud.google.com/gke-nodepool
              operator: Equal
              value: ${CPU_NODEPOOL}
              effect: NoSchedule
EOF
)
    fi

    if [[ -n "${WANDB_SECRET}" ]]; then
      WANDB_ENV_BLOCK=$(cat <<EOF
              - name: WANDB_API_KEY
                valueFrom:
                  secretKeyRef:
                    name: ${WANDB_SECRET}
                    key: api-key
              - name: WANDB_MODE
                value: "${WANDB_MODE}"
              - name: WANDB_RUN_GROUP
                value: "${WANDB_GROUP}"
              - name: WANDB_NAME
                value: "${WANDB_NAME}"
EOF
)
    else
      WANDB_ENV_BLOCK=$(cat <<EOF
              - name: WANDB_MODE
                value: "${WANDB_MODE}"
              - name: WANDB_RUN_GROUP
                value: "${WANDB_GROUP}"
              - name: WANDB_NAME
                value: "${WANDB_NAME}"
EOF
)
    fi

    export R_JOBSET_NAME="${JOBSET_NAME}"
    export R_NAMESPACE="${NAMESPACE}"
    export R_QUEUE_NAME="${QUEUE_NAME}"
    export R_SERVICE_ACCOUNT="${SERVICE_ACCOUNT}"
    export R_IMAGE="${IMAGE}"
    export R_ACCELERATOR="${ACCELERATOR}"
    export R_TOPOLOGY="${TOPOLOGY}"
    export R_TPU_COUNT="${TPU_COUNT}"
    export R_NUM_WORKERS="${NUM_WORKERS:-1}"
    export R_NUM_CHIPS="${NUM_CHIPS:-${TPU_COUNT}}"
    export R_FSDP_SIZE="${FSDP_SIZE:-1}"
    export R_TRAIN_MICRO_BATCH_SIZE="${TRAIN_MICRO_BATCH_SIZE:-4}"
    export R_ROLLOUT_HBM_UTIL="${ROLLOUT_HBM_UTIL:-0.20}"
    export R_MAX_RESTARTS="${MAX_RESTARTS}"
    export R_PRIORITY_CLASS_LINE="${PRIORITY_CLASS_LINE}"
    export R_RESERVATION_LINE="${RESERVATION_LINE}"
    export R_RESERVATION_TOLERATION_BLOCK="${RESERVATION_TOLERATION_BLOCK}"
    export R_CPU_NODEPOOL_BLOCK="${CPU_NODEPOOL_BLOCK}"
    export R_WANDB_ENV_BLOCK="${WANDB_ENV_BLOCK}"
    export R_MODEL_KIND="${MODEL_KIND}"
    export R_ZERO_TIM_FLAG="${ZERO_TIM_FLAG:-1}"
    export R_TPU_INFERENCE_REPO="${TPU_INFERENCE_REPO}"
    export R_TPU_INFERENCE_REF="${TPU_INFERENCE_REF}"
    export R_TUNIX_REPO="${TUNIX_REPO}"
    export R_TUNIX_REF="${TUNIX_REF}"
    export R_NUM_BATCHES="${NUM_BATCHES}"
    export R_DATA_GCS_URI="${DATA_GCS_URI}"
    export R_MODEL_GCS_URI="${MODEL_GCS_URI}"
    export R_GCS_SCRATCH="${GCS_SCRATCH}"
    export R_PATHWAYS_PROXY_IMAGE="${PATHWAYS_PROXY_IMAGE:-us-docker.pkg.dev/cloud-tpu-v2-images/pathways/proxy_server:${PATHWAYS_TAG}}"
    export R_PATHWAYS_SERVER_IMAGE="${PATHWAYS_SERVER_IMAGE:-us-docker.pkg.dev/cloud-tpu-v2-images/pathways/server:${PATHWAYS_TAG}}"
    export R_EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS}"

    python3 - "${TEMPLATE_FILE}" "${RENDERED}" << 'PYEOF'
import os, re, sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
def sub(m):
  key = "R_" + m.group(1)
  if key not in os.environ:
    sys.exit(f"unset placeholder {m.group(1)}")
  return os.environ[key]

out = re.sub(r"\{\{([A-Z0-9_]+)\}\}", sub, text)
# Remove empty optional lines left when optional blocks are empty.
lines = [l for l in out.splitlines() if l.strip() != ""]
open(dst, "w", encoding="utf-8").write("\n".join(lines) + "\n")
PYEOF

    echo "Rendered manifest (${PRESET}, model=${MODEL_KIND}) -> ${RENDERED}"
    if [[ "${RENDER_ONLY}" == 1 ]]; then
      exit 0
    elif [[ "${DRY_RUN}" == 1 ]]; then
      kubectl apply --dry-run=server -f "${RENDERED}"
    else
      kubectl apply -f "${RENDERED}"
      echo "Launched JobSet ${JOBSET_NAME} in namespace ${NAMESPACE}."
    fi
    ;;

  down)
    kubectl delete jobset "${JOBSET_NAME}" -n "${NAMESPACE}" --ignore-not-found
    ;;

  status)
    kubectl get jobset "${JOBSET_NAME}" -n "${NAMESPACE}" -o wide || true
    kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${JOBSET_NAME}" -n "${NAMESPACE}" -o wide || true
    ;;

  logs)
    if [[ "${PRESET}" == "qwen3_30b_a3b" ]]; then
      POD=$(kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${JOBSET_NAME},jobset.sigs.k8s.io/replicatedjob-name=pathways-head" -n "${NAMESPACE}" -o jsonpath='{.items[0].metadata.name}')
      [[ -n "${POD}" ]] || die "no pathways-head pod found for JobSet ${JOBSET_NAME}"
      kubectl logs -f "${POD}" -c jax-tpu -n "${NAMESPACE}" --tail=200
    else
      POD=$(kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${JOBSET_NAME}" -n "${NAMESPACE}" -o jsonpath='{.items[0].metadata.name}')
      [[ -n "${POD}" ]] || die "no pod found for JobSet ${JOBSET_NAME}"
      kubectl logs -f "${POD}" -n "${NAMESPACE}" --tail=200
    fi
    ;;

  *)
    die "unknown subcommand: ${SUBCMD}"
    ;;
esac
