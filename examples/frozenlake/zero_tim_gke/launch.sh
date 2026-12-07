#!/usr/bin/env bash
# Build and launch Zero-TIM (or Stock control) FrozenLake GRPO on GKE TPU v5p.
#
# Usage:
#   # 1. Build & push container image (via Docker or Cloud Build):
#   examples/frozenlake/zero_tim_gke/launch.sh build --image <REGISTRY/IMAGE:TAG> [--cloud-build --project <GCP_PROJECT>]
#
#   # 2. Launch 20-step Zero-TIM run (or --smoke for 3 steps, or --model stock for control):
#   examples/frozenlake/zero_tim_gke/launch.sh up --image <REGISTRY/IMAGE:TAG> [options]
#
#   # 3. Inspect / tail logs / clean up:
#   examples/frozenlake/zero_tim_gke/launch.sh status [--name <JOBSET>]
#   examples/frozenlake/zero_tim_gke/launch.sh logs   [--name <JOBSET>]
#   examples/frozenlake/zero_tim_gke/launch.sh down   [--name <JOBSET>]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../../.." && pwd)"

die() { echo "error: $*" >&2; exit 1; }

SUBCMD="${1:-}"
[[ -n "${SUBCMD}" ]] || die "expected subcommand: build | up | down | status | logs"
shift

IMAGE="${IMAGE:-}"
MODEL_KIND="${MODEL_KIND:-zero_tim}"
NUM_BATCHES="${NUM_BATCHES:-20}"
JOBSET_NAME="${JOBSET_NAME:-}"
NAMESPACE="${NAMESPACE:-default}"
QUEUE_NAME="${QUEUE_NAME:-default}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-default}"
ACCELERATOR="${ACCELERATOR:-tpu-v5p-slice}"
TOPOLOGY="${TOPOLOGY:-2x2x1}"
TPU_COUNT="${TPU_COUNT:-4}"
PRIORITY_CLASS="${PRIORITY_CLASS:-}"
RESERVATION="${RESERVATION:-}"
MAX_RESTARTS="${MAX_RESTARTS:-1}"
WANDB_SECRET="${WANDB_SECRET:-}"
WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_GROUP="${WANDB_GROUP:-zero-tim-frozenlake-poc}"
WANDB_NAME="${WANDB_NAME:-}"
DATA_GCS_URI="${DATA_GCS_URI:-}"
MODEL_GCS_URI="${MODEL_GCS_URI:-}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"
USE_CLOUD_BUILD=0
GCP_PROJECT="${GCP_PROJECT:-}"
DRY_RUN=0
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --model) MODEL_KIND="$2"; shift 2 ;;
    --num-batches) NUM_BATCHES="$2"; shift 2 ;;
    --smoke) SMOKE=1; NUM_BATCHES=3; shift ;;
    --name) JOBSET_NAME="$2"; shift 2 ;;
    --namespace) NAMESPACE="$2"; shift 2 ;;
    --queue) QUEUE_NAME="$2"; shift 2 ;;
    --service-account) SERVICE_ACCOUNT="$2"; shift 2 ;;
    --accelerator) ACCELERATOR="$2"; shift 2 ;;
    --topology) TOPOLOGY="$2"; shift 2 ;;
    --tpu-count) TPU_COUNT="$2"; shift 2 ;;
    --priority-class) PRIORITY_CLASS="$2"; shift 2 ;;
    --reservation) RESERVATION="$2"; shift 2 ;;
    --wandb-secret) WANDB_SECRET="$2"; WANDB_MODE="online"; shift 2 ;;
    --wandb-mode) WANDB_MODE="$2"; shift 2 ;;
    --wandb-group) WANDB_GROUP="$2"; shift 2 ;;
    --wandb-name) WANDB_NAME="$2"; shift 2 ;;
    --data-gcs) DATA_GCS_URI="$2"; shift 2 ;;
    --model-gcs) MODEL_GCS_URI="$2"; shift 2 ;;
    --extra-args) EXTRA_TRAIN_ARGS="$2"; shift 2 ;;
    --cloud-build) USE_CLOUD_BUILD=1; shift ;;
    --project) GCP_PROJECT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) die "unknown option: $1" ;;
  esac
done

case "${MODEL_KIND}" in
  zero_tim|stock) ;;
  *) die "--model must be 'zero_tim' or 'stock', got '${MODEL_KIND}'" ;;
esac

if [[ -z "${JOBSET_NAME}" ]]; then
  slug="${MODEL_KIND//_/-}"
  JOBSET_NAME="tunix-${slug}-fl-v5p"
  [[ "${SMOKE}" == 1 ]] && JOBSET_NAME="${JOBSET_NAME}-smoke"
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
    RENDERED="/tmp/zero_tim_jobset_${JOBSET_NAME}.yaml"

    PRIORITY_CLASS_LINE=""
    if [[ -n "${PRIORITY_CLASS}" ]]; then
      PRIORITY_CLASS_LINE="            priorityClassName: ${PRIORITY_CLASS}"
    fi

    RESERVATION_LINE=""
    if [[ -n "${RESERVATION}" ]]; then
      RESERVATION_LINE="              cloud.google.com/reservation-name: ${RESERVATION}"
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
    export R_MAX_RESTARTS="${MAX_RESTARTS}"
    export R_PRIORITY_CLASS_LINE="${PRIORITY_CLASS_LINE}"
    export R_RESERVATION_LINE="${RESERVATION_LINE}"
    export R_WANDB_ENV_BLOCK="${WANDB_ENV_BLOCK}"
    export R_MODEL_KIND="${MODEL_KIND}"
    export R_NUM_BATCHES="${NUM_BATCHES}"
    export R_DATA_GCS_URI="${DATA_GCS_URI}"
    export R_MODEL_GCS_URI="${MODEL_GCS_URI}"
    export R_EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS}"

    python3 - "${HERE}/jobset_v5p.yaml" "${RENDERED}" << 'PYEOF'
import os, re, sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
def sub(m):
  key = "R_" + m.group(1)
  if key not in os.environ:
    sys.exit(f"unset placeholder {m.group(1)}")
  return os.environ[key]

out = re.sub(r"\{\{([A-Z0-9_]+)\}\}", sub, text)
# Remove empty optional lines left when PRIORITY_CLASS_LINE or RESERVATION_LINE is empty.
lines = [l for l in out.splitlines() if l.strip() != ""]
open(dst, "w").write("\n".join(lines) + "\n")
PYEOF

    echo "Rendered manifest -> ${RENDERED}"
    if [[ "${DRY_RUN}" == 1 ]]; then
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
    POD=$(kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${JOBSET_NAME}" -n "${NAMESPACE}" -o jsonpath='{.items[0].metadata.name}')
    [[ -n "${POD}" ]] || die "no pod found for JobSet ${JOBSET_NAME}"
    kubectl logs -f "${POD}" -n "${NAMESPACE}" --tail=200
    ;;

  *)
    die "unknown subcommand: ${SUBCMD}"
    ;;
esac
