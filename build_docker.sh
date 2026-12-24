# This scripts takes a docker image that already contains the GRL dependencies, copies the local source code in and
# uploads that image into GCR. Once in GCR the docker image can be used for development.

# Each time you update the base image via a "bash docker_build_dependency_image.sh", there will be a slow upload process
# (minutes). However, if you are simply changing local code and not updating dependencies, uploading just takes a few seconds.

# Script to buid a GRL base image locally, example cmd is:
# bash build_docker.sh

set -e

INSTALL_MAXTEXT=false
INSTALL_RAIDEN=false
RAIDEN_WHEEL_DIR=/app/raiden_wheels
INSTALL_DEEPSWE_DEPS=false
SCAFFOLD="${SCAFFOLD:-r2egym}"

usage() {
    cat <<'MSG'
Usage: bash build_docker.sh [--maxtext] [--raiden] [--raiden-wheel-dir PATH] [--deepswe] [--scaffold NAME]

Options:
  --maxtext               Install MaxText-specific dependencies.
  --raiden                Install Raiden-specific dependencies.
  --raiden-wheel-dir PATH Use prebuilt Raiden wheels from PATH inside the Docker build context.
  --deepswe               Install DeepSWE evaluation dependencies.
  --scaffold NAME         Agent scaffold (defaults to $SCAFFOLD or r2egym; e.g. openhands installs openhands-k8s-agent-sandbox).
MSG
}

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --maxtext) INSTALL_MAXTEXT=true; shift ;;
        --raiden) INSTALL_RAIDEN=true; shift ;;
        --raiden-wheel-dir)
            if [[ -z "$2" ]]; then
                echo "Error: --raiden-wheel-dir requires a path"
                usage
                exit 1
            fi
            RAIDEN_WHEEL_DIR="$2"
            shift 2
            ;;
        --deepswe) INSTALL_DEEPSWE_DEPS=true; shift ;;
        --scaffold)
            if [[ -z "${2:-}" ]]; then
                echo "Error: --scaffold requires a non-empty name"
                usage
                exit 1
            fi
            SCAFFOLD="$2"
            shift 2
            ;;
        --scaffold=*)
            SCAFFOLD="${1#*=}"
            if [[ -z "$SCAFFOLD" ]]; then
                echo "Error: --scaffold requires a non-empty name"
                usage
                exit 1
            fi
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *) echo "Unknown parameter: $1"; usage; exit 1 ;;
    esac
done

DOCKERFILE=./Dockerfile

if [ ! -f "$DOCKERFILE" ]; then
    echo "Error: Dockerfile not found at $DOCKERFILE"
    exit 1
fi

export LOCAL_IMAGE_NAME=tunix_base_image
echo "Building base image: $LOCAL_IMAGE_NAME"

echo "Using Dockerfile: $DOCKERFILE"

echo "Starting to build your docker image. This will take a few minutes but the image can be reused as you iterate."

build_ai_image() {
    COMMIT_HASH=$(git rev-parse --short HEAD)
    echo "Building Tunix Image at commit hash ${COMMIT_HASH}..."

    local -a docker_cmd
    local use_sudo=false
    if docker info >/dev/null 2>&1; then
        docker_cmd=(docker)
    elif sudo -n docker info >/dev/null 2>&1; then
        docker_cmd=(sudo -n docker)
        use_sudo=true
    else
        cat <<'MSG'
Docker does not appear usable from this account and the build would prompt for a password.

Run the build with sufficient privileges (will prompt): sudo bash build_docker.sh
On Linux, add your user to the docker group so sudo isn't required (you must re-login):
  sudo usermod -aG docker "$USER" && newgrp docker

MSG
        exit 1
    fi

    # Use Docker BuildKit when buildx is available; fall back cleanly to the
    # legacy builder on hosts without the docker-buildx plugin (multi-stage
    # works on both). When running via sudo, pass DOCKER_BUILDKIT through
    # `sudo -n env` if passwordless env is permitted so default env_reset does
    # not strip it; otherwise fall back to `env ... sudo -n docker` for hosts
    # whose sudoers only grants NOPASSWD on docker.
    local buildkit="${DOCKER_BUILDKIT:-}"
    if [ -z "${buildkit}" ]; then
        if "${docker_cmd[@]}" buildx version >/dev/null 2>&1; then
            buildkit=1
        else
            buildkit=0
        fi
    fi

    local -a build_cmd
    if [ "${use_sudo}" = true ]; then
        if sudo -n env true >/dev/null 2>&1; then
            build_cmd=(sudo -n env "DOCKER_BUILDKIT=${buildkit}" docker)
        else
            build_cmd=(env "DOCKER_BUILDKIT=${buildkit}" sudo -n docker)
        fi
    else
        build_cmd=(env "DOCKER_BUILDKIT=${buildkit}" docker)
    fi

    "${build_cmd[@]}" build \
        --network=host \
        --build-arg INSTALL_MAXTEXT=${INSTALL_MAXTEXT} \
        --build-arg INSTALL_RAIDEN=${INSTALL_RAIDEN} \
        --build-arg RAIDEN_WHEEL_DIR=${RAIDEN_WHEEL_DIR} \
        --build-arg INSTALL_DEEPSWE_DEPS=${INSTALL_DEEPSWE_DEPS} \
        --build-arg SCAFFOLD="${SCAFFOLD}" \
        -t ${LOCAL_IMAGE_NAME} \
        -f ${DOCKERFILE} .
}

build_ai_image

echo ""
echo "*************************
"

echo "Built your docker image and named it ${LOCAL_IMAGE_NAME}.
It now installs Tunix and the pinned vLLM and tpu-inference dependencies from requirements/requirements.txt. "
