# syntax=docker/dockerfile:1.29.0@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# Adds the Pathways colocated Python sidecar to a Tunix image built by
# `build_docker.sh --maxtext`. Pass the result as `cluster_config.k8s.tunix_image`
# to run `cluster_config.pathways.trainer.checkpoint_backend: colocated_python`.
# PATHWAYS_TAG is the tag of the run's `cluster_config.pathways.server_image`.
#
#   DOCKER_BUILDKIT=1 docker build -f colocated_python_sidecar.Dockerfile \
#     --build-arg TUNIX_IMAGE=<image> --build-arg PATHWAYS_TAG=<tag> -t <new image> .
ARG TUNIX_IMAGE
ARG PATHWAYS_TAG
FROM us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/colocated_python_sidecar:${PATHWAYS_TAG} AS sidecar

FROM ${TUNIX_IMAGE}
ARG PATHWAYS_TAG

RUN --mount=type=bind,from=sidecar,target=/mnt/sidecar <<'EOF'
set -e
cd /mnt/sidecar/app
jaxlib_ver="$(python -c 'import jaxlib; print(jaxlib.__version__)')"
if ! grep -Fqx -- "jaxlib==${jaxlib_ver}" server_constraints.txt; then
  echo "The Tunix image has jaxlib==${jaxlib_ver}, but the sidecar image needs $(grep -F jaxlib== server_constraints.txt)." >&2
  exit 1
fi
mkdir /opt/pathways_sidecar
printf '%s\n' "${PATHWAYS_TAG}" > /opt/pathways_sidecar/pathways_tag
cp -a pathways_sidecar main.py /opt/pathways_sidecar/
sed 's#/app#/opt/pathways_sidecar#g' entrypoint.sh > /opt/pathways_sidecar/entrypoint.sh
cat > /usr/local/bin/pathways-colocated-sidecar <<'WRAPPER'
#!/bin/sh
# The tag must match the run's Pathways server and proxy images.
echo "Colocated Python sidecar from cloud-pathways tag $(cat /opt/pathways_sidecar/pathways_tag)." >&2
# As PID 1 the sidecar would ignore SIGTERM, so it runs as a child.
JAX_PLATFORMS=cpu sh /opt/pathways_sidecar/entrypoint.sh "$@" &
child=$!
trap 'kill -TERM "$child" 2>/dev/null; wait "$child"; exit 0' TERM INT
wait "$child"
WRAPPER
chmod 0755 /usr/local/bin/pathways-colocated-sidecar
PYTHONPATH=/opt/pathways_sidecar/pathways_sidecar \
  LD_LIBRARY_PATH=/opt/pathways_sidecar/pathways_sidecar \
  JAX_PLATFORMS=cpu python -c 'import sidecar_main_lib'
EOF
