#!/bin/bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Unified distributed RL launcher entry point.
#
# Resolves YAML + CLI key=value configuration via `resolve_config.py` and
# dispatches to `local.sh` (when `cluster_config.target=local`) or `k8s.sh`
# (when `cluster_config.target=k8s`). This is the only script that parses
# command-line arguments. Another launcher (e.g. a job scheduler that starts
# each process separately) starts the processes of
# `cluster_config.target=external` runs, so this script rejects that target.
#
# Usage:
#   bash launch.sh [start|stop|orchestrator|trainer|rollout|otel|stop-otel] \
#     [--dry-run] \
#     [override_config_file=<config.yaml> ...] [section.key=value ...]

set -Eeuo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/legacy_env.sh"

usage() {
  echo "Usage: $0 [start|stop|orchestrator|trainer|rollout|otel|stop-otel]" \
    "[--dry-run]" \
    "[override_config_file=<config.yaml> ...] [section.key=value ...]"
}

COMMAND="start"
CONFIG_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    start|stop|orchestrator|trainer|rollout|otel|stop-otel)
      COMMAND="$1"
      shift
      ;;
    --command)
      COMMAND="$2"
      shift 2
      ;;
    --command=*)
      COMMAND="${1#*=}"
      shift
      ;;
    --dry-run|--render)
      CONFIG_ARGS+=("cluster_config.dry_run=true")
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      CONFIG_ARGS+=("$1")
      shift
      ;;
  esac
done

fail_on_legacy_launcher_env
fail_on_maxtext_env_overrides
resolve_config_or_die "${CONFIG_ARGS[@]}"

# The commands that start nodes need a task (except standalone `stateless_eval`
# rollout); `stop`, `otel` and `stop-otel` only need the cluster settings.
# Checked after the target and the command, so an unsupported combination
# reports that first.
require_task() {
  case "${COMMAND}" in
    start|orchestrator|trainer|rollout)
      if [[ "${COMMAND}" == "rollout" && "${OPENAI_SERVER_MODE}" == "stateless_eval" ]]; then
        return 0
      fi
      if [[ -n "${TASK_CONFIG_ERROR}" ]]; then
        echo "Error: ${TASK_CONFIG_ERROR}" >&2
        exit 1
      fi
      ;;
  esac
}

case "${CLUSTER_TARGET}" in
  local)
    if [[ "${COMMAND}" != "start" ]]; then
      echo "Error: command '${COMMAND}' is not supported for cluster_config.target=local (only 'start' is supported)." >&2
      exit 1
    fi
    require_task
    exec "${LAUNCH_DIR}/local.sh" "${CONFIG_ARGS[@]}"
    ;;
  k8s)
    require_task
    exec "${LAUNCH_DIR}/k8s.sh" "${COMMAND}" "${CONFIG_ARGS[@]}"
    ;;
  external)
    echo "Error: cluster_config.target=external runs are started by another launcher (e.g. a job scheduler that starts each process separately), not by launch.sh; use cluster_config.target=local or k8s here." >&2
    exit 1
    ;;
  *)
    echo "Error: Unsupported CLUSTER_TARGET='${CLUSTER_TARGET}' (expected 'local' or 'k8s')." >&2
    exit 1
    ;;
esac
