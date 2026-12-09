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

# Shared single-host launcher for the distributed RL launchers.
#
# Invoked by `launch.sh` (never directly). Consumes the cluster/deployment
# environment variables exported by `resolve_config.py` and forwards YAML +
# `key=value` arguments directly to the `tunix.deployment.nodes` trainer,
# rollout, inference, and orchestrator mains via
# `tunix.deployment.runtime.main`.

set -Ee

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_cluster_target local

CONFIG_ARGS=("$@")

ORCHESTRATOR_ID="${ORCHESTRATOR_ID:-orchestrator}"
LOG_ROOT="${LOG_ROOT:-${ARTIFACT_ROOT}}"
TRAINER_LOG="${LOG_ROOT}/trainer.log"
ROLLOUT_LOG="${LOG_ROOT}/rollout.log"
INFERENCE_LOG="${LOG_ROOT}/inference.log"
ORCHESTRATOR_LOG="${LOG_ROOT}/orchestrator.log"

SHUTDOWN_SIGNAL_COUNT=0
DRAIN_START_SECONDS=0
FORCE_KILL=0

if is_true "${LOCAL_AUTO_DETECT_DEVICES:-false}"; then
  if [[ "${TRAINER_ACCELERATOR}" == "tpu" && "${ROLLOUT_ACCELERATOR}" == "tpu" ]]; then
    GET_SORTED_TPUS_SCRIPT="${REPO_ROOT}/scripts/get_sorted_tpu_ids.py"
    if [[ -f "$GET_SORTED_TPUS_SCRIPT" && -d /dev/vfio ]]; then
      DETECTED_ALL_TPUS=$("$PYTHON_BIN" "$GET_SORTED_TPUS_SCRIPT" 2>/dev/null || true)
      IFS=, read -r -a detected_tpu_ids <<<"$DETECTED_ALL_TPUS"
      DETECTED_TPU_COUNT="${#detected_tpu_ids[@]}"
      if [[ "${EXECUTION_PLACEMENT}" == "colocated" ]] && (( DETECTED_TPU_COUNT >= 1 )); then
        LOCAL_TRAINER_DEVICES="$DETECTED_ALL_TPUS"
        LOCAL_ROLLOUT_DEVICES="$LOCAL_TRAINER_DEVICES"
        if [[ "${INFERENCE_ACCELERATOR}" == "tpu" ]]; then
          LOCAL_INFERENCE_DEVICES="$LOCAL_TRAINER_DEVICES"
        fi
        echo "Discovered PCI-sorted TPU devices: Trainer=[$LOCAL_TRAINER_DEVICES], Rollout=[$LOCAL_ROLLOUT_DEVICES], Inference=[$LOCAL_INFERENCE_DEVICES]"
      elif (( DETECTED_TPU_COUNT >= 2 )); then
        DETECTED_HALF_TPUS=$((DETECTED_TPU_COUNT / 2))
        LOCAL_TRAINER_DEVICES="$(IFS=,; echo "${detected_tpu_ids[*]:0:DETECTED_HALF_TPUS}")"
        LOCAL_ROLLOUT_DEVICES="$(IFS=,; echo "${detected_tpu_ids[*]:DETECTED_HALF_TPUS:DETECTED_HALF_TPUS}")"
        echo "Discovered PCI-sorted TPU devices: Trainer=[$LOCAL_TRAINER_DEVICES], Rollout=[$LOCAL_ROLLOUT_DEVICES], Inference=[$LOCAL_INFERENCE_DEVICES]"
      fi
    fi
  elif [[ "${TRAINER_ACCELERATOR}" == "gpu" && "${ROLLOUT_ACCELERATOR}" == "gpu" ]]; then
    DETECTED_GPU_COUNT="$(detect_gpu_count)"
    if [[ "${EXECUTION_PLACEMENT}" == "colocated" ]] && (( DETECTED_GPU_COUNT >= 1 )); then
      LOCAL_TRAINER_DEVICES="$(seq -s, 0 $((DETECTED_GPU_COUNT - 1)))"
      LOCAL_ROLLOUT_DEVICES="$LOCAL_TRAINER_DEVICES"
      if [[ "${INFERENCE_ACCELERATOR}" == "gpu" ]]; then
        LOCAL_INFERENCE_DEVICES="$LOCAL_TRAINER_DEVICES"
      fi
      echo "Discovered GPU devices: Trainer=[$LOCAL_TRAINER_DEVICES], Rollout=[$LOCAL_ROLLOUT_DEVICES], Inference=[$LOCAL_INFERENCE_DEVICES]"
    elif (( DETECTED_GPU_COUNT >= 2 )); then
      DETECTED_HALF_GPUS=$((DETECTED_GPU_COUNT / 2))
      LOCAL_TRAINER_DEVICES="$(seq -s, 0 $((DETECTED_HALF_GPUS - 1)))"
      LOCAL_ROLLOUT_DEVICES="$(seq -s, "$DETECTED_HALF_GPUS" $((2 * DETECTED_HALF_GPUS - 1)))"
      echo "Discovered GPU devices: Trainer=[$LOCAL_TRAINER_DEVICES], Rollout=[$LOCAL_ROLLOUT_DEVICES], Inference=[$LOCAL_INFERENCE_DEVICES]"
    fi
  fi
fi

if is_true "${RUN_INFERENCE_NODE}" && [[ -z "${LOCAL_INFERENCE_DEVICES}" ]]; then
  echo "Error: cluster_config.run_inference_node=true requires cluster_config.local.inference_devices to avoid accelerator contention." >&2
  exit 1
fi

NODE_CONFIG_ARGS=(
  "cluster_config.run_id=${RUN_ID}"
  "${CONFIG_ARGS[@]}"
)

TRAINER_CMD=(
  "$PYTHON_BIN" -m tunix.deployment.runtime.main
  --discovery_addrs="${ORCHESTRATOR_ID}:${ORCHESTRATOR_PORT}"
  --process_framework_spec="${TRAINER_FRAMEWORK}:${TRAINER_ACCELERATOR}"
  --process_main="${TRAINER_MAIN}"
  "${NODE_CONFIG_ARGS[@]}"
)

ROLLOUT_CMD=(
  "$PYTHON_BIN" -m tunix.deployment.runtime.main
  --discovery_addrs="${ORCHESTRATOR_ID}:${ORCHESTRATOR_PORT}"
  --process_framework_spec="${ROLLOUT_FRAMEWORK}:${ROLLOUT_ACCELERATOR}"
  --process_main="${ROLLOUT_MAIN}"
  "${NODE_CONFIG_ARGS[@]}"
)

INFERENCE_CMD=(
  "$PYTHON_BIN" -m tunix.deployment.runtime.main
  --discovery_addrs="${ORCHESTRATOR_ID}:${ORCHESTRATOR_PORT}"
  --process_framework_spec="${INFERENCE_FRAMEWORK}:${INFERENCE_ACCELERATOR}"
  --process_main="${INFERENCE_MAIN}"
  "${NODE_CONFIG_ARGS[@]}"
)

ORCHESTRATOR_CMD=(
  "$PYTHON_BIN" -m tunix.deployment.runtime.main
  --discovery_id="${ORCHESTRATOR_ID}"
  --discovery_port="${ORCHESTRATOR_PORT}"
  --process_main="${ORCHESTRATOR_MAIN}"
  "${NODE_CONFIG_ARGS[@]}"
)

print_command() {
  local label="$1"
  shift
  echo "$label:"
  printf '  %q' "$@"
  echo
}

print_env() {
  if [[ -n "$2" ]]; then
    echo "$1 environment: $2"
  fi
}

export_env() {
  if [[ -n "$1" ]]; then
    eval "export $1"
  fi
}

export_sandbox_env() {
  if [[ -n "${SANDBOX_NAMESPACE}" ]]; then
    export NAMESPACE="${SANDBOX_NAMESPACE}"
    if [[ -n "${SANDBOX_NODE_SELECTOR_KEY}" && -n "${SANDBOX_NODE_SELECTOR_VAL}" ]]; then
      export NODE_SELECTOR_KEY="${SANDBOX_NODE_SELECTOR_KEY}"
      export NODE_SELECTOR_VAL="${SANDBOX_NODE_SELECTOR_VAL}"
    fi
  fi
  # Keys the job-scoped `SandboxFleet` the orchestrator and rollout share; the
  # run id keeps concurrent local runs on one sandbox namespace apart.
  export ORCHESTRATOR_ID="${RUN_ID}"
}

AUX_ROLLOUT_NAMES=()
AUX_ROLLOUT_PORTS=()
AUX_ROLLOUT_DEVICES=()
AUX_ROLLOUT_TPU_CHIPS_BOUNDS=()
AUX_ROLLOUT_TPU_HOST_BOUNDS=()
AUX_ROLLOUT_FRAMEWORKS=()
AUX_ROLLOUT_ACCELERATORS=()
AUX_ROLLOUT_MAINS=()
AUX_ROLLOUT_ROLE_ENVS=()
AUX_ROLLOUT_MODEL_IDS=()
AUX_ROLLOUT_MODEL_DIRS=()
AUX_ROLLOUT_LOGS=()
AUX_ROLLOUT_PIDS=()

_build_aux_rollout_cmd() {
  local framework="$1" accelerator="$2" main_fn="$3"
  AUX_ROLLOUT_CMD=(
    "$PYTHON_BIN" -m tunix.deployment.runtime.main
    --discovery_addrs="${ORCHESTRATOR_ID}:${ORCHESTRATOR_PORT}"
    --process_framework_spec="${framework}:${accelerator}"
    --process_main="${main_fn}"
    "${NODE_CONFIG_ARGS[@]}"
  )
}

for pool_name in ${AUX_ROLLOUT_POOLS:-}; do
  pool_vars="$(
    resolve_config_or_die --pool="${pool_name}" "${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"}" "cluster_config.run_id=${RUN_ID}"
    printf 'pool_placement=%q pool_port=%q pool_devices=%q pool_tpu_chips_bounds=%q pool_tpu_host_bounds=%q pool_framework=%q pool_accelerator=%q pool_main=%q pool_role_env=%q pool_model_id=%q pool_model_dir=%q' \
      "${EXECUTION_PLACEMENT}" "${ROLLOUT_PORT}" "${LOCAL_ROLLOUT_DEVICES}" \
      "${LOCAL_TPU_CHIPS_PER_HOST_BOUNDS:-}" "${LOCAL_TPU_HOST_BOUNDS:-}" \
      "${ROLLOUT_FRAMEWORK}" "${ROLLOUT_ACCELERATOR}" "${ROLLOUT_MAIN}" \
      "${ROLE_ENV_ROLLOUT}" "${ROLLOUT_MODEL_ID}" "${ROLLOUT_MODEL_DIR}"
  )"
  eval "${pool_vars}"
  if [[ "${pool_placement}" == "colocated" && -z "${pool_devices}" ]]; then
    pool_devices="${LOCAL_TRAINER_DEVICES}"
  fi
  AUX_ROLLOUT_NAMES+=("${pool_name}")
  AUX_ROLLOUT_PORTS+=("${pool_port}")
  AUX_ROLLOUT_DEVICES+=("${pool_devices}")
  AUX_ROLLOUT_TPU_CHIPS_BOUNDS+=("${pool_tpu_chips_bounds}")
  AUX_ROLLOUT_TPU_HOST_BOUNDS+=("${pool_tpu_host_bounds}")
  AUX_ROLLOUT_FRAMEWORKS+=("${pool_framework}")
  AUX_ROLLOUT_ACCELERATORS+=("${pool_accelerator}")
  AUX_ROLLOUT_MAINS+=("${pool_main}")
  AUX_ROLLOUT_ROLE_ENVS+=("${pool_role_env}")
  AUX_ROLLOUT_MODEL_IDS+=("${pool_model_id}")
  AUX_ROLLOUT_MODEL_DIRS+=("${pool_model_dir}")
  AUX_ROLLOUT_LOGS+=("${LOG_ROOT}/rollout_${pool_name}.log")
done

if is_true "${DRY_RUN}"; then
  if runs_trainer_node; then
    print_env "Trainer" "${ROLE_ENV_TRAINER}"
    print_command "Trainer command" "${TRAINER_CMD[@]}"
  fi
  print_env "Rollout" "${ROLE_ENV_ROLLOUT}"
  print_command "Rollout command" "${ROLLOUT_CMD[@]}"
  for idx in "${!AUX_ROLLOUT_NAMES[@]}"; do
    pool_name="${AUX_ROLLOUT_NAMES[$idx]}"
    pool_env="TUNIX_POOL_NAME=$(printf '%q' "${pool_name}")${AUX_ROLLOUT_ROLE_ENVS[$idx]:+ ${AUX_ROLLOUT_ROLE_ENVS[$idx]}}"
    _build_aux_rollout_cmd "${AUX_ROLLOUT_FRAMEWORKS[$idx]}" "${AUX_ROLLOUT_ACCELERATORS[$idx]}" "${AUX_ROLLOUT_MAINS[$idx]}"
    echo "Rollout pool '${pool_name}' devices: ${AUX_ROLLOUT_DEVICES[$idx]}"
    print_env "Rollout pool '${pool_name}'" "${pool_env}"
    print_command "Rollout pool '${pool_name}' command" "${AUX_ROLLOUT_CMD[@]}"
  done
  if is_true "${RUN_INFERENCE_NODE}"; then
    print_env "Inference" "${ROLE_ENV_INFERENCE}"
    print_command "Inference command" "${INFERENCE_CMD[@]}"
  fi
  print_env "Orchestrator" "${ROLE_ENV_ORCHESTRATOR}"
  print_command "Orchestrator command" "${ORCHESTRATOR_CMD[@]}"
  exit 0
fi

print_section() {
  echo
  echo "================ $1 ================"
}

print_file_debug() {
  local label="$1"
  local file_path="$2"
  echo "$label log path: $file_path"
  if [[ -f "$file_path" ]]; then
    ls -lh "$file_path" 2>/dev/null || true
    echo "$label log last ${WAIT_LOG_TAIL_LINES} lines:"
    tail -n "$WAIT_LOG_TAIL_LINES" "$file_path" 2>/dev/null || true
  else
    echo "$label log does not exist yet."
  fi
}

print_process_debug() {
  local label="$1"
  local pid="$2"
  echo "$label pid=$pid"
  ps -fp "$pid" 2>/dev/null || true
  ps -o pid,ppid,stat,etime,pcpu,pmem,rss,args -p "$pid" 2>/dev/null || true
}

print_port_debug() {
  local port="$1"
  echo "Port $port listeners:"
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp 2>/dev/null | grep -E "(:${port}\\b|:${port} )" || true
  elif command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null || true
  else
    echo "Neither ss nor lsof is available."
  fi
}

print_related_processes() {
  echo "Related processes:"
  pgrep -af "tunix.deployment.runtime.main|vllm" 2>/dev/null || true
}

dump_debug_snapshot() {
  print_section "process snapshot"
  if [[ -n "${TRAINER_PID:-}" ]]; then
    print_process_debug "trainer" "$TRAINER_PID"
  fi
  if [[ -n "${ROLLOUT_PID:-}" ]]; then
    print_process_debug "rollout" "$ROLLOUT_PID"
  fi
  for idx in "${!AUX_ROLLOUT_PIDS[@]}"; do
    [[ -n "${AUX_ROLLOUT_PIDS[$idx]:-}" ]] && print_process_debug "rollout:${AUX_ROLLOUT_NAMES[$idx]}" "${AUX_ROLLOUT_PIDS[$idx]}"
  done
  if [[ -n "${INFERENCE_PID:-}" ]]; then
    print_process_debug "inference" "$INFERENCE_PID"
  fi
  print_related_processes
  print_section "port snapshot"
  print_port_debug "$TRAINER_PORT"
  print_port_debug "$ROLLOUT_PORT"
  for port in "${AUX_ROLLOUT_PORTS[@]}"; do
    print_port_debug "$port"
  done
  print_port_debug "$INFERENCE_PORT"
  print_section "log snapshot"
  print_file_debug "trainer" "$TRAINER_LOG"
  print_file_debug "rollout" "$ROLLOUT_LOG"
  for idx in "${!AUX_ROLLOUT_LOGS[@]}"; do
    print_file_debug "rollout:${AUX_ROLLOUT_NAMES[$idx]}" "${AUX_ROLLOUT_LOGS[$idx]}"
  done
  print_file_debug "inference" "$INFERENCE_LOG"
  print_file_debug "orchestrator" "$ORCHESTRATOR_LOG"
}

on_error() {
  local exit_code="$?"
  print_section "launcher error"
  echo "Launcher failed with exit code $exit_code."
  dump_debug_snapshot
  exit "$exit_code"
}

has_direct_safetensors() {
  local dir="$1"
  [[ -d "$dir" ]] && [[ -n "$(
    find "$dir" -maxdepth 1 -type f -name '*.safetensors' -print -quit 2>/dev/null || true
  )" ]]
}

ensure_model_dir_for() {
  local model_id="$1"
  local model_dir="$2"
  if [[ -e "$model_dir" && ! -d "$model_dir" ]]; then
    echo "Error: MODEL_DIR exists but is not a directory: $model_dir" >&2
    exit 1
  fi
  if has_direct_safetensors "$model_dir"; then
    return
  fi
  echo "Downloading ${model_id} to ${model_dir}"
  "$PYTHON_BIN" - "$model_id" "$model_dir" <<'PY'
import os
import sys

from tunix.oss import utils as oss_utils

model_id, model_dir = sys.argv[1], sys.argv[2]
os.makedirs(model_dir, exist_ok=True)
oss_utils.hf_pipeline(model_id, model_dir)
PY
  if ! has_direct_safetensors "$model_dir"; then
    echo "Error: download finished but MODEL_DIR has no direct '*.safetensors': ${model_dir}" >&2
    exit 1
  fi
}

convert_maxtext_ckpt() {
  if [[ "${ACTOR_TRAINER_BACKEND}" != "maxtext" ]]; then
    return
  fi
  if [[ "${ACTOR_MAXTEXT_CKPT_PATH}" =~ ^gs:// ]]; then
    echo "Using GCS MAXTEXT_CKPT: ${ACTOR_MAXTEXT_CKPT_PATH}"
    return
  fi
  if [[ -d "${ACTOR_MAXTEXT_CKPT_PATH}" ]]; then
    echo "Found existing local MAXTEXT_CKPT: ${ACTOR_MAXTEXT_CKPT_PATH}"
    return
  fi
  local ckpt_base
  ckpt_base="$(dirname "$(dirname "${ACTOR_MAXTEXT_CKPT_PATH}")")"
  echo "Converting HF checkpoint ${ACTOR_MODEL_DIR} to MaxText Orbax checkpoint at ${ckpt_base}..."
  mkdir -p "$ckpt_base"
  JAX_PLATFORMS=cpu "$PYTHON_BIN" \
    -m maxtext.checkpoint_conversion.to_maxtext \
    model_name="${ACTOR_MAXTEXT_MODEL_NAME}" \
    --hf_model_path="${ACTOR_MODEL_DIR}" \
    base_output_directory="${ckpt_base}" \
    scan_layers=True \
    skip_jax_distributed_system=True \
    checkpoint_storage_use_zarr3=false \
    checkpoint_storage_use_ocdbt=false
  if [[ ! -d "${ACTOR_MAXTEXT_CKPT_PATH}" ]]; then
    echo "Error: MaxText checkpoint conversion did not produce expected directory: ${ACTOR_MAXTEXT_CKPT_PATH}" >&2
    exit 1
  fi
}

check_process_alive() {
  local name="$1"
  local pid="$2"
  local log_file="$3"
  local process_state
  process_state="$(ps -o stat= -p "$pid" 2>/dev/null || true)"
  if [[ -z "$process_state" || "$process_state" == Z* ]]; then
    echo "Error: $name process exited before gRPC port became ready (pid=$pid)."
    print_file_debug "$name" "$log_file"
    dump_debug_snapshot
    exit 1
  fi
}

wait_for_port() {
  local name="$1"
  local port="$2"
  local pid="$3"
  local log_file="$4"
  local elapsed=0
  local poll_count=0
  while true; do
    check_process_alive "$name" "$pid" "$log_file"
    if "$PYTHON_BIN" - "$port" <<'PY'
import socket
import sys

port = int(sys.argv[1])
try:
  socket.create_connection(("localhost", port), timeout=1).close()
except OSError:
  sys.exit(1)
PY
    then
      echo "$name port $port is ready after ${elapsed}s."
      return
    fi
    if (( elapsed >= WAIT_TIMEOUT_SECS )); then
      echo "Error: timed out waiting ${WAIT_TIMEOUT_SECS}s for $name port $port."
      dump_debug_snapshot
      exit 1
    fi
    echo "Waiting for $name port $port... elapsed=${elapsed}s pid=$pid log=$log_file"
    if (( poll_count == 0 || poll_count % WAIT_DEBUG_EVERY_POLLS == 0 )); then
      print_process_debug "$name" "$pid"
      print_port_debug "$port"
      print_file_debug "$name" "$log_file"
    fi
    sleep "$WAIT_POLL_SECS"
    elapsed=$((elapsed + WAIT_POLL_SECS))
    poll_count=$((poll_count + 1))
  done
}

on_shutdown_signal() {
  SHUTDOWN_SIGNAL_COUNT=$((SHUTDOWN_SIGNAL_COUNT + 1))
  if (( SHUTDOWN_SIGNAL_COUNT == 1 )); then
    DRAIN_START_SECONDS=$SECONDS
    print_section "graceful shutdown"
    echo "Received $1. Draining workers so the trainer can finalize its"
    echo "checkpoint. Press Ctrl+C again (after ${LOCAL_FORCE_ARM_SECS}s) to ABANDON"
    echo "the in-flight checkpoint and kill workers immediately."
    exit 130
  elif (( SECONDS - DRAIN_START_SECONDS < LOCAL_FORCE_ARM_SECS )); then
    echo "Ignoring rapid $1 (within the ${LOCAL_FORCE_ARM_SECS}s grace period)."
    echo "Press Ctrl+C again if you really want to abandon the checkpoint."
  else
    echo "Received $1. Killing workers immediately."
    FORCE_KILL=1
  fi
}

cleanup() {
  trap - EXIT ERR
  # Entering cleanup starts the drain. Mark it so a Ctrl+C during the drain
  # takes the grace-period / force-kill path in `on_shutdown_signal` instead of
  # `exit 130`, which would abort cleanup and orphan the workers.
  if (( SHUTDOWN_SIGNAL_COUNT == 0 )); then
    SHUTDOWN_SIGNAL_COUNT=1
    DRAIN_START_SECONDS=$SECONDS
  fi
  local trainer_pids=()
  local worker_pids=()
  local all_pids=()

  if [[ -n "${TRAINER_PID:-}" ]]; then
    trainer_pids+=("$TRAINER_PID")
    all_pids+=("$TRAINER_PID")
  fi
  for pid in "${ROLLOUT_PID:-}" "${AUX_ROLLOUT_PIDS[@]}" "${INFERENCE_PID:-}"; do
    if [[ -n "$pid" ]]; then
      worker_pids+=("$pid")
      all_pids+=("$pid")
    fi
  done

  if (( ${#all_pids[@]} == 0 )); then
    return
  fi

  echo "Cleaning up worker processes: ${all_pids[*]}"
  echo "Waiting worker processes shutdown (grace period: ${LOCAL_TRAINER_SHUTDOWN_GRACE_SECS} seconds)"
  kill "${all_pids[@]}" 2>/dev/null || true
  local waited=0
  local poll_interval=2
  while true; do
    if (( FORCE_KILL == 1 )); then
      echo "Aborting after ${waited}s at user request."
      break
    fi
    local alive=0
    for pid in "${worker_pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        if (( waited >= LOCAL_WORKER_SHUTDOWN_GRACE_SECS )); then
          kill -9 "$pid" 2>/dev/null || true
        else
          alive=1
        fi
      fi
    done
    for pid in "${trainer_pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        if (( waited >= LOCAL_TRAINER_SHUTDOWN_GRACE_SECS )); then
          kill -9 "$pid" 2>/dev/null || true
        else
          alive=1
        fi
      fi
    done
    if (( alive == 0 )); then
      break
    fi
    sleep "$poll_interval" || true
    waited=$((waited + poll_interval))
  done
  for pid in "${all_pids[@]}"; do
    kill -9 "$pid" 2>/dev/null || true
  done
  wait "${all_pids[@]}" 2>/dev/null || true
  echo "Workers stopped after ${waited}s of graceful drain."
}

trap on_error ERR
trap cleanup EXIT
trap 'on_shutdown_signal SIGINT' INT
trap 'on_shutdown_signal SIGTERM' TERM

if is_true "${LOCAL_DOWNLOAD_MODEL_WEIGHTS}"; then
  ensure_model_dir_for "${ACTOR_MODEL_ID}" "${ACTOR_MODEL_DIR}"
  if [[ "${ROLLOUT_MODEL_DIR}" != "${ACTOR_MODEL_DIR}" ]]; then
    ensure_model_dir_for "${ROLLOUT_MODEL_ID}" "${ROLLOUT_MODEL_DIR}"
  fi
  for idx in "${!AUX_ROLLOUT_NAMES[@]}"; do
    pool_model_dir="${AUX_ROLLOUT_MODEL_DIRS[$idx]}"
    if [[ -n "${AUX_ROLLOUT_MODEL_IDS[$idx]}" && -n "${pool_model_dir}" && "${pool_model_dir}" != "${ACTOR_MODEL_DIR}" && "${pool_model_dir}" != "${ROLLOUT_MODEL_DIR}" ]]; then
      ensure_model_dir_for "${AUX_ROLLOUT_MODEL_IDS[$idx]}" "${pool_model_dir}"
    fi
  done
  # The converted MaxText checkpoint is the trainer's starting point.
  if runs_trainer_node; then
    convert_maxtext_ckpt
  fi
fi

mkdir -p "$LOG_ROOT" "$ARTIFACT_ROOT"
: > "$TRAINER_LOG"
: > "$ROLLOUT_LOG"
for log in "${AUX_ROLLOUT_LOGS[@]}"; do
  : > "$log"
done
: > "$INFERENCE_LOG"
: > "$ORCHESTRATOR_LOG"

configure_local_worker_env() {
  local role_framework="$1"
  local role_accelerator="$2"
  local role_devices="$3"
  local use_pathways="$4"

  if [[ "${role_accelerator}" == "gpu" ]]; then
    unset TPU_VISIBLE_DEVICES TPU_VISIBLE_CHIPS TPU_CHIPS_PER_HOST_BOUNDS TPU_HOST_BOUNDS LIBTPU_INIT_ARGS
    if [[ -n "${role_devices}" ]]; then
      export CUDA_VISIBLE_DEVICES="${role_devices}"
    else
      unset CUDA_VISIBLE_DEVICES
    fi
    if [[ "${role_framework}" == "jax" ]]; then
      export JAX_PLATFORMS=cuda,cpu
    else
      unset JAX_PLATFORMS
    fi
    return
  fi

  unset CUDA_VISIBLE_DEVICES
  if is_true "${use_pathways}"; then
    export JAX_PLATFORMS=proxy,cpu
    export JAX_BACKEND_TARGET="${LOCAL_JAX_BACKEND_TARGET}"
    export TRAINER_PATHWAYS_LOCAL_INIT=1
    unset TPU_VISIBLE_DEVICES TPU_VISIBLE_CHIPS LIBTPU_INIT_ARGS
  else
    if [[ "${role_framework}" == "jax" ]]; then
      export JAX_PLATFORMS=tpu,cpu
    else
      unset JAX_PLATFORMS
    fi
    export TPU_VISIBLE_DEVICES="${role_devices}"
    export TPU_VISIBLE_CHIPS="${TPU_VISIBLE_DEVICES}"
    export TPU_CHIPS_PER_HOST_BOUNDS="${LOCAL_TPU_CHIPS_PER_HOST_BOUNDS}"
    export TPU_HOST_BOUNDS="${LOCAL_TPU_HOST_BOUNDS}"
    export LIBTPU_INIT_ARGS="--deepsea_chips_per_host_bounds=${LOCAL_TPU_CHIPS_PER_HOST_BOUNDS} --deepsea_host_bounds=${LOCAL_TPU_HOST_BOUNDS}"
  fi
  if is_true "${LOCAL_ALLOW_MULTIPLE_LIBTPU_LOAD}"; then
    export ALLOW_MULTIPLE_LIBTPU_LOAD=1
  fi
}

if runs_trainer_node; then
  echo "Launching trainer node (${TRAINER_FRAMEWORK}:${TRAINER_ACCELERATOR}) on devices ${LOCAL_TRAINER_DEVICES}..."
  (
    configure_local_worker_env "${TRAINER_FRAMEWORK}" "${TRAINER_ACCELERATOR}" "${LOCAL_TRAINER_DEVICES}" "${LOCAL_TRAINER_PATHWAYS}"
    export PYTHONUNBUFFERED=1
    export_env "${ROLE_ENV_TRAINER}"
    print_env "Trainer" "${ROLE_ENV_TRAINER}"
    print_command "Trainer command" "${TRAINER_CMD[@]}"
    exec "${TRAINER_CMD[@]}" > "$TRAINER_LOG" 2>&1
  ) &
  TRAINER_PID=$!
  echo "Trainer pid=$TRAINER_PID log=$TRAINER_LOG"
fi

echo "Launching rollout node (${ROLLOUT_FRAMEWORK}:${ROLLOUT_ACCELERATOR}) on devices ${LOCAL_ROLLOUT_DEVICES}..."
(
  configure_local_worker_env "${ROLLOUT_FRAMEWORK}" "${ROLLOUT_ACCELERATOR}" "${LOCAL_ROLLOUT_DEVICES}" "false"
  export_sandbox_env
  export PYTHONUNBUFFERED=1
  export_env "${ROLE_ENV_ROLLOUT}"
  print_env "Rollout" "${ROLE_ENV_ROLLOUT}"
  print_command "Rollout command" "${ROLLOUT_CMD[@]}"
  exec "${ROLLOUT_CMD[@]}" > "$ROLLOUT_LOG" 2>&1
) &
ROLLOUT_PID=$!
echo "Rollout pid=$ROLLOUT_PID log=$ROLLOUT_LOG"

for idx in "${!AUX_ROLLOUT_NAMES[@]}"; do
  pool_name="${AUX_ROLLOUT_NAMES[$idx]}"
  pool_framework="${AUX_ROLLOUT_FRAMEWORKS[$idx]}"
  pool_accelerator="${AUX_ROLLOUT_ACCELERATORS[$idx]}"
  _build_aux_rollout_cmd "${pool_framework}" "${pool_accelerator}" "${AUX_ROLLOUT_MAINS[$idx]}"
  echo "Launching rollout pool '${pool_name}' (${pool_framework}:${pool_accelerator}) on devices ${AUX_ROLLOUT_DEVICES[$idx]}..."
  (
    LOCAL_TPU_CHIPS_PER_HOST_BOUNDS="${AUX_ROLLOUT_TPU_CHIPS_BOUNDS[$idx]}"
    LOCAL_TPU_HOST_BOUNDS="${AUX_ROLLOUT_TPU_HOST_BOUNDS[$idx]}"
    configure_local_worker_env "${pool_framework}" "${pool_accelerator}" "${AUX_ROLLOUT_DEVICES[$idx]}" "false"
    export_sandbox_env
    export TUNIX_POOL_NAME="${pool_name}" PYTHONUNBUFFERED=1
    export_env "${AUX_ROLLOUT_ROLE_ENVS[$idx]}"
    exec "${AUX_ROLLOUT_CMD[@]}" > "${AUX_ROLLOUT_LOGS[$idx]}" 2>&1
  ) &
  AUX_ROLLOUT_PIDS+=("$!")
done

if is_true "${RUN_INFERENCE_NODE}"; then
  echo "Launching reference inference node (${INFERENCE_FRAMEWORK}:${INFERENCE_ACCELERATOR}) on devices ${LOCAL_INFERENCE_DEVICES}..."
  (
    configure_local_worker_env "${INFERENCE_FRAMEWORK}" "${INFERENCE_ACCELERATOR}" "${LOCAL_INFERENCE_DEVICES}" "false"
    export PYTHONUNBUFFERED=1
    export_env "${ROLE_ENV_INFERENCE}"
    print_env "Inference" "${ROLE_ENV_INFERENCE}"
    print_command "Inference command" "${INFERENCE_CMD[@]}"
    exec "${INFERENCE_CMD[@]}" > "$INFERENCE_LOG" 2>&1
  ) &
  INFERENCE_PID=$!
  echo "Inference pid=$INFERENCE_PID log=$INFERENCE_LOG"
fi

echo "Waiting for gRPC servers to bind..."
if runs_trainer_node; then
  wait_for_port "trainer" "$TRAINER_PORT" "$TRAINER_PID" "$TRAINER_LOG"
fi
wait_for_port "rollout" "$ROLLOUT_PORT" "$ROLLOUT_PID" "$ROLLOUT_LOG"
for idx in "${!AUX_ROLLOUT_NAMES[@]}"; do
  wait_for_port "rollout:${AUX_ROLLOUT_NAMES[$idx]}" "${AUX_ROLLOUT_PORTS[$idx]}" "${AUX_ROLLOUT_PIDS[$idx]}" "${AUX_ROLLOUT_LOGS[$idx]}"
done
if is_true "${RUN_INFERENCE_NODE}"; then
  wait_for_port "inference" "$INFERENCE_PORT" "$INFERENCE_PID" "$INFERENCE_LOG"
fi

echo "Launching CPU orchestrator..."
(
  export JAX_PLATFORMS=cpu
  export PYTHONUNBUFFERED=1
  export_sandbox_env
  export_env "${ROLE_ENV_ORCHESTRATOR}"
  print_env "Orchestrator" "${ROLE_ENV_ORCHESTRATOR}"
  print_command "Orchestrator command" "${ORCHESTRATOR_CMD[@]}"
  "${ORCHESTRATOR_CMD[@]}" > "$ORCHESTRATOR_LOG" 2>&1
)

echo "Distributed RL pipeline finished successfully."
if runs_trainer_node; then
  echo "Trainer log:      $TRAINER_LOG"
fi
echo "Rollout log:      $ROLLOUT_LOG"
if is_true "${RUN_INFERENCE_NODE}"; then
  echo "Inference log:    $INFERENCE_LOG"
fi
echo "Orchestrator log: $ORCHESTRATOR_LOG"
