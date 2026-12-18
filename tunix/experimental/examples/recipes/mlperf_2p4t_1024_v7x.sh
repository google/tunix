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

# Launches the MLPerf DeepSWE 2.4T recipe (`mlperf_2p4t_1024_v7x.yaml`:
# Qwen3.8-2.4T-A95B MoE on 1,024 compute TPU v7x chips — 512c JAX MaxText
# trainer and 16x32c multi-host TorchTPU vLLM rollouts — plus a 4c CPU-only
# orchestrator, 1,028 physical chips total) on GKE through the shared launcher
# (`tunix/deployment/`). Pass per-run settings as `section.key=value`
# arguments (including `cluster_config.k8s.kueue_queue_name=<queue>`,
# `cluster_config.k8s.namespace=<ns>`, and
# `cluster_config.k8s.tpu_reservation=<name>` as needed); see `README.md`.

set -Eeuo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared by the trainer container (`LIBTPU_INIT_ARGS`), the Pathways workers,
# and the Pathways proxy (its `--xla_*` flags).
# Note: TPU v7x caps scoped VMEM at 67,043,328 bytes (65472 KiB); 65536 KiB is
# rejected with `INVALID_ARGUMENT` in `pathways-rm`.
trainer_libtpu_flags=(
  --DANGEROUS_tpu_runtime_abi_verification_disabled=true
  --xla_tpu_use_tc_device_shape_on_sc=true
  --xla_sc_disable_megacore_partitioning=true
  --xla_tpu_enable_offloading_gather_to_sparsecore=false
  --xla_tpu_enable_sparse_core_collective_offload_all_gather=true
  --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true
  --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true
  --xla_tpu_enable_sparse_core_reduce_scatter_v2=true
  --xla_tpu_use_single_sparse_core_for_all_gather_offload=true
  --xla_tpu_use_single_sparse_core_for_reduce_scatter_offload=true
  --xla_tpu_enable_concurrent_sparse_core_offloading=true
  # Preserve optimization barriers required by
  # `moe_ring_pipeline_mode=software_pipeline`.
  --xla_tpu_aggressive_opt_barrier_removal=false
  --xla_tpu_scoped_vmem_limit_kib=65472
  --xla_tpu_enable_sublane_major_scaling_bitcast_fusion=false
  --xla_tpu_enable_offloading_copy_to_sparsecore=false
  --xla_tpu_dvfs_p_state=7
)
# Reserve ~10 GiB of TPU v7x HBM headroom for Raiden FFI staging buffers by
# default; set TRAINER_MAX_HBM_SIZE_MIB=0 to disable the cap.
: "${TRAINER_MAX_HBM_SIZE_MIB:=84992}"
if [[ -n "${TRAINER_MAX_HBM_SIZE_MIB}" && "${TRAINER_MAX_HBM_SIZE_MIB}" != "0" ]]; then
  trainer_libtpu_flags+=(
    "--xla_tpu_max_hbm_size_mib=${TRAINER_MAX_HBM_SIZE_MIB}"
  )
fi
trainer_libtpu_args="${trainer_libtpu_flags[*]}"
xla_flags=""
for flag in "${trainer_libtpu_flags[@]}"; do
  if [[ "${flag}" == --xla_* ]]; then
    xla_flags+="${flag} "
  fi
done
# TODO(b/573199194): remove once Tunix upgrades to jax>=0.12.0.
proxy_extra_args="${xla_flags% } --temporary_flags_for_debugging=temporary_flag_for_debugging_test_only_hold_death_ref=false;;;temporary_flag_for_debugging_pipe_unreachable_timeout=60s;;;temporary_flag_for_debugging_executable_verify_input_devices=false"

# The libtpu flags go to the trainer process, the Pathways workers and (the
# `--xla_*` ones) the Pathways proxy. `mlperf_2p4t_1024_v7x.yaml` holds the
# other Pathways, TorchTPU Ray, and Raiden settings.
exec "${DIR}/../../../deployment/launch/launch.sh" \
  "override_config_file=${DIR}/mlperf_2p4t_1024_v7x.yaml" \
  "cluster_config.roles.trainer.env.LIBTPU_INIT_ARGS=${trainer_libtpu_args}" \
  "cluster_config.pathways.worker_env.LIBTPU_INIT_ARGS=${trainer_libtpu_args} --megascale_port=-1 --xprof_compress_jftrace=true" \
  "cluster_config.pathways.proxy_extra_args=${proxy_extra_args}" \
  "$@"
