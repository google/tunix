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

"""Shared Cerebro runtime helpers for disaggregated and colocated RL drivers.

Connects a single Python driver process to a Cerebro cluster (remote TPU/CPU
controller via `--cerebro_controller_address`, or local in-process CPU workers
for hermetic tests), partitions cluster slices into trainer and rollout meshes,
builds `MaxTextTrainingEngine` and in-process
`RolloutManager(InprocessVllmSampler)`
instances on explicit meshes, transfers weights via `jax.device_put` (Cerebro
`IfrtClient::ReshardArrays`), and offloads/restores trainer state via
`pinned_host` for colocated execution.
"""

from __future__ import annotations

import collections
from collections.abc import Iterator, Mapping, Sequence
from concurrent import futures
import contextlib
import dataclasses
import functools
import gc
import importlib
import math
import os
import time
from typing import Any, Literal, Protocol, runtime_checkable

from absl import logging
from flax import nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from tunix.common import datatypes as common_datatypes
from tunix.experimental.standalone_rl import config as config_lib
from tunix.experimental.standalone_rl import driver as driver_lib
from tunix.experimental.standalone_rl import rollout_server
from tunix.rl import utils as rl_utils
from tunix.rl.common import registry
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.rollout import inprocess_vllm_sampler
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.train import abstract_trainer
from tunix.rl.weight_sync import weight_sync

_OPTIMIZER_STATE_KEY = "optimizer"

_cerebro_client = None


def init_cerebro_jax() -> list[Any]:
  """Activates the Cerebro JAX backend (via IFRT proxy or direct) and lists devices."""
  requested_platform = os.environ.get("JAX_PLATFORMS", "").strip().lower()
  use_proxy = requested_platform == "proxy" or (
      not requested_platform
      and _cerebro_client is None
      and bool(os.environ.get("JAX_BACKEND_TARGET"))
  )
  if use_proxy:
    os.environ["JAX_PLATFORMS"] = "proxy"
    jax.config.update("jax_platforms", "proxy")
    # Register the IFRT proxy backend factory (via pathwaysutils) when running
    # against an out-of-process proxy server (reusing driver._init_jax_runtime).
    driver_lib._init_jax_runtime()  # pylint: disable=protected-access
    backend = jax.extend.backend.get_backend("proxy")
    runtime_type = str(backend.runtime_type)
    if not runtime_type.startswith("proxy"):
      raise RuntimeError(
          "Expected IFRT proxy JAX backend (runtime_type starting with"
          f" 'proxy'), got runtime_type={runtime_type!r}."
      )
  else:
    if _cerebro_client is None:
      raise ImportError(
          "Neither JAX_PLATFORMS=proxy (with JAX_BACKEND_TARGET) nor the"
          " in-process Cerebro JAX IFRT client is configured."
      )
    os.environ["JAX_PLATFORMS"] = "cerebro"
    jax.config.update("jax_platforms", "cerebro")
    backend = jax.extend.backend.get_backend("cerebro")
    runtime_type = str(backend.runtime_type)
    if runtime_type != "cerebro":
      raise RuntimeError(
          f"Expected Cerebro JAX backend, got runtime_type={runtime_type!r}."
      )
  devices = list(jax.devices())
  if not devices:
    raise RuntimeError(f"{runtime_type} backend reported zero devices.")
  slices = collections.Counter(getattr(d, "slice_index", 0) for d in devices)
  logging.info(
      "Initialized Cerebro JAX backend: platform=%s runtime_type=%s"
      " total_devices=%d slices=%s",
      backend.platform,
      runtime_type,
      len(devices),
      dict(sorted(slices.items())),
  )
  return devices


def _device_locality_key(dev: Any) -> tuple[int, int, int]:
  """Returns `(slice_index, worker_index, device_id)` for host-local ordering.

  On single-controller Cerebro, `process_index` is 0 for every device, so
  `virtual_task_index` identifies the host worker within its slice (matching
  Orbax's Pathways convention). Falls back to `process_index` when
  `virtual_task_index` is unset (e.g. multi-controller JAX or local devices).
  """
  slice_idx = getattr(dev, "slice_index", None)
  norm_slice = 0 if slice_idx is None else int(slice_idx)
  vtask = getattr(dev, "virtual_task_index", None)
  if vtask is not None:
    worker_idx = int(vtask)
  else:
    worker_idx = int(getattr(dev, "process_index", 0))
  return (norm_slice, worker_idx, int(dev.id))


def _group_devices_by_slice(devices: Sequence[Any]) -> list[list[Any]]:
  """Groups devices by `slice_index` (preserving order within each slice)."""
  by_slice: dict[int, list[Any]] = collections.defaultdict(list)
  for dev in devices:
    slice_idx = getattr(dev, "slice_index", None)
    by_slice[0 if slice_idx is None else int(slice_idx)].append(dev)
  return [by_slice[idx] for idx in sorted(by_slice)]


def partition_devices(
    devices: Sequence[Any],
    *,
    mode: Literal["disaggregated", "colocated"],
    trainer_slices: int = 1,
    rollout_replicas: int = 1,
    trainer_device_count: int = 0,
) -> tuple[list[Any], list[list[Any]]]:
  """Partitions Cerebro cluster devices into trainer and per-replica rollout sets.

  Args:
    devices: Full list of cluster devices from `jax.devices()`.
    mode: `"disaggregated"` assigns disjoint slices/devices to trainer and
      rollout replicas; `"colocated"` assigns the same devices to both trainer
      and rollout replicas.
    trainer_slices: Number of TPU slices assigned to the trainer when the
      cluster exposes multiple `slice_index` groups (disaggregated mode).
    rollout_replicas: Number of rollout replicas to form.
    trainer_device_count: Optional explicit trainer device count when the
      cluster has a single `slice_index` (e.g. local CPU tests or sub-slice
      partitioning). If 0, defaults to splitting evenly across slices or
      `len(devices) // (1 + rollout_replicas)`.

  Returns:
    `(trainer_devices, rollout_device_groups)` where `rollout_device_groups`
    has length `rollout_replicas`.
  """
  if rollout_replicas <= 0:
    raise ValueError(f"rollout_replicas must be > 0, got {rollout_replicas}.")
  all_devices = list(devices)
  if not all_devices:
    raise ValueError("partition_devices requires at least one device.")

  if mode == "colocated":
    if len(all_devices) % rollout_replicas != 0:
      raise ValueError(
          f"Colocated mode requires total devices ({len(all_devices)}) to be"
          f" divisible by rollout_replicas ({rollout_replicas})."
      )
    # Sort rollout slices by (slice, worker, id) so sub-slice replicas (e.g.
    # 16x 4-chip replicas on a 4x4x4 host-group of 16 workers) stay host-local
    # without altering `trainer_devices` order for MaxText mesh creation.
    ordered = sorted(all_devices, key=_device_locality_key)
    per_replica = len(ordered) // rollout_replicas
    rollout_groups = [
        ordered[i * per_replica : (i + 1) * per_replica]
        for i in range(rollout_replicas)
    ]
    return all_devices, rollout_groups

  if mode != "disaggregated":
    raise ValueError(
        f"Unsupported mode {mode!r}; expected 'disaggregated' or 'colocated'."
    )

  slices = _group_devices_by_slice(all_devices)
  if len(slices) > 1 and trainer_device_count <= 0:
    if trainer_slices <= 0 or trainer_slices >= len(slices):
      raise ValueError(
          "Disaggregated mode requires 1 <= trainer_slices < num_slices"
          f" ({len(slices)}), got trainer_slices={trainer_slices}."
      )
    # Place the largest slices on the trainer first (stable sort keeps
    # ascending slice_index order for uniform clusters), so heterogeneous
    # clusters (e.g. 1x 4x4x4 + 16x 2x2x1) assign deterministically regardless
    # of worker registration order.
    slices.sort(key=len, reverse=True)
    trainer_devices = [d for s in slices[:trainer_slices] for d in s]
    rem_slices = slices[trainer_slices:]
    if len(rem_slices) % rollout_replicas == 0:
      slices_per_replica = len(rem_slices) // rollout_replicas
      rollout_groups = [
          [
              d
              for s in rem_slices[
                  i * slices_per_replica : (i + 1) * slices_per_replica
              ]
              for d in s
          ]
          for i in range(rollout_replicas)
      ]
      return trainer_devices, rollout_groups
    rem_devices = [d for s in rem_slices for d in s]
  else:
    n_train = (
        trainer_device_count
        if trainer_device_count > 0
        else len(all_devices) // (1 + rollout_replicas)
    )
    if n_train <= 0 or n_train >= len(all_devices):
      raise ValueError(
          f"Cannot split {len(all_devices)} devices into trainer ({n_train})"
          f" and {rollout_replicas} rollout replica(s)."
      )
    trainer_devices = all_devices[:n_train]
    rem_devices = all_devices[n_train:]

  if len(rem_devices) % rollout_replicas != 0:
    raise ValueError(
        f"Remaining rollout devices ({len(rem_devices)}) must be divisible by"
        f" rollout_replicas ({rollout_replicas})."
    )
  ordered_rem = sorted(rem_devices, key=_device_locality_key)
  per_replica = len(ordered_rem) // rollout_replicas
  rollout_groups = [
      ordered_rem[i * per_replica : (i + 1) * per_replica]
      for i in range(rollout_replicas)
  ]
  return trainer_devices, rollout_groups


def build_rollout_mesh(
    cfg: config_lib.StandaloneRLConfig,
    devices: Sequence[Any],
) -> jax.sharding.Mesh:
  """Builds a rollout `jax.sharding.Mesh` on `devices` matching `cfg.rollout`."""
  rc = cfg.rollout
  n_dev = len(devices)
  dp = rc.data_parallel_size
  tp = rc.tensor_parallel_size
  ep = rc.expert_parallel_size
  if dp * tp * ep != n_dev:
    raise ValueError(
        f"Rollout parallelism dp={dp} * tp={tp} * ep={ep} = {dp * tp * ep}"
        f" does not match rollout replica device count {n_dev}."
    )
  dev_arr = np.asarray(list(devices))
  if ep > 1:
    return jax.sharding.Mesh(dev_arr.reshape(dp, ep, tp), ("fsdp", "ep", "tp"))
  return jax.sharding.Mesh(dev_arr.reshape(dp, tp), ("fsdp", "tp"))


@runtime_checkable
class OffloadableTrainer(Protocol):
  """Canonical contract for trainers whose state can be offloaded to host."""

  _compiled: bool

  @property
  def state(self) -> nnx.Module:
    ...

  def _optimizer_offload_enabled(self) -> bool:
    ...

  def _invalidate_pure_state(self) -> None:
    ...

  def _refresh_pure_state(self) -> None:
    ...


@runtime_checkable
class ColocatedTrainer(
    OffloadableTrainer, abstract_trainer.AbstractTrainer, Protocol
):
  """Canonical contract for colocated RL trainers."""


def build_maxtext_trainer_on_devices(
    cfg: config_lib.StandaloneRLConfig,
    *,
    devices: Sequence[Any],
    pad_id: int,
    preferred_device_order: Sequence[Any] | None = None,
) -> ColocatedTrainer:
  """Constructs `MaxTextTrainingEngine` placed exclusively on `devices`."""
  from tunix.utils import maxtext_utils  # pylint: disable=g-import-not-at-top

  tc = cfg.trainer
  rc = cfg.rollout
  adamw_options = maxtext_utils.AdamWOptions(
      b1=tc.adam_b1,
      b2=tc.adam_b2,
      eps=tc.adam_eps,
      weight_decay=tc.weight_decay,
      gradient_clipping_threshold=tc.max_grad_norm,
  )
  use_packing = tc.max_seq_tokens_per_device > 0 or bool(
      tc.maxtext_extra_config.get("packing", False)
  )
  if use_packing:
    grad_accum = 1
  else:
    grad_accum = max(
        1,
        (cfg.algo.batch_size * cfg.algo.num_generations)
        // max(1, tc.train_micro_batch_size),
    )
  num_trainer_slices = len(_group_devices_by_slice(devices))
  extra_flags = list(
      driver_lib._format_maxtext_extra_flags(tc.maxtext_extra_config)  # pylint: disable=protected-access
  )
  if not any(f.startswith("num_slices=") for f in extra_flags):
    extra_flags.append(f"num_slices={num_trainer_slices}")

  maxtext_cfg = maxtext_utils.build_maxtext_config(
      model_name=cfg.model.maxtext_model_name,
      worker_id=f"{cfg.run_name}-trainer",
      train_micro_batch_size=tc.train_micro_batch_size,
      mesh_fsdp=tc.mesh_fsdp,
      mesh_tp=tc.mesh_tp,
      mesh_expert=tc.mesh_expert,
      mesh_context=tc.mesh_context,
      num_devices=len(devices),
      max_prompt_length=rc.max_prompt_length,
      max_response_length=rc.max_response_length,
      learning_rate=tc.learning_rate,
      warmup_steps_fraction=tc.warmup_steps_fraction,
      adamw_options=adamw_options,
      load_parameters_path=cfg.model.model_path,
      padded_moe_mlp_dim=tc.padded_moe_mlp_dim,
      base_output_directory=tc.maxtext_output_dir,
      gradient_accumulation_steps=grad_accum,
      checkpoint_save_interval_steps=tc.save_interval_steps,
      checkpoint_max_to_keep=tc.checkpoint_max_to_keep,
      base_num_kv_heads=tc.base_num_kv_heads,
      rollout_mesh_tp=rc.tensor_parallel_size,
      prefuse_moe_weights=tc.prefuse_moe_weights,
      use_weight_converter=cfg.weight_sync.use_weight_converter,
      max_seq_token_per_tpu=tc.max_seq_tokens_per_device,
      weight_dtype=cfg.model.load_dtype,
      attention=tc.attention,
      device_host_concurrent_gb=tc.ckpt_d2h_concurrent_gb,
      extra_flags=extra_flags,
      skip_step_on_nan=tc.skip_step_on_nan,
  )
  _, _, m_utils = maxtext_utils.maxtext_modules()
  devices_array = m_utils.create_device_mesh(maxtext_cfg, devices=list(devices))
  if preferred_device_order is not None:
    preferred_list = list(preferred_device_order)
    expected_ids = sorted(int(d.id) for d in devices_array.flat)
    preferred_ids = sorted(int(d.id) for d in preferred_list)
    if preferred_ids != expected_ids:
      raise ValueError(
          "preferred_device_order must contain the exact same devices as the"
          f" trainer mesh (expected ids={expected_ids}, got"
          f" ids={preferred_ids})."
      )
    devices_array = np.asarray(preferred_list).reshape(devices_array.shape)
  mesh = jax.sharding.Mesh(devices_array, maxtext_cfg.mesh_axes)
  logging.info(
      "Created MaxText trainer mesh on %d Cerebro device(s): %s",
      len(devices),
      mesh,
  )
  return maxtext_utils.create_maxtext_engine(
      maxtext_cfg,
      mesh=mesh,
      tokenizer_pad_id=pad_id,
      wrap_with_tunix_adapter=True,
  )


def build_inprocess_rollout_manager(
    cfg: config_lib.StandaloneRLConfig,
    *,
    replica_index: int,
    mesh: jax.sharding.Mesh,
    tokenizer: Any,
    eos_ids: Sequence[int],
    partial_rollout: bool,
    free_kv_cache_during_weight_sync: bool = False,
) -> tuple[
    inprocess_vllm_sampler.InprocessVllmSampler, manager_lib.RolloutManager
]:
  """Constructs an in-process `InprocessVllmSampler` + `RolloutManager` on `mesh`."""
  os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
  os.environ.setdefault("VLLM_TPU_RPA_VERSION", "2")
  os.environ.setdefault("DISABLE_MOSAIC_ATTN", "1")
  os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
  os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
  # On single-controller Cerebro (`jax.process_count() == 1`), `VllmSampler`
  # does not automatically disable tpu-inference's multiprocess DP rewrite.
  os.environ.setdefault("TPU_MULTIPROCESS_DP", "0")
  os.environ.setdefault("NEW_MODEL_DESIGN", "1")

  from tunix.generate import tokenizer_adapter  # pylint: disable=g-import-not-at-top

  importlib.import_module(cfg.task.registry_module)
  worker_id = f"rollout-{replica_index}"
  base_rollout_cfg = config_lib.build_rollout_worker_config(
      cfg, replica_index=replica_index, eos_token_ids=eos_ids
  )
  # `InprocessVllmSampler` delegates to `VllmSampler`, which already decodes
  # completed sequences once in `_decode_single_output` and automatically turns
  # incremental detokenization back on when string `stop` sequences are set.
  # Keeping `detokenize=False` here avoids per-step `hf.decode` calls inside
  # vLLM's `LogprobsProcessor` across hundreds of concurrent DP requests.
  sampling_kwargs = dict(base_rollout_cfg.rollout_vllm_sampling_kwargs)
  sampling_kwargs.pop("detokenize", None)
  rollout_cfg = dataclasses.replace(
      base_rollout_cfg,
      weight_sync_mode=weight_sync.WeightSyncMode.NONE,
      partial_rollout=partial_rollout,
      rollout_vllm_free_kv_cache_during_weight_sync=(
          free_kv_cache_during_weight_sync
      ),
      rollout_vllm_delete_dst_buffers=True,
      rollout_vllm_sampling_kwargs=sampling_kwargs,
  )
  sampler = inprocess_vllm_sampler.InprocessVllmSampler(
      server_id=worker_id,
      tokenizer=tokenizer,
      config=rollout_cfg,
      mesh=mesh,
      max_concurrency=cfg.rollout.max_concurrency,
  )
  sampler.initialize()
  manager = manager_lib.RolloutManager(
      config=rollout_cfg,
      sampler=sampler,
      env_factory=registry.ENV_REGISTRY.get(cfg.task.env_name),
      agent_factory=registry.AGENT_REGISTRY.get(cfg.task.agent_name),
      env_config=dict(cfg.task.env_kwargs),
      agent_config=dict(cfg.task.agent_kwargs),
      tokenizer=tokenizer_adapter.TokenizerAdapter(tokenizer),
      chat_parser=rollout_server._build_chat_parser(cfg, tokenizer),  # pylint: disable=protected-access
      staging_buffer=None,
  )
  logging.info(
      "Initialized in-process rollout replica %s on %d Cerebro device(s)"
      " (partial_rollout=%s, free_kv_cache=%s).",
      worker_id,
      mesh.size,
      partial_rollout,
      free_kv_cache_during_weight_sync,
  )
  return sampler, manager


def configure_routed_experts(
    cfg: config_lib.StandaloneRLConfig,
    assembler: batch_assembly.SequencePackedBatchAssembler,
    managers: Sequence[manager_lib.RolloutManager],
) -> None:
  """Registers the routed-experts wire spec on `assembler` when enabled."""
  if not cfg.rollout.return_routed_experts:
    return
  routed_shape = managers[0].sampler.routed_experts_shape()
  if routed_shape is None:
    raise RuntimeError(
        "rollout.return_routed_experts=True but rollout sampler reported no"
        " routed_experts_shape."
    )
  encoding = common_datatypes.resolve_routed_experts_wire_encoding(
      cfg.rollout.routed_experts_encode_mode,
      cfg.rollout.routed_experts_num_experts,
  )
  assembler.set_routed_experts_spec(
      batch_assembly.RoutedExpertsSpec(
          num_layers=routed_shape[0],
          top_k=routed_shape[1],
          encoding=encoding,
      )
  )


def _resolve_jnp_dtype(dtype_name: str) -> jnp.dtype:
  return jnp.dtype(dtype_name)


def _iter_jax_arrays(tree: Any) -> list[jax.Array]:
  """Collects all `jax.Array` leaves in `tree`, unwrapping `nnx.Variable`s."""
  arrays: list[jax.Array] = []
  for leaf in jax.tree.leaves(tree):
    if isinstance(leaf, nnx.Variable):
      leaf = leaf[...]
    if isinstance(leaf, jax.Array):
      arrays.append(leaf)
  return arrays


def _flatten_param_keys(tree: Any) -> dict[tuple[str, ...], Any]:
  """Flattens a nested mapping / NNX state into normalized `(str, ...)` keys."""
  node = tree
  while isinstance(node, Mapping) and "base" in node:
    node = node["base"]
  while isinstance(node, Mapping) and "model" in node:
    node = node["model"]
  if hasattr(node, "to_pure_dict"):
    node = node.to_pure_dict()
  if not isinstance(node, Mapping):
    return {}
  return {
      tuple(str(part) for part in k): v
      for k, v in traverse_util.flatten_dict(node).items()
  }


def extract_rollout_weights(
    trainer: Any,
    *,
    rollout_dtype: str = "bfloat16",
    detach: bool = False,
) -> Any:
  """Extracts trainable weights from `trainer` for rollout weight sync.

  Uses `trainer._weight_converter.convert(..., target_state=None)` when the
  trainer enables MaxText's weight converter (required for inhomogeneous
  cycle-scanned MoE architectures such as Qwen3.5-35B-A3B whose scanned layers
  cannot be unstacked directly by `tunix.generate.utils`). When the converter is
  used, its per-tensor output dtypes are preserved (e.g. `float8_e4m3fn` expert
  weights and `float32` `*_scale` tensors) rather than cast to `rollout_dtype`;
  otherwise floating-point arrays are cast on-device to `rollout_dtype`.

  Args:
    trainer: Trainer exposing `_get_trainable_params_state()` or an `nnx.Module`
      `.model`.
    rollout_dtype: Target dtype name (e.g. `"bfloat16"`) used when the weight
      converter is not enabled.
    detach: If True, copies `jax.Array` leaves (when not already copied by a
      dtype cast) so the returned tree never aliases buffers owned by
      `trainer.state` (needed before eagerly deleting/offloading
      `trainer.state`).

  Returns:
    A PyTree of `jax.Array`s (or `nnx.Param`s) on the trainer's devices.
  """
  t0 = time.perf_counter()
  if hasattr(trainer, "_get_trainable_params_state"):
    params = trainer._get_trainable_params_state()  # pylint: disable=protected-access
  elif isinstance(getattr(trainer, "model", None), nnx.Module):
    params = nnx.state(trainer.model, nnx.Param)
  else:
    raise TypeError(
        "Trainer must expose _get_trainable_params_state() or an nnx.Module"
        f" .model attribute, got {type(trainer).__name__}."
    )

  used_converter = False
  converter = getattr(trainer, "_weight_converter", None)
  if getattr(trainer, "_use_weight_converter", False) and converter is not None:
    params = converter.convert(params, target_state=None)
    used_converter = True

  if used_converter:
    # Preserve WeightConverter's per-tensor output dtypes (e.g. float8_e4m3fn
    # expert weights, float32 *_scale tensors, and float32 gate/router weights).
    # `maxtext_utils.create_maxtext_engine` installs the target-free rollout
    # dtype shim for older MaxText images whose converter lacks
    # `rollout_weight_dtype`.
    if detach:
      converted = jax.tree.map(
          lambda leaf: jnp.copy(leaf) if isinstance(leaf, jax.Array) else leaf,
          params,
      )
    else:
      converted = params
  else:
    target_dtype = _resolve_jnp_dtype(rollout_dtype)

    def _cast_leaf(leaf: Any) -> Any:
      if isinstance(leaf, jax.Array) and jnp.issubdtype(
          leaf.dtype, jnp.floating
      ):
        if leaf.dtype != target_dtype:
          return leaf.astype(target_dtype)
        if detach:
          return jnp.copy(leaf)
      elif detach and isinstance(leaf, jax.Array):
        return jnp.copy(leaf)
      return leaf

    # Cast on the trainer's own devices before transferring across slices so we
    # halve DCN traffic when master weights are FP32 and rollout weights are
    # BF16.
    converted = jax.tree.map(_cast_leaf, params)
  arrays = _iter_jax_arrays(converted)
  total_gib = sum(a.nbytes for a in arrays) / (1024**3)
  logging.info(
      "Extracted rollout weights: %d arrays (%.2f GiB, converter=%s) in %.2fs.",
      len(arrays),
      total_gib,
      used_converter,
      time.perf_counter() - t0,
  )
  return converted


@functools.lru_cache(maxsize=64)
def _identity_to_shardings(out_shardings: tuple[Any, ...]):
  return jax.jit(lambda xs: xs, out_shardings=out_shardings)


_STAGING_MESH_CACHE: dict[
    tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...]],
    jax.sharding.Mesh,
] = {}


def _get_staging_mesh(
    mapped_devices: Sequence[Any],
    shape: tuple[int, ...],
    axis_names: tuple[str, ...],
) -> jax.sharding.Mesh:
  """Returns a cached `Mesh` matching `shape`/`axis_names` on `mapped_devices`."""
  key = (tuple(int(d.id) for d in mapped_devices), shape, axis_names)
  mesh = _STAGING_MESH_CACHE.get(key)
  if mesh is None:
    mesh = jax.sharding.Mesh(
        np.asarray(list(mapped_devices)).reshape(shape), axis_names
    )
    _STAGING_MESH_CACHE[key] = mesh
  return mesh


def _unwrap_state_leaf(val: Any) -> Any:
  if isinstance(val, nnx.Variable):
    return val[...]
  if hasattr(val, "value") and not isinstance(val, jax.Array):
    return val.value
  return val


def _flatten_raw_param_keys(tree: Any) -> dict[tuple[Any, ...], Any]:
  """Flattens a nested mapping / NNX state preserving original key types."""
  node = tree
  while isinstance(node, Mapping) and "base" in node:
    node = node["base"]
  while isinstance(node, Mapping) and "model" in node:
    node = node["model"]
  if hasattr(node, "to_pure_dict"):
    node = node.to_pure_dict()
  if not isinstance(node, Mapping):
    return {}
  return dict(traverse_util.flatten_dict(node))


def get_sampler_device_order(sampler: Any) -> list[Any] | None:
  """Returns the flattened device order of a sampler's compiled model mesh."""
  vllm_s = getattr(sampler, "vllm_sampler", None)
  if vllm_s is None:
    return None
  transformer_state = getattr(vllm_s, "transformer_state", None)
  if transformer_state is not None:
    for leaf in _flatten_raw_param_keys(transformer_state).values():
      arr = _unwrap_state_leaf(leaf)
      sharding = getattr(arr, "sharding", None)
      if isinstance(sharding, jax.sharding.NamedSharding):
        return list(sharding.mesh.devices.flat)
  mesh = getattr(vllm_s, "mesh", None)
  if isinstance(mesh, jax.sharding.Mesh):
    return list(mesh.devices.flat)
  return None


def _try_pre_reshard_direct_sync(
    weights: Any,
    sampler: Any,
    *,
    preserve_active_kv_cache: bool | None,
) -> bool:
  """Pre-reshards direct-mapped weights on source devices via XLA SPMD `jit`.

  When a single rollout engine uses the exact same device set as the source
  (colocated) or a disjoint equal-sized device set (disaggregated homogeneous),
  resharding on the source devices first via a cached identity `jax.jit` avoids
  Cerebro's monolithic `ManualReshardBuilder` (which emits per-shard
  slice/concat graphs whenever source and target device lists or orderings
  differ). In colocated mode, the resharded arrays are installed directly with
  zero extra copy; in disaggregated homogeneous mode, the subsequent
  cross-slice copy has identical `HloSharding` (`any_reshard=false`) and runs
  over Cerebro's data plane with zero XLA copy-plan compilation.

  Returns:
    True if the fast path handled the sync; False to fall back to
    `update_params`.
  """
  vllm_s = getattr(sampler, "vllm_sampler", None)
  if (
      vllm_s is None
      or getattr(vllm_s, "transformer_state", None) is None
      or getattr(vllm_s, "to_hf_key_mappings", None)
  ):
    return False

  src_flat = _flatten_raw_param_keys(weights)
  tgt_flat = _flatten_raw_param_keys(vllm_s.transformer_state)
  common_keys = [k for k in tgt_flat if k in src_flat]
  if not common_keys:
    return False
  common_keys.sort(key=lambda k: tuple(str(p) for p in k))

  matched_keys: list[tuple[Any, ...]] = []
  src_arrays: list[jax.Array] = []
  src_shardings: list[jax.sharding.NamedSharding] = []
  tgt_shardings: list[jax.sharding.NamedSharding] = []
  for k in common_keys:
    src_arr = _unwrap_state_leaf(src_flat[k])
    tgt_leaf = _unwrap_state_leaf(tgt_flat[k])
    if (
        not isinstance(src_arr, jax.Array)
        or not isinstance(src_arr.sharding, jax.sharding.NamedSharding)
        or not hasattr(tgt_leaf, "sharding")
        or not isinstance(tgt_leaf.sharding, jax.sharding.NamedSharding)
        or not hasattr(tgt_leaf, "shape")
        or tuple(src_arr.shape) != tuple(tgt_leaf.shape)
    ):
      return False
    matched_keys.append(k)
    src_arrays.append(src_arr)
    src_shardings.append(src_arr.sharding)
    tgt_shardings.append(tgt_leaf.sharding)

  src_devices = list(src_shardings[0].mesh.devices.flat)
  tgt_devices = list(tgt_shardings[0].mesh.devices.flat)
  src_id_tuple = tuple(int(d.id) for d in src_devices)
  tgt_id_tuple = tuple(int(d.id) for d in tgt_devices)
  src_ids = set(src_id_tuple)
  tgt_ids = set(tgt_id_tuple)
  if len(src_id_tuple) != len(tgt_id_tuple) or len(src_ids) != len(tgt_ids):
    return False
  same_device_set = src_ids == tgt_ids
  same_device_order = src_id_tuple == tgt_id_tuple
  if not same_device_set and not src_ids.isdisjoint(tgt_ids):
    return False
  for src_sh, tgt_sh in zip(src_shardings[1:], tgt_shardings[1:], strict=True):
    if tuple(int(d.id) for d in src_sh.mesh.devices.flat) != src_id_tuple:
      return False
    if tuple(int(d.id) for d in tgt_sh.mesh.devices.flat) != tgt_id_tuple:
      return False

  def _spmd_reshard(source: Any, target: Any) -> Any:
    src_f = traverse_util.flatten_dict(source)
    tgt_f = traverse_util.flatten_dict(target)
    ks = sorted(tgt_f, key=lambda k: tuple(str(p) for p in k))
    outs = _identity_to_shardings(tuple(tgt_f[k] for k in ks))(
        tuple(src_f[k] for k in ks)
    )
    jax.block_until_ready(outs)
    return traverse_util.unflatten_dict(
        {k: arr for k, arr in zip(ks, outs, strict=True)}
    )

  if same_device_order:
    from tunix.generate import utils as generate_utils  # pylint: disable=g-import-not-at-top

    t_sync = time.perf_counter()
    src_tree = traverse_util.unflatten_dict(
        {k: arr for k, arr in zip(matched_keys, src_arrays, strict=True)}
    )
    with vllm_s._weight_update_context(  # pylint: disable=protected-access
        preserve_active_kv_cache=preserve_active_kv_cache
    ):
      generate_utils.transfer_state_directly(
          src_state=src_tree,
          dst_state=vllm_s.transformer_state,
          reshard_fn=_spmd_reshard,
          delete_dst_buffers=True,
      )
    logging.info(
        "Colocated SPMD sync (same device order): %d arrays in %.3fs.",
        len(matched_keys),
        time.perf_counter() - t_sync,
    )
    return True

  from tunix.utils import reshard as reshard_lib  # pylint: disable=g-import-not-at-top

  src_total_bytes = sum(
      math.prod(sh.shard_shape(arr.shape))
      * arr.dtype.itemsize
      * len(src_id_tuple)
      for arr, sh in zip(src_arrays, src_shardings, strict=True)
  )
  tgt_total_bytes = sum(
      math.prod(sh.shard_shape(arr.shape))
      * arr.dtype.itemsize
      * len(tgt_id_tuple)
      for arr, sh in zip(src_arrays, tgt_shardings, strict=True)
  )

  # When source layout is smaller or equal in total replicated bytes (the common
  # FSDP trainer -> DP/EP rollout case, e.g. 64.5 GiB vs 1.01 TiB), copy the
  # compact source shards to `tgt_devices` first with identical `HloSharding`
  # (`any_reshard=false` -> data-plane copy, zero compile), then expand via XLA
  # SPMD `jit` over `tgt_devices`'s ICI after freeing old rollout weights.
  if src_total_bytes <= tgt_total_bytes:
    from tunix.generate import utils as generate_utils  # pylint: disable=g-import-not-at-top

    dst_compact_shardings = tuple(
        jax.sharding.NamedSharding(
            _get_staging_mesh(
                tgt_devices,
                tuple(src_sh.mesh.devices.shape),
                tuple(src_sh.mesh.axis_names),
            ),
            src_sh.spec,
            memory_kind=src_sh.memory_kind,
        )
        for src_sh in src_shardings
    )
    t_copy = time.perf_counter()
    compact = reshard_lib.reshard_pytree(
        tuple(src_arrays), dst_compact_shardings
    )
    jax.block_until_ready(compact)
    copy_s = time.perf_counter() - t_copy
    compact_tree = traverse_util.unflatten_dict(
        {k: arr for k, arr in zip(matched_keys, compact, strict=True)}
    )
    t_expand = time.perf_counter()
    try:
      with vllm_s._weight_update_context(  # pylint: disable=protected-access
          preserve_active_kv_cache=preserve_active_kv_cache
      ):
        try:
          generate_utils.transfer_state_directly(
              src_state=compact_tree,
              dst_state=vllm_s.transformer_state,
              reshard_fn=_spmd_reshard,
              delete_dst_buffers=True,
          )
        finally:
          jax.effects_barrier()
          for arr in compact:
            if not arr.is_deleted():
              arr.delete()
    finally:
      for arr in compact:
        if not arr.is_deleted():
          arr.delete()
    logging.info(
        "%s compact-first SPMD sync: %d arrays (copy=%.3fs %.2f GiB,"
        " expand+install=%.3fs).",
        "Colocated" if same_device_set else "Disaggregated",
        len(matched_keys),
        copy_s,
        src_total_bytes / (1024**3),
        time.perf_counter() - t_expand,
    )
    return True

  # Reverse case (`src_total_bytes > tgt_total_bytes`): shrink on `src_devices`
  # first, then copy the smaller target shards to `tgt_devices`.
  if same_device_set and preserve_active_kv_cache:
    return False
  staging_shardings = tuple(
      jax.sharding.NamedSharding(
          _get_staging_mesh(
              src_devices,
              tuple(tgt_sh.mesh.devices.shape),
              tuple(tgt_sh.mesh.axis_names),
          ),
          tgt_sh.spec,
          memory_kind=tgt_sh.memory_kind,
      )
      for tgt_sh in tgt_shardings
  )
  t_stage = time.perf_counter()
  staged = _identity_to_shardings(staging_shardings)(tuple(src_arrays))
  jax.block_until_ready(staged)
  stage_s = time.perf_counter() - t_stage
  staged_tree = traverse_util.unflatten_dict(
      {k: arr for k, arr in zip(matched_keys, staged, strict=True)}
  )
  t_copy = time.perf_counter()
  try:
    if same_device_set:
      from tunix.generate import utils as generate_utils  # pylint: disable=g-import-not-at-top

      vllm_s.delete_cache()
      jax.effects_barrier()
      generate_utils.transfer_state_directly(
          src_state=staged_tree,
          dst_state=vllm_s.transformer_state,
          reshard_fn=reshard_lib.reshard_pytree,
          delete_dst_buffers=True,
      )
    else:
      vllm_s.update_params(
          staged_tree, preserve_active_kv_cache=preserve_active_kv_cache
      )
  finally:
    jax.effects_barrier()
    for arr in staged:
      if not arr.is_deleted():
        arr.delete()
  copy_s = time.perf_counter() - t_copy
  if same_device_set:
    vllm_s.restore_after_training()
  logging.info(
      "%s pre-reshard SPMD sync: %d arrays (stage=%.3fs copy=%.3fs).",
      "Colocated" if same_device_set else "Disaggregated",
      len(matched_keys),
      stage_s,
      copy_s,
  )
  return True


def _try_pre_reshard_multi_sampler_sync(
    weights: Any,
    samplers: Sequence[Any],
    *,
    preserve_active_kv_cache: bool | None,
) -> bool:
  """Stages replicated per-replica shards once on trainer, then fans out raw copies.

  For heterogeneous disaggregated topologies (e.g. one 64-chip `4x4x4` trainer
  and 16 disjoint 4-chip `2x2x1` rollout slices), calling `reshard_pytree`
  directly on each sampler triggers Cerebro's `ManualReshardBuilder` 16 times.
  When `len(src_devices)` is a positive multiple of each sampler's device count
  `G` and all samplers share the same direct-mapped `NamedSharding` layout on
  disjoint device sets, this stages one `(num_groups, *tgt_mesh_shape)` tree on
  `src_devices` via a single cached SPMD `jax.jit`, reassembles zero-copy
  `G`-device views on each disjoint trainer subgroup, and copies them to the
  rollout slices in parallel with identical `HloSharding` (`any_reshard=false`,
  zero XLA copy-plan compilation).
  """
  if len(samplers) < 2:
    return False
  vllm_samplers = []
  for sampler in samplers:
    vllm_s = getattr(sampler, "vllm_sampler", None)
    if (
        vllm_s is None
        or getattr(vllm_s, "transformer_state", None) is None
        or getattr(vllm_s, "to_hf_key_mappings", None)
    ):
      return False
    vllm_samplers.append(vllm_s)

  src_flat = _flatten_raw_param_keys(weights)
  ref_tgt_flat = _flatten_raw_param_keys(vllm_samplers[0].transformer_state)
  common_keys = sorted(
      (k for k in ref_tgt_flat if k in src_flat),
      key=lambda k: tuple(str(p) for p in k),
  )
  if not common_keys:
    return False

  src_arrays: list[jax.Array] = []
  src_shardings: list[jax.sharding.NamedSharding] = []
  ref_tgt_shardings: list[jax.sharding.NamedSharding] = []
  for k in common_keys:
    src_arr = _unwrap_state_leaf(src_flat[k])
    tgt_leaf = _unwrap_state_leaf(ref_tgt_flat[k])
    if (
        not isinstance(src_arr, jax.Array)
        or not isinstance(src_arr.sharding, jax.sharding.NamedSharding)
        or not hasattr(tgt_leaf, "sharding")
        or not isinstance(tgt_leaf.sharding, jax.sharding.NamedSharding)
        or not hasattr(tgt_leaf, "shape")
        or tuple(src_arr.shape) != tuple(tgt_leaf.shape)
    ):
      return False
    src_arrays.append(src_arr)
    src_shardings.append(src_arr.sharding)
    ref_tgt_shardings.append(tgt_leaf.sharding)

  src_devices = list(src_shardings[0].mesh.devices.flat)
  src_id_tuple = tuple(int(d.id) for d in src_devices)
  src_ids = set(src_id_tuple)
  for src_sh in src_shardings[1:]:
    if tuple(int(d.id) for d in src_sh.mesh.devices.flat) != src_id_tuple:
      return False
  if any(len(a.addressable_shards) != len(src_devices) for a in src_arrays):
    return False

  ref_tgt_devices = list(ref_tgt_shardings[0].mesh.devices.flat)
  group_size = len(ref_tgt_devices)
  if group_size == 0 or len(src_devices) % group_size != 0:
    return False
  ref_shape = tuple(ref_tgt_shardings[0].mesh.devices.shape)
  ref_axes = tuple(ref_tgt_shardings[0].mesh.axis_names)
  for tgt_sh in ref_tgt_shardings[1:]:
    if (
        tuple(tgt_sh.mesh.devices.shape) != ref_shape
        or tuple(tgt_sh.mesh.axis_names) != ref_axes
    ):
      return False

  seen_tgt_ids: set[int] = set()
  for vllm_s in vllm_samplers:
    tgt_flat = _flatten_raw_param_keys(vllm_s.transformer_state)
    if set(tgt_flat) != set(ref_tgt_flat):
      return False
    r_devs = list(
        _unwrap_state_leaf(tgt_flat[common_keys[0]]).sharding.mesh.devices.flat
    )
    r_ids = {int(d.id) for d in r_devs}
    if (
        len(r_devs) != group_size
        or not src_ids.isdisjoint(r_ids)
        or not seen_tgt_ids.isdisjoint(r_ids)
    ):
      return False
    seen_tgt_ids.update(r_ids)
    r_id_tuple = tuple(int(d.id) for d in r_devs)
    for k, ref_sh in zip(common_keys, ref_tgt_shardings, strict=True):
      leaf = _unwrap_state_leaf(tgt_flat[k])
      if (
          not hasattr(leaf, "sharding")
          or not isinstance(leaf.sharding, jax.sharding.NamedSharding)
          or tuple(int(d.id) for d in leaf.sharding.mesh.devices.flat)
          != r_id_tuple
          or tuple(leaf.sharding.mesh.devices.shape) != ref_shape
          or tuple(leaf.sharding.mesh.axis_names) != ref_axes
          or leaf.sharding.spec != ref_sh.spec
      ):
        return False

  num_groups = len(src_devices) // group_size
  replica_axis = "_cerebro_replica"
  while replica_axis in ref_axes:
    replica_axis = f"_{replica_axis}"
  staged_mesh = _get_staging_mesh(
      src_devices, (num_groups,) + ref_shape, (replica_axis,) + ref_axes
  )
  # Leaving `replica_axis` out of `PartitionSpec` replicates every array across
  # all `num_groups` disjoint trainer subgroups while preserving `ref_sh.spec`
  # within each subgroup.
  staged_shardings = tuple(
      jax.sharding.NamedSharding(
          staged_mesh, ref_sh.spec, memory_kind=ref_sh.memory_kind
      )
      for ref_sh in ref_tgt_shardings
  )

  from tunix.generate import utils as generate_utils  # pylint: disable=g-import-not-at-top
  from tunix.utils import reshard as reshard_lib  # pylint: disable=g-import-not-at-top

  t_stage = time.perf_counter()
  staged = _identity_to_shardings(staged_shardings)(tuple(src_arrays))
  jax.block_until_ready(staged)
  stage_s = time.perf_counter() - t_stage

  # Build zero-copy `group_size`-device views for each trainer subgroup.
  shards_by_dev_per_arr = [
      {int(s.device.id): s.data for s in arr.addressable_shards}
      for arr in staged
  ]
  sub_trees: list[dict[Any, Any]] = []
  all_sub_arrays: list[jax.Array] = []
  try:
    for g in range(num_groups):
      grp_devs = src_devices[g * group_size : (g + 1) * group_size]
      grp_mesh = _get_staging_mesh(grp_devs, ref_shape, ref_axes)
      grp_dict: dict[tuple[Any, ...], jax.Array] = {}
      for k, arr, ref_sh, by_dev in zip(
          common_keys,
          staged,
          ref_tgt_shardings,
          shards_by_dev_per_arr,
          strict=True,
      ):
        sub_sh = jax.sharding.NamedSharding(
            grp_mesh, ref_sh.spec, memory_kind=ref_sh.memory_kind
        )
        sub_arr = jax.make_array_from_single_device_arrays(
            arr.shape, sub_sh, [by_dev[int(d.id)] for d in grp_devs]
        )
        grp_dict[k] = sub_arr
        all_sub_arrays.append(sub_arr)
      sub_trees.append(traverse_util.unflatten_dict(grp_dict))

    def _copy_to_replica(args: tuple[int, Any]) -> None:
      idx, vllm_s = args
      src_tree = sub_trees[idx % num_groups]
      with vllm_s._weight_update_context(  # pylint: disable=protected-access
          preserve_active_kv_cache=preserve_active_kv_cache
      ):
        generate_utils.transfer_state_directly(
            src_state=src_tree,
            dst_state=vllm_s.transformer_state,
            reshard_fn=reshard_lib.reshard_pytree,
            delete_dst_buffers=True,
        )
      jax.block_until_ready([
          _unwrap_state_leaf(v)
          for v in _flatten_raw_param_keys(vllm_s.transformer_state).values()
          if isinstance(_unwrap_state_leaf(v), jax.Array)
      ])

    t_copy = time.perf_counter()
    with futures.ThreadPoolExecutor(
        max_workers=min(len(vllm_samplers), 16),
        thread_name_prefix="cerebro-weight-sync",
    ) as pool:
      list(pool.map(_copy_to_replica, enumerate(vllm_samplers)))
    copy_s = time.perf_counter() - t_copy
  finally:
    jax.effects_barrier()
    for arr in all_sub_arrays:
      if not arr.is_deleted():
        arr.delete()
    for arr in staged:
      if not arr.is_deleted():
        arr.delete()

  per_replica_gib = sum(
      math.prod(sh.shard_shape(arr.shape)) * arr.dtype.itemsize * group_size
      for arr, sh in zip(src_arrays, ref_tgt_shardings, strict=True)
  ) / (1024**3)
  logging.info(
      "Disaggregated multi-replica SPMD sync: %d arrays -> %d replicas"
      " (%d groups x %d devices, %.2f GiB/replica; stage=%.3fs copy=%.3fs).",
      len(common_keys),
      len(vllm_samplers),
      num_groups,
      group_size,
      per_replica_gib,
      stage_s,
      copy_s,
  )
  return True


def _is_optimizer_path(path: tuple[Any, ...]) -> bool:
  """Returns whether a `jax.tree_util` key path lives under `"optimizer"`."""
  if not path:
    return False
  key0 = path[0]
  return (
      isinstance(key0, jax.tree_util.DictKey)
      and key0.key == _OPTIMIZER_STATE_KEY
  )


def move_trainer_state_memory_kind(
    trainer: OffloadableTrainer,
    memory_kind: Literal["device", "pinned_host"],
) -> float:
  """Moves `trainer.state` to `memory_kind` while honoring optimizer offload."""
  t0 = time.perf_counter()
  state_obj = trainer.state
  if not isinstance(state_obj, nnx.Module):
    raise TypeError(
        "Colocated offload requires trainer.state to be an nnx.Module, got"
        f" {type(state_obj).__name__}."
    )

  state_pure = nnx.state(state_obj)
  keep_optimizer_offloaded = (
      memory_kind == "device" and trainer._optimizer_offload_enabled()  # pylint: disable=protected-access
  )
  if keep_optimizer_offloaded and _OPTIMIZER_STATE_KEY not in state_pure:
    raise KeyError(
        "Optimizer host offload is enabled, but trainer.state has no"
        f" {_OPTIMIZER_STATE_KEY!r} subtree."
    )

  def _is_movable_array(leaf: Any) -> bool:
    # Only transfer committed non-scalar JAX arrays; skip Python metadata and
    # 0-D uncommitted bookkeeping scalars (e.g. optax `count` / `step`) so we
    # never prematurely pin them to a SingleDeviceSharding before MaxText's
    # `_settle_state()` commits them to the trainer mesh.
    return (
        isinstance(leaf, jax.Array) and leaf.ndim > 0 and bool(leaf.committed)
    )

  path_leaves, treedef = jax.tree_util.tree_flatten_with_path(state_pure)
  flat_leaves = [leaf for _, leaf in path_leaves]
  array_leaves = [leaf for leaf in flat_leaves if _is_movable_array(leaf)]
  if not array_leaves:
    if memory_kind == "device" and trainer._compiled:  # pylint: disable=protected-access
      trainer._refresh_pure_state()  # pylint: disable=protected-access
    return 0.0
  before_kinds = dict(
      sorted(
          collections.Counter(
              str(leaf.sharding.memory_kind) for leaf in array_leaves
          ).items()
      )
  )

  to_move_idx = [
      i
      for i, (path, leaf) in enumerate(path_leaves)
      if _is_movable_array(leaf)
      and leaf.sharding.memory_kind != memory_kind
      and not (keep_optimizer_offloaded and _is_optimizer_path(path))
  ]
  if not to_move_idx:
    if memory_kind == "device" and trainer._compiled:  # pylint: disable=protected-access
      trainer._refresh_pure_state()  # pylint: disable=protected-access
    return 0.0

  new_flat = list(flat_leaves)
  if memory_kind == "device":
    # In JAX 0.11.x over IFRT Proxy, `jax.device_put(..., memory_kind="device")`
    # (`CopyArrays`) updates client-side sharding metadata to `device` while
    # leaving the backing TPU buffer in `pinned_host`. A cached identity
    # `jax.jit` with explicit `out_shardings` emits the physical H2D transfer on
    # both proxy and direct backends.
    dst_shardings = tuple(
        jax.NamedSharding(
            flat_leaves[i].sharding.mesh,
            flat_leaves[i].sharding.spec,
            memory_kind="device",
        )
        if isinstance(flat_leaves[i].sharding, jax.NamedSharding)
        else flat_leaves[i].sharding.with_memory_kind("device")
        for i in to_move_idx
    )
    restored = _identity_to_shardings(dst_shardings)(
        tuple(flat_leaves[i] for i in to_move_idx)
    )
    for i, arr in zip(to_move_idx, restored, strict=True):
      new_flat[i] = arr
  else:
    for i in to_move_idx:
      new_flat[i] = rl_utils.put_params_on_memory_kind(
          flat_leaves[i], memory_kind
      )
  moved = jax.tree.unflatten(treedef, new_flat)
  jax.block_until_ready([new_flat[i] for i in to_move_idx])
  trainer._invalidate_pure_state()  # pylint: disable=protected-access
  nnx.update(state_obj, moved)
  # Delete previous buffers eagerly so HBM is reclaimed before the other phase
  # allocates.
  for i in to_move_idx:
    old_leaf = flat_leaves[i]
    new_leaf = new_flat[i]
    if (
        isinstance(old_leaf, jax.Array)
        and isinstance(new_leaf, jax.Array)
        and old_leaf is not new_leaf
        and not old_leaf.is_deleted()
    ):
      old_leaf.delete()
  if memory_kind == "device" and trainer._compiled:  # pylint: disable=protected-access
    trainer._refresh_pure_state()  # pylint: disable=protected-access
  after_kinds = dict(
      sorted(
          collections.Counter(
              str(leaf.sharding.memory_kind)
              for leaf in new_flat
              if _is_movable_array(leaf)
          ).items()
      )
  )
  elapsed = time.perf_counter() - t0
  logging.info(
      "Moved trainer state (%d/%d arrays) %s -> %s (target=%s,"
      " keep_optimizer_offloaded=%s) in %.3fs.",
      len(to_move_idx),
      len(array_leaves),
      before_kinds,
      after_kinds,
      memory_kind,
      keep_optimizer_offloaded,
      elapsed,
  )
  return elapsed


def sync_weights_to_samplers(
    weights: Any,
    samplers: Sequence[Any],
    *,
    preserve_active_kv_cache: bool | None = None,
) -> float:
  """Transfers `weights` to every in-process sampler via Cerebro `ReshardArrays`."""
  t0 = time.perf_counter()
  if samplers and getattr(samplers[0], "transformer_state", None) is not None:
    src_flat = _flatten_param_keys(weights)
    tgt_flat = _flatten_param_keys(samplers[0].transformer_state)
    # Only enforce direct overlap when source isn't still compactly scanned.
    if tgt_flat and src_flat and len(src_flat) >= len(tgt_flat) // 2:
      matched = sum(1 for k in tgt_flat if k in src_flat)
      matched_gib = sum(
          (
              src_flat[k][...]
              if isinstance(src_flat[k], nnx.Variable)
              else src_flat[k]
          ).nbytes
          for k in tgt_flat
          if k in src_flat
          and isinstance(
              src_flat[k][...]
              if isinstance(src_flat[k], nnx.Variable)
              else src_flat[k],
              jax.Array,
          )
      ) / (1024**3)
      logging.info(
          "Cerebro weight sync key overlap: %d/%d target keys matched"
          " (src=%d, %.2f GiB) -> %d sampler(s).",
          matched,
          len(tgt_flat),
          len(src_flat),
          matched_gib,
          len(samplers),
      )
      if len(tgt_flat) >= 10 and matched < len(tgt_flat) // 2:
        sample_src = sorted(".".join(k) for k in src_flat)[:5]
        sample_tgt = sorted(".".join(k) for k in tgt_flat if k not in src_flat)[
            :5
        ]
        raise RuntimeError(
            f"Weight sync matched only {matched}/{len(tgt_flat)} rollout keys"
            f" (sample src={sample_src}, sample missing tgt={sample_tgt})."
        )

  def _sync_one(sampler: Any) -> None:
    if (
        preserve_active_kv_cache is not None
        and getattr(sampler, "vllm_sampler", None) is not None
    ):
      sampler.vllm_sampler.update_params(
          weights, preserve_active_kv_cache=preserve_active_kv_cache
      )
    else:
      sampler.update_params(weights)

  if len(samplers) <= 1:
    for sampler in samplers:
      if not _try_pre_reshard_direct_sync(
          weights,
          sampler,
          preserve_active_kv_cache=preserve_active_kv_cache,
      ):
        _sync_one(sampler)
  else:
    if not _try_pre_reshard_multi_sampler_sync(
        weights,
        samplers,
        preserve_active_kv_cache=preserve_active_kv_cache,
    ):
      # Fan out across rollout replicas concurrently so cross-slice transfers
      # saturate all disjoint trainer intermediate-host groups (up to 16
      # replicas in parallel) without stalling when one slice finishes early.
      with futures.ThreadPoolExecutor(
          max_workers=min(len(samplers), 16),
          thread_name_prefix="cerebro-weight-sync",
      ) as pool:
        list(pool.map(_sync_one, samplers))
  jax.effects_barrier()
  return time.perf_counter() - t0


def summarize_response_tokens(
    groups: Sequence[Sequence[Any]],
) -> tuple[int, float, int]:
  """Returns `(total, mean, max)` valid response token counts across `groups`."""
  lengths: list[int] = []
  for group in groups:
    for item in group:
      if item.is_valid and "conversation_masks" in item.traj:
        lengths.append(
            int(np.sum(np.asarray(item.traj["conversation_masks"]) > 0))
        )
  if not lengths:
    return 0, 0.0, 0
  total = sum(lengths)
  return total, total / len(lengths), max(lengths)


def build_weight_key_mask(
    weights: Any, transformer_state: Any
) -> dict[Any, Any]:
  """Returns a placeholder dict covering `transformer_state` keys in `weights`.

  `tunix.generate.utils.delete_state_buffers(..., src_state=...)` deletes all
  non-`'rng'` leaves when `src_state` is `None`, which also removes unmatched
  auxiliary buffers that weight sync never repopulates and leaves deleted
  `ArrayImpl` handles in `state_leaves` (forcing every `jax.jit` call off the
  C++ fastpath). Passing this key mask preserves unmatched leaves while freeing
  every overwritten weight buffer using the exact raw key paths of
  `transformer_state` (including any `'base'`/`'model'` wrappers).
  """
  from tunix.generate import utils as generate_utils  # pylint: disable=g-import-not-at-top

  src_keys = set(_flatten_param_keys(weights))
  if not src_keys:
    return {}
  tgt_flat = generate_utils._flatten_state(transformer_state)  # pylint: disable=protected-access
  matched_mask: dict[tuple[str, ...], None] = {}
  for raw_key in tgt_flat:
    stripped = raw_key
    while stripped and stripped[0] == "base":
      stripped = stripped[1:]
    while stripped and stripped[0] == "model":
      stripped = stripped[1:]
    if stripped in src_keys:
      matched_mask[raw_key] = None
  logging.info(
      "Built rollout weight key mask: %d/%d target keys matched (src=%d).",
      len(matched_mask),
      len(tgt_flat),
      len(src_keys),
  )
  if not matched_mask:
    return {}
  return traverse_util.unflatten_dict(matched_mask)


@contextlib.contextmanager
def suspend_cyclic_gc() -> Iterator[None]:
  """Disables cyclic GC during hot rollout decode and collects on exit.

  Reference counting still immediately frees unreferenced objects, while
  deferring cyclic scans avoids multi-second gen-2 GC pauses across millions of
  live vLLM `Logprob` dictionaries during long concurrent decoding.
  """
  was_enabled = gc.isenabled()
  if was_enabled:
    gc.disable()
  try:
    yield
  finally:
    if was_enabled:
      gc.collect()
      gc.enable()


def release_weights_tree(weights: Any, *, protected: Any = None) -> None:
  """Deletes temporary `jax.Array` leaves in `weights` not aliased in `protected`."""
  protected_ids: set[int] = set()
  if protected is not None:
    for leaf in _iter_jax_arrays(protected):
      protected_ids.add(id(leaf))
  for leaf in _iter_jax_arrays(weights):
    if id(leaf) not in protected_ids and not leaf.is_deleted():
      leaf.delete()
