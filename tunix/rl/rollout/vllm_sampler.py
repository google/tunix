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
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project

"""Asynchronous vLLM Sampler engine implementation for tpu-inference.

This module provides a standalone vLLM serving and rollout sampler
(`VllmSampler`) tailored for Reinforcement Learning (RL) workloads on TPUs.
Satisfies the open-source Tunix `Sampler` and `WeightSyncDestination` Protocols.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Mapping, Sequence
import json
import logging
import math
import os
import time
from typing import Any, TYPE_CHECKING

import numpy as np
from tunix.common import configs
from tunix.generate import vllm_utils
from tunix.rl.common import datatypes
from tunix.rl.rollout import sampler as base_sampler_lib
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator

# TODO(yatlas): Clean up lazy vLLM imports so TYPE_CHECKING is not needed.
if TYPE_CHECKING:
  from vllm.engine.arg_utils import AsyncEngineArgs  # pylint: disable=g-import-not-at-top
  from vllm.engine.async_llm_engine import AsyncLLMEngine  # pylint: disable=g-import-not-at-top
  from vllm.sampling_params import SamplingParams as VllmSamplingParams  # pylint: disable=g-import-not-at-top

Sampler = base_sampler_lib.Sampler
logger = logging.getLogger(__name__)


def _normalize_model_dtype(raw_model_dtype: Any) -> str | None:
  """Normalizes a dtype class, instance, torch dtype, or string to lowercase."""
  if raw_model_dtype is None:
    return None
  if isinstance(raw_model_dtype, type):
    return raw_model_dtype.__name__.lower()
  name = getattr(raw_model_dtype, "name", None)
  if isinstance(name, str):
    return name.lower()
  return str(raw_model_dtype).strip().removeprefix("torch.").lower()


def _resolve_param_dtype(item_size: int, raw_model_dtype: Any) -> str:
  """Resolves canonical JAX dtype name from Raiden `item_size` and model dtype.

  `tpu_inference`'s `RaidenWorkerSync` publishes `item_size` without a dtype
  name; 2-byte TPU weights default to `bfloat16` when `model_config.dtype` is
  `bfloat16`, `auto`, or unset.

  Args:
    item_size: Byte width of each element reported by Raiden (2, 4, or 8).
    raw_model_dtype: Model dtype from `model_config.dtype` (dtype class,
      instance, torch dtype, string, or None).

  Returns:
    Canonical JAX dtype name (`"float16"`, `"bfloat16"`, `"float32"`, or
    `"float64"`).
  """
  if item_size == 2:
    normalized = _normalize_model_dtype(raw_model_dtype)
    if normalized in ("float16", "fp16", "half"):
      return "float16"
    if normalized in (None, "", "auto", "bfloat16", "bf16"):
      return "bfloat16"
    raise ValueError(
        "Cannot resolve 2-byte Raiden variable dtype from"
        f" model_config.dtype={raw_model_dtype!r}."
    )
  if item_size == 4:
    return "float32"
  if item_size == 8:
    return "float64"
  raise ValueError(
      f"Unsupported Raiden variable item_size={item_size} for HF mapping"
      " (expected 2, 4, or 8 bytes)."
  )


def _unit_head_sharding_size(
    unit: weight_sync.WorkUnitMetadata, tp_size: int
) -> int:
  """Extracts the `model` mesh axis size from `unit`, falling back to `tp_size`."""
  if unit.mesh_axes and unit.mesh_shape:
    if len(unit.mesh_axes) != len(unit.mesh_shape):
      raise ValueError(
          f"WorkUnit {unit.unit} has mismatched mesh_axes {unit.mesh_axes}"
          f" and mesh_shape {unit.mesh_shape}."
      )
    mesh_map = dict(zip(unit.mesh_axes, unit.mesh_shape))
    if "model" in mesh_map:
      return int(mesh_map["model"])
  return tp_size


def _extract_unit_param_dtypes(
    unit: weight_sync.WorkUnitMetadata,
    raw_model_dtype: Any,
) -> tuple[tuple[str, str], ...]:
  """Extracts ordered `(canonical_key, dtype_name)` pairs from `unit.variables`."""
  seen: set[str] = set()
  entries: list[tuple[str, str]] = []
  for var in unit.variables:
    if var.name.endswith(weight_sync.PATCH_NAME_SUFFIX):
      continue
    if not var.name:
      raise ValueError(
          f"WorkUnit {unit.unit} reported an empty Raiden variable name."
      )
    if var.name in seen:
      raise ValueError(
          f"WorkUnit {unit.unit} reported duplicate canonical variable key"
          f" {var.name!r}."
      )
    seen.add(var.name)
    entries.append(
        (var.name, _resolve_param_dtype(var.item_size, raw_model_dtype))
    )
  if not entries:
    raise RuntimeError(
        f"WorkUnit {unit.unit} reported no bindable weight variables for HF"
        " mapping."
    )
  return tuple(entries)


def _merge_hf_unit_metadata(
    server_id: str,
    units: Sequence[weight_sync.WorkUnitMetadata],
    *,
    tp_size: int,
    raw_model_dtype: Any,
) -> tuple[int, tuple[tuple[str, str], ...]]:
  """Validates cross-unit agreement on `head_sharding_size` and `param_dtypes`."""
  if not units:
    raise RuntimeError(
        f"VllmSampler [{server_id}] received no Raiden work-unit metadata for"
        " HF mapping."
    )
  head_sharding_size = _unit_head_sharding_size(units[0], tp_size)
  param_dtypes = _extract_unit_param_dtypes(units[0], raw_model_dtype)
  for unit in units[1:]:
    unit_head_sharding = _unit_head_sharding_size(unit, tp_size)
    if unit_head_sharding != head_sharding_size:
      raise RuntimeError(
          f"VllmSampler [{server_id}] reported inconsistent head_sharding_size"
          f" across work units: {head_sharding_size} vs {unit_head_sharding}"
          f" ({unit.unit})."
      )
    unit_dtypes = _extract_unit_param_dtypes(unit, raw_model_dtype)
    if unit_dtypes != param_dtypes:
      raise RuntimeError(
          f"VllmSampler [{server_id}] reported inconsistent param_dtypes"
          f" across work units ({units[0].unit} vs {unit.unit})."
      )
  return head_sharding_size, param_dtypes


def _is_missing_worker_method_error(exc: Exception, method_name: str) -> bool:
  """Returns True when vLLM collective_rpc failed on an absent worker method."""
  msg = str(exc)
  return (
      f"Method '{method_name}' is not implemented" in msg
      or f'Method "{method_name}" is not implemented' in msg
      or f"has no attribute '{method_name}'" in msg
      or f'has no attribute "{method_name}"' in msg
  )


def _parse_worker_mesh_shape(
    server_id: str, worker_idx: int, key: object, raw_shape: object
) -> tuple[str, list[int]]:
  """Validates one `(canonical_key, mesh_shape)` entry from a TPU worker."""
  if not isinstance(key, str) or not key:
    raise RuntimeError(
        f"VllmSampler [{server_id}] worker {worker_idx} returned invalid weight"
        f" mesh shape key: {key!r}."
    )
  if isinstance(raw_shape, (str, bytes, bytearray)) or not isinstance(
      raw_shape, Sequence
  ):
    raise RuntimeError(
        f"VllmSampler [{server_id}] worker {worker_idx} returned invalid mesh"
        f" shape for {key!r}: {raw_shape!r}."
    )
  shape: list[int] = []
  for dim in raw_shape:
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
      raise RuntimeError(
          f"VllmSampler [{server_id}] worker {worker_idx} returned invalid mesh"
          f" shape for {key!r}: {raw_shape!r}."
      )
    shape.append(dim)
  return key, shape


def _merge_worker_mesh_shapes(
    server_id: str, results: Sequence[object] | None
) -> dict[str, list[int]] | None:
  """Merges and validates per-worker weight mesh shape maps."""
  merged: dict[str, list[int]] = {}
  for worker_idx, worker_shapes in enumerate(results or ()):
    if worker_shapes is None:
      continue
    if not isinstance(worker_shapes, Mapping):
      raise RuntimeError(
          f"VllmSampler [{server_id}] worker {worker_idx} returned"
          " non-mapping weight mesh shapes:"
          f" {type(worker_shapes).__name__}."
      )
    for raw_key, raw_shape in worker_shapes.items():
      key, shape = _parse_worker_mesh_shape(
          server_id, worker_idx, raw_key, raw_shape
      )
      existing = merged.get(key)
      if existing is not None and existing != shape:
        raise RuntimeError(
            f"VllmSampler [{server_id}] reported conflicting weight mesh"
            f" shapes for {key!r}: {existing} vs {shape} (worker"
            f" {worker_idx})."
        )
      merged[key] = shape
  return merged or None


def _sync_request_id(
    sync_request: base_sampler_lib.WeightSyncRequest,
) -> Any | None:
  """Extracts the transfer request ID from `sync_request`, if present."""
  if sync_request.extra_config:
    rid = sync_request.extra_config.get("req_id")
    if rid:
      return rid
  return sync_request.request_id


def _merge_raiden_metrics(
    raw_metrics: Any, merged: dict[str, float]
) -> None:
  """Merges valid numeric receiver metrics (ms) into `merged` via max."""
  if not isinstance(raw_metrics, Mapping):
    return
  for key, val in raw_metrics.items():
    if not isinstance(key, str) or isinstance(val, (bool, np.bool_)):
      continue
    if not isinstance(val, (int, float, np.integer, np.floating)):
      continue
    try:
      fval = float(val)
    except (OverflowError, TypeError, ValueError):
      continue
    if not math.isfinite(fval) or fval < 0.0:
      continue
    norm = fval + 0.0
    merged[key] = max(merged.get(key, 0.0), norm)


def _extract_raiden_h2d_payload(
    h2d_results: Sequence[Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
  """Separates optional checksums and `__raiden_metrics__` from `raiden_h2d`.

  Matches upstream `tpu-inference` PR #4118, where `TPUWorker.raiden_h2d`
  attaches receiver-side latency metrics (ms) under `"__raiden_metrics__"`.
  Older worker wheels that omit `"__raiden_metrics__"` produce an empty metrics
  dict.

  Args:
    h2d_results: Per-worker `raiden_h2d` reply sequence, or `None`.

  Returns:
    Tuple `(checksum_dicts, merged_metrics)` where metrics across multiple
    workers in the same replica are aggregated by `max`.
  """
  if not h2d_results:
    return [], {}
  checksums: list[dict[str, Any]] = []
  merged: dict[str, float] = {}
  for entry in h2d_results:
    if not isinstance(entry, Mapping):
      continue
    if "__raiden_metrics__" in entry:
      _merge_raiden_metrics(entry["__raiden_metrics__"], merged)
      entry_checksums = dict(entry)
      entry_checksums.pop("__raiden_metrics__")
    else:
      entry_checksums = dict(entry)
    if entry_checksums:
      checksums.append(entry_checksums)
  return checksums, merged


async def _flush_engine_stats_periodically(
    engine: AsyncLLMEngine, interval_s: float
) -> None:
  """Logs vLLM engine stats every `interval_s` seconds until cancelled.

  `AsyncLLM` records engine stats (throughput, running/waiting requests, KV
  cache usage, prefix cache hit rate) but never logs them by itself:
  `do_log_stats()` has no internal caller and is normally driven by
  `lifespan()` in vllm/entrypoints/serve/utils/server_utils.py. `VllmSampler`
  binds the engine directly without that server, so it drives the flush
  itself. Unlike the server, this runs regardless of `disable_log_stats`: with
  stats disabled (and no stat-logger plugins installed) the engine has no stat
  loggers and `do_log_stats()` is a no-op.

  Args:
    engine: The running vLLM engine.
    interval_s: Seconds between flushes (`VLLM_LOG_STATS_INTERVAL`).
  """
  while True:
    await asyncio.sleep(interval_s)
    try:
      await engine.do_log_stats()
    except Exception:  # pylint: disable=broad-exception-caught
      # Stats are observability-only: log the failure and keep flushing.
      logger.exception("Failed to flush vLLM engine stats.")


def _resolve_weight_sync_mode(
    config: configs.RolloutConfig, server_id: str
) -> weight_sync.WeightSyncMode:
  """Returns the configured weight-sync mode; FS needs in-process rollout.

  Args:
    config: Rollout configuration carrying `weight_sync_mode`.
    server_id: Rollout replica id, for logging.

  Raises:
    ValueError: If the mode is FS, which `VllmSampler` cannot serve.
  """
  mode = weight_sync.WeightSyncMode(config.weight_sync_mode)
  if mode == weight_sync.WeightSyncMode.FS:
    raise ValueError(
        f"weight_sync_mode={mode.value!r} needs the in-process rollout"
        " (rollout_engine: inprocess_vllm); VllmSampler syncs only over"
        " Raiden."
    )
  if mode != weight_sync.WeightSyncMode.RAIDEN:
    logger.info(
        "VllmSampler [%s] weight_sync_mode=%s; Raiden weight sync is"
        " disabled.",
        server_id,
        mode,
    )
  return mode


def _apply_request_sampling_overrides(
    vllm_kwargs: dict[str, Any],
    req: base_sampler_lib.SamplingRequest,
) -> None:
  """Applies per-request sampling overrides onto `vllm_kwargs` in place."""
  if req.max_tokens is not None:
    vllm_kwargs["max_tokens"] = req.max_tokens
  if req.stop is not None:
    vllm_kwargs["stop"] = list(req.stop)
    if req.stop:
      vllm_kwargs["detokenize"] = True
      vllm_kwargs["include_stop_str_in_output"] = True
  if req.temperature is not None:
    vllm_kwargs["temperature"] = req.temperature
  if req.top_p is not None:
    vllm_kwargs["top_p"] = req.top_p


class VllmSampler(Sampler, weight_sync.WeightSyncDestination):
  """Rollout sampler backed by vLLM's asynchronous engine (`AsyncLLMEngine`).

  Use this sampler to keep the engine in its own process, with a trainer that
  emits weights in the rollout model's layout (such as MaxText), or with a
  Tunix trainer when `weight_sync_use_hf_mapping=True` on the JAX backend.

  Raiden is the only way to update this sampler's weights. There is no
  `update_params` fallback, and `get_target_state()` returns None; when
  `weight_sync_use_hf_mapping=True` (Raiden + JAX backend),
  `get_target_metadata()` publishes `(hf_manifest, param_dtypes)` for Tunix
  trainer weight conversion.

  `get_load_info()` reports real engine load, and `get_transfer_status()`
  tracks each weight transfer.
  """

  def __init__(
      self,
      server_id: str,
      config: configs.RolloutConfig,
      worker_index: int = 0,
      parallelism: int = 4,
  ):
    """Initializes the sampler and builds its vLLM engine arguments.

    Args:
      server_id: Unique identifier for this rollout replica.
      config: Rollout configuration. The engine arguments come from its
        `rollout_vllm_model_version`, `tensor_parallel_size`,
        `data_parallel_size`, `kv_cache_size` (as `max_model_len`),
        `rollout_vllm_hbm_utilization` (as `gpu_memory_utilization`),
        `rollout_vllm_lora_config`, `rollout_vllm_hf_config_path`,
        `rollout_vllm_async_scheduling`, `rollout_vllm_max_num_seqs`,
        `rollout_vllm_max_num_batched_tokens`, `rollout_vllm_logprobs_mode`,
        `return_routed_experts`, `seed` and `rollout_vllm_additional_config`
        fields, then `rollout_vllm_kwargs`. `sample()` reads the sampling
        settings from it and `rollout_vllm_sampling_kwargs`. Its other
        `rollout_vllm_*` fields are not used.
      worker_index: Host index within this replica.
      parallelism: Number of hosts in this replica.
    """
    self.config: configs.RolloutConfig = config
    self.server_id = server_id
    if not config.rollout_vllm_server_mode:
      logger.warning(
          "VllmSampler [%s] always runs in server mode; ignoring"
          " config.rollout_vllm_server_mode=False.",
          self.server_id,
      )
    lora_config = config.rollout_vllm_lora_config
    # TODO(tunix-dev): Share this engine-kwargs construction with
    # `InprocessVllmSampler.initialize` in one helper so the two samplers can't
    # drift.
    engine_kwargs: dict[str, Any] = {
        "model": config.rollout_vllm_model_version,
        "tensor_parallel_size": config.tensor_parallel_size,
        "data_parallel_size": config.data_parallel_size,
        "max_model_len": config.kv_cache_size,
        "async_scheduling": config.rollout_vllm_async_scheduling,
        "max_num_seqs": config.rollout_vllm_max_num_seqs,
        "max_num_batched_tokens": config.rollout_vllm_max_num_batched_tokens,
        # The sampled token's logprob, plus the top-k Score Centering uses.
        "max_logprobs": config.num_logprobs,
        "logprobs_mode": config.rollout_vllm_logprobs_mode,
        "enable_return_routed_experts": config.return_routed_experts,
        "trust_remote_code": True,
        "enable_lora": lora_config is not None,
    }
    if lora_config is not None:
      max_lora_rank = lora_config.get("max_lora_rank")
      if max_lora_rank is not None:
        engine_kwargs["max_lora_rank"] = max_lora_rank
      max_loras = lora_config.get("max_loras", 1)
      if max_loras is not None:
        engine_kwargs["max_loras"] = max_loras
    # TODO(yatlas): Remove default hbm_utilization once colocated hbm fixes are
    # landed.
    if config.rollout_vllm_hbm_utilization is not None:
      engine_kwargs["gpu_memory_utilization"] = (
          config.rollout_vllm_hbm_utilization
      )
    if config.rollout_vllm_hf_config_path is not None:
      engine_kwargs["hf_config_path"] = config.rollout_vllm_hf_config_path
    if config.seed is not None:
      engine_kwargs["seed"] = config.seed
    extra_kwargs = dict(config.rollout_vllm_kwargs)
    additional_config = vllm_utils.merge_additional_config(
        config.rollout_vllm_additional_config,
        extra_kwargs.pop("additional_config", None),
    )
    if additional_config is not None:
      engine_kwargs["additional_config"] = additional_config
    # Applied last, so these override the values above.
    engine_kwargs.update(extra_kwargs)
    tp_size = engine_kwargs["tensor_parallel_size"]
    dp_size = engine_kwargs["data_parallel_size"]
    if tp_size < 1 or dp_size < 1:
      raise ValueError(
          f"VllmSampler [{server_id}] requires positive"
          " config.tensor_parallel_size and config.data_parallel_size, got"
          f" {tp_size} and {dp_size}."
      )
    if (lora_config is not None or engine_kwargs.get("enable_lora")) and (
        dp_size > 1
    ):
      raise ValueError(
          "LoRA is not supported with rollout data parallelism:"
          f" config.data_parallel_size={dp_size} with"
          " config.rollout_vllm_lora_config. Set data_parallel_size=1 or drop"
          " LoRA."
      )
    self._data_parallel_size: int = dp_size
    self._route_to_dp_rank: dict[str, int] = {}
    self._engine_kwargs: dict[str, Any] = engine_kwargs
    self.engine_args: AsyncEngineArgs | None = None
    self.worker_index = worker_index
    # Raiden treats units sharing a job_name as hosts of ONE job and splits the
    # weights across them (`num_dst_physical_hosts` in raiden_controller), so
    # independent rollout replicas each need their own job_name to be sent a
    # full copy. server_id already has that granularity; worker_index stays the
    # host index *within* one replica.
    self.raiden_job_name = f"replica_{self.server_id}"
    self._parallelism = parallelism

    self.weight_sync_mode = _resolve_weight_sync_mode(
        self.config, self.server_id
    )
    self.enable_raiden = (
        self.weight_sync_mode == weight_sync.WeightSyncMode.RAIDEN
    )

    self._engine: AsyncLLMEngine | None = None
    self._is_running: bool = False
    self._is_paused: bool = False
    self._paused_generation: bool = False
    self._cache_valid: bool = True
    self._mesh: Any | None = None
    self._transfer_statuses: dict[str, str] = {}
    self._tracker = weight_sync_coordinator.WorkerRoundTracker()
    self._sync_lock = asyncio.Lock()
    self._policy_version: int = 0
    self._kv_cache_freed: bool = False
    self._uncommitted_mutation: bool = False
    self._serving_corrupted: bool = False
    self._log_stats_task: asyncio.Task[None] | None = None
    self._routed_experts_shape: tuple[int, int] | None = None

  @property
  def serving_corrupted(self) -> bool:
    """Whether serving weights were corrupted by a failed or aborted sync."""
    return self._serving_corrupted

  @property
  def has_uncommitted_mutation(self) -> bool:
    """Whether an in-place weight update has started and not yet committed."""
    return self._uncommitted_mutation

  def _check_serving_healthy(self, action: str) -> None:
    """Raises RuntimeError if serving weights are corrupted."""
    if self._serving_corrupted:
      raise RuntimeError(
          f"VllmSampler [{self.server_id}] serving weights are corrupted from a"
          f" previous failed or aborted weight install; cannot {action}."
      )

  def initialize(self) -> None:
    """Builds the vLLM `AsyncEngineArgs` from the rollout configuration."""
    if self.engine_args is not None:
      return
    from vllm.engine.arg_utils import AsyncEngineArgs  # pylint: disable=g-import-not-at-top

    self.engine_args = AsyncEngineArgs(**self._engine_kwargs)

  # ---------------------------------------------------------------------------
  # Lifecycle & Inference Methods
  # ---------------------------------------------------------------------------

  async def start(self, **kwargs: Any) -> None:
    """Initializes the vLLM engine and execution environment."""
    del kwargs
    self._check_serving_healthy("start sampler")
    if self._is_running:
      logger.warning("VllmSampler is already running.")
      return
    self.initialize()
    assert self.engine_args is not None

    logger.info(
        "Initializing VllmSampler with model: %s", self.engine_args.model
    )
    from vllm import envs as vllm_envs  # pylint: disable=g-import-not-at-top
    from vllm.engine.async_llm_engine import AsyncLLMEngine  # pylint: disable=g-import-not-at-top

    log_stats_interval_s = float(vllm_envs.VLLM_LOG_STATS_INTERVAL)
    engine = AsyncLLMEngine.from_engine_args(self.engine_args)
    self._engine = engine
    # Sync routable DP rank count from the live engine config: platforms such as
    # tpu-inference rewrite data_parallel_size to 1 for single-process SPMD DP,
    # and hybrid/external/offline modes expose fewer ranks than requested.
    parallel_config = engine.vllm_config.parallel_config
    if (
        parallel_config.data_parallel_external_lb
        or parallel_config.data_parallel_rank_local is not None
    ):
      routable_dp = 1
    elif parallel_config.local_engines_only:
      routable_dp = parallel_config.data_parallel_size_local
    else:
      routable_dp = parallel_config.data_parallel_size
    self._data_parallel_size = max(1, int(routable_dp))
    self._route_to_dp_rank.clear()
    self._is_paused = False
    self._paused_generation = False
    self._kv_cache_freed = False
    self._is_running = True
    self._log_stats_task = asyncio.create_task(
        _flush_engine_stats_periodically(engine, log_stats_interval_s)
    )
    try:
      await self._validate_processed_logprobs_support()
    except BaseException:
      await self.stop()
      raise
    logger.info("VllmSampler started successfully.")

  def _needs_processed_logprobs(self) -> bool:
    """Returns whether active sampling transforms require processed logprobs."""
    if not (self.config.return_logprobs or self.config.num_logprobs > 1):
      return False
    logprobs_mode = str(
        self._engine_kwargs.get("logprobs_mode") or "processed_logprobs"
    ).lower()
    if not logprobs_mode.startswith("processed"):
      return False
    sampling_overrides = self.config.rollout_vllm_sampling_kwargs
    raw_temp = sampling_overrides.get("temperature", self.config.temperature)
    raw_top_k = sampling_overrides.get("top_k", self.config.top_k)
    raw_top_p = sampling_overrides.get("top_p", self.config.top_p)
    temp = 1.0 if raw_temp is None else float(raw_temp)
    top_k = -1 if raw_top_k is None else int(raw_top_k)
    top_p = 0.95 if raw_top_p is None else float(raw_top_p)
    return (
        not math.isclose(temp, 1.0, rel_tol=0.0, abs_tol=1e-6)
        or top_k > 0
        or top_p < 1.0 - 1e-6
    )

  async def _validate_processed_logprobs_support(self) -> None:
    """Verifies TPU workers support processed logprobs when transforms apply."""
    if not self._needs_processed_logprobs():
      return
    try:
      results = await self._call_worker_method("supports_processed_logprobs")
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if _is_missing_worker_method_error(exc, "supports_processed_logprobs"):
        logger.info(
            "VllmSampler [%s] TPU worker does not implement"
            " supports_processed_logprobs; skipping startup probe: %s",
            self.server_id,
            exc,
        )
        return
      raise
    if results and not all(bool(r) for r in results):
      raise RuntimeError(
          f"VllmSampler [{self.server_id}] worker(s) reported"
          f" supports_processed_logprobs=False ({results!r}) while"
          " processed_logprobs is required under active sampling transforms"
          " (temperature, top_k, or top_p)."
      )

  async def _ensure_started(self) -> None:
    """Brings the engine up if nothing has needed it yet.

    VllmSampler builds its AsyncLLM lazily and `sample()` is the only caller
    of `start()`. Weight sync needs the engine too -- it owns the TPU worker,
    and therefore the Raiden binding -- and the first sync lands before the
    first sample, because `prepare_rollout_policy` syncs ahead of dispatch.
    Without this the round finds no worker, reports an empty destination
    manifest, and deadlocks: the engine waits for a sample that dispatch is
    waiting on the sync to allow. Guarded on `_is_running` rather than calling
    `start()` unconditionally, because `start()` warns when the engine is
    already up and this runs on every sync round.

    TODO(tunix-dev): drop this once the orchestrator owns rollout-worker
    lifecycle and can guarantee the engine is up before it issues any phase
    call; the ordering belongs there, not in a guard on each entry point.
    """
    self._check_serving_healthy("ensure sampler is started")
    if not self._is_running:
      logger.info(
          "VllmSampler [%s] starting engine for weight sync (no sample has"
          " forced it up yet).",
          self.server_id,
      )
      await self.start()

  async def stop(self, **kwargs: Any) -> None:
    """Stops the sampler and releases resources."""
    del kwargs
    if not self._is_running:
      return
    logger.info("Stopping VllmSampler...")
    self._is_paused = True
    self._paused_generation = False
    if self._log_stats_task is not None:
      self._log_stats_task.cancel()
      await asyncio.wait([self._log_stats_task])
      self._log_stats_task = None
    self._route_to_dp_rank.clear()
    self._engine = None
    self._is_running = False
    logger.info("VllmSampler stopped.")

  async def pause(self, **kwargs: Any) -> None:
    """Pauses request intake and drains or freezes active batch iterations during weight updates."""
    del kwargs
    self._is_paused = True
    if self.config.partial_rollout and self._engine is not None:
      logger.info(
          "Pausing VllmSampler generation in-place (mode='keep',"
          " clear_cache=False)..."
      )
      # Mark before awaiting so a mid-pause cancellation followed by a retried
      # pre_weight_sync still re-issues pause and resumes generation on
      # post/abort.
      self._paused_generation = True
      await self._engine.pause_generation(mode="keep", clear_cache=False)
    else:
      # TODO(tunix-dev): Without partial_rollout this neither drains nor
      # freezes the engine; RolloutManager drains in-flight trajectories before
      # pre_weight_sync. Drain here or correct the docstring.
      self._paused_generation = False

  async def resume(self, **kwargs: Any) -> None:
    """Resumes inference processing after weight sync completion."""
    del kwargs
    self._check_serving_healthy("resume")
    if not self._is_paused:
      return
    if self._paused_generation and self._engine is not None:
      logger.info("Resuming VllmSampler generation...")
      await self._engine.resume_generation()
      self._paused_generation = False
    self._is_paused = False

  async def get_mesh(self, **kwargs: Any) -> Any | None:
    """Returns the JAX device mesh."""
    del kwargs
    return self._mesh

  @property
  def supports_stop_strings(self) -> bool:
    """Returns True; `VllmSampler` forwards `SamplingRequest.stop` to vLLM."""
    return True

  @property
  def supports_sampling_overrides(self) -> bool:
    """Returns True; request `temperature` and `top_p` override the config."""
    return True

  @property
  def routed_experts_excludes_last_token(self) -> bool:
    """Returns True; vLLM emits routing for `P + max(0, G - 1)` tokens."""
    return True

  def routed_experts_shape(self) -> tuple[int, int] | None:
    """Returns `(num_layers, top_k)` when MoE routing capture is enabled, else None."""
    if not self.config.return_routed_experts:
      return None
    if self._routed_experts_shape is not None:
      return self._routed_experts_shape
    if self._engine is not None:
      model_cfg = self._engine.vllm_config.model_config
    elif self.engine_args is not None:
      model_cfg = self.engine_args.create_model_config()
    else:
      return None
    num_layers = int(model_cfg.get_total_num_hidden_layers())
    top_k = int(model_cfg.get_num_experts_per_tok())
    if num_layers <= 0 or top_k <= 0:
      return None
    self._routed_experts_shape = (num_layers, top_k)
    return self._routed_experts_shape

  # ---------------------------------------------------------------------------
  # Helper Methods for Sample Stream Processing
  # ---------------------------------------------------------------------------

  def _build_vllm_params(
      self, req: base_sampler_lib.SamplingRequest
  ) -> VllmSamplingParams:
    """Builds vLLM SamplingParams for one request."""
    from vllm.sampling_params import SamplingParams as vllm_sampling_params_cls  # pylint: disable=g-import-not-at-top

    vllm_kwargs: dict[str, Any] = dict(
        temperature=self.config.temperature,
        # TODO(tunix-dev): RolloutConfig.top_p=None means greedy decoding in
        # VanillaSampler, the engine's default top_p in InprocessVllmSampler,
        # and 0.95 here. Give None one meaning across the samplers.
        top_p=self.config.top_p if self.config.top_p is not None else 0.95,
        top_k=self.config.top_k if self.config.top_k is not None else -1,
        max_tokens=self.config.max_tokens_to_generate,
        stop_token_ids=(
            list(self.config.eos_tokens)
            if self.config.eos_tokens is not None
            else None
        ),
        include_stop_str_in_output=True,
        # Detokenize by default so callers that read `SamplingResponse.text`
        # (e.g. agentic rollouts) receive populated text, matching vLLM's
        # default. Token-only callers can opt out via
        # `config.rollout_vllm_sampling_kwargs`.
        detokenize=True,
        # Score Centering's top-k is returned even when the orchestrator does
        # not use the sampled logprobs.
        logprobs=(
            self.config.num_logprobs
            if self.config.return_logprobs or self.config.num_logprobs > 1
            else None
        ),
    )
    vllm_kwargs.update(self.config.rollout_vllm_sampling_kwargs)
    _apply_request_sampling_overrides(vllm_kwargs, req)
    struct_fields = getattr(vllm_sampling_params_cls, "__struct_fields__", ())
    if req.cache_salt is not None and "cache_salt" in struct_fields:
      vllm_kwargs["cache_salt"] = req.cache_salt
    if "routed_experts_prompt_start" in struct_fields:
      vllm_kwargs["routed_experts_prompt_start"] = (
          req.routed_experts_prompt_start
      )
    params = vllm_sampling_params_cls(**vllm_kwargs)
    if req.cache_salt is not None:
      setattr(params, "cache_salt", req.cache_salt)
    setattr(
        params, "routed_experts_prompt_start", req.routed_experts_prompt_start
    )
    return params

  async def _process_request_output(
      self,
      req_id: str,
      task: Any,
      expected_prompt_token_ids: list[int] | None = None,
  ) -> base_sampler_lib.SamplingResponse:
    """Consumes an AsyncLLMEngine output stream and formats a SamplingResponse."""
    try:
      final_output = None
      async for step_output in task:
        final_output = step_output

      if not (final_output and final_output.outputs):
        err_obj = datatypes.ErrorInfo(
            error_type="EmptyOutput",
            message="No output generated by vLLM",
            retryable=False,
        )
        return base_sampler_lib.SamplingResponse(
            request_id=req_id,
            text="",
            token_ids=np.zeros(0, dtype=np.int32),
            prompt_token_ids=np.zeros(0, dtype=np.int32),
            logprobs=None,
            routed_experts=None,
            finish_reason="error",
            error=err_obj,
        )

      output_choice = final_output.outputs[0]
      text = output_choice.text
      token_ids_arr = np.array(output_choice.token_ids, dtype=np.int32)
      # On the RequestOutput, not the CompletionOutput. Tunix feeds
      # this into np.asarray(..., dtype=np.int32), so omitting it
      # surfaces as "int() argument must be ... not 'NoneType'".
      raw_prompt_token_ids = getattr(final_output, "prompt_token_ids", None)
      if expected_prompt_token_ids is not None:
        expected_arr = np.asarray(expected_prompt_token_ids, dtype=np.int32)
        if raw_prompt_token_ids is not None:
          actual_arr = np.asarray(raw_prompt_token_ids, dtype=np.int32)
          if not np.array_equal(actual_arr, expected_arr):
            raise ValueError(
                f"vLLM prompt token echo mismatch for req_id={req_id}: "
                f"expected {expected_arr.tolist()}, got {actual_arr.tolist()}"
            )
        prompt_token_ids_arr = expected_arr
      else:
        prompt_token_ids_arr = np.array(
            raw_prompt_token_ids or [], dtype=np.int32
        )

      logprobs_arr = None
      if getattr(output_choice, "logprobs", None):
        logprob_vals = [
            lp_dict[next(iter(lp_dict.keys()))].logprob if lp_dict else 0.0
            for lp_dict in output_choice.logprobs
        ]
        logprobs_arr = np.array(logprob_vals, dtype=np.float32)
      topk_ids = topk_logps = None
      if self.config.num_logprobs > 1:
        # Off the event loop. `SamplingResponse` rejects top-k that does not
        # cover every token.
        topk_ids, topk_logps = await asyncio.to_thread(
            vllm_utils.get_topk_logprobs_from_vllm_output,
            output_choice.logprobs,
            self.config.num_logprobs,
        )

      routed_experts = getattr(output_choice, "routed_experts", None)
      if routed_experts is not None and not isinstance(
          routed_experts, np.ndarray
      ):
        routed_experts = np.array(routed_experts)

      finish_reason = getattr(output_choice, "finish_reason", "stop") or "stop"
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.exception("Error generating sampling result for req_id=%s", req_id)
      err_obj = datatypes.ErrorInfo(
          error_type=type(e).__name__,
          message=str(e),
          retryable=True,
      )
      return base_sampler_lib.SamplingResponse(
          request_id=req_id,
          text="",
          token_ids=np.zeros(0, dtype=np.int32),
          prompt_token_ids=np.zeros(0, dtype=np.int32),
          logprobs=None,
          routed_experts=None,
          finish_reason="error",
          error=err_obj,
      )

    # Built outside the `try` so that a malformed response (for example a
    # logprobs/token_ids shape mismatch rejected by
    # `SamplingResponse.__post_init__`) raises instead of being converted into
    # a silent empty completion.
    return base_sampler_lib.SamplingResponse(
        request_id=req_id,
        text=text,
        token_ids=token_ids_arr,
        prompt_token_ids=prompt_token_ids_arr,
        logprobs=logprobs_arr,
        topk_token_ids=topk_ids,
        topk_logprobs=topk_logps,
        routed_experts=routed_experts,
        finish_reason=finish_reason,
        error=None,
    )

  # ---------------------------------------------------------------------------
  # Dynamic Batch Sampling
  # ---------------------------------------------------------------------------

  async def sample(
      self,
      sampling_requests: (
          base_sampler_lib.SamplingRequest
          | Sequence[base_sampler_lib.SamplingRequest]
      ),
  ) -> (
      base_sampler_lib.SamplingResponse
      | Sequence[base_sampler_lib.SamplingResponse]
  ):
    """Generates completions for a single SamplingRequest or a batch."""
    self._check_serving_healthy("sample")
    while self._is_paused:
      await asyncio.sleep(0.05)
      self._check_serving_healthy("sample")

    if not self._is_running or self._engine is None:
      await self.start()
    assert self._engine is not None

    if isinstance(sampling_requests, base_sampler_lib.SamplingRequest):
      req_list: list[base_sampler_lib.SamplingRequest] = [sampling_requests]
      is_sequence = False
    else:
      req_list = list(sampling_requests)
      is_sequence = True

    from vllm.inputs import TextPrompt, TokensPrompt  # pylint: disable=g-import-not-at-top,g-multiple-import

    pending_tasks = []
    for idx, req in enumerate(req_list):
      vllm_params = self._build_vllm_params(req)
      req_id = req.request_id or f"req_{time.time_ns()}_{idx}"
      prompt_val = req.prompt
      cache_salt = req.cache_salt
      engine_prompt: TextPrompt | TokensPrompt | str
      expected_prompt_ids: list[int] | None
      if vllm_utils.is_token_id_sequence(prompt_val):
        token_ids: list[int] = [
            int(x)
            for x in np.asarray(prompt_val, dtype=np.int32).reshape(-1).tolist()
        ]
        expected_prompt_ids = token_ids
        if cache_salt is not None:
          engine_prompt = {
              "prompt_token_ids": token_ids,
              "cache_salt": cache_salt,
          }
        else:
          engine_prompt = {"prompt_token_ids": token_ids}
      else:
        expected_prompt_ids = None
        prompt_str = (
            prompt_val if isinstance(prompt_val, str) else str(prompt_val)
        )
        if cache_salt is not None:
          engine_prompt = {
              "prompt": prompt_str,
              "cache_salt": cache_salt,
          }
        else:
          engine_prompt = prompt_str

      task_gen = self._engine.generate(
          engine_prompt,
          vllm_params,
          request_id=req_id,
          data_parallel_rank=self._resolve_dp_rank(req.route_key),
      )
      pending_tasks.append((req_id, task_gen, expected_prompt_ids))

    results = list(
        await asyncio.gather(*[
            self._process_request_output(
                req_id, task_gen, expected_prompt_token_ids=expected_ids
            )
            for req_id, task_gen, expected_ids in pending_tasks
        ])
    )

    if is_sequence:
      return results
    return results[0] if results else base_sampler_lib.SamplingResponse()

  # ---------------------------------------------------------------------------
  # Data-Parallel Sticky Routing & Cache Management
  # ---------------------------------------------------------------------------

  def _resolve_dp_rank(self, route_key: str | None) -> int | None:
    """Returns a sticky DP rank for `route_key`, or None when unpinned.

    For `data_parallel_size > 1` and a non-empty `route_key` (assumed unique
    among concurrently active episodes), pins the first turn to the DP rank
    with the fewest currently pinned route keys and reuses that rank on
    subsequent turns so multi-turn KV prefix caches stay warm on one engine.
    Anonymous requests (`route_key` empty/None) remain unpinned so they cannot
    leak entries without a matching `release_route`.

    Args:
      route_key: Sticky routing affinity key, or None for unpinned requests.

    Returns:
      The assigned DP engine rank in `[0, data_parallel_size)`, or `None` when
      `data_parallel_size <= 1` or `route_key` is empty/None.
    """
    if self._data_parallel_size <= 1 or not route_key:
      return None
    rank = self._route_to_dp_rank.get(route_key)
    if rank is None:
      load = collections.Counter(self._route_to_dp_rank.values())
      rank = min(range(self._data_parallel_size), key=load.__getitem__)
      self._route_to_dp_rank[route_key] = rank
    return rank

  def release_route(self, route_key: str) -> None:
    """Releases a sticky DP rank pin when an episode completes or aborts."""
    self._route_to_dp_rank.pop(route_key, None)

  async def _clear_prefix_cache(self) -> None:
    """Purges prefix caching blocks from HBM and clears sticky DP routes."""
    logger.info("Clearing vLLM RadixAttention prefix cache...")
    self._cache_valid = False
    # Prefix caches are cold after purging; clear pins so surviving episodes
    # re-spread evenly across DP ranks on their next turn.
    self._route_to_dp_rank.clear()
    if self._engine is not None:
      reset_ok = await self._engine.reset_prefix_cache()
      if isinstance(reset_ok, bool) and not reset_ok:
        raise RuntimeError(
            f"VllmSampler [{self.server_id}] reset_prefix_cache() returned"
            " False; active KV blocks prevented prefix cache invalidation."
        )

  # ---------------------------------------------------------------------------
  # Weight Synchronization (Integrated with TPUWorker)
  # ---------------------------------------------------------------------------

  async def _call_worker_method(
      self, method_name: str, *args: Any, **kwargs: Any
  ) -> list[Any]:
    """Dispatches a method call across all TPU workers via collective_rpc.

    For live `self._data_parallel_size <= 1` (synced from `engine.vllm_config`
    in `start()`, so single-process `tpu-inference` SPMD DP stays on the single
    engine core path), `AsyncLLMEngine.collective_rpc` queries the engine core
    directly. For `self._data_parallel_size > 1`, vLLM's
    `DPLBAsyncMPClient.call_utility_async` broadcasts to every DP engine core
    but returns only rank 0's result, so we call
    `engine_core.call_utility_all_async("collective_rpc", ...)` directly and
    flatten per-DP-engine worker results in DP rank order.

    Returns:
      Flattened list of per-worker RPC results in DP rank order.

    Raises:
      RuntimeError: If `data_parallel_size > 1` and the returned engine count
        does not match `self._data_parallel_size`.
    """
    if self._engine is None:
      return []
    if self._data_parallel_size <= 1:
      return await self._engine.collective_rpc(
          method_name, args=args, kwargs=kwargs
      )
    per_engine = await self._engine.engine_core.call_utility_all_async(
        "collective_rpc", method_name, None, args, kwargs
    )
    if len(per_engine) != self._data_parallel_size:
      raise RuntimeError(
          f"VllmSampler [{self.server_id}] expected"
          f" {self._data_parallel_size} DP engine results for"
          f" collective_rpc({method_name!r}), got {len(per_engine)}."
      )
    results: list[Any] = []
    for engine_results in per_engine:
      results.extend(engine_results)
    return results

  async def get_weights_state(self) -> list[Any]:
    """Returns the PyTree of weights or state from active TPU workers."""
    return await self._call_worker_method("get_weights_state")

  async def bind_raiden_sync(
      self,
      worker_index: int = 0,
      parallelism: int = 4,
      job_name: str = "rollout",
      auto_h2d: bool | None = None,
      delta_layers: Mapping[str, Mapping[str, object]] | None = None,
  ) -> None:
    """Binds Raiden to each TPU worker's live weights, in-process.

    `get_weights_state()` cannot back a rollout-side weight sync: the
    live `nnx.State` it returns has to be dispatched back across
    `collective_rpc` into this (parent) process to be useful, but vLLM's
    RPC transport can't serialize `nnx.State`/live TPU arrays, and even a
    pickle-based fallback would bind Raiden to a disconnected host copy
    rather than the device buffers actually being served. Binding must
    happen in the worker subprocess instead -- see
    `tpu_worker.TPUWorker.bind_raiden_sync`.

    Args:
      worker_index: Replicated rollout worker index.
      parallelism: Raiden TCP transfer parallelism.
      job_name: Raiden job name for this rollout unit.
      auto_h2d: Optional override for the TPU worker's Raiden `auto_h2d` mode.
        When None (the default), omits `auto_h2d` from the worker RPC so older
        worker wheels keep their default behavior.
      delta_layers: Optional mapping from canonical/raw weight name to delta
        layer spec (`{"capacity": int, "trainer_shards": Sequence[int]}`). When
        None (the default), omits `delta_layers` from the worker RPC for
        compatibility with older `tpu_inference` wheels.
    """
    if auto_h2d is not None and not isinstance(auto_h2d, bool):
      raise TypeError(f"auto_h2d must be a bool or None, got {auto_h2d!r}")
    if delta_layers is not None and not isinstance(delta_layers, Mapping):
      raise TypeError(
          "delta_layers must be a Mapping or None, got"
          f" {type(delta_layers).__name__}"
      )
    rpc_kwargs: dict[str, object] = {}
    if auto_h2d is not None:
      rpc_kwargs["auto_h2d"] = auto_h2d
    if delta_layers is not None:
      rpc_kwargs["delta_layers"] = delta_layers
    await self._call_worker_method(
        "bind_raiden_sync",
        worker_index,
        parallelism,
        job_name,
        **rpc_kwargs,
    )

  async def refresh_model_state_leaves(self) -> None:
    """Re-points each worker's dispatch view after an h2d weight update."""
    await self._call_worker_method("refresh_model_state_leaves")

  async def get_raiden_metadata(self) -> list[dict[str, Any]]:
    """Wire-safe registration metadata for each worker's current Raiden binding."""
    return await self._call_worker_method("get_raiden_metadata")

  async def raiden_h2d(self, uuid: int | None = None) -> list[dict[str, Any]]:
    """Blocks each worker until its just-landed transfer is visible on-device.

    Args:
        uuid: Identifies the transfer generation to wait for.

    Returns each worker's checksums dict (empty unless VERIFY_WEIGHTS=true).
    """
    return await self._call_worker_method("raiden_h2d", uuid=uuid)

  async def raiden_metrics(self) -> list[dict[str, Any]]:
    """Returns Raiden transfer metrics from each worker."""
    return await self._call_worker_method("raiden_metrics")

  # ---------------------------------------------------------------------------
  # WeightSyncDestination Protocol Implementation
  # ---------------------------------------------------------------------------

  async def bind_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest | Any = None,
      *,
      delta_layers: Mapping[str, Mapping[str, object]] | None = None,
      **kwargs: Any,
  ) -> Any:
    """Idempotent transport binding called while the worker is STILL SERVING."""
    del sync_request, kwargs
    if not self.enable_raiden:
      return None
    await self._ensure_started()
    auto_h2d = False if not self.config.weight_sync_auto_h2d else None
    return await self.bind_raiden_sync(
        worker_index=self.worker_index,
        parallelism=self._parallelism,
        job_name=self.raiden_job_name,
        auto_h2d=auto_h2d,
        delta_layers=delta_layers,
    )

  async def get_weight_sync_metadata(
      self,
      **kwargs: Any,
  ) -> Sequence[weight_sync.WorkUnitMetadata] | Any:
    """Returns transport metadata with Raiden endpoints and TensorMetadata."""
    del kwargs
    if not self.enable_raiden:
      raise NotImplementedError(
          f"VllmSampler [{self.server_id}] does not support"
          " get_weight_sync_metadata when Raiden is disabled"
          f" (weight_sync_mode={self.config.weight_sync_mode})."
      )
    await self._ensure_started()
    meta = await self.get_raiden_metadata()
    parsed = [
        weight_sync.WorkUnitMetadata.from_dict(
            weight_sync.canonicalize_variable_names(m)
        )
        for m in meta or []
    ]
    if len({m.unit for m in parsed}) != len(parsed):
      counts = collections.Counter(m.unit for m in parsed)
      duplicates = [unit for unit, count in counts.items() if count > 1]
      raise RuntimeError(
          f"VllmSampler [{self.server_id}] reported duplicate Raiden work unit"
          f" IDs across workers: {duplicates}."
      )
    auto_h2d_values = {m.auto_h2d for m in parsed}
    if len(auto_h2d_values) > 1:
      raise RuntimeError(
          f"VllmSampler [{self.server_id}] reported inconsistent auto_h2d"
          f" values across workers: {sorted(auto_h2d_values, key=repr)}."
      )
    return parsed

  async def pre_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      free_kv_cache: bool = False,
      **kwargs: Any,
  ) -> Any:
    """Phase 1: Pauses intake, invalidates prefix cache, and optionally drops KV cache.

    `free_kv_cache` defaults to False because Raiden weight sync streams updates
    directly into the existing live TPU weight buffers in-place without
    materializing a second copy of the weights in HBM. Invalidating the
    scheduler's prefix cache (`_clear_prefix_cache`) is sufficient to prevent
    serving stale KV activations computed under old weights while avoiding the
    per-step latency overhead of deallocating (`delete_kv_cache`) and
    reallocating (`reinitialize_kv_cache`) the HBM KV buffer pool.
    """
    del kwargs
    if not self.enable_raiden:
      return True
    async with self._sync_lock:
      self._check_serving_healthy("admit new weight sync round")
      if not self._tracker.admit(sync_request, "prepared"):
        return True

      use_partial = self.config.partial_rollout
      use_free_kv = bool(free_kv_cache)
      logger.info(
          "Executing pre_weight_sync for server_id=%s (free_kv_cache=%s,"
          " partial_rollout=%s)",
          self.server_id,
          use_free_kv,
          use_partial,
      )

      rid = _sync_request_id(sync_request)
      if rid:
        self._transfer_statuses[str(rid)] = "IN_PROGRESS"

      await self.pause()
      if not (use_partial and not use_free_kv):
        await self._clear_prefix_cache()

      # `AsyncLLMEngine.start_weight_update()` takes no arguments, so it
      # can't forward `free_kv_cache` to the worker -- go through
      # collective_rpc directly instead of the engine-level wrapper.
      # Close any half-open update session left by a cancelled attempt first,
      # and mark `_kv_cache_freed` before awaiting so abort/retry always cleans
      # up via idempotent `finish_weight_update()`.
      if self._kv_cache_freed:
        await self._call_worker_method("finish_weight_update")
      self._kv_cache_freed = True
      await self._call_worker_method(
          "start_weight_update", free_kv_cache=use_free_kv
      )

      self._tracker.complete(sync_request, "prepared")
      return True

  async def weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs: Any,
  ) -> base_sampler_lib.WeightSyncMetricsPayload | None:
    """Phase 2: Flushes/awaits H2D transfers across TPU workers and refreshes state_leaves."""
    del kwargs
    if not self.enable_raiden:
      # VllmSampler owns its weight buffers, so there is no host-side
      # update_params fallback like InprocessVllmSampler's.
      raise RuntimeError(
          f"VllmSampler [{self.server_id}] supports Raiden weight sync only;"
          " no fallback path exists"
          f" (weight_sync_mode={self.config.weight_sync_mode})."
      )
    async with self._sync_lock:
      self._check_serving_healthy("admit weight_sync")
      if not self._tracker.admit(sync_request, "h2d_done"):
        return None

      transfer_uuid = weight_sync.round_uuid(sync_request)
      logger.info("Executing weight_sync barrier on Raiden synchronizers...")
      self._uncommitted_mutation = True
      try:
        h2d_results = await self.raiden_h2d(uuid=transfer_uuid)
        checksums, weight_sync_metrics = _extract_raiden_h2d_payload(
            h2d_results
        )
        if checksums:
          logger.info("Destination weights checksums: %s", checksums)

        # Never silently skip this: the sampler's runner dispatches through a
        # `state_leaves` view derived from `state` at load time, so without the
        # refresh it keeps serving pre-sync weights and the only symptom is
        # garbage completions.
        await self.refresh_model_state_leaves()
      except BaseException:
        self._serving_corrupted = True
        raise

      self._tracker.complete(sync_request, "h2d_done")
      if weight_sync_metrics:
        return {"weight_sync_metrics": weight_sync_metrics}
      return None

  async def post_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs: Any,
  ) -> Any:
    """Phase 3: Closes weight update session (reinitializes KV cache if freed), restores request intake, and bumps active policy version."""
    del kwargs
    if not self.enable_raiden:
      return True
    async with self._sync_lock:
      self._check_serving_healthy("commit weight sync round")
      if not self._tracker.admit(sync_request, "committed"):
        return True

      rid = _sync_request_id(sync_request)
      logger.info("Executing post_weight_sync (req_id=%s)...", rid)
      try:
        if self._kv_cache_freed:
          await self._call_worker_method("finish_weight_update")
          self._kv_cache_freed = False
        await self.resume()
      except BaseException:
        if self._uncommitted_mutation:
          self._serving_corrupted = True
        raise

      self._uncommitted_mutation = False
      self._cache_valid = True
      if rid:
        self._transfer_statuses[str(rid)] = "SUCCESS"
      self._policy_version = sync_request.policy_version
      self._tracker.complete(sync_request, "committed")

      if os.environ.get("VERIFY_WEIGHTS", "").lower() == "true":
        logger.info("Raiden transfer metrics: %s", await self.raiden_metrics())

      return self._policy_version

  async def abort_weight_sync(
      self,
      sync_request: base_sampler_lib.WeightSyncRequest,
      **kwargs: Any,
  ) -> Any:
    """Safely rolls back to serving previous policy version without publishing staging."""
    del kwargs
    if not self.enable_raiden:
      return True
    async with self._sync_lock:
      self._check_serving_healthy(
          "abort weight sync after partial weight install failure"
      )
      if not self._tracker.admit(sync_request, "aborted"):
        return False
      if self._uncommitted_mutation:
        self._serving_corrupted = True
        raise RuntimeError(
            "Cannot roll back uncommitted weight update when aborting round;"
            " serving weights may be partially overwritten."
        )

      logger.warning(
          "Aborting weight sync round: rolling back to policy_version=%d",
          self._policy_version,
      )
      # VllmSampler has no dedicated abort path; finish_weight_update + resume
      # does the same recovery (reinitialize KV cache + resume).
      if self._kv_cache_freed:
        await self._call_worker_method("finish_weight_update")
        self._kv_cache_freed = False
      await self.resume()

      self._tracker.complete(sync_request, "aborted")
      return True

  async def get_weight_sync_status(self) -> Mapping[str, Any]:
    """Reports worker-side round status for coordinator recovery checks."""
    return self._tracker.report()

  async def get_transfer_status(self, req_id: Any, **kwargs: Any) -> str:
    """Queries status of an ongoing weight transfer or KV-cache migration."""
    del kwargs
    return self._transfer_statuses.get(str(req_id), "MISSING")

  def get_target_state(self) -> Any:
    """Returns target state shape/dtype pytree for weight conversion."""
    return None

  async def get_weight_mesh_shapes(self) -> dict[str, list[int]] | None:
    """Returns per-weight logical mesh shapes from TPU workers (read-only).

    Returns `None` when Raiden is disabled, workers return no shapes, or the
    TPU worker wheel does not implement `get_weight_mesh_shapes`.

    Raises:
      RuntimeError: If workers return non-mapping/malformed entries or disagree
        on the mesh shape for the same canonical weight key.
    """
    if not self.enable_raiden:
      return None
    await self._ensure_started()
    try:
      results = await self._call_worker_method("get_weight_mesh_shapes")
    except Exception as exc:  # pylint: disable=broad-exception-caught
      if _is_missing_worker_method_error(exc, "get_weight_mesh_shapes"):
        logger.warning(
            "VllmSampler [%s] TPU worker does not implement"
            " get_weight_mesh_shapes; skipping mesh-shape query: %s",
            self.server_id,
            exc,
        )
        return None
      raise
    return _merge_worker_mesh_shapes(self.server_id, results)

  async def get_target_metadata(self) -> datatypes.WeightSyncTargetMetadata:
    """Returns target metadata relayed to the trainer before weight sync."""
    if not self.config.weight_sync_use_hf_mapping:
      return datatypes.WeightSyncTargetMetadata(state=self.get_target_state())
    if not self.enable_raiden:
      raise NotImplementedError(
          f"VllmSampler [{self.server_id}] requires weight_sync_mode='raiden'"
          " for weight_sync_use_hf_mapping=True, got"
          f" weight_sync_mode={self.config.weight_sync_mode!r}."
      )
    if self.config.rollout_vllm_tpu_backend_type != "jax":
      raise NotImplementedError(
          f"VllmSampler [{self.server_id}] weight_sync_use_hf_mapping requires"
          " rollout_vllm_tpu_backend_type='jax', got"
          f" {self.config.rollout_vllm_tpu_backend_type!r}."
      )
    # Lazy imports keep `tunix.rl.rollout` free of eager JAX/Flax imports.
    from tunix.generate import vllm_hf_manifest  # pylint: disable=g-import-not-at-top
    from tunix.rl.rollout import raiden_weight_sync_mixin  # pylint: disable=g-import-not-at-top

    additional_config = self._engine_kwargs.get("additional_config")
    vllm_hf_manifest.validate_vllm_jax_manifest_preconditions(
        additional_config=additional_config
    )
    await self.bind_weight_sync()
    units = await self.get_weight_sync_metadata()
    if self._engine is None:
      raise RuntimeError(
          f"VllmSampler [{self.server_id}] engine is not running after"
          " bind_weight_sync."
      )
    vllm_config = self._engine.vllm_config
    model_config = vllm_config.model_config
    tp_size = int(vllm_config.parallel_config.tensor_parallel_size)
    head_sharding_size, param_dtypes = _merge_hf_unit_metadata(
        self.server_id,
        units,
        tp_size=tp_size,
        raw_model_dtype=model_config.dtype,
    )
    manifest = vllm_hf_manifest.build_from_hf_manifest(
        model_config.hf_config,
        tp_size=tp_size,
        head_sharding_size=head_sharding_size,
        vocab_size=int(model_config.get_vocab_size()),
    )
    validated = raiden_weight_sync_mixin.validate_manifest_coverage(
        manifest, [k for k, _ in param_dtypes]
    )
    return datatypes.WeightSyncTargetMetadata(
        state=None,
        hf_manifest=json.dumps(validated, sort_keys=True),
        param_dtypes=param_dtypes,
    )

  async def get_load_info(self, **kwargs: Any) -> base_sampler_lib.LoadInfo:
    """Returns current load info (num_requests_waiting, num_requests_running, kv_cache_usage_perc)."""
    del kwargs
    num_waiting = 0
    num_running = 0
    kv_cache_usage_perc = 0.0

    if self._engine:
      engine_obj = getattr(self._engine, "engine", self._engine)

      # If running under DPScheduler, get aggregated stats across DP ranks
      if hasattr(engine_obj, "make_stats"):
        stats = engine_obj.make_stats()
        if stats:
          num_waiting = getattr(stats, "num_waiting_reqs", 0)
          num_running = getattr(stats, "num_running_reqs", 0)
          kv_usage = getattr(stats, "kv_cache_usage", 0.0)
          kv_cache_usage_perc = (
              (kv_usage * 100.0) if kv_usage <= 1.0 else float(kv_usage)
          )
      # Otherwise, read directly from standard vLLM scheduler(s)
      elif getattr(engine_obj, "scheduler", None):
        schedulers = engine_obj.scheduler
        sched_list = (
            schedulers if isinstance(schedulers, list) else [schedulers]
        )
        for sched in sched_list:
          num_waiting += len(getattr(sched, "waiting", []))
          num_running += len(getattr(sched, "running", []))

          block_manager = getattr(sched, "block_manager", None)
          if block_manager:
            get_free = getattr(block_manager, "get_num_free_gpu_blocks", None)
            get_total = getattr(block_manager, "get_num_total_gpu_blocks", None)
            if get_free and get_total:
              total_blocks = get_total()
              free_blocks = get_free()
              if total_blocks > 0:
                used_ratio = 1.0 - (free_blocks / total_blocks)
                kv_cache_usage_perc = max(
                    kv_cache_usage_perc, used_ratio * 100.0
                )

    return base_sampler_lib.LoadInfo(
        num_requests_waiting=num_waiting,
        num_requests_running=num_running,
        kv_cache_usage_perc=kv_cache_usage_perc,
    )

  async def migrate_kv_cache(
      self,
      source_server_id: str,
      target_server_id: str,
      token_ids: list[int],
      **kwargs: Any,
  ) -> bool:
    """Triggers Raiden P2P KV-cache block transfer from source to target sampler slice."""
    del source_server_id, target_server_id, token_ids, kwargs
    raise NotImplementedError(
        "P2P KV-cache migration is pending live TPU Raiden controller"
        " integration."
    )
