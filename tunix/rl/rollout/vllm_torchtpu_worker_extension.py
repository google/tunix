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

"""Standalone worker extension for `vllm-torchtpu` TPUWorker processes."""

from __future__ import annotations

from collections.abc import Mapping
import ctypes
import dataclasses
import gc
import importlib
import logging
import os
import pathlib
import socket
import time
from typing import Any

from tunix.rl.weight_sync import weight_sync


_WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"
_SYNC_INTERVAL_TARGETS = 32


def _weight_flipped_attr() -> str:
  """Returns the weight-transposed attribute name from `vllm_torchtpu`."""
  try:
    mod = importlib.import_module("vllm_torchtpu.layers.adapter.linear_common")
  except ImportError:
    return _WEIGHT_FLIPPED_ATTR
  return str(mod.WEIGHT_FLIPPED_ATTR)


def _get_weight_synchronizer_cls() -> Any:
  """Lazily imports `WeightSynchronizer` without top-level `tpu_sync` deps."""
  mod = importlib.import_module(
      "tpu_sync.api.torch.weight_synchronizer"
  )
  return mod.WeightSynchronizer


def _release_free_host_heap() -> None:
  """Returns freed host allocator pages back to the OS after weight sync."""
  gc.collect()
  try:
    process = ctypes.CDLL(None)
    if hasattr(process, "MallocExtension_ReleaseFreeMemory"):
      process.MallocExtension_ReleaseFreeMemory()
    elif hasattr(process, "malloc_trim"):
      process.malloc_trim(0)
  except Exception:  # pylint: disable=broad-exception-caught
    pass


def _local_ip() -> str:
  """Returns a routable local IP string for this worker host."""
  for family, probe in (
      (socket.AF_INET, ("8.8.8.8", 80)),
      (socket.AF_INET6, ("2001:4860:4860::8888", 80)),
  ):
    try:
      sock = socket.socket(family, socket.SOCK_DGRAM)
      try:
        sock.connect(probe)
        ip = sock.getsockname()[0]
      finally:
        sock.close()
      return f"[{ip}]" if ":" in ip else ip
    except OSError:
      continue
  return "localhost"


def _routable_address(endpoint: str, ip: str) -> str:
  """Rewrites wildcard/loopback host parts in `endpoint` to `ip`."""
  host, sep, port = endpoint.partition(":")
  if sep and host in ("", "0.0.0.0", "127.0.0.1"):
    return f"{ip}:{port}"
  return endpoint


def _synchronize_accelerator(device: Any, torch_mod: Any) -> None:
  """Synchronizes non-CPU accelerator queues when available."""
  if (
      device.type != "cpu"
      and hasattr(torch_mod, "accelerator")
      and torch_mod.accelerator.is_available()
  ):
    torch_mod.accelerator.synchronize()


def _read_host_view(
    ws_dst: Any, spec: _RaidenLayerSpec, torch_mod: Any
) -> Any:
  """Returns a typed CPU tensor view over `ws_dst`'s staging buffer."""
  hb = ws_dst.get_host_buffer(spec.layer_idx, 0)
  return (
      hb.view(torch_mod.uint8)
      .reshape(-1)[: spec.local_nbytes]
      .view(spec.dtype)
      .reshape(spec.local_shape)
  )


@dataclasses.dataclass
class _RaidenLayerSpec:
  """Canonical HF logical layer descriptor for one `WeightSynchronizer` slot."""

  name: str
  global_shape: tuple[int, ...]
  local_shape: tuple[int, ...]
  mesh_shape: tuple[int, ...]
  layout: tuple[int, ...]
  sharding_spec: tuple[str, ...]
  global_shard_indices: tuple[int, ...]
  dtype: Any
  item_size: int
  local_nbytes: int
  layer_idx: int = -1


@dataclasses.dataclass(frozen=True)
class _RaidenTarget:
  """Maps one live model `Parameter` to its logical Raiden slot(s)."""

  kind: str
  param: Any
  specs: tuple[_RaidenLayerSpec, ...]


@dataclasses.dataclass
class _RaidenState:
  """Bound Raiden receiver state held on the `vllm-torchtpu` worker."""

  worker_index: int
  job_name: str
  ws: Any
  specs: tuple[_RaidenLayerSpec, ...]
  targets: tuple[_RaidenTarget, ...]
  cpu_staging: dict[tuple[tuple[int, ...], Any], Any]
  metadata_dict: dict[str, Any]
  tp_rank: int
  dp_rank: int
  device: Any
  last_metrics: dict[str, float] = dataclasses.field(default_factory=dict)
  update_active: bool = False


def _make_layer_spec(
    name: str,
    global_shape: tuple[int, ...],
    local_shape: tuple[int, ...],
    mesh_shape: tuple[int, ...],
    layout: tuple[int, ...],
    sharding_spec: tuple[str, ...],
    global_shard_indices: tuple[int, ...],
    param: Any,
) -> _RaidenLayerSpec:
  """Constructs a `_RaidenLayerSpec` from shapes, sharding, and `param`."""
  canon_name = weight_sync.param_key(name)
  if not canon_name:
    raise ValueError(
        f"vLLM variable name {name!r} canonicalized to an empty key."
    )
  item_size = int(param.element_size())
  numel = 1
  for dim in local_shape:
    numel *= int(dim)
  return _RaidenLayerSpec(
      name=canon_name,
      global_shape=global_shape,
      local_shape=local_shape,
      mesh_shape=mesh_shape,
      layout=layout,
      sharding_spec=sharding_spec,
      global_shard_indices=global_shard_indices,
      dtype=param.dtype,
      item_size=item_size,
      local_nbytes=numel * item_size,
  )


def _split_fused_output_sizes(
    mod: Any,
    mod_name: str,
    expected_count: int,
    tp_size: int,
) -> tuple[int, ...] | None:
  """Extracts per-shard split widths from `mod.output_sizes` when present."""
  output_sizes = getattr(mod, "output_sizes", None)
  if output_sizes is None or len(output_sizes) != expected_count:
    return None
  widths: list[int] = []
  for size in output_sizes:
    int_size = int(size)
    if int_size <= 0 or int_size % tp_size != 0:
      raise ValueError(
          f"{mod_name}: output_sizes={tuple(output_sizes)} not evenly"
          f" divisible by tp_size={tp_size}."
      )
    widths.append(int_size // tp_size)
  return tuple(widths)


class VllmTorchTpuWorkerExtension:
  """Worker extension for zero-HBM Raiden sync on `vllm-torchtpu` workers.

  Loaded on each `vllm-torchtpu` worker via `worker_extension_cls` without
  monkey-patching `vllm_torchtpu` internals.
  """

  def _resolve_parallelism(
      self, model: Any
  ) -> tuple[int, int, int]:
    """Resolves `(tp_size, tp_rank, dp_rank)` from worker & model config."""
    parallel_cfg = getattr(self, "parallel_config", None)
    tp_size: int | None = None
    if parallel_cfg is not None:
      raw_tp = getattr(parallel_cfg, "tensor_parallel_size", None)
      if raw_tp is not None:
        tp_size = max(1, int(raw_tp))

    tp_rank: int | None = None
    for _, mod in model.named_modules():
      if tp_size is None and getattr(mod, "tp_size", None) is not None:
        tp_size = max(1, int(mod.tp_size))
      if tp_rank is None and getattr(mod, "tp_rank", None) is not None:
        tp_rank = int(mod.tp_rank)
      if tp_size is not None and tp_rank is not None:
        break

    if tp_size is None:
      tp_size = 1
    if tp_rank is None:
      tp_rank = int(getattr(self, "rank", 0) or 0) % tp_size

    raw_dp_rank = (
        getattr(parallel_cfg, "data_parallel_rank", None)
        if parallel_cfg is not None
        else None
    )
    if raw_dp_rank is None:
      dp_rank = 0
    else:
      if isinstance(raw_dp_rank, bool):
        raise TypeError(
            f"data_parallel_rank must be an int or None, got {raw_dp_rank!r}"
        )
      dp_rank = int(raw_dp_rank)
      if dp_rank < 0:
        raise ValueError(
            f"data_parallel_rank must be non-negative, got {dp_rank}"
        )
    return tp_size, tp_rank, dp_rank

  def _build_manifest_and_targets(
      self, model: Any, tp_size: int, tp_rank: int
  ) -> tuple[list[_RaidenLayerSpec], list[_RaidenTarget], Any]:
    """Inspects `model` and builds sorted `_RaidenLayerSpec`s and targets."""
    flipped_attr = _weight_flipped_attr()
    inner_model = getattr(model, "model", None)
    embed_mod = (
        getattr(inner_model, "embed_tokens", None)
        if inner_model is not None
        else None
    )
    embed_weight = (
        dict(embed_mod.named_parameters(recurse=False)).get("weight")
        if embed_mod is not None
        else None
    )

    specs: list[_RaidenLayerSpec] = []
    targets: list[_RaidenTarget] = []
    covered_param_ids: set[int] = set()
    device: Any = None

    for mod_name, mod in model.named_modules():
      param = dict(mod.named_parameters(recurse=False)).get("weight")
      if param is None:
        continue
      if device is None:
        device = param.device

      if mod_name.endswith(".qkv_proj"):
        if not getattr(mod, flipped_attr, False):
          raise RuntimeError(
              f"{mod_name}: expected {flipped_attr}=True on"
              " vllm-torchtpu QKVParallelLinear."
          )
        kv_replicas = getattr(mod, "num_kv_head_replicas", 1)
        if kv_replicas != 1:
          raise ValueError(
              f"{mod_name}: num_kv_head_replicas={kv_replicas} > 1 is not"
              " supported."
          )
        if param.ndim != 2:
          raise ValueError(
              f"{mod_name}: expected 2D weight, got ndim={param.ndim}"
          )
        widths = _split_fused_output_sizes(mod, mod_name, 3, tp_size)
        if widths is not None:
          q_out, k_out, v_out = widths[0], widths[1], widths[2]
        else:
          q_out = int(mod.q_size)
          k_out = int(mod.kv_size)
          v_out = int(mod.kv_size)
        hidden = int(param.shape[0])
        if q_out + k_out + v_out != int(param.shape[1]):
          raise ValueError(
              f"{mod_name}: split sizes {(q_out, k_out, v_out)} do not sum to"
              f" param.shape[1]={param.shape[1]}."
          )
        prefix = mod_name[: -len("qkv_proj")]
        child_specs = tuple(
            _make_layer_spec(
                f"{prefix}{proj_name}.weight",
                (hidden, out_dim * tp_size),
                (hidden, out_dim),
                (1, tp_size),
                (1, 0),
                ("", "tp"),
                (tp_rank,),
                param,
            )
            for proj_name, out_dim in (
                ("q_proj", q_out),
                ("k_proj", k_out),
                ("v_proj", v_out),
            )
        )
        specs.extend(child_specs)
        targets.append(
            _RaidenTarget(kind="fused", param=param, specs=child_specs)
        )
        covered_param_ids.add(id(param))
      elif mod_name.endswith(".gate_up_proj"):
        if not getattr(mod, flipped_attr, False):
          raise RuntimeError(
              f"{mod_name}: expected {flipped_attr}=True on"
              " vllm-torchtpu MergedColumnParallelLinear."
          )
        if param.ndim != 2:
          raise ValueError(
              f"{mod_name}: expected 2D weight, got ndim={param.ndim}"
          )
        widths = _split_fused_output_sizes(mod, mod_name, 2, tp_size)
        if widths is not None:
          gate_out, up_out = widths[0], widths[1]
        else:
          gate_out = int(param.shape[1]) // 2
          up_out = int(param.shape[1]) - gate_out
        hidden = int(param.shape[0])
        if gate_out + up_out != int(param.shape[1]):
          raise ValueError(
              f"{mod_name}: split sizes {(gate_out, up_out)} do not sum to"
              f" param.shape[1]={param.shape[1]}."
          )
        prefix = mod_name[: -len("gate_up_proj")]
        child_specs = tuple(
            _make_layer_spec(
                f"{prefix}{proj_name}.weight",
                (hidden, out_dim * tp_size),
                (hidden, out_dim),
                (1, tp_size),
                (1, 0),
                ("", "tp"),
                (tp_rank,),
                param,
            )
            for proj_name, out_dim in (
                ("gate_proj", gate_out),
                ("up_proj", up_out),
            )
        )
        specs.extend(child_specs)
        targets.append(
            _RaidenTarget(kind="fused", param=param, specs=child_specs)
        )
        covered_param_ids.add(id(param))
      elif mod_name.endswith((".o_proj", ".down_proj")):
        if not getattr(mod, flipped_attr, False):
          raise RuntimeError(
              f"{mod_name}: expected {flipped_attr}=True on"
              " vllm-torchtpu RowParallelLinear."
          )
        if param.ndim != 2:
          raise ValueError(
              f"{mod_name}: expected 2D weight, got ndim={param.ndim}"
          )
        local_shape = (int(param.shape[0]), int(param.shape[1]))
        spec = _make_layer_spec(
            f"{mod_name}.weight",
            (local_shape[0] * tp_size, local_shape[1]),
            local_shape,
            (tp_size, 1),
            (1, 0),
            ("tp", ""),
            (tp_rank,),
            param,
        )
        specs.append(spec)
        targets.append(
            _RaidenTarget(kind="standalone", param=param, specs=(spec,))
        )
        covered_param_ids.add(id(param))
      elif mod_name in ("model.embed_tokens", "lm_head"):
        if mod_name == "lm_head" and param is embed_weight:
          continue
        num_emb = getattr(mod, "num_embeddings", None)
        num_emb_pad = getattr(mod, "num_embeddings_padded", None)
        if (
            num_emb is not None
            and num_emb_pad is not None
            and int(num_emb) != int(num_emb_pad)
        ):
          raise ValueError(
              f"{mod_name}: vocab padding {num_emb} -> {num_emb_pad} is not"
              " supported by direct Raiden sharding."
          )
        if param.ndim != 2:
          raise ValueError(
              f"{mod_name}: expected 2D weight, got ndim={param.ndim}"
          )
        local_shape = (int(param.shape[0]), int(param.shape[1]))
        spec = _make_layer_spec(
            f"{mod_name}.weight",
            (local_shape[0] * tp_size, local_shape[1]),
            local_shape,
            (tp_size, 1),
            (1, 0),
            ("tp", ""),
            (tp_rank,),
            param,
        )
        specs.append(spec)
        targets.append(
            _RaidenTarget(kind="standalone", param=param, specs=(spec,))
        )
        covered_param_ids.add(id(param))
      elif param.ndim == 1 and id(param) not in covered_param_ids:
        local_shape = (int(param.shape[0]),)
        name = f"{mod_name}.weight" if mod_name else "weight"
        spec = _make_layer_spec(
            name,
            local_shape,
            local_shape,
            (1,),
            (0,),
            ("",),
            (0,),
            param,
        )
        specs.append(spec)
        targets.append(
            _RaidenTarget(kind="standalone", param=param, specs=(spec,))
        )
        covered_param_ids.add(id(param))

    uncovered = [
        pname
        for pname, p in model.named_parameters()
        if id(p) not in covered_param_ids
    ]
    if uncovered:
      raise RuntimeError(
          f"Uncovered vLLM model parameter(s) in Raiden manifest: {uncovered}"
      )
    if not specs or device is None:
      raise RuntimeError("No parameters found in vLLM model for Raiden sync.")

    seen_names: set[str] = set()
    for spec in specs:
      if spec.name in seen_names:
        raise ValueError(
            f"Duplicate canonical Raiden variable name {spec.name!r} in vLLM"
            " model manifest."
        )
      seen_names.add(spec.name)

    specs.sort(key=lambda s: s.name)
    for idx, spec in enumerate(specs):
      spec.layer_idx = idx
    return specs, targets, device

  def bind_raiden_sync(
      self,
      worker_index: int = 0,
      parallelism: int = 4,
      job_name: str = "rollout",
      auto_h2d: bool | None = None,
      delta_layers: Mapping[str, Mapping[str, object]] | None = None,
      bind_ip: str = "",
  ) -> dict[str, Any]:
    """Binds a zero-HBM host-staged `WeightSynchronizer` receiver.

    Args:
      worker_index: Replicated rollout worker index.
      parallelism: Raiden TCP transfer parallelism (positive int).
      job_name: Raiden job name for this rollout work unit.
      auto_h2d: Must be `False` or `None`; `True` is rejected because this
        extension requires host-staged zero-HBM sync.
      delta_layers: Must be `None` or empty; non-empty raises
        `NotImplementedError`.
      bind_ip: Optional explicit bind IP address.

    Returns:
      Wire-safe `WorkUnitMetadata` dictionary compatible with
      `WorkUnitMetadata.from_dict`.

    Raises:
      ValueError: On invalid arguments or conflicting rebind parameters.
      TypeError: On malformed argument types.
      NotImplementedError: When `delta_layers` is non-empty.
      RuntimeError: On unflipped weights, uncovered parameters, or missing
        endpoints.
    """
    if auto_h2d is not None and not isinstance(auto_h2d, bool):
      raise TypeError(
          f"auto_h2d must be a bool or None, got {auto_h2d!r}"
      )
    if auto_h2d:
      raise ValueError(
          "VllmTorchTpuWorkerExtension requires auto_h2d=False"
          " (host-staged zero-HBM sync)."
      )
    if delta_layers is not None and not isinstance(delta_layers, Mapping):
      raise TypeError(
          "delta_layers must be a Mapping or None, got"
          f" {type(delta_layers).__name__}"
      )
    if delta_layers:
      raise NotImplementedError(
          "Delta weight sync is not supported by VllmTorchTpuWorkerExtension."
      )
    if (
        isinstance(parallelism, bool)
        or not isinstance(parallelism, int)
        or parallelism <= 0
    ):
      raise ValueError(
          f"parallelism must be a positive int (not bool), got {parallelism!r}"
      )
    if isinstance(worker_index, bool) or not isinstance(worker_index, int):
      raise TypeError(
          f"worker_index must be an int (not bool), got {worker_index!r}"
      )
    if not isinstance(job_name, str) or not job_name:
      raise ValueError(f"job_name must be a non-empty str, got {job_name!r}")

    existing = getattr(self, "_raiden_state", None)
    if existing is not None:
      if (
          existing.job_name != job_name
          or existing.worker_index != worker_index
      ):
        raise ValueError(
            "bind_raiden_sync already bound with"
            f" (job_name={existing.job_name!r},"
            f" worker_index={existing.worker_index}); cannot rebind with"
            f" (job_name={job_name!r}, worker_index={worker_index})."
        )
      return existing.metadata_dict

    import torch  # pylint: disable=g-import-not-at-top

    runner = getattr(self, "model_runner", None)
    if runner is None:
      raise RuntimeError("model_runner is not initialized on worker.")
    model = runner.get_model()
    if model is None:
      raise RuntimeError("model_runner.get_model() returned None.")

    tp_size, tp_rank, dp_rank = self._resolve_parallelism(model)
    specs, targets, device = self._build_manifest_and_targets(
        model, tp_size, tp_rank
    )

    # Allocate 1 deduplicated dummy device tensor per unique
    # (local_shape, dtype) — never slice a flat buffer (slicing fails
    # WeightSynchronizer::Create).
    dummy_cache: dict[tuple[tuple[int, ...], Any], Any] = {}
    device_tensors: list[list[Any]] = []
    for spec in specs:
      key = (spec.local_shape, spec.dtype)
      dummy = dummy_cache.get(key)
      if dummy is None:
        dummy = torch.empty(spec.local_shape, dtype=spec.dtype, device=device)
        dummy_cache[key] = dummy
      device_tensors.append([dummy])

    ws_cls = _get_weight_synchronizer_cls()
    ws_dst = ws_cls(
        device_tensors,
        local_port=0,
        parallelism=parallelism,
        listener_port=0,
        bind_ip=bind_ip or None,
        auto_h2d=False,
        global_shard_indices=[tp_rank],
    )
    # Immediately unbind and drop dummy device buffers -> 0 permanent extra HBM.
    ws_dst.unbind_weights()
    del dummy_cache, device_tensors
    _synchronize_accelerator(device, torch)

    ip = bind_ip or _local_ip()
    eps = ws_dst.get_local_endpoints()
    if not eps:
      raise RuntimeError(
          f"WeightSynchronizer returned no endpoints on TP rank {tp_rank}"
      )
    shards = [_routable_address(ep["endpoint"], ip) for ep in eps]
    listener_port = getattr(ws_dst, "listener_port", None)
    control_addr = f"{ip}:{listener_port}" if listener_port else ""

    variables = [
        {
            "name": spec.name,
            "shape": list(spec.global_shape),
            "mesh_shape": list(spec.mesh_shape),
            "layout": list(spec.layout),
            "item_size": int(spec.item_size),
            "layer_idx": int(spec.layer_idx),
            "sharding_spec": list(spec.sharding_spec),
            "global_shard_indices": list(spec.global_shard_indices),
        }
        for spec in specs
    ]
    metadata_dict: dict[str, Any] = {
        "unit": {
            "job_name": str(job_name),
            "job_replica_id": str(tp_rank),
            "data_name": "",
            "data_replica_idx": int(dp_rank),
        },
        "shards": shards,
        "control_plane_rpc_address": control_addr,
        "mesh_shape": [tp_size],
        "mesh_axes": ["tp"],
        "variables": variables,
        "transport_mode": "tcp",
        "use_ffi": False,
        "auto_h2d": False,
    }
    self._raiden_state = _RaidenState(
        worker_index=worker_index,
        job_name=job_name,
        ws=ws_dst,
        specs=tuple(specs),
        targets=tuple(targets),
        cpu_staging={},
        metadata_dict=metadata_dict,
        tp_rank=tp_rank,
        dp_rank=dp_rank,
        device=device,
        last_metrics={},
        update_active=bool(getattr(self, "_weight_update_active", False)),
    )
    logging.info(
        "[RAIDEN_DST] dp=%d tp=%d/%d bound zero-HBM WeightSynchronizer"
        " (%d logical layers / %d params, shards=%s control=%s)",
        dp_rank,
        tp_rank,
        tp_size,
        len(specs),
        len(targets),
        shards,
        control_addr,
    )
    return metadata_dict

  def get_raiden_metadata(self) -> dict[str, Any]:
    """Returns the cached wire-safe `WorkUnitMetadata` dict."""
    state = getattr(self, "_raiden_state", None)
    if state is None:
      raise RuntimeError(
          "bind_raiden_sync must run before get_raiden_metadata."
      )
    return state.metadata_dict

  def raiden_h2d(self, uuid: int | None = None) -> dict[str, Any]:
    """Waits for transfer `uuid` and installs host-staged weights in-place.

    Args:
      uuid: Positive integer transfer generation stamped by the coordinator.

    Returns:
      Dictionary matching `VllmSampler._extract_raiden_h2d_payload`, always
      carrying `"__raiden_metrics__"` in milliseconds and optionally carrying
      per-layer + `"__grand_total__"` L1 checksums when `VERIFY_WEIGHTS=true`.

    Raises:
      ValueError: If `uuid` is missing, a bool, non-int, or non-positive.
      RuntimeError: If `bind_raiden_sync` has not been called.
    """
    if (
        uuid is None
        or isinstance(uuid, bool)
        or not isinstance(uuid, int)
        or uuid <= 0
    ):
      raise ValueError(
          f"raiden_h2d requires a positive int uuid (not bool), got {uuid!r}."
      )

    state = getattr(self, "_raiden_state", None)
    if state is None:
      raise RuntimeError("bind_raiden_sync must run before raiden_h2d.")

    import torch  # pylint: disable=g-import-not-at-top

    ws_dst = state.ws
    specs = state.specs
    targets = state.targets
    cpu_staging = state.cpu_staging
    device = state.device

    t_total0 = time.perf_counter()
    ws_dst.wait_for_transfer_completion(int(uuid))
    wait_ms = max(0.0, (time.perf_counter() - t_total0) * 1000.0)

    t_copy0 = time.perf_counter()
    with torch.no_grad():
      for idx, target in enumerate(targets):
        if target.kind == "standalone":
          target.param.data.copy_(
              _read_host_view(ws_dst, target.specs[0], torch)
          )
        else:
          fused_key = (
              tuple(int(d) for d in target.param.shape),
              target.param.dtype,
          )
          cpu_buf = cpu_staging.get(fused_key)
          if cpu_buf is None:
            cpu_buf = torch.empty(
                fused_key[0], dtype=fused_key[1], device="cpu"
            )
            cpu_staging[fused_key] = cpu_buf
          col_offset = 0
          for child in target.specs:
            width = child.local_shape[1]
            cpu_buf[:, col_offset : col_offset + width].copy_(
                _read_host_view(ws_dst, child, torch)
            )
            col_offset += width
          target.param.data.copy_(cpu_buf)

        if (idx + 1) % _SYNC_INTERVAL_TARGETS == 0 and idx + 1 < len(targets):
          _synchronize_accelerator(device, torch)

      _synchronize_accelerator(device, torch)

    t_done = time.perf_counter()
    copy_ms = max(0.0, (t_done - t_copy0) * 1000.0)
    total_ms = max(0.0, (t_done - t_total0) * 1000.0)
    metrics = {
        "wait_ms": round(wait_ms, 4),
        "copy_ms": round(copy_ms, 4),
        "total_ms": round(total_ms, 4),
    }
    state.last_metrics = metrics

    payload: dict[str, Any] = {"__raiden_metrics__": dict(metrics)}
    if os.environ.get("VERIFY_WEIGHTS", "").lower() == "true":
      grand_total = 0.0
      for spec in specs:
        layer_sum = float(
            _read_host_view(ws_dst, spec, torch).float().abs().sum().item()
        )
        payload[spec.name] = layer_sum
        grand_total += layer_sum
      payload["__grand_total__"] = grand_total
    return payload

  def refresh_model_state_leaves(self) -> None:
    """No-op because live `torch.nn.Parameter` buffers are updated in-place."""
    return None

  def start_weight_update(self, free_kv_cache: bool = False) -> None:
    """Marks the start of an in-place weight-update window."""
    if free_kv_cache:
      raise NotImplementedError(
          "VllmTorchTpuWorkerExtension does not support free_kv_cache=True;"
          " in-place host-staged Raiden sync preserves the KV pool."
      )
    self._weight_update_active = True
    state = getattr(self, "_raiden_state", None)
    if state is not None:
      state.update_active = True

  def finish_weight_update(self) -> None:
    """Closes the weight-update window and trims freed host heap pages."""
    self._weight_update_active = False
    state = getattr(self, "_raiden_state", None)
    if state is not None:
      state.update_active = False
    _release_free_host_heap()

  def raiden_metrics(self) -> dict[str, Any]:
    """Returns a copy of the most recent `raiden_h2d` timing metrics."""
    state = getattr(self, "_raiden_state", None)
    if state is None:
      return {}
    return dict(state.last_metrics)

  def supports_processed_logprobs(self) -> bool:
    """Returns whether the active model runner computes processed logprobs."""
    runner = getattr(self, "model_runner", None)
    return bool(getattr(runner, "supports_processed_logprobs", False))

  def get_compile_stats(self) -> dict[str, Any]:
    """Returns torch.compile, XLA cache, HBM, KV cache, and host RSS stats."""
    stats: dict[str, Any] = {
        "rank": int(getattr(self, "rank", 0) or 0),
    }
    try:
      import torch._dynamo.utils as dynamo_utils  # pylint: disable=g-import-not-at-top

      frames = dict(dynamo_utils.counters.get("frames", {}))
      stats["frames_compiled"] = int(frames.get("ok", 0))
      stats["frames_total"] = int(frames.get("total", 0))
    except Exception:  # pylint: disable=broad-exception-caught
      stats["frames_compiled"] = -1

    runner = getattr(self, "model_runner", None)
    for attr in ("xla_compile_count", "compile_count"):
      if runner is not None and hasattr(runner, attr):
        val = getattr(runner, attr)
        if isinstance(val, (int, float)):
          stats["xla_compile_count"] = int(val)
          break
    else:
      stats["xla_compile_count"] = None

    try:
      import torch  # pylint: disable=g-import-not-at-top

      cache_fn = getattr(getattr(torch, "tpu", None), "_get_cache_stats", None)
      if callable(cache_fn):
        cache_stats = cache_fn()
        stats["xla_num_compilations"] = int(
            getattr(cache_stats, "num_compilations", -1)
        )
        stats["xla_num_cache_hits"] = int(
            getattr(cache_stats, "num_cache_hits", -1)
        )
        stats["xla_num_cache_reqs"] = int(
            getattr(cache_stats, "num_cache_reqs", -1)
        )
        per_entry = getattr(cache_stats, "per_entry_stats", None)
        if per_entry is not None:
          stats["xla_cache_entries"] = len(per_entry)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

    try:
      import torch  # pylint: disable=g-import-not-at-top

      if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        devices = getattr(self, "devices", None)
        dev = devices[0] if devices else torch.device("tpu")
        free_bytes, limit_bytes = torch.accelerator.get_memory_info(dev)
        gib = float(1024**3)
        stats["hbm_free_gib"] = round(float(free_bytes) / gib, 3)
        stats["hbm_limit_gib"] = round(float(limit_bytes) / gib, 3)
        stats["hbm_used_gib"] = round(float(limit_bytes - free_bytes) / gib, 3)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

    try:
      cache_cfg = getattr(self, "cache_config", None)
      if cache_cfg is not None:
        num_blocks = getattr(cache_cfg, "num_gpu_blocks", None)
        block_size = getattr(cache_cfg, "block_size", None)
        if num_blocks is not None:
          stats["num_gpu_blocks"] = int(num_blocks)
        if block_size is not None:
          stats["block_size"] = int(block_size)
        if num_blocks is not None and block_size is not None:
          stats["kv_cache_capacity_tokens"] = int(num_blocks) * int(block_size)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

    try:
      for line in (
          pathlib.Path("/proc/self/status")
          .read_text(encoding="utf-8")
          .splitlines()
      ):
        if line.startswith("VmRSS:"):
          stats["vm_rss_mb"] = round(float(line.split()[1]) / 1024.0, 2)
        elif line.startswith("VmHWM:"):
          stats["vm_hwm_mb"] = round(float(line.split()[1]) / 1024.0, 2)
    except Exception:  # pylint: disable=broad-exception-caught
      pass

    return stats

  def close_raiden_weight_sync(self) -> None:
    """Releases `WeightSynchronizer` host staging resources on shutdown."""
    state = getattr(self, "_raiden_state", None)
    if state is None:
      return
    self._raiden_state = None
    self._weight_update_active = False
    state.cpu_staging.clear()
    ws_dst = state.ws
    if ws_dst is not None:
      try:
        ws_dst.shutdown()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
