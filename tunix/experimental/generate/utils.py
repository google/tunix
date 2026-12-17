# Copyright 2026 The Tunix Authors.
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

"""Utilities for the v2 sampler."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import math
import numbers
from typing import Any

from absl import logging
import jax
import jax.numpy as jnp
import numpy as np
from tunix.common import configs as common_configs
from tunix.common import datatypes
from tunix.experimental.generate import configs
from tunix.experimental.generate import request as request_lib

_GIB = 1 << 30


def _device_hbm_limit_bytes(device: Any) -> int:
  """Returns the total HBM bytes per JAX device from its `device_kind`."""
  kind = device.device_kind
  if "TPU" not in kind:
    raise ValueError(
        f"Device {device} does not report HBM memory_stats() and has "
        f"unsupported device_kind={kind!r}."
    )
  if kind.endswith(" lite"):
    kind = kind[: -len(" lite")] + "e"
  if kind in ("TPU v5p", "TPU v5"):
    return 95 * _GIB
  if kind == "TPU v5e":
    return 16 * _GIB
  if kind in ("TPU v6e", "TPU v4"):
    return 32 * _GIB
  if kind.startswith("TPU7") or kind == "TPU v7":
    return 96 * _GIB
  if kind.startswith("TPU8") or kind == "TPU v8i":
    return 144 * _GIB
  raise ValueError(f"Unknown TPU device_kind={kind!r} on {device}.")


def _live_arrays_hbm_usage_bytes(devices: list[Any]) -> dict[Any, int]:
  """Computes per-device HBM bytes in use from `jax.live_arrays()` (Pathways)."""
  used: dict[Any, int] = defaultdict(int)
  seen_buffers: set[int] = set()
  for array in jax.live_arrays():
    if array.is_deleted():
      continue
    for shard in array.addressable_shards:
      buf_id = id(shard.data)
      if buf_id not in seen_buffers:
        seen_buffers.add(buf_id)
        used[shard.data.device] += shard.data.nbytes
  return {d: used[d] for d in devices}


def resolve_max_device_size_gib(
    hbm_utilization: float,
    mesh: jax.sharding.Mesh,
    fixed_size_gib: float = 0.0,
) -> float:
  """Computes available per-device KV cache GiB from an HBM utilization cap.

  Matches vLLM's `determine_available_memory`: budgets `int(bytes_limit *
  hbm_utilization)` total HBM per device and subtracts `bytes_in_use` (e.g.
  already-allocated model weights), returning the minimum across local devices
  in GiB. Falls back to `jax.live_arrays()` + `device_kind` HBM limits when
  running under Pathways (where IFRT proxy devices do not implement
  `memory_stats()`).

  If `fixed_size_gib` is positive it is returned as is, so the KV page count
  does not depend on the HBM in use at startup. It must still fit in the same
  headroom as the utilization budget, `int(bytes_limit * hbm_utilization) -
  bytes_in_use`, on every local device. Only this host's devices are checked;
  in a multi-host run each host validates its own devices.

  Args:
    hbm_utilization: Fraction of total device HBM (`bytes_limit`) to budget, in
      `(0, 1]`. Also caps `fixed_size_gib`.
    mesh: The JAX mesh whose local devices are queried.
    fixed_size_gib: If positive, the KV cache GiB per device to use instead of
      the utilization budget. Must be a finite real number >= 0, not a bool.

  Returns:
    `fixed_size_gib` if positive, else the minimum available GiB per device
    across queried devices.

  Raises:
    ValueError: If `hbm_utilization` is out of `(0, 1]`, `fixed_size_gib` is
      a bool, not a real number, negative or not finite, no local devices
      are available, `memory_stats()` does not report `bytes_limit` /
      `bytes_in_use`, `bytes_in_use` already exceeds the utilization cap, or
      `fixed_size_gib` exceeds
      `int(bytes_limit * hbm_utilization) - bytes_in_use` on some device.
  """
  if not 0.0 < hbm_utilization <= 1.0:
    raise ValueError(
        "rollout_vanilla_v2_hbm_utilization must be in (0, 1], got"
        f" {hbm_utilization}."
    )
  # Same check as `RolloutConfig`: bool is an int subclass, so reject it
  # before the numeric checks; non-real values (np.bool_, str) fail too.
  if (
      isinstance(fixed_size_gib, bool)
      or not isinstance(fixed_size_gib, numbers.Real)
      or not math.isfinite(fixed_size_gib)
      or fixed_size_gib < 0
  ):
    raise ValueError(
        "rollout_vanilla_v2_device_size_gib must be a finite number >= 0, got"
        f" {fixed_size_gib!r}."
    )
  devices = list(mesh.local_devices)
  if not devices:
    raise ValueError("No addressable JAX devices found to query HBM stats.")

  available_per_device: list[int] = []
  live_used_by_device: dict[Any, int] | None = None
  for device in devices:
    try:
      stats = device.memory_stats()
    except jax.errors.JaxRuntimeError:
      stats = None
    if not stats or "bytes_limit" not in stats or "bytes_in_use" not in stats:
      if live_used_by_device is None:
        live_used_by_device = _live_arrays_hbm_usage_bytes(devices)
      stats = {
          "bytes_limit": _device_hbm_limit_bytes(device),
          "bytes_in_use": live_used_by_device[device],
      }
    limit = int(stats["bytes_limit"])
    used = int(stats["bytes_in_use"])
    limit_cap = int(limit * hbm_utilization)
    avail = limit_cap - used
    if fixed_size_gib > 0:
      fixed_bytes = int(fixed_size_gib * _GIB)
      if fixed_bytes > avail:
        raise ValueError(
            f"Insufficient HBM on device {device} for"
            f" rollout_vanilla_v2_device_size_gib={fixed_size_gib}"
            f" ({fixed_bytes} bytes) within"
            f" rollout_vanilla_v2_hbm_utilization={hbm_utilization}: headroom"
            f" is int(bytes_limit ({limit}) * {hbm_utilization}) -"
            f" bytes_in_use ({used}) = {avail} bytes. Lower"
            " rollout_vanilla_v2_device_size_gib or raise"
            " rollout_vanilla_v2_hbm_utilization."
        )
      continue
    if avail <= 0:
      raise ValueError(
          f"Insufficient HBM on device {device} for"
          f" rollout_vanilla_v2_hbm_utilization={hbm_utilization}:"
          f" bytes_in_use ({used}) >="
          f" int(bytes_limit ({limit}) * {hbm_utilization}) ({limit_cap})."
      )
    available_per_device.append(avail)

  if fixed_size_gib > 0:
    logging.info(
        "vanilla_v2 KV cache: %.3f GiB per device from"
        " rollout_vanilla_v2_device_size_gib.",
        fixed_size_gib,
    )
    return fixed_size_gib
  size_gib = min(available_per_device) / _GIB
  logging.info(
      "vanilla_v2 KV cache: %.3f GiB per device from"
      " rollout_vanilla_v2_hbm_utilization=%s less HBM in use.",
      size_gib,
      hbm_utilization,
  )
  return size_gib


def to_cache_config(
    rollout_config: common_configs.RolloutConfig,
    scheduler_config: configs.SchedulerConfig,
    dtype: jax.typing.DTypeLike,
    mesh: jax.sharding.Mesh,
    cache_geometries: Mapping[str, datatypes.CacheGeometry],
) -> configs.CacheConfig:
  """Returns the cache config of each DP rank of `mesh`.

  The device budget is per device, so every rank gets all of it. It is
  `rollout_vanilla_v2_device_size_gib` when positive (checked against the
  utilization headroom of each device), else the `rollout_vanilla_v2_hbm_utilization` budget less
  the HBM in use. The host budget is for the whole host, so the ranks split it.

  Args:
    rollout_config: The rollout configuration.
    scheduler_config: The scheduler configuration, which bounds the pages a
      sliding-window cache needs.
    dtype: The data type of KV cache entries.
    mesh: The mesh the KV caches are sharded over.
    cache_geometries: The geometry of each named cache.
  """
  page_size = rollout_config.rollout_vanilla_v2_kv_cache_page_size
  use_full_sliding_kvcache = (
      rollout_config.rollout_vanilla_v2_use_full_kv_cache_for_sliding_window
  )

  max_window_pages = None
  if not use_full_sliding_kvcache:
    # Limit the number of pages allocated to sliding-window layers to the worst
    # case for active sequences. This decreases the prefix hit rate but frees up
    # device pages for global-attention layers.
    max_window_pages = {}
    for g in cache_geometries.values():
      if g.window_size is None:
        continue

      max_pages = max_window_pages_per_seq(
          scheduler_config, g.window_size, page_size
      )
      max_window_pages[g.window_size] = (
          scheduler_config.max_num_seqs * max_pages
      )

  return configs.CacheConfig(
      max_device_size_gib=resolve_max_device_size_gib(
          rollout_config.rollout_vanilla_v2_hbm_utilization,
          mesh,
          fixed_size_gib=rollout_config.rollout_vanilla_v2_device_size_gib,
      ),
      max_host_size_gib=(
          rollout_config.rollout_vanilla_v2_host_size_gib / len(dp_ranks(mesh))
      ),
      page_size=page_size,
      enable_prefix_caching=rollout_config.rollout_vanilla_v2_enable_prefix_caching,
      dtype=dtype,
      max_window_pages=max_window_pages,
  )


def to_scheduler_config(
    rollout_config: common_configs.RolloutConfig,
    cache_geometries: Mapping[str, datatypes.CacheGeometry],
) -> configs.SchedulerConfig:
  """Returns the scheduler config for the given rollout config and geometries."""
  # A sliding window layer must hold the KV of every token in its window while
  # it processes a prefill chunk, so a longer chunk size is truncated to the
  # largest power of 2 within the smallest window.
  window_sizes = [
      g.window_size
      for g in cache_geometries.values()
      if g.window_size is not None
  ]
  max_chunked_prefill_length = (
      rollout_config.rollout_vanilla_v2_chunked_prefill_length
  )
  if window_sizes:
    min_window_size = min(window_sizes)
    max_chunked_prefill_length = min(
        max_chunked_prefill_length,
        1 << (min_window_size.bit_length() - 1),
    )
  return configs.SchedulerConfig(
      max_num_batched_tokens=rollout_config.rollout_vanilla_v2_max_num_batched_tokens,
      max_num_seqs=rollout_config.rollout_vanilla_v2_max_num_seqs,
      max_chunked_prefill_length=max_chunked_prefill_length,
      num_scheduler_steps=rollout_config.rollout_vanilla_v2_num_scheduler_steps,
  )


def to_model_runner_config(
    rollout_config: common_configs.RolloutConfig,
    mesh: jax.sharding.Mesh,
    vocab_size: int,
) -> configs.ModelRunnerConfig:
  """Returns the model runner config for the given rollout config and mesh.

  Args:
    rollout_config: The engine's rollout configuration.
    mesh: The device mesh the model runs on.
    vocab_size: The model's vocabulary size.

  Raises:
    ValueError: If `rollout_vanilla_v2_num_top_logprobs` is set without
      `return_logprobs`, or exceeds `vocab_size`.
  """
  num_top_logprobs = rollout_config.rollout_vanilla_v2_num_top_logprobs
  if num_top_logprobs and not rollout_config.return_logprobs:
    raise ValueError(
        "rollout_vanilla_v2_num_top_logprobs != 0 "
        f" requires return_logprobs=True got {num_top_logprobs}."
    )
  if num_top_logprobs == -1:
    num_top_logprobs = vocab_size
  elif num_top_logprobs > vocab_size:
    raise ValueError(
        f"rollout_vanilla_v2_num_top_logprobs={num_top_logprobs} exceeds the"
        f" vocabulary size {vocab_size}."
    )

  return configs.ModelRunnerConfig(
      max_top_k=rollout_config.top_k or -1,
      mesh=mesh,
      num_top_logprobs=num_top_logprobs,
      return_logprobs=rollout_config.return_logprobs,
      return_logits=rollout_config.return_logits,
      num_scheduler_steps=rollout_config.rollout_vanilla_v2_num_scheduler_steps,
      seed=0 if rollout_config.seed is None else int(rollout_config.seed),
  )


def verify_sampling_params(
    request_id: str,
    params: request_lib.SamplingParams,
    rollout_config: common_configs.RolloutConfig,
) -> None:
  """Raises a ValueError if the engine cannot sample with `params`."""
  if params.max_tokens < 1:
    raise ValueError(
        f"Request {request_id} has max_tokens={params.max_tokens}; it must"
        " be positive."
    )
  if params.temperature < 0.0:
    raise ValueError(
        f"Request {request_id} has temperature={params.temperature}; it"
        " must be non-negative."
    )
  if params.top_p is not None and not 0.0 < params.top_p <= 1.0:
    raise ValueError(
        f"Request {request_id} has top_p={params.top_p}; it must be in"
        " (0, 1]."
    )
  if params.top_k is not None:
    max_top_k = rollout_config.top_k or -1
    if max_top_k > 0 and params.top_k > max_top_k:
      raise ValueError(
          f"Request {request_id} has top_k={params.top_k}, over"
          f" max_top_k={max_top_k}."
      )

  unsupported = {
      "cache_salt": params.cache_salt is not None,
      "beam_size": params.beam_size is not None,
      "return_routed_experts": params.return_routed_experts,
      "routed_experts_prompt_start": params.routed_experts_prompt_start != 0,
  }
  for name, is_set in unsupported.items():
    if is_set:
      raise ValueError(
          f"Request {request_id} sets {name}, which the engine does not"
          " support."
      )
  # The model runner config fixes the outputs of every step, so a request
  # must ask for exactly those.
  if params.return_logprobs != rollout_config.return_logprobs:
    raise ValueError(
        f"Request {request_id} has return_logprobs={params.return_logprobs},"
        " but the engine has"
        f" return_logprobs={rollout_config.return_logprobs}."
    )
  if params.return_logits != rollout_config.return_logits:
    raise ValueError(
        f"Request {request_id} has return_logits={params.return_logits},"
        f" but the engine has return_logits={rollout_config.return_logits}."
    )


def cdiv(a: int, b: int) -> int:
  """Returns the ceiling of `a / b` for integers."""
  return -(-a // b)


def max_window_pages_per_seq(
    scheduler_config: configs.SchedulerConfig,
    window_size: int,
    page_size: int,
) -> int:
  """Returns the most device pages one sequence holds in a sliding window.

  A sliding-window cache keeps the last `window_size` completed tokens, and
  the scheduler allocates slots past them for the tokens it runs next:
  - A decode allocates `num_scheduler_steps` slots while the previous step's
    `num_scheduler_steps` tokens may still be in flight, so not yet completed,
    which is `2 * num_scheduler_steps - 1` slots past the window.
  - A full prefill of at most `chunked_prefill_length` tokens allocates
    `num_scheduler_steps - 1` extra slots for the tokens it decodes in the same
    engine step. Nothing is in flight before a prefill runs.
  - A chunked prefill allocates `chunked_prefill_length` slots.
  See `Scheduler._get_n_tokens_to_schedule` and `DPCoordinator`'s in-flight
  accounting. The window may start mid-page, so the span can cover one more
  page than its length requires.

  Args:
    scheduler_config: The scheduler configuration.
    window_size: The number of tokens the sliding window attends to.
    page_size: The number of tokens per page.

  Returns:
    The maximum number of device pages a sequence holds in the window.
  """
  tokens_past_window = max(
      scheduler_config.chunked_prefill_length
      + scheduler_config.num_scheduler_steps
      - 1,
      2 * scheduler_config.num_scheduler_steps - 1,
  )
  return cdiv(window_size + tokens_past_window, page_size) + 1


def next_power_of_2(x: int) -> int:
  """Returns the next power of 2 that is not smaller than `x`."""
  x = int(x)
  if x <= 1:
    return 1
  return 1 << (x - 1).bit_length()


def get_dtype_packing(dtype: jax.typing.DTypeLike) -> int:
  """Returns the number of elements of `dtype` packed into 32 bits."""
  return max(1, 32 // jax.dtypes.itemsize_bits(dtype))


@jax.jit
def jit_scatter_last_column(
    target: jax.Array,
    source: jax.Array,
    target_idxs: jax.Array,
) -> jax.Array:
  """Writes the last column of `source` into `target` at `target_idxs`.

  Out-of-bounds indices in `target_idxs` are dropped.

  Args:
    target: Destination array to update.
    source: 2D array whose last column (`source[:, -1]`) supplies the values.
    target_idxs: 1D index array mapping each row of `source` into the flattened
      `target`.

  Returns:
    A copy of `target` with `source[:, -1]` written at `target_idxs`.
  """
  return (
      target.reshape(-1)
      .at[target_idxs]
      .set(source[:, -1], mode="drop")
      .reshape(target.shape)
  )


def dp_ranks(
    mesh: jax.sharding.Mesh,
) -> tuple[jax.sharding.Mesh, ...]:
  """Returns the sub-mesh of each DP rank of `mesh`, in DP-axis order.

  A DP rank is the slice of `mesh` at a fixed coordinate along the DP axes
  (`"dp"` and `"fsdp"`). When `mesh` has no non-DP axes, each rank's 1-device
  sub-mesh is given a length-1 `"tp"` axis.

  Args:
    mesh: The mesh the KV caches are sharded over.

  Returns:
    A tuple of `jax.sharding.Mesh` objects, one per DP rank in DP-axis order.
  """
  dp_axes = kv_cache_dp_axes(mesh)
  if not dp_axes:
    return (mesh,)
  other_axes = tuple(axis for axis in mesh.axis_names if axis not in dp_axes)
  axis_order = [
      mesh.axis_names.index(axis) for axis in (*dp_axes, *other_axes)
  ]
  num_ranks = math.prod(mesh.shape[axis] for axis in dp_axes)
  rank_shape = tuple(mesh.shape[axis] for axis in other_axes) or (1,)
  rank_axis_names = other_axes or ("tp",)
  devices = np.transpose(mesh.devices, axis_order).reshape(
      num_ranks, *rank_shape
  )
  return tuple(
      jax.sharding.Mesh(devices[r], rank_axis_names) for r in range(num_ranks)
  )


def stitch_physical_pages(
    mesh: jax.sharding.Mesh,
    rank_pages: Sequence[Mapping[str, jax.Array]],
) -> dict[str, jax.Array]:
  """Returns every DP rank's device pages of each cache, as one array.

  Rank `r`'s pages are the array's pages `[r * n, (r + 1) * n)`, where `n` is a
  rank's page count, on the rank's own devices. The array shares the ranks'
  device memory.

  Args:
    mesh: The mesh of the whole engine.
    rank_pages: Each DP rank's mapping from cache name to its physical device
      page array.

  Returns:
    Mapping from cache name to the combined physical device page array sharded
    across all DP ranks.
  """
  if len(rank_pages) == 1:
    return dict(rank_pages[0])
  with jax.set_mesh(mesh):
    sharding = derive_cache_sharding()
  physical_pages = {}
  for name in rank_pages[0]:
    shards: dict[jax.Device, jax.Array] = {}
    for pages in rank_pages:
      for shard in pages[name].addressable_shards:
        shards[shard.device] = shard.data
    rank_shape = rank_pages[0][name].shape
    shape = (len(rank_pages) * rank_shape[0], *rank_shape[1:])
    physical_pages[name] = jax.make_array_from_single_device_arrays(
        shape,
        sharding,
        [shards[d] for d in sharding.addressable_devices_indices_map(shape)],
    )
  return physical_pages


def split_physical_pages(
    stitched_pages: Mapping[str, jax.Array],
    rank_pages: Sequence[Mapping[str, jax.Array]],
) -> tuple[dict[str, jax.Array], ...]:
  """Splits full-mesh `stitched_pages` into each DP rank's device page dict.

  Each returned array wraps the rank's single-device shards from
  `stitched_pages` with the shape and sharding of that rank's existing array
  in `rank_pages`, without copying device memory.

  Args:
    stitched_pages: Mapping from cache name to the full-mesh physical device
      page array returned by `ModelRunner.execute_step`.
    rank_pages: Each DP rank's current mapping from cache name to its
      physical device page array (used for per-rank shape and sharding).

  Returns:
    A tuple of dicts (one per DP rank) mapping each cache name to that rank's
    updated `jax.Array`.
  """
  if len(rank_pages) == 1:
    return (dict(stitched_pages),)
  per_rank: list[dict[str, jax.Array]] = [{} for _ in rank_pages]
  for name, stitched in stitched_pages.items():
    shards: dict[jax.Device, jax.Array] = {
        shard.device: shard.data for shard in stitched.addressable_shards
    }
    for r, existing in enumerate(rank_pages):
      template = existing[name]
      sharding = template.sharding
      shape = template.shape
      per_rank[r][name] = jax.make_array_from_single_device_arrays(
          shape,
          sharding,
          [shards[d] for d in sharding.addressable_devices_indices_map(shape)],
      )
  return tuple(per_rank)


def derive_kv_geometry(
    config: configs.CacheConfig,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int]:
  """Derives the packed shape of a KV cache element.

  When `num_kv_heads < tp_size`, the KV head count is padded up to `tp_size` so
  that each tensor-parallel shard holds one replicated KV head.

  Args:
    config: Cache configuration specifying dtype.
    num_kv_heads: Number of KV attention heads before tensor-parallel padding.
    head_dim: Dimension of each attention head.

  Returns:
    A `(packed_kv_dim, kv_packing, head_dim)` tuple representing the packed
    element shape of a single token in the KV cache.

  Raises:
    ValueError: If no JAX mesh is active, if `num_kv_heads` and `tp_size` are
      not divisible by one another, or if `2 * (num_kv_heads // tp_size)`
      (after padding) is not divisible by `kv_packing`.
  """
  mesh = jax.sharding.get_mesh()
  if mesh.empty:
    raise ValueError("An active JAX mesh is required to derive KV geometry.")
  tp_size = mesh.shape["tp"] if "tp" in mesh.shape else 1
  if num_kv_heads < tp_size:
    if tp_size % num_kv_heads != 0:
      raise ValueError(
          f"tp_size ({tp_size}) must be divisible by "
          f"num_kv_heads ({num_kv_heads})."
      )
    num_kv_heads = tp_size
  elif num_kv_heads % tp_size != 0:
    raise ValueError(
        f"num_kv_heads ({num_kv_heads}) must be divisible by "
        f"tp_size ({tp_size})."
    )

  kv_packing = get_dtype_packing(config.dtype)
  if (2 * (num_kv_heads // tp_size)) % kv_packing != 0:
    raise ValueError(
        f"2 * (num_kv_heads // tp_size) ({2 * (num_kv_heads // tp_size)}) must "
        f"be divisible by kv_packing ({kv_packing})."
    )

  packed_kv_dim = (2 * num_kv_heads) // kv_packing
  return (packed_kv_dim, kv_packing, head_dim)


def kv_cache_dp_axes(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
) -> tuple[str, ...]:
  """Returns the mesh axes that index the DP groups (`'dp'` and `'fsdp'`)."""
  return tuple(axis for axis in mesh.axis_names if axis in ("dp", "fsdp"))


def derive_cache_sharding() -> jax.sharding.NamedSharding:
  """Derives the device sharding for a KV cache page pool from the active mesh.

  Returns:
    A `NamedSharding` partitioning pages (`axis=0`) across data-parallel mesh
    axes and packed KV heads (`axis=2`) across `"tp"`.

  Raises:
    ValueError: If no JAX mesh is active.
  """
  mesh = jax.sharding.get_mesh()
  if mesh.empty:
    raise ValueError(
        "An active JAX mesh is required to derive KV cache sharding."
    )

  # The cache has shape:
  #   (num_pages, page_size, packed_kv_dim, kv_packing, head_dim)
  #   i.e. (num_pages, num_elements_per_page, *element_shape)
  # Pages are sharded across DP and KV elements are sharded across TP.
  dp_axes = kv_cache_dp_axes(mesh)
  dp_size = math.prod(mesh.shape[axis] for axis in dp_axes)
  tp_axis = "tp" if "tp" in mesh.shape else None
  sharding_spec = jax.sharding.PartitionSpec(
      dp_axes if dp_size > 1 else None, None, tp_axis, None, None
  )
  return jax.sharding.NamedSharding(mesh, sharding_spec)


def compute_page_limits(
    config: configs.CacheConfig,
    cache_geometries: Mapping[str, datatypes.CacheGeometry],
    element_shapes: Mapping[datatypes.CacheGeometry, tuple[int, int, int]],
    sharding: jax.sharding.NamedSharding,
) -> dict[datatypes.CacheGeometry, tuple[int, int]]:
  """Calculates the device and host page capacities of each cache geometry.

  First, the device budget is split so every cache gets the same number of
  device pages. Each geometry whose window size is listed in
  `config.max_window_pages` is then capped at `min(equal_pages, cap)` (with the
  cap rounded down to a multiple of the DP size), and only geometries without
  an entry split the remaining device budget equally. Host pages are split
  equally across all caches.

  Args:
    config: Cache capacity configuration.
    cache_geometries: The geometry of each named cache.
    element_shapes: The packed element shape of each geometry's caches.
    sharding: The device sharding of every cache.

  Returns:
    The `(num_device_pages, num_host_pages)` of each cache of each geometry.

  Raises:
    ValueError: If `cache_geometries` is empty, or if
      `config.max_device_size_gib` cannot hold at least one page per
      data-parallel replica across all caches.
  """
  if not cache_geometries:
    raise ValueError("cache_geometries must not be empty.")

  num_caches_per_geometry = Counter(cache_geometries.values())
  dtype_bytes = jnp.dtype(config.dtype).itemsize

  # Pages are sharded across DP replicas, so they are allocated in groups of
  # `dp_size`, one page per replica. Each device only stores its shard of a
  # group.
  dp_axes = kv_cache_dp_axes(sharding.mesh)
  dp_size = math.prod(sharding.mesh.shape[axis] for axis in dp_axes)

  # The bytes each device needs for one page per replica, and the host needs
  # for one page, of every cache of a geometry.
  device_bytes_per_replica_page = {}
  host_bytes_per_page = {}
  for geometry, num_caches in num_caches_per_geometry.items():
    element_shape = element_shapes[geometry]
    device_shard_shape = sharding.shard_shape(
        (dp_size, config.page_size, *element_shape)
    )
    device_bytes_per_replica_page[geometry] = (
        num_caches * dtype_bytes * math.prod(device_shard_shape)
    )
    host_bytes_per_page[geometry] = (
        num_caches * dtype_bytes * config.page_size * math.prod(element_shape)
    )
  device_budget_bytes = math.floor(config.max_device_size_gib * _GIB)
  host_budget_bytes = math.floor(config.max_host_size_gib * _GIB)

  # First, distribute bytes so each cache has an equal number of
  # device pages.
  equal_pages_per_replica = device_budget_bytes // sum(
      device_bytes_per_replica_page.values()
  )
  if equal_pages_per_replica <= 0:
    raise ValueError(
        "Cannot allocate 0 device pages. max_device_size_gib="
        f"{config.max_device_size_gib} ({device_budget_bytes} bytes) is"
        f" smaller than the {sum(device_bytes_per_replica_page.values())} bytes"
        f" each device needs to hold one page on each of {dp_size} DP"
        " replica(s)."
    )

  # Then, cap device pages for geometries with `max_window_pages`.
  max_window_pages = config.max_window_pages or {}
  capped_pages_per_replica = {}
  uncapped_geometries = []
  for geometry in num_caches_per_geometry:
    if geometry.window_size not in max_window_pages:
      uncapped_geometries.append(geometry)
      continue

    max_replica_pages = max_window_pages[geometry.window_size] // dp_size
    if max_replica_pages <= 0:
      raise ValueError(
          f"Cannot allocate 0 device pages. max_window_pages"
          f"[{geometry.window_size}]={max_window_pages[geometry.window_size]}"
          f" is smaller than dp_size={dp_size}."
      )
    capped_pages_per_replica[geometry] = min(
        equal_pages_per_replica, max_replica_pages
    )

  # TODO(yatlas): Distribute host pages so that the total number of pages
  # (device + host) remains the same across geometries.
  n_host_pages = host_budget_bytes // sum(host_bytes_per_page.values())
  limits = {
      geometry: (pages * dp_size, n_host_pages)
      for geometry, pages in capped_pages_per_replica.items()
  }

  # Redistribute the remaining device bytes across uncapped geometries.
  if uncapped_geometries:
    remaining_device_bytes = device_budget_bytes - sum(
        pages * device_bytes_per_replica_page[geometry]
        for geometry, pages in capped_pages_per_replica.items()
    )
    uncapped_pages_per_replica = remaining_device_bytes // sum(
        device_bytes_per_replica_page[g] for g in uncapped_geometries
    )
    for g in uncapped_geometries:
      limits[g] = (uncapped_pages_per_replica * dp_size, n_host_pages)
  return limits
