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

"""Top-level coordinator for a model's key-value caches.

Dispatches cache operations to underlying `SingleTypeKVCacheManager` instances
grouped by attention geometry (KV heads, head dimension, window size).

Per-Step Lifecycle:
    During an engine step, requests flow through three phases:
    1. Synchronization (`sync_request_state`): Persist computed tokens and trim
       out-of-window pages.
    2. Allocation (`get_computed_pages`, `allocate_slots`): Match cached
       prefixes for new requests and reserve pages for incoming tokens.
    3. Hardware Execution (`get_page_idxs`, `get_physical_pages`): Retrieve page
       mappings for kernel dispatch.

Use `release_request` upon completion, or `reset_kv_caches` to invalidate all state.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence

import jax
import numpy as np
from tunix.common import datatypes
from tunix.experimental.generate import configs
from tunix.experimental.generate import request as request_lib
from tunix.experimental.generate import single_type_kv_cache_manager
from tunix.experimental.generate import tiered_page_pool as page_pool_lib
from tunix.experimental.generate import utils


Page = single_type_kv_cache_manager.Page


class GroupedPageIndices(dict[str, jax.Array | np.ndarray]):
  """`{cache_name: page_table}` dict that flattens once per KV-cache group.

  Every cache in a KV-cache group shares one `[num_rows, max_pages_per_seq]`
  page table array. Registering this dict as a custom PyTree node whose leaves
  are the unique per-group tables ensures `jax.device_put`, `jax.jit`, and
  `jax.tree.map` transfer, trace, and transform one buffer per group rather than
  one duplicate copy per layer.
  """

  def __init__(
      self,
      groups: Sequence[jax.Array | np.ndarray],
      cache_names_per_group: Sequence[Sequence[str]],
  ):
    self.groups = tuple(groups)
    self.cache_names_per_group = tuple(
        tuple(names) for names in cache_names_per_group
    )
    if len(self.groups) != len(self.cache_names_per_group):
      raise ValueError(
          f"Got {len(self.groups)} page table groups for"
          f" {len(self.cache_names_per_group)} cache-name groups."
      )
    if any(not names for names in self.cache_names_per_group):
      raise ValueError("Every page table group must bind at least one cache.")
    by_cache: dict[str, jax.Array | np.ndarray] = {}
    for group, names in zip(self.groups, self.cache_names_per_group):
      for name in names:
        if name in by_cache:
          raise ValueError(
              "Duplicate cache names across groups:"
              f" {self.cache_names_per_group}."
          )
        by_cache[name] = group
    super().__init__(by_cache)

  @classmethod
  def concat(cls, shards: Sequence[GroupedPageIndices]) -> GroupedPageIndices:
    """Concatenates per-rank host `GroupedPageIndices` shards along axis 0."""
    if not shards:
      raise ValueError("shards must be non-empty.")
    if len(shards) == 1:
      return shards[0]
    cache_names_per_group = shards[0].cache_names_per_group
    for shard in shards[1:]:
      if shard.cache_names_per_group != cache_names_per_group:
        raise ValueError(
            "All shards must share cache_names_per_group:"
            f" {shard.cache_names_per_group} != {cache_names_per_group}."
        )
    groups = tuple(
        np.concatenate([s.groups[g] for s in shards], axis=0)
        for g in range(len(cache_names_per_group))
    )
    return cls(groups, cache_names_per_group)


jax.tree_util.register_pytree_node(
    GroupedPageIndices,
    lambda m: (m.groups, m.cache_names_per_group),
    lambda cache_names_per_group, groups: GroupedPageIndices(
        groups, cache_names_per_group
    ),
)


def _create_kv_cache_group_managers(
    config: configs.CacheConfig,
    cache_geometries: Mapping[str, datatypes.CacheGeometry],
) -> tuple[
    Sequence[single_type_kv_cache_manager.SingleTypeKVCacheManager],
    dict[int | None, int],
]:
  """Creates one `SingleTypeKVCacheManager` per unique cache geometry."""
  if not cache_geometries:
    raise ValueError("At least one cache must be configured.")

  caches_by_geometry: dict[datatypes.CacheGeometry, list[str]] = (
      collections.defaultdict(list)
  )
  for cache, geometry in cache_geometries.items():
    caches_by_geometry[geometry].append(cache)

  kv_shapes: dict[datatypes.CacheGeometry, tuple[int, int, int]] = {
      geometry: utils.derive_kv_geometry(
          config, geometry.num_kv_heads, geometry.head_dim
      )
      for geometry in caches_by_geometry
  }
  sharding = utils.derive_cache_sharding()
  page_limits = utils.compute_page_limits(
      config, cache_geometries, kv_shapes, sharding
  )

  managers: list[single_type_kv_cache_manager.SingleTypeKVCacheManager] = []
  for geometry, caches in caches_by_geometry.items():
    num_device_pages, num_host_pages = page_limits[geometry]
    page_pool_config = page_pool_lib.TieredPagePoolConfig(
        page_size=config.page_size,
        element_shape=kv_shapes[geometry],
        dtype=config.dtype,
        partition_keys=tuple(caches),
        num_device_pages=num_device_pages,
        num_host_pages=num_host_pages,
        sharding=sharding,
    )
    managers.append(
        single_type_kv_cache_manager.SingleTypeKVCacheManager(
            page_pool_config=page_pool_config,
            window_size=geometry.window_size,
        )
    )
  device_pages_by_window = {
      geometry.window_size: num_device_pages
      for geometry, (num_device_pages, _) in page_limits.items()
  }
  return managers, device_pages_by_window


class KVCacheManager:
  """Manages a model's KV caches."""

  def __init__(
      self,
      config: configs.CacheConfig,
      cache_geometries: Mapping[str, datatypes.CacheGeometry],
  ):
    """Initializes the cache.

    Args:
      config: Cache configuration.
      cache_geometries: The geometry of each named cache.
    """
    self._cache_names = tuple(cache_geometries.keys())

    self._page_size = config.page_size
    self._enable_prefix_caching = config.enable_prefix_caching
    self._request_to_prefix_hashes: dict[str, list[int]] = {}
    self._kv_cache_group_managers, self._device_pages_by_window = (
        _create_kv_cache_group_managers(config, cache_geometries)
    )
    self._cache_names_per_group: tuple[tuple[str, ...], ...] = tuple(
        tuple(manager.cache_names) for manager in self._kv_cache_group_managers
    )

  @property
  def page_size(self) -> int:
    return self._page_size

  @property
  def device_pages_by_window(self) -> Mapping[int | None, int]:
    """The device pages of each cache, keyed by its sliding window size.

    Global-attention caches are keyed by None.
    """
    return self._device_pages_by_window

  @property
  def cache_names(self) -> tuple[str, ...]:
    """Returns the names of all allocated caches."""
    return self._cache_names

  @property
  def _null_computed_pages(self) -> tuple[tuple[Page | None, ...], ...]:
    """Returns the computed pages of a request with no prefix match."""
    return tuple(() for _ in self._kv_cache_group_managers)

  def _chunk_and_hash(
      self, tokens: Sequence[int], start_hash: int = 0
  ) -> list[int]:
    """Chunks tokens into pages and hashes them."""
    hashes = []
    parent_hash = start_hash
    aligned_n_tokens = (len(tokens) // self._page_size) * self._page_size
    # TODO(yatlas): Python hash is only 64 bits, so collisions are not
    # negligible. This should be replaced with SHA256.
    for i in range(0, aligned_n_tokens, self._page_size):
      chunk = tuple(tokens[i : i + self._page_size])
      parent_hash = hash((parent_hash, chunk))
      hashes.append(parent_hash)
    return hashes

  def _find_longest_cache_hit(
      self,
      page_hashes: Sequence[int],
  ) -> tuple[int, tuple[tuple[Page | None, ...], ...]]:
    """Finds the longest prefix of `page_hashes` cached in every group.

    Groups may hit different prefix lengths. Each round truncates the hashes to
    the shortest hit, and queries the groups again, until they agree. Groups
    must be requeried since a local attention group may miss on a shorter
    prefix, as the window covers different pages.

    Args:
      page_hashes: The prefix hashes of the request's full pages.

    Returns:
      A tuple of
        - The number of computed pages, common to all groups.
        - The computed pages of each group. Entries are `None` for pages
          outside a group's active window.
    """
    if not self._enable_prefix_caching:
      return 0, self._null_computed_pages

    if not page_hashes:
      return 0, self._null_computed_pages

    while True:
      hits = [
          manager.find_longest_cache_hit(page_hashes)
          for manager in self._kv_cache_group_managers
      ]
      min_n_hit = min(len(h) for h in hits)
      max_n_hit = max(len(h) for h in hits)
      if min_n_hit == max_n_hit:
        prefix_match_len = min_n_hit
        return prefix_match_len, tuple(tuple(h) for h in hits)

      page_hashes = page_hashes[:min_n_hit]

  def get_page_idxs(
      self,
      reqs: Sequence[request_lib.RequestState],
      num_rows: int,
      max_pages_per_seq: int,
  ) -> GroupedPageIndices:
    """Returns a `[num_rows, max_pages_per_seq]` page table per KV cache.

    Args:
        reqs: The requests to get page indices for, in row order.
        num_rows: The row capacity of the page table.
        max_pages_per_seq: The page capacity of each row.

    Returns:
        A `GroupedPageIndices` mapping each cache name to its
        `[num_rows, max_pages_per_seq]` device page table, padded with -1.
        Caches in the same group share a single page table array.
    """
    if num_rows < 0:
      raise ValueError(f"num_rows must be non-negative, got {num_rows}.")
    if max_pages_per_seq < 0:
      raise ValueError(
          f"max_pages_per_seq must be non-negative, got {max_pages_per_seq}."
      )
    if len(reqs) > num_rows:
      raise ValueError(
          f"Got {len(reqs)} requests for page table with num_rows={num_rows}."
      )

    groups: list[np.ndarray] = []
    for manager in self._kv_cache_group_managers:
      table = np.full((num_rows, max_pages_per_seq), -1, dtype=np.int32)
      for row, req in enumerate(reqs):
        idxs = manager.get_page_idxs(req.request_id)
        if len(idxs) > max_pages_per_seq:
          raise ValueError(
              f"Request {req.request_id!r} holds {len(idxs)} pages, exceeding"
              f" max_pages_per_seq={max_pages_per_seq}."
          )
        table[row, : len(idxs)] = idxs
      groups.append(table)
    return GroupedPageIndices(groups, self._cache_names_per_group)

  def get_physical_pages(self) -> dict[str, jax.Array]:
    """Returns a mapping of cache name to physical device pages."""
    physical_pages: dict[str, jax.Array] = {}
    for manager in self._kv_cache_group_managers:
      physical_pages.update(manager.get_physical_pages())
    return physical_pages

  def sync_request_state(self, req: request_lib.RequestState) -> None:
    """Advances the cache's view of a request to its current token count.

    Registers the pages the request has filled since its last schedule, and
    releases the ones that have fallen out of a sliding window.

    Must be called before `get_computed_pages` or `allocate_slots`.

    Args:
        req: The request to sync the internal state for.
    """
    num_computed = req.num_computed_tokens - req.num_in_flight_tokens
    completed_page_hashes: list[int] = []
    if self._enable_prefix_caching:
      page_hashes = self._request_to_prefix_hashes.setdefault(
          req.request_id, []
      )
      n_hashed_tokens = len(page_hashes) * self._page_size

      # Withhold the last token from hashing so that it is not hit in the
      # cache. Otherwise, 0-len prefills may occur if all tokens are stored in
      # the cache.
      unhashed_tokens = req.token_ids[n_hashed_tokens : req.num_total_tokens - 1]
      last_page_hash = page_hashes[-1] if page_hashes else 0
      page_hashes.extend(self._chunk_and_hash(unhashed_tokens, last_page_hash))

      num_completed_pages = num_computed // self._page_size
      completed_page_hashes = page_hashes[:num_completed_pages]

    for manager in self._kv_cache_group_managers:
      manager.sync_request_state(
          req.request_id, completed_page_hashes, num_computed
      )

  def get_computed_pages(
      self,
      req: request_lib.RequestState,
  ) -> tuple[int, tuple[tuple[Page | None, ...], ...]]:
    """Returns the computed (prefix matched) pages for a request.

    Looks the request's prompt up against the pages other requests have
    already cached. `sync_request_state` must be called on a request before
    this to ensure it has registered its hashable pages.

    Args:
        req: The request to get the computed pages for.

    Returns:
        A tuple containing:
          - The number of computed pages.
          - The computed pages, to be passed to `allocate_slots`.
    """
    if not self._enable_prefix_caching:
      return 0, self._null_computed_pages

    page_hashes = self._request_to_prefix_hashes.get(req.request_id, [])
    return self._find_longest_cache_hit(page_hashes)

  def allocate_slots(
      self,
      req: request_lib.RequestState,
      num_new_tokens: int,
      new_computed_pages: Sequence[Sequence[Page | None]] | None = None,
  ) -> bool:
    """Allocates token slots for a request.

    Args:
        req: The request to prepare for the next engine step.
        num_new_tokens: The number of new tokens to be allocated and computed.
        new_computed_pages: The computed pages, as returned by
            `get_computed_pages`. `None` if there are no computed pages.

    Returns:
        True if the allocation succeeded, False if there is insufficient space.
        On failure, no slots are allocated.
    """
    if new_computed_pages is None:
      new_computed_pages = self._null_computed_pages

    if len(new_computed_pages) != len(self._kv_cache_group_managers):
      raise ValueError(
          "new_computed_pages must be the computed pages returned by "
          "get_computed_pages."
      )

    n_computed_tokens = len(new_computed_pages[0])
    if not all(len(p) == n_computed_tokens for p in new_computed_pages):
      raise ValueError(
          "All computed pages must have the same length, got "
          f"{[len(p) for p in new_computed_pages]}."
      )

    if num_new_tokens <= 0:
      raise ValueError(
          f"num_new_tokens must be positive, got {num_new_tokens}."
      )

    managers_and_pages = list(
        zip(self._kv_cache_group_managers, new_computed_pages)
    )
    if not all(
        manager.has_sufficient_space(
            req.request_id, num_new_tokens, req.num_computed_tokens, pages
        )
        for manager, pages in managers_and_pages
    ):
      return False

    for manager, pages in managers_and_pages:
      manager.allocate_slots(
          req.request_id, num_new_tokens, req.num_computed_tokens, pages
      )
    return True

  def release_request(self, req: request_lib.RequestState) -> None:
    """Releases pages for a finished request."""
    # Cache any outstanding pages before releasing the request.
    self.sync_request_state(req)

    for manager in self._kv_cache_group_managers:
      manager.release_request(req.request_id)
    self._request_to_prefix_hashes.pop(req.request_id, None)

  def update_device_pool(
      self, new_pages: dict[str, jax.Array]
  ) -> None:
    """Updates the physical device pages."""
    unknown_caches = set(new_pages) - set(self._cache_names)
    if unknown_caches:
      raise ValueError(f"Unknown caches: {sorted(unknown_caches)}.")

    for manager in self._kv_cache_group_managers:
      manager.update_device_pool(new_pages)

  def reset_kv_caches(self) -> None:
    """Releases all requests and frees all pages."""
    for manager in self._kv_cache_group_managers:
      manager.reset_kv_caches()
    self._request_to_prefix_hashes.clear()

  def delete_device_pool(self) -> None:
    """Releases all requests and deletes physical device page buffers."""
    self.reset_kv_caches()
    for manager in self._kv_cache_group_managers:
      manager.delete_device_pool()

  def reallocate_device_pool(self) -> None:
    """Reallocates physical device page buffers if they were deleted."""
    for manager in self._kv_cache_group_managers:
      manager.reallocate_device_pool()
