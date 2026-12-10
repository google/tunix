"""A tiered page index manager for device and host memory.

# TODO(yatlas): Rename TieredPagePool* once decoupled from physical buffers.

This module provides a `TieredPagePoolManager`.

The `TieredPagePoolManager` tracks logical page IDs, their current tier
(`DEVICE` or `HOST`), and free/in-use physical page indices, delegating actual
H2D/D2H transfers to `ModelRunner`.

Caller should initialize a TieredPagePoolManager via
TieredPagePoolConfig.create_manager(model_runner).
"""

from collections.abc import Sequence
import dataclasses
import enum

from tunix.experimental.generate import model_runner as model_runner_lib


class PageLocation(enum.Enum):
  """The memory tier where a page resides."""

  DEVICE = enum.auto()
  HOST = enum.auto()


@dataclasses.dataclass(kw_only=True)
class _PartitionedPagePool:
  """Tracks free and in-use page indices for one memory tier."""

  num_pages: int
  # A list of available page indices across all partitions.
  _available_page_indices: list[int] = dataclasses.field(
      default_factory=list, init=False
  )
  # A set of allocated pages. This is used to validate and prevent double-free
  # operations.
  _in_use: set[int] = dataclasses.field(default_factory=set, init=False)

  def __post_init__(self):
    if self.num_pages <= 0:
      raise ValueError(f"num_pages must be positive, got {self.num_pages}.")
    self._available_page_indices = list(range(self.num_pages))
    self._in_use = set()

  def allocate(self, num_pages: int) -> list[int]:
    """Allocates `num_pages` page indices."""
    if num_pages < 0:
      raise ValueError(
          f"Cannot allocate a negative number of pages: {num_pages}."
      )

    if num_pages > self.num_free_pages:
      raise ValueError(
          f"Cannot allocate {num_pages} pages, "
          f"only {self.num_free_pages} available."
      )

    if num_pages == 0:
      return []

    indices = self._available_page_indices[-num_pages:]
    del self._available_page_indices[-num_pages:]

    self._in_use.update(indices)

    return indices

  def free(self, indices: Sequence[int]):
    """Frees pages with the given indices."""
    indices_set = set(indices)
    if len(indices_set) != len(indices):
      raise ValueError("Cannot free duplicate page indices.")

    if len(indices_set - self._in_use) > 0:
      raise ValueError(
          f"Cannot free pages {indices_set - self._in_use}. "
          "These pages are not in use."
      )

    for idx in indices:
      self._in_use.remove(idx)
    self._available_page_indices.extend(indices)

  @property
  def num_free_pages(self) -> int:
    return len(self._available_page_indices)


@dataclasses.dataclass(frozen=True, kw_only=True)
class TieredPagePoolConfig:
  """Configuration for tiered page pool."""

  # The number of elements in a page.
  page_size: int
  # The names of the pool partitions (e.g. layer1, layer2).
  partition_keys: tuple[str, ...]
  # The number of device pages to allocate.
  num_device_pages: int
  # The number of host pages to allocate.
  num_host_pages: int = 0

  def __post_init__(self):
    if self.page_size <= 0:
      raise ValueError(f"page_size must be positive, got {self.page_size}.")
    if self.num_device_pages <= 0:
      raise ValueError(
          f"num_device_pages must be positive, got {self.num_device_pages}."
      )
    if self.num_host_pages < 0:
      raise ValueError(
          f"num_host_pages cannot be negative, got {self.num_host_pages}."
      )
    if not self.partition_keys:
      raise ValueError("partition_keys cannot be empty.")

  def create_manager(
      self, model_runner: model_runner_lib.ModelRunner
  ) -> "TieredPagePoolManager":
    """Initializes a TieredPagePoolManager with the given configuration."""
    return TieredPagePoolManager(
        device_pool=_PartitionedPagePool(num_pages=self.num_device_pages),
        host_pool=(
            _PartitionedPagePool(num_pages=self.num_host_pages)
            if self.num_host_pages > 0
            else None
        ),
        partition_keys=self.partition_keys,
        model_runner=model_runner,
    )


class TieredPagePoolManager:
  """Manager for tiered device/host page indices."""

  def __init__(
      self,
      device_pool: _PartitionedPagePool,
      # None if host offloading is disabled.
      host_pool: _PartitionedPagePool | None,
      partition_keys: tuple[str, ...],
      model_runner: model_runner_lib.ModelRunner,
  ):
    self._device_pool = device_pool
    self._host_pool = host_pool
    self._partition_keys = partition_keys
    self._model_runner = model_runner

    self._next_page_id: int = 0
    self._page_id_to_idx: dict[int, int] = {}
    self._page_location: dict[int, PageLocation] = {}

  @property
  def num_free_device_pages(self) -> int:
    return self._device_pool.num_free_pages

  @property
  def num_free_host_pages(self) -> int:
    if self._host_pool:
      return self._host_pool.num_free_pages
    return 0

  def page_location(self, page_id: int) -> PageLocation | None:
    return self._page_location.get(page_id)

  def page_idx(self, page_id: int) -> int | None:
    return self._page_id_to_idx.get(page_id)

  def allocate_device_pages(self, num_pages: int) -> list[int]:
    """Allocate logical device pages."""
    if num_pages < 0:
      raise ValueError("Cannot allocate a negative number of pages.")

    if num_pages == 0:
      return []

    if num_pages > self.num_free_device_pages:
      raise ValueError(
          f"Cannot allocate {num_pages} device pages, "
          f"only {self.num_free_device_pages} available."
      )

    allocated_ids = []
    phys_indices = self._device_pool.allocate(num_pages)

    for phys_idx in phys_indices:
      pid = self._next_page_id
      self._next_page_id += 1
      self._page_id_to_idx[pid] = phys_idx
      self._page_location[pid] = PageLocation.DEVICE

      allocated_ids.append(pid)

    return allocated_ids

  def load(self, page_ids: Sequence[int]) -> None:
    """Transfers logical pages from host to device."""
    # TODO(yatlas): device_get only handles process local sharding.
    # Support for cross-host sharding needs to be added.
    if not page_ids:
      return

    if self._host_pool is None:
      raise ValueError(
          "Cannot load pages from host to device, host pool is not initialized."
      )

    if len(page_ids) > self.num_free_device_pages:
      raise ValueError(
          f"Cannot load {len(page_ids)} pages, "
          f"only {self.num_free_device_pages} available."
      )

    if len(set(page_ids)) != len(page_ids):
      raise ValueError("Cannot load duplicate pages.")

    for pid in page_ids:
      if self._page_location.get(pid) != PageLocation.HOST:
        raise ValueError(
            f"Page ID {pid} is not on host "
            f"(location: {self._page_location.get(pid)})."
        )

    host_idxs = [self._page_id_to_idx[pid] for pid in page_ids]
    device_idxs = self._device_pool.allocate(len(page_ids))
    self._model_runner.load_kv_pages(
        self._partition_keys, host_idxs, device_idxs
    )

    # Update page state
    self._host_pool.free(host_idxs)
    for pid, p_idx in zip(page_ids, device_idxs):
      self._page_id_to_idx[pid] = p_idx
      self._page_location[pid] = PageLocation.DEVICE

  def offload(self, page_ids: Sequence[int]) -> None:
    """Moves logical pages from device to host transferring only active ones."""
    if not page_ids:
      return

    if self._host_pool is None:
      raise ValueError(
          "Cannot offload pages to host, host pool is not initialized."
      )

    if len(page_ids) > self.num_free_host_pages:
      raise ValueError(
          f"Cannot offload {len(page_ids)} pages, "
          f"only {self.num_free_host_pages} available."
      )

    if len(set(page_ids)) != len(page_ids):
      raise ValueError("Cannot offload duplicate pages.")

    for pid in page_ids:
      if self._page_location.get(pid) != PageLocation.DEVICE:
        raise ValueError(
            f"Page ID {pid} is not on device "
            f"(location: {self._page_location.get(pid)})."
        )

    physical_device_idxs = [self._page_id_to_idx[pid] for pid in page_ids]
    physical_host_idxs = self._host_pool.allocate(len(page_ids))
    self._model_runner.offload_kv_pages(
        self._partition_keys, physical_device_idxs, physical_host_idxs
    )

    self._device_pool.free(physical_device_idxs)
    for pid, p_idx in zip(page_ids, physical_host_idxs):
      self._page_id_to_idx[pid] = p_idx
      self._page_location[pid] = PageLocation.HOST

  def free(self, page_ids: Sequence[int]) -> None:
    """Releases physical allocations in device_pool or host_pool and removes logical IDs."""
    if not page_ids:
      return

    if len(set(page_ids)) != len(page_ids):
      raise ValueError("Cannot free duplicate pages.")

    for pid in page_ids:
      if pid not in self._page_location or pid not in self._page_id_to_idx:
        raise ValueError(f"Attempting to free page {pid} which is not in use.")

    host_idxs_to_free = []
    device_idxs_to_free = []

    for pid in page_ids:
      loc = self._page_location[pid]
      if loc == PageLocation.HOST:
        host_idxs_to_free.append(self._page_id_to_idx[pid])
      elif loc == PageLocation.DEVICE:
        device_idxs_to_free.append(self._page_id_to_idx[pid])

    if host_idxs_to_free and self._host_pool:
      self._host_pool.free(host_idxs_to_free)
    if device_idxs_to_free and self._device_pool:
      self._device_pool.free(device_idxs_to_free)

    for pid in page_ids:
      del self._page_location[pid]
      del self._page_id_to_idx[pid]
