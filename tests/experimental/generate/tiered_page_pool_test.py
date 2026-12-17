from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.experimental.generate import model_runner as model_runner_lib
from tunix.experimental.generate import tiered_page_pool

PageLocation = tiered_page_pool.PageLocation


def _mock_runner() -> mock.MagicMock:
  return mock.create_autospec(model_runner_lib.ModelRunner, instance=True)


class PagePoolTest(parameterized.TestCase):

  def test_init_state(self):
    total_pages = 10
    pool = tiered_page_pool._PartitionedPagePool(num_pages=total_pages)
    self.assertEqual(pool.num_free_pages, total_pages)
    self.assertEqual(pool._available_page_indices, list(range(total_pages)))
    self.assertEqual(pool._in_use, set())

  @parameterized.parameters((0,), (1,), (5,))
  def test_allocate(self, num_pages: int):
    total_pages = 10
    pool = tiered_page_pool._PartitionedPagePool(num_pages=total_pages)
    prev_unallocated = set(range(total_pages))
    prev_len = total_pages

    allocated = pool.allocate(num_pages)

    # Check set(available page indices) does not have allocated pages
    avail_set = set(pool._available_page_indices)
    for idx in allocated:
      self.assertNotIn(idx, avail_set)

    # Check available page indices contains all unallocated pages
    expected_unallocated = prev_unallocated - set(allocated)
    self.assertEqual(avail_set, expected_unallocated)

    # Check that returned indices were previously unallocated
    for idx in allocated:
      self.assertIn(idx, prev_unallocated)

    # Check len
    self.assertLen(pool._available_page_indices, prev_len - num_pages)
    self.assertEqual(pool.num_free_pages, prev_len - num_pages)

  @parameterized.parameters((0,), (1,), (5,))
  def test_free(self, num_pages: int):
    total_pages = 10
    pool = tiered_page_pool._PartitionedPagePool(num_pages=total_pages)
    allocated = pool.allocate(num_pages)
    prev_avail = list(pool._available_page_indices)
    prev_len = len(prev_avail)

    pool.free(allocated)

    avail_set = set(pool._available_page_indices)

    # Check available page indices contains all previous pages
    for idx in prev_avail:
      self.assertIn(idx, avail_set)

    # Check available page indices contains new freed pages
    for idx in allocated:
      self.assertIn(idx, avail_set)

    # Check len
    self.assertLen(pool._available_page_indices, prev_len + num_pages)
    self.assertEqual(pool.num_free_pages, prev_len + num_pages)

  def test_validations(self):
    with self.assertRaisesRegex(
        ValueError, r"num_pages must be positive, got 0\."
    ):
      tiered_page_pool._PartitionedPagePool(num_pages=0)

    pool = tiered_page_pool._PartitionedPagePool(num_pages=5)

    with self.assertRaisesRegex(
        ValueError, r"Cannot allocate a negative number of pages: -1\."
    ):
      pool.allocate(-1)

    with self.assertRaisesRegex(
        ValueError, r"Cannot allocate 10 pages, only 5 available\."
    ):
      pool.allocate(10)

    allocated = pool.allocate(2)

    with self.assertRaisesRegex(
        ValueError, r"Cannot free duplicate page indices\."
    ):
      pool.free([allocated[0], allocated[0]])

    with self.assertRaisesRegex(
        ValueError, r"Cannot free pages \{0\}\. These pages are not in use\."
    ):
      pool.free([0])


class TieredPagePoolConfigTest(parameterized.TestCase):

  def test_config_validations(self):
    with self.assertRaisesRegex(
        ValueError, r"page_size must be positive, got 0\."
    ):
      tiered_page_pool.TieredPagePoolConfig(
          page_size=0,
          partition_keys=("layer_0",),
          num_device_pages=10,
      )
    with self.assertRaisesRegex(
        ValueError, r"partition_keys cannot be empty\."
    ):
      tiered_page_pool.TieredPagePoolConfig(
          page_size=16,
          partition_keys=(),
          num_device_pages=10,
      )
    with self.assertRaisesRegex(
        ValueError, r"num_device_pages must be positive, got -1\."
    ):
      tiered_page_pool.TieredPagePoolConfig(
          page_size=16,
          partition_keys=("layer_0",),
          num_device_pages=-1,
      )
    with self.assertRaisesRegex(
        ValueError, r"num_device_pages must be positive, got 0\."
    ):
      tiered_page_pool.TieredPagePoolConfig(
          page_size=16,
          partition_keys=("layer_0",),
          num_device_pages=0,
      )
    with self.assertRaisesRegex(
        ValueError, r"num_host_pages cannot be negative, got -1\."
    ):
      tiered_page_pool.TieredPagePoolConfig(
          page_size=16,
          partition_keys=("layer_0",),
          num_device_pages=10,
          num_host_pages=-1,
      )

  def test_create_manager(self):
    config = tiered_page_pool.TieredPagePoolConfig(
        page_size=16,
        partition_keys=("layer_0", "layer_1"),
        num_device_pages=10,
        num_host_pages=5,
    )
    manager = config.create_manager(_mock_runner())
    self.assertIsNotNone(manager._host_pool)
    self.assertEqual(manager.num_free_device_pages, 10)
    self.assertEqual(manager.num_free_host_pages, 5)

    config_no_host = tiered_page_pool.TieredPagePoolConfig(
        page_size=16,
        partition_keys=("layer_0",),
        num_device_pages=10,
        num_host_pages=0,
    )
    manager_no_host = config_no_host.create_manager(_mock_runner())
    self.assertIsNone(manager_no_host._host_pool)
    self.assertEqual(manager_no_host.num_free_host_pages, 0)
    self.assertEqual(manager_no_host.num_free_device_pages, 10)


class TieredPagePoolManagerTest(parameterized.TestCase):

  def _make_config(
      self,
      num_device_pages: int = 10,
      num_host_pages: int = 10,
      partition_keys: tuple[str, ...] = ("layer_0", "layer_1"),
  ) -> tiered_page_pool.TieredPagePoolConfig:
    return tiered_page_pool.TieredPagePoolConfig(
        page_size=16,
        partition_keys=partition_keys,
        num_device_pages=num_device_pages,
        num_host_pages=num_host_pages,
    )

  @parameterized.parameters((0,), (1,), (5,))
  def test_allocate_device_pages(self, num_pages: int):
    manager = self._make_config().create_manager(_mock_runner())

    allocated = manager.allocate_device_pages(num_pages)

    self.assertLen(set(allocated), num_pages)
    for pid in allocated:
      self.assertEqual(manager.page_location(pid), PageLocation.DEVICE)
      phys_idx = manager.page_idx(pid)
      self.assertNotIn(phys_idx, manager._device_pool._available_page_indices)

  def test_allocate_device_pages_errors(self):
    manager = self._make_config().create_manager(_mock_runner())

    with self.assertRaisesRegex(
        ValueError, r"Cannot allocate a negative number of pages\."
    ):
      manager.allocate_device_pages(-1)

    with self.assertRaisesRegex(
        ValueError, r"Cannot allocate 100 device pages, only 10 available\."
    ):
      manager.allocate_device_pages(100)

  def test_num_free_host_pages_when_host_pool_is_none(self):
    manager_no_host = self._make_config(
        partition_keys=("layer_0",), num_host_pages=0
    ).create_manager(_mock_runner())
    self.assertEqual(manager_no_host.num_free_host_pages, 0)

  @parameterized.parameters(1, 2, 5)
  def test_load_offload(self, num_pages: int):
    runner = _mock_runner()
    config = self._make_config()
    manager = config.create_manager(runner)

    device_pids = manager.allocate_device_pages(num_pages)
    orig_device_idxs = [manager.page_idx(pid) for pid in device_pids]

    prev_host_free = manager.num_free_host_pages
    prev_device_free = manager.num_free_device_pages

    manager.offload(device_pids)

    for pid in device_pids:
      self.assertEqual(manager.page_location(pid), PageLocation.HOST)
    self.assertEqual(manager.num_free_host_pages, prev_host_free - num_pages)
    self.assertEqual(
        manager.num_free_device_pages, prev_device_free + num_pages
    )
    host_idxs = [manager.page_idx(pid) for pid in device_pids]
    runner.offload_kv_pages.assert_called_once_with(
        config.partition_keys, orig_device_idxs, host_idxs
    )

    manager.load(device_pids)

    for pid in device_pids:
      self.assertEqual(manager.page_location(pid), PageLocation.DEVICE)
    self.assertEqual(manager.num_free_host_pages, prev_host_free)
    self.assertEqual(manager.num_free_device_pages, prev_device_free)
    reloaded_device_idxs = [manager.page_idx(pid) for pid in device_pids]
    runner.load_kv_pages.assert_called_once_with(
        config.partition_keys, host_idxs, reloaded_device_idxs
    )

  def test_empty_load_offload(self):
    runner = _mock_runner()
    manager = self._make_config().create_manager(runner)
    # Empty operations should be no-ops
    manager.load([])
    manager.offload([])
    runner.load_kv_pages.assert_not_called()
    runner.offload_kv_pages.assert_not_called()

  def test_load_offload_errors(self):
    manager_no_host = self._make_config(num_host_pages=0).create_manager(
        _mock_runner()
    )
    pids = manager_no_host.allocate_device_pages(2)
    with self.assertRaisesRegex(
        ValueError,
        r"Cannot offload pages to host, host pool is not initialized\.",
    ):
      manager_no_host.offload(pids)

    with self.assertRaisesRegex(
        ValueError,
        r"Cannot load pages from host to device, host pool is not"
        r" initialized\.",
    ):
      manager_no_host.load(pids)

    manager = self._make_config().create_manager(_mock_runner())
    device_pids = manager.allocate_device_pages(2)

    with self.assertRaisesRegex(
        ValueError, r"Cannot offload duplicate pages\."
    ):
      manager.offload([device_pids[0], device_pids[0]])

    with self.assertRaisesRegex(
        ValueError, r"Page ID 999 is not on device \(location: None\)\."
    ):
      manager.offload([999])

    mgr_small = self._make_config(
        partition_keys=("layer_0",), num_host_pages=1
    ).create_manager(_mock_runner())
    more_pids = mgr_small.allocate_device_pages(2)
    with self.assertRaisesRegex(
        ValueError, r"Cannot offload 2 pages, only 1 available\."
    ):
      mgr_small.offload(more_pids)

    # Attempting to load a page that is already on device
    with self.assertRaisesRegex(
        ValueError,
        r"Page ID \d+ is not on host \(location: PageLocation\.DEVICE\)\.",
    ):
      manager.load(device_pids)

    manager.offload(device_pids)

    # Attempting to offload a page that is already on host
    with self.assertRaisesRegex(
        ValueError,
        r"Page ID \d+ is not on device \(location: PageLocation\.HOST\)\.",
    ):
      manager.offload(device_pids)

    with self.assertRaisesRegex(ValueError, r"Cannot load duplicate pages\."):
      manager.load([device_pids[0], device_pids[0]])

    with self.assertRaisesRegex(
        ValueError, r"Page ID 999 is not on host \(location: None\)\."
    ):
      manager.load([999])

    # Test load when device pool is full / has insufficient free pages.
    mgr_small_device = self._make_config(
        partition_keys=("layer_0",), num_device_pages=2, num_host_pages=2
    ).create_manager(_mock_runner())
    pids_device = mgr_small_device.allocate_device_pages(2)
    mgr_small_device.offload(pids_device)
    # Re-allocate device pool to capacity so 0 free device pages remain
    _ = mgr_small_device.allocate_device_pages(2)
    with self.assertRaisesRegex(
        ValueError, r"Cannot load 2 pages, only 0 available\."
    ):
      mgr_small_device.load(pids_device)

  def test_free(self):
    manager = self._make_config().create_manager(_mock_runner())

    device_pids = manager.allocate_device_pages(4)
    # Offload 2 pages to host
    manager.offload(device_pids[:2])

    self.assertEqual(manager.page_location(device_pids[0]), PageLocation.HOST)
    self.assertEqual(manager.page_location(device_pids[2]), PageLocation.DEVICE)

    prev_device_free = manager.num_free_device_pages
    prev_host_free = manager.num_free_host_pages

    manager.free(device_pids)

    self.assertEqual(manager.num_free_device_pages, prev_device_free + 2)
    self.assertEqual(manager.num_free_host_pages, prev_host_free + 2)

    for pid in device_pids:
      self.assertIsNone(manager.page_location(pid))
      self.assertIsNone(manager.page_idx(pid))

    # Freeing an empty list is a safe no-op.
    manager.free([])

    # Test freeing only host pages
    device_pids_host_only = manager.allocate_device_pages(2)
    manager.offload(device_pids_host_only)
    manager.free(device_pids_host_only)
    self.assertIsNone(manager.page_location(device_pids_host_only[0]))

    # Test freeing only device pages
    device_pids_device_only = manager.allocate_device_pages(2)
    manager.free(device_pids_device_only)
    self.assertIsNone(manager.page_location(device_pids_device_only[0]))

  def test_free_errors(self):
    manager = self._make_config().create_manager(_mock_runner())
    pids = manager.allocate_device_pages(2)

    with self.assertRaisesRegex(
        ValueError, r"Attempting to free page 999 which is not in use\."
    ):
      manager.free([999])

    with self.assertRaisesRegex(ValueError, r"Cannot free duplicate pages\."):
      manager.free([pids[0], pids[0]])


if __name__ == "__main__":
  absltest.main()
