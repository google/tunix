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

"""Tests for `tunix.perf.metrics_reduction`."""

import ast
import importlib.util
import inspect
import pickle
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np
from tunix.perf import metrics
from tunix.perf import metrics_reduction
from tunix.rl.common import train_common as common
from tunix.sft import utils as sft_utils

_ML_FRAMEWORKS = (
    "jax",
    "flax",
    "optax",
    "torch",
    "jaxtyping",
    "vllm",
    "pathwaysutils",
    "tpu_sync",
)
_TRAINER_PACKAGES = ("tunix.sft", "tunix.rl")


class _Processes:
  """Simulates JAX processes, one thread each, for a collective under test."""

  def __init__(self, num_processes: int, timeout: float = 60):
    self.num_processes = num_processes
    self.gathered = []
    self._barrier = threading.Barrier(num_processes, timeout=timeout)
    self._inputs = [None] * num_processes
    self._local = threading.local()

  def _allgather(self, x, tiled=False):
    x = np.asarray(jax.device_put(x))
    index = self._local.index
    self.gathered.append((index, x))
    self._inputs[index] = x
    self._barrier.wait()
    out = np.concatenate(self._inputs) if tiled else np.stack(self._inputs)
    self._barrier.wait()
    return out

  def reduce(self, per_process):
    """Runs `reduce_metrics_across_processes` on every process."""
    assert len(per_process) == self.num_processes
    results = [None] * self.num_processes
    errors = []

    def run(index):
      self._local.index = index
      try:
        results[index] = metrics_reduction.reduce_metrics_across_processes(
            per_process[index]
        )
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)
        self._barrier.abort()

    threads = [
        threading.Thread(target=run, args=(index,))
        for index in range(self.num_processes)
    ]
    with mock.patch.object(
        multihost_utils, "process_allgather", self._allgather
    ):
      for thread in threads:
        thread.start()
      for thread in threads:
        thread.join()
    if errors:
      raise errors[0]
    return results

  def reduce_errors(self, per_process):
    """Runs `reduce_metrics_across_processes` and returns each process's error."""
    assert len(per_process) == self.num_processes
    errors: list[BaseException | None] = [None] * self.num_processes

    def run(index):
      self._local.index = index
      try:
        metrics_reduction.reduce_metrics_across_processes(per_process[index])
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors[index] = e

    threads = [
        threading.Thread(target=run, args=(index,))
        for index in range(self.num_processes)
    ]
    with mock.patch.object(
        multihost_utils, "process_allgather", self._allgather
    ):
      for thread in threads:
        thread.start()
      for thread in threads:
        thread.join()
    return errors


def _apply(values, op):
  """Reduces values the way `RLCluster._log_metrics` does."""
  return op(np.array(values))


def _spanning():
  """A stand-in for an array computed by a multi-process program."""
  leaf = mock.MagicMock(spec=jax.Array)
  leaf.is_fully_addressable = False
  return leaf


def _pearson(x, y):
  if not x.size:
    return common.make_pearson_metric(*np.zeros(6, np.float32))
  mx, my = x.mean(), y.mean()
  return common.make_pearson_metric(
      ((x - mx) * (y - my)).sum(),
      ((x - mx) ** 2).sum(),
      ((y - my) ** 2).sum(),
      np.float32(x.size),
      mx,
      my,
  )


class _StructuralWeighted:
  """Structural WeightedMetricLike without `.compute()`."""

  def __init__(self, unreduced_sum, denominator, eps=None, min_denom=None):
    self.unreduced_sum = unreduced_sum
    self.denominator = denominator
    self.eps = eps
    self.min_denom = min_denom


class _CustomWeighted:
  """A weighted metric with a custom `reduce` classmethod (not Pearson)."""

  def __init__(self, unreduced_sum, denominator, eps=None, min_denom=None):
    self.unreduced_sum = unreduced_sum
    self.denominator = denominator
    self.eps = eps
    self.min_denom = min_denom

  @classmethod
  def reduce(cls, values):
    return max(float(v.unreduced_sum / v.denominator) for v in values)


class ReduceMetricsAcrossProcessesTest(parameterized.TestCase):

  @parameterized.parameters(
      np.mean,
      np.min,
      np.max,
      np.sum,
      np.std,
      np.nanmean,
      np.nansum,
      np.nanmin,
      np.nanmax,
      np.nanstd,
  )
  def test_per_example_values_of_uneven_and_empty_shards(self, op):
    shards = [np.array([]), np.array([1.0, 3.0]), np.array([2.0, 6.0, 7.0])]
    results = _Processes(3).reduce([{"m": ([shard], op)} for shard in shards])
    expected = float(op(np.concatenate(shards)))
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), expected)

  @parameterized.parameters(
      (np.nanmean, 3.0),
      (np.nansum, 9.0),
      (np.nanmin, 1.0),
      (np.nanmax, 6.0),
  )
  def test_nan_aware_reducers_ignore_nans(self, op, expected):
    shards = [
        np.array([np.nan]),
        np.array([1.0, np.nan, 2.0]),
        np.array([6.0]),
    ]
    results = _Processes(3).reduce([{"m": ([shard], op)} for shard in shards])
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), expected)

  @parameterized.parameters(np.mean, np.sum, np.min, np.max, np.std)
  def test_non_nan_reducers_propagate_nans(self, op):
    shards = [np.array([1.0, np.nan]), np.array([2.0, 3.0])]
    results = _Processes(2).reduce([{"m": ([shard], op)} for shard in shards])
    for result in results:
      self.assertTrue(np.isnan(_apply(*result["m"])))

  def test_std_stability_large_mean_and_large_count_under_x64_false(self):
    # Large mean (~1e9) and count > 2**24 would lose precision in float32.
    # Verify float64 packing via uint32 stays lossless even with x64 disabled.
    with jax.enable_x64(False):
      self.assertFalse(jax.config.jax_enable_x64)
      mean0 = 1e9 + 1.0
      mean1 = 1e9 + 3.0
      n0 = float(2**25 + 1)
      n1 = float(2**25 + 3)
      table0 = np.array([[n0, n0 * mean0, mean0, 10.0, mean0, mean0]])
      table1 = np.array([[n1, n1 * mean1, mean1, 20.0, mean1, mean1]])
      rows = np.concatenate([table0, table1], axis=0)
      expected_std = metrics_reduction._combine_scalar(rows, "std")

      # End-to-end through _allgather_float64 on 1 process (real JAX path).
      gathered = metrics_reduction._allgather_float64(table0)
      np.testing.assert_array_equal(gathered[0], table0)

      # End-to-end through reduce_metrics_across_processes with large means.
      x0 = np.array([1e9 + 1.0, 1e9 + 2.0], dtype=np.float64)
      x1 = np.array([1e9 + 4.0, 1e9 + 5.0, 1e9 + 6.0], dtype=np.float64)
      results = _Processes(2).reduce(
          [{"m": ([x0], np.std)}, {"m": ([x1], np.std)}]
      )
      expected = float(np.std(np.concatenate([x0, x1])))
      for result in results:
        self.assertAlmostEqual(_apply(*result["m"]), expected, places=9)
      self.assertAlmostEqual(expected_std, 1.0, places=5)

  def test_metric_only_some_processes_buffered_is_returned_everywhere(self):
    results = _Processes(3).reduce([
        {"z": ([1.0], np.sum)},
        {"m": ([np.array([3.0, 5.0])], np.sum), "z": ([2.0], np.sum)},
        {"z": ([3.0], np.sum), "m": ([np.array([4.0])], np.sum)},
    ])
    for result in results:
      self.assertEqual(_apply(*result["m"]), 12.0)
      self.assertEqual(_apply(*result["z"]), 6.0)

  def test_results_are_global_metrics_and_equal_on_every_process(self):
    rng = np.random.default_rng(0)
    per_process = [
        {"m": ([rng.standard_normal(n).astype(np.float32)], np.mean)}
        for n in (3, 5)
    ]
    results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertIsInstance(result, metrics_reduction.GlobalMetrics)
    self.assertEqual(_apply(*results[0]["m"]), _apply(*results[1]["m"]))

  def test_per_call_scalar_mean_becomes_a_mean_of_process_means(self):
    # A data-dependent number of valid items: 1 on process 0, 3 on process 1.
    shards = [np.array([4.0]), np.array([0.0, 0.0, 0.0])]
    global_mean = np.concatenate(shards).mean()  # 1.0
    processes = _Processes(2)
    results = processes.reduce([{"m": ([s.mean()], np.mean)} for s in shards])
    self.assertEqual(_apply(*results[0]["m"]), 2.0)
    # Per-example values and WeightedMetric values give the global mean.
    results = processes.reduce([{"m": ([s], np.mean)} for s in shards])
    self.assertEqual(_apply(*results[0]["m"]), global_mean)
    results = processes.reduce([
        {
            "m": (
                [sft_utils.WeightedMetric(s.sum(), np.float32(s.size))],
                common.global_weighted_mean,
            )
        }
        for s in shards
    ])
    self.assertEqual(_apply(*results[0]["m"]), global_mean)

  def test_weighted_metric_keeps_real_denominators(self):
    shards = [
        sft_utils.WeightedMetric(jnp.float32(0.0), jnp.float32(0.0)),
        sft_utils.WeightedMetric(jnp.float32(6.0), jnp.float32(2.0)),
        sft_utils.WeightedMetric(jnp.float32(30.0), jnp.float32(4.0)),
    ]
    results = _Processes(3).reduce(
        [{"m": ([s], common.global_weighted_mean)} for s in shards]
    )
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), 36.0 / 6.0)

  def test_weighted_metric_bounds_travel_with_the_values(self):
    clamped_shards = [
        sft_utils.WeightedMetric(
            np.float32(6.0), np.float32(2.0), eps=0.5, min_denom=10.0
        ),
        sft_utils.WeightedMetric(
            np.float32(30.0), np.float32(4.0), eps=0.5, min_denom=10.0
        ),
    ]
    results = _Processes(2).reduce(
        [{"m": ([s], sft_utils.weighted_metric_mean)} for s in clamped_shards]
    )
    # Summed denom = 6.0, + eps(0.5) = 6.5, clamped to min_denom(10.0).
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), 36.0 / 10.0)

    eps_only_shards = [
        sft_utils.WeightedMetric(
            np.float32(6.0), np.float32(2.0), eps=0.5, min_denom=None
        ),
        sft_utils.WeightedMetric(
            np.float32(30.0), np.float32(4.0), eps=0.5, min_denom=None
        ),
    ]
    eps_results = _Processes(2).reduce(
        [{"m": ([s], sft_utils.weighted_metric_mean)} for s in eps_only_shards]
    )
    # Summed denom = 6.0, + eps(0.5) = 6.5 (unclamped).
    for result in eps_results:
      self.assertAlmostEqual(_apply(*result["m"]), 36.0 / 6.5)

  def test_weighted_metric_empty_buffer_on_some_or_all_processes(self):
    shard = sft_utils.WeightedMetric(np.float32(12.0), np.float32(4.0))
    results = _Processes(2).reduce([
        {"m": ([], sft_utils.weighted_metric_mean)},
        {"m": ([shard], sft_utils.weighted_metric_mean)},
    ])
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), 3.0)

    all_empty = _Processes(2).reduce([
        {"m": ([], sft_utils.weighted_metric_mean)},
        {"m": ([], sft_utils.weighted_metric_mean)},
    ])
    for result in all_empty:
      self.assertEqual(_apply(*result["m"]), 0.0)

  def test_weighted_metric_mixed_bounds_raises_value_error(self):
    shards = [
        sft_utils.WeightedMetric(np.float32(6.0), np.float32(2.0)),
        sft_utils.WeightedMetric(
            np.float32(30.0), np.float32(4.0), eps=0.5, min_denom=1.0
        ),
    ]
    with self.assertRaisesRegex(ValueError, "consistent denominator bounds"):
      _Processes(2).reduce(
          [{"m": ([s], sft_utils.weighted_metric_mean)} for s in shards]
      )

  def test_pearson_metric_of_the_union(self):
    rng = np.random.default_rng(0)
    x = rng.normal(size=9).astype(np.float32)
    y = (0.5 * x + rng.normal(size=9)).astype(np.float32)
    shards = [
        _pearson(x[:0], y[:0]),
        _pearson(x[:4], y[:4]),
        _pearson(x[4:], y[4:]),
    ]
    results = _Processes(3).reduce(
        [{"m": ([s], sft_utils.weighted_metric_mean)} for s in shards]
    )
    for result in results:
      self.assertAlmostEqual(
          _apply(*result["m"]), np.corrcoef(x, y)[0, 1], places=5
      )

  def test_combine_pearson_rows_preserves_exact_combined_means(self):
    x0 = np.array([10.0, 12.0, 14.0], dtype=np.float64)
    y0 = np.array([20.0, 25.0, 30.0], dtype=np.float64)
    x1 = np.array([100.0, 104.0], dtype=np.float64)
    y1 = np.array([200.0, 210.0], dtype=np.float64)
    m0, m1 = _pearson(x0, y0), _pearson(x1, y1)
    rows = np.stack([
        np.concatenate(
            [np.asarray(m.unreduced_sum), np.asarray(m.denominator)]
        ).astype(np.float64)
        for m in (m0, m1)
    ])
    combined = metrics_reduction._combine_pearson_rows(rows)
    self.assertAlmostEqual(combined[4], np.concatenate([x0, x1]).mean())
    self.assertAlmostEqual(combined[5], np.concatenate([y0, y1]).mean())

  def test_pearson_metric_subclass_is_reduced_as_pearson(self):
    class _PearsonSubclass(common.PearsonMetric):
      pass

    rng = np.random.default_rng(1)
    x = rng.normal(size=8).astype(np.float32)
    y = (0.7 * x + rng.normal(size=8)).astype(np.float32)
    p0, p1 = _pearson(x[:4], y[:4]), _pearson(x[4:], y[4:])
    shards = [
        _PearsonSubclass(p.unreduced_sum, p.denominator, min_denom=p.min_denom)
        for p in (p0, p1)
    ]
    results = _Processes(2).reduce(
        [{"m": ([s], sft_utils.weighted_metric_mean)} for s in shards]
    )
    for result in results:
      self.assertAlmostEqual(
          _apply(*result["m"]), np.corrcoef(x, y)[0, 1], places=5
      )

  def test_mixed_pearson_and_scalar_weighted_in_one_process_is_dropped(self):
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y = np.array([2.0, 4.0, 6.0], dtype=np.float32)
    mixed = [
        _pearson(x, y),
        sft_utils.WeightedMetric(
            np.float32(3.0), np.float32(1.0), min_denom=1e-12
        ),
    ]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce([
          {"m": (mixed, sft_utils.weighted_metric_mean)},
          {"m": ([_pearson(x, y)], sft_utils.weighted_metric_mean)},
      ])
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn(
        "could not be sent from process(es) [0]", "\n".join(logs.output)
    )

  def test_mean_of_means_reduces_weighted_and_scalar_items(self):
    per_process = [
        {
            "m": (
                [
                    sft_utils.WeightedMetric(
                        jnp.float32(2.0), jnp.float32(2.0)
                    ),
                    sft_utils.WeightedMetric(
                        jnp.float32(9.0), jnp.float32(3.0)
                    ),
                ],
                common.mean_of_means,
            )
        },
        {
            "m": (
                [sft_utils.WeightedMetric(jnp.float32(20.0), jnp.float32(4.0))],
                common.mean_of_means,
            )
        },
    ]
    with mock.patch.object(
        sft_utils.WeightedMetric,
        "compute",
        side_effect=AssertionError("unexpected device compute()"),
    ):
      results = _Processes(2).reduce(per_process)
    # Per-item means are 1.0, 3.0, 5.0 -> mean_of_means = 3.0.
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), 3.0)

  def test_mean_of_means_supports_structural_weighted_metric_without_compute(
      self,
  ):
    per_process = [
        {
            "m": (
                [
                    _StructuralWeighted(
                        np.float32(3.0), np.float32(1.0), eps=0.5
                    ),
                    4.0,
                ],
                common.mean_of_means,
            )
        },
        {
            "m": (
                [
                    _StructuralWeighted(
                        np.float32(12.0), np.float32(1.0), min_denom=2.0
                    )
                ],
                common.mean_of_means,
            )
        },
    ]
    results = _Processes(2).reduce(per_process)
    # Per-item values: 3.0 / 1.5 = 2.0, 4.0, and 12.0 / 2.0 = 6.0 -> mean 4.0.
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), 4.0)

  def test_mean_of_means_supports_pearson_without_compute(self):
    x0 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y0 = np.array([2.0, 4.0, 6.0], dtype=np.float32)  # corr = +1.0
    x1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y1 = np.array([6.0, 4.0, 2.0], dtype=np.float32)  # corr = -1.0
    per_process = [
        {"m": ([_pearson(x0, y0)], common.mean_of_means)},
        {"m": ([_pearson(x1, y1)], common.mean_of_means)},
    ]
    with mock.patch.object(
        common.PearsonMetric,
        "compute",
        side_effect=AssertionError("unexpected device compute()"),
    ):
      results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertAlmostEqual(_apply(*result["m"]), 0.0, places=5)

  def test_mean_of_means_drops_unsupported_custom_weighted_metric(self):
    shards = [
        _CustomWeighted(np.float32(3.0), np.float32(2.0)),
        _CustomWeighted(np.float32(8.0), np.float32(2.0)),
    ]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(
          [{"m": ([s], common.mean_of_means)} for s in shards]
      )
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn(
        "could not be sent from process(es) [0, 1]", "\n".join(logs.output)
    )

  def test_bfloat16_values_are_reduced_cleanly(self):
    results = _Processes(2).reduce([
        {"m": ([jnp.arange(3, dtype=jnp.bfloat16)], np.max)},
        {"m": ([np.arange(2).astype(jnp.bfloat16)], np.max)},
    ])
    for result in results:
      self.assertEqual(_apply(*result["m"]), 2.0)

  def test_metric_a_process_cannot_send_is_dropped_on_every_process(self):
    per_process = [
        {"m": ([1.0], np.mean), "ok": ([1.0], np.mean)},
        {"m": (["one"], np.mean), "ok": ([3.0], np.mean)},
        {"m": ([2.0], np.mean)},
    ]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(3).reduce(per_process)
    for result in results:
      self.assertNotIn("m", result)
      self.assertEqual(_apply(*result["ok"]), 2.0)
    self.assertIn(
        "could not be sent from process(es) [1]", "\n".join(logs.output)
    )

  def test_unknown_custom_weighted_metric_is_dropped(self):
    shards = [
        _CustomWeighted(np.float32(3.0), np.float32(2.0)),
        _CustomWeighted(np.float32(8.0), np.float32(2.0)),
    ]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(
          [{"m": ([s], sft_utils.weighted_metric_mean)} for s in shards]
      )
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn(
        "could not be sent from process(es) [0, 1]", "\n".join(logs.output)
    )

  def test_unsupported_reducer_is_dropped_with_a_warning(self):
    def _p90(values):
      return np.percentile(values, 90)

    per_process = [{"m": ([np.arange(5.0)], _p90)}, {"m": ([5.0], _p90)}]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertNotIn("m", result)
    log_text = "\n".join(logs.output)
    self.assertIn(
        f"reducer {_p90.__module__}.{_p90.__qualname__} is not supported on"
        " process(es) [0, 1]",
        log_text,
    )

  def test_unhashable_reducer_is_dropped_with_a_warning(self):
    class _UnhashableReducer:

      def __eq__(self, other):
        return isinstance(other, _UnhashableReducer)

      def __call__(self, values):
        return float(np.mean(values))

    reducer = _UnhashableReducer()
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(
          [{"m": ([1.0], reducer)}, {"m": ([2.0], reducer)}]
      )
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn("not supported on process(es) [0, 1]", "\n".join(logs.output))

  def test_reducer_that_differs_across_processes_is_dropped(self):
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(
          [{"m": ([1.0], np.mean)}, {"m": ([2.0], np.max)}]
      )
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn("reducer differs across processes", "\n".join(logs.output))

  def test_metric_already_global_on_every_process_is_kept(self):
    per_process = [{"m": ([_spanning()], np.mean)} for _ in range(2)]
    per_process.append({})
    results = _Processes(3).reduce(per_process)
    for result, buffered in zip(results, per_process):
      self.assertIs(result.get("m"), buffered.get("m"))

  def test_metric_already_global_on_some_processes_only_is_dropped(self):
    per_process = [
        {"m": ([_spanning()], np.mean)},
        {},
        {"m": ([2.0], np.mean)},
    ]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(3).reduce(per_process)
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn(
        "already global on process(es) [0] but not on process(es) [2]",
        "\n".join(logs.output),
    )

  def test_metrics_without_a_reducer_stay_host_local(self):
    per_process = [
        {"prompts": (["a", "b"], None), "m": ([1.0], np.mean)},
        {"prompts": (["c"], None), "m": ([3.0], np.mean)},
    ]
    results = _Processes(2).reduce(per_process)
    for result, buffered in zip(results, per_process):
      self.assertIs(result["prompts"], buffered["prompts"])
      self.assertEqual(list(result), ["prompts", "m"])
      self.assertAlmostEqual(_apply(*result["m"]), 2.0)

  def test_values_travel_as_numeric_arrays_without_pickle(self):
    processes = _Processes(2)
    with mock.patch.object(
        pickle, "dumps", side_effect=AssertionError("pickled")
    ), mock.patch.object(
        pickle, "loads", side_effect=AssertionError("unpickled")
    ):
      results = processes.reduce(
          [{"m": ([np.ones(2)], np.mean)}, {"m": ([np.zeros(3)], np.mean)}]
      )
    self.assertAlmostEqual(_apply(*results[0]["m"]), 0.4)
    self.assertEqual(
        {array.dtype for _, array in processes.gathered},
        {np.dtype(np.int32), np.dtype(np.uint8), np.dtype(np.uint32)},
    )

  def test_one_real_process(self):
    buffered = {"m": ([np.arange(3.0), 4.0], np.max), "s": (["x"], None)}
    result = metrics_reduction.reduce_metrics_across_processes(buffered)
    self.assertIsInstance(result, metrics_reduction.GlobalMetrics)
    self.assertEqual(list(result), ["m", "s"])
    self.assertEqual(_apply(*result["m"]), 4.0)

  def test_device_get_runtime_error_propagates_across_processes(self):
    boom = OSError("device lost")
    with mock.patch.object(jax, "device_get", side_effect=boom, autospec=True):
      with self.assertRaises(OSError) as ctx:
        metrics_reduction.reduce_metrics_across_processes(
            {"loss": ([1.0], np.mean)}
        )
    self.assertIs(ctx.exception, boom)

    processes = _Processes(2, timeout=5)
    real_device_get = jax.device_get

    def flaky_device_get(x):
      if processes._local.index == 1:
        raise boom
      return real_device_get(x)

    with mock.patch.object(
        jax, "device_get", side_effect=flaky_device_get, autospec=True
    ):
      errors = processes.reduce_errors(
          [{"loss": ([1.0], np.mean)}, {"loss": ([2.0], np.mean)}]
      )
    self.assertFalse(processes._barrier.broken)
    self.assertIs(errors[1], boom)
    self.assertIsInstance(errors[0], RuntimeError)
    self.assertRegex(
        str(errors[0]), r"process\(es\) \[1\].*OSError: device lost"
    )

  def test_secondary_allgather_error_chains_local_error(self):
    boom = OSError("device lost")
    gather_err = RuntimeError("collective aborted")
    with (
        mock.patch.object(jax, "device_get", side_effect=boom, autospec=True),
        mock.patch.object(
            metrics_reduction,
            "_allgather_json",
            side_effect=gather_err,
            autospec=True,
        ),
    ):
      with self.assertRaises(OSError) as ctx:
        metrics_reduction.reduce_metrics_across_processes(
            {"loss": ([1.0], np.mean)}
        )
    self.assertIs(ctx.exception, boom)
    self.assertIs(ctx.exception.__cause__, gather_err)


def _imports(source: str, package: str) -> tuple[set[str], list[str]]:
  imported, dynamic = set(), []
  for node in ast.walk(ast.parse(source)):
    if isinstance(node, ast.Import):
      imported.update(alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
      module = node.module or ""
      if node.level:
        module = importlib.util.resolve_name("." * node.level + module, package)
      imported.add(module)
      imported.update(f"{module}.{alias.name}" for alias in node.names)
    elif isinstance(node, ast.Call):
      func = node.func
      name = getattr(func, "attr", None) or getattr(func, "id", None)
      if name in ("import_module", "__import__"):
        dynamic.append(ast.unparse(node))
  return imported, dynamic


def _within(name: str, packages: tuple[str, ...]) -> bool:
  return any(name == p or name.startswith(f"{p}.") for p in packages)


class LayeringTest(parameterized.TestCase):
  """`tunix.perf.metrics` imports no ML framework and no trainer module."""

  @parameterized.named_parameters(
      ("metrics", metrics, _ML_FRAMEWORKS + _TRAINER_PACKAGES),
      ("metrics_reduction", metrics_reduction, _TRAINER_PACKAGES),
  )
  def test_module_does_not_import(self, module, forbidden):
    imported, dynamic = _imports(inspect.getsource(module), module.__package__)
    self.assertEmpty(sorted(n for n in imported if _within(n, forbidden)))
    self.assertEmpty(dynamic)

  def test_finds_nested_relative_and_dynamic_imports(self):
    imported, dynamic = _imports(
        "def f():\n"
        "  import jax\n"
        "  from .. import rl\n"
        "  return importlib.import_module('tunix.sft.utils')\n",
        "tunix.perf",
    )
    self.assertEqual(imported, {"jax", "tunix", "tunix.rl"})
    self.assertEqual(dynamic, ["importlib.import_module('tunix.sft.utils')"])


if __name__ == "__main__":
  absltest.main()
