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
import importlib
import importlib.util
import inspect
import pickle
import sys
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

# ML frameworks that `tunix.perf.metrics` does not import.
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
# The Tunix packages above `tunix.perf`. They register their own reducers.
_TRAINER_PACKAGES = ("tunix.sft", "tunix.rl")
# A module that registers a reducer and a weighted metric type on import.
_REGISTERING_MODULE = """
from tunix.perf import metrics_reduction


def reducer(values):
  return max(values)


class Metric:
  pass


metrics_reduction.register_reducer("reimported", reducer)
metrics_reduction.register_weighted_metric_type("reimported", Metric)
"""


class _Processes:
  """Simulates JAX processes, one thread each, for a collective under test.

  The fake `process_allgather` blocks until every simulated process passed
  its array, then returns all of them stacked in process order, like the real
  collective.
  """

  def __init__(self, num_processes: int, timeout: float = 60):
    self.num_processes = num_processes
    self.gathered = []  # (process, array) of every process_allgather call.
    self._barrier = threading.Barrier(num_processes, timeout=timeout)
    self._inputs = [None] * num_processes
    self._local = threading.local()

  def _allgather(self, x, tiled=False):
    x = np.asarray(x)
    index = self._local.index
    self.gathered.append((index, x))
    self._inputs[index] = x
    self._barrier.wait()
    out = np.concatenate(self._inputs) if tiled else np.stack(self._inputs)
    self._barrier.wait()  # Nobody overwrites an input before all read it.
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
    """Runs `reduce_metrics_across_processes` and returns each process's error.

    Does not abort the barrier on exceptions, so a process that crashes before
    reaching `process_allgather` would cause healthy peers to hit the barrier
    timeout (`threading.BrokenBarrierError`).

    Args:
      per_process: Per-process buffered metrics mappings, one per process.

    Returns:
      List of raised exceptions (or None) indexed by process.
    """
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


class _MaxRatio:
  """A weighted metric type with a custom reduction: the largest ratio."""

  def __init__(self, unreduced_sum, denominator, eps=None, min_denom=None):
    self.unreduced_sum = unreduced_sum
    self.denominator = denominator
    self.eps = eps
    self.min_denom = min_denom

  @classmethod
  def reduce(cls, values):
    return max(float(v.unreduced_sum / v.denominator) for v in values)


class ReduceMetricsAcrossProcessesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(metrics_reduction._REDUCERS))
    self.enter_context(mock.patch.dict(metrics_reduction._WEIGHTED_TYPES))

  @parameterized.parameters(
      np.mean, np.min, np.max, np.sum, np.std, np.nanmean, np.nanstd
  )
  def test_per_example_values_of_uneven_and_empty_shards(self, op):
    # Process 0 has no valid items (empty array), the others differ in size.
    shards = [np.array([]), np.array([1.0, 3.0]), np.array([2.0, 6.0, 7.0])]
    results = _Processes(3).reduce([{"m": ([shard], op)} for shard in shards])
    for result in results:
      self.assertIs(result["m"][1], op)
      self.assertAlmostEqual(_apply(*result["m"]), op(np.concatenate(shards)))

  def test_equal_shapes_keep_the_buffered_structure(self):
    results = _Processes(2).reduce(
        [{"m": ([1.0, 2.0], np.mean)}, {"m": ([4.0, 5.0], np.mean)}]
    )
    for result in results:
      self.assertEqual(result["m"][0], [1.0, 2.0, 4.0, 5.0])

  def test_metric_only_some_processes_buffered_is_returned_everywhere(self):
    # Process 0 knows the reducer by its registered name only.
    results = _Processes(3).reduce([
        {},
        {"m": ([np.array([3.0, 5.0])], np.sum)},
        {"m": ([np.array([4.0])], np.sum)},
    ])
    for result in results:
      self.assertIs(result["m"][1], np.sum)
      self.assertEqual(_apply(*result["m"]), 12.0)

  def test_results_are_global_metrics_and_equal_on_every_process(self):
    rng = np.random.default_rng(0)
    per_process = [
        {"m": ([rng.standard_normal(n).astype(np.float32)], np.mean)}
        for n in (3, 5)
    ]
    results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertIsInstance(result, metrics_reduction.GlobalMetrics)
    got = [np.asarray(result["m"][0][0]).tobytes() for result in results]
    self.assertEqual(got[0], got[1])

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
    # Process 0 has no valid tokens (denominator 0).
    shards = [
        sft_utils.WeightedMetric(jnp.float32(0.0), jnp.float32(0.0)),
        sft_utils.WeightedMetric(jnp.float32(6.0), jnp.float32(2.0)),
        sft_utils.WeightedMetric(jnp.float32(30.0), jnp.float32(4.0)),
    ]
    results = _Processes(3).reduce(
        [{"m": ([s], common.global_weighted_mean)} for s in shards]
    )
    for result in results:
      values, op = result["m"]
      self.assertIs(op, common.global_weighted_mean)
      self.assertTrue(
          all(type(v) is sft_utils.WeightedMetric for v in values)  # pylint: disable=unidiomatic-typecheck
      )
      self.assertAlmostEqual(_apply(values, op), 36.0 / 6.0)

  def test_weighted_metric_bounds_travel_with_the_values(self):
    shards = [
        sft_utils.WeightedMetric(np.float32(6.0), np.float32(2.0)),
        sft_utils.WeightedMetric(
            np.float32(30.0), np.float32(4.0), eps=0.5, min_denom=1.0
        ),
    ]
    results = _Processes(2).reduce(
        [{"m": ([s], sft_utils.weighted_metric_mean)} for s in shards]
    )
    values, op = results[0]["m"]
    self.assertEqual(
        [(v.eps, v.min_denom) for v in values], [(None, None), (0.5, 1.0)]
    )
    # Mixed bounds fail in the reducer, as they would on one process.
    with self.assertRaisesRegex(ValueError, "consistent denominator bounds"):
      op(values)

  def test_pearson_metric_of_the_union(self):
    rng = np.random.default_rng(0)
    x = rng.normal(size=9).astype(np.float32)
    y = (0.5 * x + rng.normal(size=9)).astype(np.float32)
    # Process 0 has no valid tokens; the others hold 4 and 5 of them.
    shards = [_pearson(x[:0], y[:0]), _pearson(x[:4], y[:4])]
    shards.append(_pearson(x[4:], y[4:]))
    results = _Processes(3).reduce(
        [{"m": ([s], sft_utils.weighted_metric_mean)} for s in shards]
    )
    values, _ = results[0]["m"]
    self.assertTrue(all(type(v) is common.PearsonMetric for v in values))  # pylint: disable=unidiomatic-typecheck
    self.assertAlmostEqual(
        _apply(*results[0]["m"]), np.corrcoef(x, y)[0, 1], places=5
    )

  def test_jax_and_bfloat16_values_keep_their_dtype(self):
    results = _Processes(2).reduce([
        {"m": ([jnp.arange(3, dtype=jnp.bfloat16)], np.max)},
        {"m": ([np.arange(2).astype(jnp.bfloat16)], np.max)},
    ])
    (values,) = results[1]["m"][0]
    self.assertEqual(values.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(values, [0, 1, 2, 0, 1])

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
        "not logging metric m on any process: its values could not be sent"
        " from process(es) [1]",
        "\n".join(logs.output),
    )

  def test_unregistered_reducer_is_dropped_with_a_warning(self):
    p90 = lambda values: np.percentile(values, 90)
    per_process = [{"m": ([np.arange(5.0)], p90)}, {"m": ([5.0], p90)}]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertNotIn("m", result)
    log = "\n".join(logs.output)
    self.assertIn("its reducer", log)
    self.assertIn("<lambda> is not registered on process(es) [0, 1]", log)
    self.assertIn("tunix.perf.metrics_reduction.register_reducer", log)
    # Registered, it is reduced like any other.
    metrics_reduction.register_reducer("p90", p90)
    results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertIs(result["m"][1], p90)
      self.assertEqual(_apply(*result["m"]), np.percentile(np.arange(6.0), 90))

  def test_unregistered_reducer_of_one_process_is_dropped_everywhere(self):
    # Process 0 (which logs) does not buffer the metric and could not reduce
    # it, so no process logs it and process 0 warns.
    per_process = [
        {"ok": ([1.0], np.mean)},
        {"m": ([2.0], lambda v: np.max(v)), "ok": ([3.0], np.mean)},
    ]
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertEqual(list(result), ["ok"])
    self.assertIn("not registered on process(es) [1]", "\n".join(logs.output))

  def test_reducer_that_differs_across_processes_is_dropped(self):
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(
          [{"m": ([1.0], np.mean)}, {"m": ([2.0], np.max)}]
      )
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn(
        "its reducer differs across processes: {'mean': [0], 'max': [1]}",
        "\n".join(logs.output),
    )

  def test_reducer_unknown_to_some_process_is_dropped(self):
    payloads = [
        metrics_reduction._Payload(
            {"m": (metrics_reduction._SENT, "p90", [["a", "float64", []]], 0)},
            frozenset(reducers),
            frozenset(),
            memoryview(np.zeros(1).tobytes()),
        )
        for reducers in (["p90", "mean"], ["mean"])
    ]
    reason = metrics_reduction._drop_reason(
        [(0, payloads[0].metrics["m"])], payloads
    )
    self.assertEqual(
        reason, "its reducer p90 is not registered on process(es) [1]"
    )

  def test_metric_already_global_on_every_process_is_kept(self):
    per_process = [{"m": ([_spanning()], np.mean)} for _ in range(2)]
    per_process.append({})
    results = _Processes(3).reduce(per_process)
    for result, buffered in zip(results, per_process):
      # Not merged: every process keeps the global value it buffered.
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
    with mock.patch.object(
        metrics_reduction, "_pack", wraps=metrics_reduction._pack
    ) as pack:
      results = _Processes(2).reduce(per_process)
    for result, buffered in zip(results, per_process):
      self.assertIs(result["prompts"], buffered["prompts"])
      self.assertEqual(list(result), ["prompts", "m"])
    for call in pack.call_args_list:
      self.assertEqual([e[0] for e in call.args[0]["metrics"]], ["m"])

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
    self.assertEqual(_apply(*results[0]["m"]), 0.4)
    self.assertEqual(
        {array.dtype for _, array in processes.gathered},
        {np.dtype(np.int32), np.dtype(np.uint8)},
    )

  def test_payload_accepts_numeric_dtypes_only(self):
    for dtype in ("object", "<U3", "V8", "datetime64[s]", 3):
      with self.subTest(dtype=dtype):
        with self.assertRaisesRegex(ValueError, "Non-numeric dtype"):
          metrics_reduction._wire_array_spec([dtype, [2]])
    with self.assertRaisesRegex(ValueError, "Bad shape"):
      metrics_reduction._wire_array_spec(["float32", [-1]])
    payload = metrics_reduction._pack(
        {
            "metrics": [
                ["m", metrics_reduction._SENT, "mean", [["a", "float32", [2]]]]
            ],
            "reducers": ["mean"],
            "weighted_types": [],
            "error": None,
        },
        [np.zeros(1, np.float32)],  # 4 bytes, not 8.
    )
    with self.assertRaisesRegex(ValueError, "holds 4 bytes of values, not 8"):
      metrics_reduction._Payload.parse(payload)
    missing_error = metrics_reduction._pack(
        {"metrics": [], "reducers": [], "weighted_types": []},
        [],
    )
    with self.assertRaises(KeyError):
      metrics_reduction._Payload.parse(missing_error)

  def test_one_real_process(self):
    buffered = {"m": ([np.arange(3.0), 4.0], np.max), "s": (["x"], None)}
    result = metrics_reduction.reduce_metrics_across_processes(buffered)
    self.assertIsInstance(result, metrics_reduction.GlobalMetrics)
    self.assertEqual(list(result), ["m", "s"])
    self.assertEqual(_apply(*result["m"]), 4.0)

  def test_register_reducer(self):
    def reducer(values):
      return np.max(values)

    metrics_reduction.register_reducer("custom", reducer)
    # The same pair again.
    metrics_reduction.register_reducer("custom", reducer)
    with self.assertRaisesRegex(ValueError, "already registered for"):
      metrics_reduction.register_reducer("custom", np.min)
    with self.assertRaisesRegex(ValueError, "already registered as 'custom'"):
      metrics_reduction.register_reducer("other", reducer)
    with self.assertRaisesRegex(ValueError, "already registered as 'mean'"):
      metrics_reduction.register_reducer("average", np.mean)
    with self.assertRaisesRegex(ValueError, "non-empty string"):
      metrics_reduction.register_reducer("", np.median)
    with self.assertRaises(TypeError):
      metrics_reduction.register_reducer("median", "np.median")
    # Lambdas only match themselves, whatever their qualified names.
    p50 = lambda values: np.percentile(values, 50)
    other_p50 = lambda values: np.percentile(values, 50)
    metrics_reduction.register_reducer("p50", p50)
    with self.assertRaisesRegex(ValueError, "already registered for"):
      metrics_reduction.register_reducer("p50", other_p50)
    self.assertIs(metrics_reduction._REDUCERS["nanstd"], np.nanstd)

  def test_register_weighted_metric_type(self):
    metrics_reduction.register_weighted_metric_type("max_ratio", _MaxRatio)
    # The same pair again.
    metrics_reduction.register_weighted_metric_type("max_ratio", _MaxRatio)
    with self.assertRaisesRegex(ValueError, "already registered for"):
      metrics_reduction.register_weighted_metric_type(
          "max_ratio", sft_utils.WeightedMetric
      )
    with self.assertRaisesRegex(
        ValueError, "already registered as 'max_ratio'"
    ):
      metrics_reduction.register_weighted_metric_type("other", _MaxRatio)
    with self.assertRaisesRegex(ValueError, "already registered as 'pearson'"):
      metrics_reduction.register_weighted_metric_type(
          "corr", common.PearsonMetric
      )
    with self.assertRaisesRegex(ValueError, "non-empty string"):
      metrics_reduction.register_weighted_metric_type("", _MaxRatio)
    with self.assertRaises(TypeError):
      metrics_reduction.register_weighted_metric_type(
          "instance", _MaxRatio(1.0, 1.0)
      )

  def test_registered_weighted_metric_type_is_rebuilt_on_every_process(self):
    shards = [
        _MaxRatio(np.float32(3.0), np.float32(2.0)),
        _MaxRatio(np.float32(8.0), np.float32(2.0)),
    ]
    per_process = [{"m": ([s], sft_utils.weighted_metric_mean)} for s in shards]
    # A type with a custom `reduce` cannot be sent unless it is registered.
    with self.assertLogs(level="WARNING") as logs:
      results = _Processes(2).reduce(per_process)
    for result in results:
      self.assertNotIn("m", result)
    self.assertIn(
        "its values could not be sent from process(es) [0, 1]",
        "\n".join(logs.output),
    )
    metrics_reduction.register_weighted_metric_type("max_ratio", _MaxRatio)
    results = _Processes(2).reduce(per_process)
    for result in results:
      values, op = result["m"]
      self.assertTrue(all(type(v) is _MaxRatio for v in values))  # pylint: disable=unidiomatic-typecheck
      self.assertEqual(_apply(values, op), 4.0)

  def test_reimporting_a_registering_module_changes_nothing(self):
    tmp_dir = self.create_tempdir()
    tmp_dir.create_file("registers_metrics.py", content=_REGISTERING_MODULE)
    self.enter_context(
        mock.patch.object(sys, "path", [tmp_dir.full_path, *sys.path])
    )
    self.enter_context(mock.patch.dict(sys.modules))
    first = importlib.import_module("registers_metrics")
    del sys.modules["registers_metrics"]
    # Defines and registers the reducer and the type again, as new objects.
    second = importlib.import_module("registers_metrics")
    self.assertIsNot(second.reducer, first.reducer)
    self.assertIsNot(second.Metric, first.Metric)
    self.assertIs(metrics_reduction._REDUCERS["reimported"], first.reducer)
    self.assertIs(metrics_reduction._WEIGHTED_TYPES["reimported"], first.Metric)
    # Another definition under a registered name still fails.
    with self.assertRaisesRegex(ValueError, "already registered for"):
      metrics_reduction.register_reducer("reimported", np.median)
    with self.assertRaisesRegex(ValueError, "already registered for"):
      metrics_reduction.register_weighted_metric_type("reimported", _MaxRatio)

  def test_sft_and_rl_modules_register_their_reducers_and_types(self):
    # `metrics_reduction` imports neither module: importing them registered
    # these.
    for name, reducer in (
        ("weighted_mean", sft_utils.weighted_metric_mean),
        ("global_weighted_mean", common.global_weighted_mean),
        ("mean_of_means", common.mean_of_means),
    ):
      self.assertIs(metrics_reduction._REDUCERS[name], reducer)
    for tag, cls in (
        ("weighted", sft_utils.WeightedMetric),
        ("pearson", common.PearsonMetric),
    ):
      self.assertIs(metrics_reduction._WEIGHTED_TYPES[tag], cls)

  def test_device_get_runtime_error_propagates_across_processes(self):
    # 1-process propagation.
    boom = OSError("device lost")
    with mock.patch.object(
        jax, "device_get", side_effect=boom, autospec=True
    ):
      with self.assertRaises(OSError) as ctx:
        metrics_reduction.reduce_metrics_across_processes(
            {"loss": ([1.0], np.mean)}
        )
    self.assertIs(ctx.exception, boom)

    # 2-process propagation: process 1 fails in device_get; process 0 must
    # still complete the collective and raise a RuntimeError instead of hanging.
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
            "_allgather_bytes",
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
  """What the module with `source` imports, anywhere in its code.

  Args:
    source: The source code of a module.
    package: The module's package, to resolve relative imports.

  Returns:
    The imported modules, plus `module.name` for each `from module import
    name`, and the source of every call that imports a module by name
    (`importlib.import_module`, `__import__`).
  """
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
