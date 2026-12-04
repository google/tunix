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

"""Calibrated per-host prompt shards (`prompt_sharding="calibrated"`).

With `HostLocalRolloutConfig(prompt_sharding="calibrated")`, every process of
the per-host learner rolls out the prompt groups that the `per_host_routing`
planner assigns to it. Each process plans on its own copy of the global batch,
so the shards must partition the batch exactly on every process. When the
planner cannot use the calibration, or fails, the shards must be the
length-balanced ones, and the other `prompt_sharding` values must not route at
all.
"""

# pylint: disable=protected-access

import json
import os
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import multihost_utils
import numpy as np
from tunix.common import configs
from tunix.rl import algorithm_config as algo_config_lib
from tunix.rl import per_host_routing
from tunix.rl import rl_learner

# Prompts of different lengths (in characters).
_TEXT = ["p%d " % i + "x" * k for i, k in enumerate((5, 1, 9, 3, 7, 2, 8, 4))]


class _Config(algo_config_lib.AlgorithmConfig):
  pass


class _Learner(rl_learner.RLLearner[_Config]):
  """Implements the abstract methods; the tests only shard batches."""

  generations = 4

  def _generate_and_compute_advantage(self, training_input, mode):
    raise NotImplementedError

  def _compute_trajectory_ids(self, example, steps):
    raise NotImplementedError

  def _num_iterations(self):
    return 1

  def _num_generations(self):
    return self.generations


def _batch(prompts):
  rows = len(prompts)
  return {
      "prompts": prompts,
      "answer": [f"answer {i}" for i in range(rows)],
      "row": np.arange(rows),
      "features": np.arange(2 * rows).reshape(rows, 2),
      # Not batch-aligned: passed through to every process.
      "options": {"temperature": 1.0},
  }


def _long_prompts(count, tag):
  """Prompts of 1000 characters: 250 tokens at 0.25 tokens per character."""
  return [(f"{tag} {i} " + "y" * 1000)[:1000] for i in range(count)]


def _calibration(history, **overrides):
  """A small synthetic G=4 calibration with decode-dominated cost."""
  cal = {
      "G": 4,
      "x_range": [100, 1000],
      "dbins": [200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
      "dhat_bin": [1000.0 + 500.0 * b for b in range(8)],
      "rhat_bin": [0.05 * (b + 1) for b in range(8)],
      "dhat_ood": 6000.0,
      "rhat_ood": 0.6,
      "ood_margin": 0.1,
      "ood_batch_frac_max": 0.25,
      "nohist_frac_max": 0.5,
      "kappa": 0.5,
      "history": history,
      "tokens_per_char": 0.25,
      "d_reliable": True,
      "kappa_prefill": 1.0,
      "scale": {"p": 2000.0, "d": 10000.0, "r": 0.2, "t": 12000.0},
      "weight": {"p": 0.2, "d": 0.8, "r": 0.5, "t": 1.0},
  }
  cal.update(overrides)
  return cal


def _history(prompts, decode_tokens):
  """History entries [n, mean decode tokens, cap rate] keyed by prompt."""
  return {
      per_host_routing.prompt_key(p): [8, float(d), 0.0]
      for p, d in zip(prompts, decode_tokens)
  }


def _sharding(prompt_sharding, **routing):
  """A `HostLocalRolloutConfig` with this prompt sharding and routing."""
  return configs.HostLocalRolloutConfig(
      prompt_sharding=prompt_sharding,
      routing=configs.PerHostRoutingConfig(**routing),
  )


def _calibrated(path, seed=0):
  """`prompt_sharding="calibrated"` with the calibration at `path`."""
  return _sharding("calibrated", calibration_path=path, seed=seed)


def _lengths(prompts):
  """Prompt lengths as the length-balanced shard sees them."""
  lengths = []
  for prompt in prompts:
    try:
      lengths.append(len(prompt))
    except TypeError:
      lengths.append(0)
  return lengths


class _RoutingTestCase(parameterized.TestCase):
  """Runs every process's `_shard_batch_for_process` in this process."""

  def setUp(self):
    super().setUp()
    # The cross-process check is a collective; record its input instead.
    self.assert_equal = self.enter_context(
        mock.patch.object(multihost_utils, "assert_equal")
    )

  def _write_calibration(self, cal):
    return self.create_tempfile(content=json.dumps(cal)).full_path

  def _route(self, batches, process_count, host_local_rollout, generations=4):
    """Per process (one learner each), its shard of every batch in turn."""
    cluster_config = types.SimpleNamespace(
        host_local_rollout=host_local_rollout
    )
    out = []
    for process_index in range(process_count):
      learner = object.__new__(_Learner)
      learner.generations = generations
      learner.rl_engine = types.SimpleNamespace(cluster_config=cluster_config)
      with (
          mock.patch.object(jax, "process_count", return_value=process_count),
          mock.patch.object(jax, "process_index", return_value=process_index),
      ):
        out.append([learner._shard_batch_for_process(b) for b in batches])
    return out

  def _rows(self, prompts, process_count, host_local_rollout, generations=4):
    """Per process, the rows of its shard of `prompts`."""
    shards = self._route(
        [_batch(prompts)], process_count, host_local_rollout, generations
    )
    return [shard[0]["row"].tolist() for shard in shards]

  def assertIsShardOf(self, shards, batch, rows):
    """Every batch-aligned column of `shards` holds exactly `rows`."""
    for shard, want in zip(shards, rows):
      self.assertEqual(shard["prompts"], [batch["prompts"][i] for i in want])
      self.assertEqual(shard["answer"], [batch["answer"][i] for i in want])
      np.testing.assert_array_equal(shard["row"], want)
      np.testing.assert_array_equal(shard["features"], batch["features"][want])
      self.assertIs(shard["options"], batch["options"])

  def assertIsPartition(self, rows, num_rows):
    """Every row on exactly one process, equally many on each."""
    flat = [r for shard in rows for r in shard]
    self.assertCountEqual(flat, range(num_rows))
    self.assertLen({len(shard) for shard in rows}, 1)
    for shard in rows:
      self.assertEqual(shard, sorted(shard))


class OtherShardingsTest(_RoutingTestCase):

  @parameterized.named_parameters(
      ("stride", "stride"),
      ("length_balanced", "length_balanced"),
      ("no_host_local_rollout", None),
  )
  def test_only_calibrated_routes(self, prompt_sharding):
    host_local_rollout = None
    if prompt_sharding is not None:
      # Routing settings alone do not turn routing on.
      host_local_rollout = _sharding(
          prompt_sharding,
          calibration_path="/nonexistent/calibration.json",
          seed=3,
      )
    batch = _batch(_TEXT)
    with (
        mock.patch.object(per_host_routing, "route_indices") as route,
        mock.patch.object(per_host_routing, "load_calibration") as load,
        mock.patch.object(_Learner, "_num_generations") as generations,
    ):
      shards = [s[0] for s in self._route([batch], 2, host_local_rollout)]
    if prompt_sharding == "length_balanced":
      want = rl_learner.balanced_shard_indices(_lengths(_TEXT), 2)
    else:
      want = [list(range(8))[p::2] for p in range(2)]
    self.assertIsShardOf(shards, batch, want)
    # No planner, no calibration and no cross-process check.
    route.assert_not_called()
    load.assert_not_called()
    generations.assert_not_called()
    self.assert_equal.assert_not_called()

  def test_the_removed_env_vars_are_ignored(self):
    path = self._write_calibration(_calibration({}))
    env = {
        "TUNIX_PER_HOST_ROUTING": "calibrated",
        "TUNIX_PER_HOST_ROUTING_CALIBRATION": path,
        "TUNIX_PER_HOST_ROUTING_SEED": "3",
        "TUNIX_PER_HOST_BALANCED_SHARD": "1",
    }
    with (
        mock.patch.dict(os.environ, env),
        mock.patch.object(per_host_routing, "route_indices") as route,
    ):
      rows = self._rows(_TEXT, 2, configs.HostLocalRolloutConfig())
    self.assertEqual(rows, [list(range(8))[p::2] for p in range(2)])
    route.assert_not_called()
    self.assert_equal.assert_not_called()


class CalibratedShardTest(_RoutingTestCase):

  @parameterized.product(
      prompt_sharding=("stride", "length_balanced", "calibrated"),
      process_count=(1, 2, 3, 4, 6),
  )
  def test_every_sharding_partitions_the_batch(
      self, prompt_sharding, process_count
  ):
    prompts = _long_prompts(12, "a")
    cal = _calibration(_history(prompts, range(100, 1300, 100)))
    batch = _batch(prompts)
    host_local_rollout = _sharding(
        prompt_sharding, calibration_path=self._write_calibration(cal)
    )
    shards = [
        s[0] for s in self._route([batch], process_count, host_local_rollout)
    ]
    rows = [shard["row"].tolist() for shard in shards]
    self.assertIsPartition(rows, len(prompts))
    self.assertIsShardOf(shards, batch, rows)

  def test_calibrated_is_the_planners_partition(self):
    prompts = _long_prompts(8, "a")
    # Rows 0 and 3 decode far longer than the others. All prompts have the
    # same length, so the balanced shard deals them in row order and puts
    # both on process 0; the calibrated plan splits them.
    decode = [4000, 100, 100, 4000, 100, 100, 100, 100]
    path = self._write_calibration(_calibration(_history(prompts, decode)))
    rows = self._rows(prompts, 2, _calibrated(path, seed=7))
    want, plan = per_host_routing.route_indices(
        prompts, 2, 4, per_host_routing.load_calibration(path), 7, "calibrated"
    )
    self.assertEqual(plan.policy_used, "calibrated")
    self.assertEqual(rows, want)
    self.assertIsPartition(rows, 8)
    self.assertNotEqual(rows[0].count(0) + rows[0].count(3), 2)
    self.assertEqual(
        rl_learner.balanced_shard_indices([1000] * 8, 2),
        [[0, 3, 4, 7], [1, 2, 5, 6]],
    )

  def test_seed_is_passed_to_the_planner(self):
    prompts = _long_prompts(8, "a")
    path = self._write_calibration(_calibration(_history(prompts, [500] * 8)))
    cal = per_host_routing.load_calibration(path)
    for seed in range(4):
      want, plan = per_host_routing.route_indices(
          prompts, 2, 4, cal, seed, "calibrated"
      )
      self.assertEqual(plan.policy_used, "calibrated")
      self.assertEqual(
          self._rows(prompts, 2, _calibrated(path, seed=seed)), want
      )

  @parameterized.named_parameters(
      ("text", _TEXT, 2),
      ("text_four_processes", [str(i) * (i % 5 + 1) for i in range(16)], 4),
      ("token_ids", [list(range(k)) for k in (3, 6, 1, 4, 2, 5)], 3),
      ("repeated_prompts", ["a", "bbb", "a", "cc", "bbb", "a"], 2),
      ("prompts_without_len", [None, "aaaa", None, "bb"], 2),
      ("one_process", ["a", "bb", "ccc"], 1),
      ("many_rows", ["z" * k for k in range(1, 97)], 8),
  )
  def test_planner_fallback_is_the_length_balanced_shard(
      self, prompts, process_count
  ):
    # None of these prompts has history in the calibration, so the planner
    # falls back to its balanced policy: exactly the length-balanced shard.
    path = self._write_calibration(_calibration({}))
    want = rl_learner.balanced_shard_indices(_lengths(prompts), process_count)
    self.assertEqual(
        self._rows(prompts, process_count, _calibrated(path)), want
    )
    self.assertEqual(
        self._rows(prompts, process_count, _sharding("length_balanced")), want
    )

  def test_generations_mismatch_falls_back_to_balanced(self):
    # The planner gets `_num_generations()`, here 8 against a G=4
    # calibration.
    prompts = _long_prompts(8, "a")
    decode = [4000, 100, 100, 4000, 100, 100, 100, 100]
    path = self._write_calibration(_calibration(_history(prompts, decode)))
    self.assertEqual(
        self._rows(prompts, 2, _calibrated(path), generations=8),
        rl_learner.balanced_shard_indices([1000] * 8, 2),
    )
    self.assertNotEqual(
        self._rows(prompts, 2, _calibrated(path), generations=4),
        rl_learner.balanced_shard_indices([1000] * 8, 2),
    )

  def test_prompts_without_history_fall_back_to_balanced(self):
    known = _long_prompts(8, "a")
    path = self._write_calibration(_calibration(_history(known, [500] * 8)))
    prompts = ["b" * k for k in (900, 500, 1300, 700, 1100, 600, 1200, 800)]
    self.assertEqual(
        self._rows(prompts, 2, _calibrated(path)),
        rl_learner.balanced_shard_indices([len(p) for p in prompts], 2),
    )

  @parameterized.parameters("stride", "length_balanced", "calibrated")
  def test_uneven_batch_still_raises(self, prompt_sharding):
    path = self._write_calibration(_calibration({}))
    with self.assertRaisesRegex(ValueError, "not divisible"):
      self._route(
          [_batch(["a", "bb", "ccc"])],
          2,
          _sharding(prompt_sharding, calibration_path=path),
      )


class CalibrationTest(_RoutingTestCase):

  def _balanced_rows(self, prompts, host_local_rollout):
    want = rl_learner.balanced_shard_indices([len(p) for p in prompts], 2)
    with mock.patch.object(rl_learner.logging, "warning") as warning:
      self.assertEqual(self._rows(prompts, 2, host_local_rollout), want)
    return warning

  @parameterized.named_parameters(
      ("missing_file", None),
      ("not_json", "{"),
      ("missing_keys", json.dumps({"G": 4})),
      ("not_a_mapping", json.dumps([1, 2])),
  )
  def test_unusable_calibration_falls_back_to_balanced(self, content):
    if content is None:
      path = os.path.join(self.create_tempdir().full_path, "missing.json")
    else:
      path = self.create_tempfile(content=content).full_path
    warning = self._balanced_rows(_TEXT, _calibrated(path))
    # Once per process.
    self.assertLen(warning.call_args_list, 2)
    self.assertIn(path, warning.call_args.args)

  def test_unreliable_calibration_falls_back_to_balanced(self):
    prompts = _long_prompts(8, "a")
    decode = [4000, 100, 100, 4000, 100, 100, 100, 100]
    cal = _calibration(_history(prompts, decode), d_reliable=False)
    self.assertEqual(
        self._rows(prompts, 2, _calibrated(self._write_calibration(cal))),
        rl_learner.balanced_shard_indices([1000] * 8, 2),
    )

  def test_calibration_is_loaded_once_per_process(self):
    prompts = _long_prompts(8, "a")
    path = self._write_calibration(_calibration(_history(prompts, [500] * 8)))
    batches = [_batch(prompts), _batch(prompts[::-1]), _batch(prompts)]
    with mock.patch.object(
        per_host_routing,
        "load_calibration",
        wraps=per_host_routing.load_calibration,
    ) as load:
      self._route(batches, 2, _calibrated(path))
    self.assertEqual(load.call_args_list, [mock.call(path)] * 2)


class ProcessAgreementTest(_RoutingTestCase):

  def _fingerprints(self, host_local_rollout, process_count=2, batches=3):
    """Per process, the words it passed to the cross-process check."""
    self.assert_equal.reset_mock()
    self._route(
        [_batch(_long_prompts(12, "a"))] * batches,
        process_count,
        host_local_rollout,
    )
    # Once per process, on its first batch.
    self.assertEqual(self.assert_equal.call_count, process_count)
    out = []
    for call in self.assert_equal.call_args_list:
      (words,) = call.args
      self.assertEqual(words.dtype, np.uint32)
      self.assertEqual(words.shape, (4,))
      out.append(words.tolist())
    return out

  def test_every_process_checks_the_same_settings_once(self):
    path = self._write_calibration(_calibration({}))
    fingerprints = self._fingerprints(
        _calibrated(path, seed=3), process_count=3
    )
    self.assertEqual(fingerprints, [fingerprints[0]] * 3)
    message = self.assert_equal.call_args.kwargs["fail_message"]
    self.assertIn("routing.seed=3", message)
    sha16 = per_host_routing.load_calibration(path)["sha16"]
    self.assertIn(sha16, message)

  def test_the_check_covers_seed_and_calibration(self):
    path = self._write_calibration(_calibration({}))
    other = self._write_calibration(_calibration({}, kappa=0.75))
    missing = os.path.join(self.create_tempdir().full_path, "missing.json")
    variants = [
        _calibrated(path),
        _calibrated(path, seed=1),
        _calibrated(other),
        _calibrated(missing),  # No usable calibration.
    ]
    fingerprints = [self._fingerprints(v)[0] for v in variants]
    self.assertLen({tuple(f) for f in fingerprints}, len(variants))

  def test_the_check_hashes_the_calibration_content(self):
    # Two different calibrations that declare the same sha16 must not pass
    # the check; a declared sha16 alone does not change the content hash.
    declared = {"sha16": "0123456789abcdef"}
    files = (
        self._write_calibration(_calibration({}, **declared)),
        self._write_calibration(_calibration({}, kappa=0.75, **declared)),
        self._write_calibration(_calibration({})),
    )
    fingerprints = [self._fingerprints(_calibrated(p))[0] for p in files]
    self.assertNotEqual(fingerprints[0], fingerprints[1])
    self.assertEqual(fingerprints[0], fingerprints[2])

  def test_disagreeing_processes_raise(self):
    self.assert_equal.side_effect = AssertionError("processes differ")
    path = self._write_calibration(_calibration({}))
    with self.assertRaisesRegex(AssertionError, "processes differ"):
      self._route([_batch(_TEXT)], 2, _calibrated(path))


class MalformedBatchTest(_RoutingTestCase):

  @parameterized.product(
      prompt_sharding=("stride", "length_balanced", "calibrated"),
      batch=("no_prompts", "not_a_dict"),
  )
  def test_malformed_batch_gets_the_shard_error(self, prompt_sharding, batch):
    path = self._write_calibration(_calibration({}))
    bad = {"answer": ["a", "b"]} if batch == "no_prompts" else ["a", "b"]
    with self.assertRaisesRegex(ValueError, "must be a dict with 'prompts'"):
      self._route([bad], 2, _sharding(prompt_sharding, calibration_path=path))


class FailClosedTest(_RoutingTestCase):

  def test_routing_errors_give_the_length_balanced_shard(self):
    path = self._write_calibration(_calibration({}))
    batch = _batch(_TEXT)
    with (
        mock.patch.object(
            per_host_routing,
            "route_indices",
            side_effect=RuntimeError("planner bug"),
        ),
        mock.patch.object(rl_learner.logging, "log_every_n") as log,
    ):
      shards = [s[0] for s in self._route([batch, batch], 2, _calibrated(path))]
    want = rl_learner.balanced_shard_indices(_lengths(_TEXT), 2)
    self.assertIsShardOf(shards, batch, want)
    self.assertEqual(log.call_count, 4)  # Every process, every batch.
    level, message, n, *args = log.call_args.args
    self.assertEqual(level, rl_learner.logging.WARNING)
    self.assertIn("calibrated", message)
    self.assertIn("failed", message)
    self.assertGreater(n, 1)
    self.assertIn("planner bug", repr(args))


class LoggingTest(_RoutingTestCase):

  def test_info_only_when_the_policy_used_changes(self):
    known = _long_prompts(8, "a")
    unknown = _long_prompts(8, "b")
    path = self._write_calibration(_calibration(_history(known, [500] * 8)))
    batches = [_batch(p) for p in (known, known, unknown, unknown, known)]
    with mock.patch.object(rl_learner.logging, "log") as log:
      self._route(batches, 1, _calibrated(path))
    routed = [
        c.args for c in log.call_args_list if "shard (fallbacks" in c.args[1]
    ]
    self.assertEqual(
        [(args[0], args[2]) for args in routed],
        [
            (rl_learner.logging.INFO, "calibrated"),
            (rl_learner.logging.DEBUG, "calibrated"),
            (rl_learner.logging.INFO, "balanced"),
            (rl_learner.logging.DEBUG, "balanced"),
            (rl_learner.logging.INFO, "calibrated"),
        ],
    )
    self.assertEqual(routed[0][3], "none")
    self.assertIn("calibrated->balanced", routed[2][3])

  def test_info_when_the_fallback_reason_changes(self):
    known = _long_prompts(8, "a")
    too_long = [p * 6 for p in known]  # 1500 tokens: out of the size range.
    path = self._write_calibration(
        _calibration(_history(known + too_long, [500] * 16))
    )
    unknown = _long_prompts(8, "b")
    mostly_unknown = _long_prompts(7, "c") + known[:1]
    batches = [_batch(p) for p in (unknown, mostly_unknown, too_long, too_long)]
    with mock.patch.object(rl_learner.logging, "log") as log:
      self._route(batches, 1, _calibrated(path))
    routed = [
        c.args for c in log.call_args_list if "shard (fallbacks" in c.args[1]
    ]
    info, debug = rl_learner.logging.INFO, rl_learner.logging.DEBUG
    # Same transition, new reason: INFO; only the counts differ: DEBUG.
    self.assertEqual([args[0] for args in routed], [info, debug, info, debug])
    self.assertEqual({args[2] for args in routed}, {"balanced"})
    self.assertIn("8/8 groups have no calibration history", routed[0][3])
    self.assertIn("7/8 groups have no calibration history", routed[1][3])
    self.assertIn("out of the calibrated size range", routed[2][3])


if __name__ == "__main__":
  absltest.main()
