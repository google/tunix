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

"""Tests for the per-host routing calibration builder and recorder."""

# pylint: disable=protected-access

import contextlib
import dataclasses
import functools
import io
import itertools
import json
import os
import tempfile
import types
from unittest import mock

from absl.testing import absltest
import jax.numpy as jnp
import numpy as np
from tunix.common import configs
from tunix.rl import per_host_routing
from tunix.rl import per_host_routing_calibration as calib
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.grpo import grpo_learner
from tunix.rl.rollout import base_rollout

Observation = calib.Observation


def _prompts(num_prompts, seed):
  rng = np.random.default_rng(seed)
  return [
      f"question {i}: " + "w" * int(rng.integers(20, 400))
      for i in range(num_prompts)
  ]


def _observations(
    num_runs,
    num_prompts=64,
    groups_per_step=32,
    g=4,
    max_tokens=256,
    seed=0,
    size_slope=0.3,
    prompt_effect=40.0,
    noise=10.0,
):
  """Synthetic runs over one prompt set; each run visits every prompt once.

  A prompt's mean completion length grows with its size (`size_slope` tokens
  per char) and has its own effect of standard deviation `prompt_effect`; it
  stays 15 tokens below 256 so that only some completions of a group reach a
  cap of 256 and trajectories stay distinct. Completions add `noise`.

  Args:
    num_runs: Number of runs.
    num_prompts: Number of distinct prompts.
    groups_per_step: Prompt groups per step (batch).
    g: Completions per group.
    max_tokens: Completion cap.
    seed: RNG seed.
    size_slope: Mean completion tokens per prompt char.
    prompt_effect: Standard deviation of the per-prompt effect.
    noise: Standard deviation of a completion around its prompt mean.

  Returns:
    The prompts and the observations in run, step, batch order.
  """
  rng = np.random.default_rng(seed)
  prompts = _prompts(num_prompts, seed)
  mean = [
      min(241.0, 60.0 + size_slope * len(p) + rng.normal(0.0, prompt_effect))
      for p in prompts
  ]
  out = []
  for r in range(num_runs):
    order = rng.permutation(num_prompts)
    for step, start in enumerate(range(0, num_prompts, groups_per_step)):
      for i in order[start : start + groups_per_step]:
        lengths = tuple(
            int(np.clip(rng.normal(mean[i], noise), 1, max_tokens))
            for _ in range(g)
        )
        out.append(
            Observation(
                run=f"run{r}",
                step=step,
                process=int(i) % 2,
                key=per_host_routing.prompt_key(prompts[i]),
                prompt_chars=len(prompts[i]),
                prompt_tokens=len(prompts[i]) // 4 + 3,
                completion_lengths=lengths,
                max_tokens=max_tokens,
            )
        )
  return prompts, out


def _record(obs):
  record = dataclasses.asdict(obs)
  record["completion_lengths"] = list(obs.completion_lengths)
  return record


def _by_key(observations):
  out = {}
  for o in observations:
    out.setdefault(o.key, []).append(o)
  return out


class BuildCalibrationTest(absltest.TestCase):

  def test_keys_and_history(self):
    prompts, obs = _observations(num_runs=3)
    cal = calib.build_calibration(obs)
    keys = {per_host_routing.prompt_key(p) for p in prompts}
    self.assertEqual(set(cal["history"]), keys)
    self.assertEqual(cal["G"], 4)
    self.assertEqual(cal["resp_cap"], 256)
    self.assertEqual(cal["version"], calib.VERSION)
    self.assertEqual(cal["default_policy"], "calibrated")
    for key, group in _by_key(obs).items():
      gmeans = [sum(o.completion_lengths) / 4 for o in group]
      capped = [max(o.completion_lengths) >= 256 for o in group]
      self.assertEqual(
          cal["history"][key],
          [
              len(group),
              round(float(np.mean(gmeans)), 3),
              round(float(np.mean(capped)), 4),
          ],
      )
    self.assertEqual(cal["diagnostics"]["n_prompts"], 64)
    self.assertEqual(cal["diagnostics"]["n_observations"], 3 * 64)
    self.assertEqual(cal["diagnostics"]["runs"], ["run0", "run1", "run2"])
    per_host_routing.check_calibration(cal)

  def test_size_estimate_bins_and_ood(self):
    _, obs = _observations(num_runs=2)
    cal = calib.build_calibration(obs)
    groups = _by_key(obs)
    keys = sorted(groups)
    first = [groups[k][0] for k in keys]
    tpc = float(np.median([o.prompt_tokens / o.prompt_chars for o in first]))
    self.assertEqual(cal["tokens_per_char"], tpc)
    # x is the size estimate the router computes at run time.
    xs = np.array([int(round(o.prompt_chars * tpc)) for o in first], float)
    self.assertEqual(cal["x_range"], [xs.min(), xs.max()])
    edges = [float(np.quantile(np.sort(xs), q / 8)) for q in range(1, 8)]
    self.assertEqual(cal["dbins"], edges)
    means = np.array([
        np.mean([sum(o.completion_lengths) / 4 for o in groups[k]])
        for k in keys
    ])
    caps = np.array([
        np.mean([max(o.completion_lengths) >= 256 for o in groups[k]])
        for k in keys
    ])
    bins = np.array([sum(1 for e in edges if x > e) for x in xs])
    self.assertLen(cal["dhat_bin"], 8)
    for b in range(8):
      self.assertAlmostEqual(cal["dhat_bin"][b], means[bins == b].mean())
      self.assertAlmostEqual(cal["rhat_bin"][b], caps[bins == b].mean())
    self.assertAlmostEqual(cal["dhat_ood"], np.quantile(means, 0.9))
    self.assertAlmostEqual(cal["rhat_ood"], np.quantile(caps, 0.9))
    self.assertAlmostEqual(cal["dhat_global"], means.mean())
    self.assertEqual(cal["ood_margin"], 0.10)
    self.assertEqual(cal["ood_batch_frac_max"], 0.25)
    self.assertEqual(cal["nohist_frac_max"], 0.5)
    self.assertEqual(cal["kappa_prefill"], 1.0)

  def test_kappa_is_empirical_bayes(self):
    _, obs = _observations(num_runs=4)
    cal = calib.build_calibration(obs)
    groups = _by_key(obs)
    gmeans = [
        [sum(o.completion_lengths) / 4 for o in groups[k]]
        for k in sorted(groups)
    ]
    s2w = np.mean([np.var(m, ddof=1) for m in gmeans])
    s2b = np.var([np.mean(m) for m in gmeans], ddof=1) - s2w / 4.0
    self.assertAlmostEqual(cal["kappa"], s2w / s2b)
    self.assertAlmostEqual(cal["diagnostics"]["sigma2_within"], s2w)
    self.assertAlmostEqual(cal["diagnostics"]["sigma2_between"], s2b)
    # Strong prompt effect, little noise: history is very credible.
    self.assertLess(cal["kappa"], 0.2)

  def test_history_counts_trajectories(self):
    # One run; prompt "a" and "b" are rolled out at two steps each.
    def obs(key, step, lengths):
      return Observation(
          run="r0",
          step=step,
          process=0,
          key=key,
          prompt_chars=40,
          prompt_tokens=10,
          completion_lengths=lengths,
          max_tokens=100,
      )

    cal = calib.build_calibration([
        obs("a", 0, (10, 20)),
        obs("b", 0, (30, 30)),
        obs("c", 0, (5, 5)),
        obs("a", 1, (12, 22)),
        obs("b", 1, (50, 70)),
    ])
    self.assertEqual(cal["history"]["a"], [2, 16.0, 0.0])
    self.assertEqual(cal["history"]["b"], [2, 45.0, 0.0])
    self.assertEqual(cal["history"]["c"], [1, 5.0, 0.0])
    # sigma2_between subtracts sigma2_within over the mean number of
    # trajectories per prompt (5 / 3), not of runs.
    s2w = np.mean([np.var([15, 17], ddof=1), np.var([30, 60], ddof=1)])
    s2b = np.var([16, 45, 5], ddof=1) - s2w / (5 / 3)
    self.assertAlmostEqual(cal["diagnostics"]["sigma2_between"], s2b)
    self.assertAlmostEqual(cal["kappa"], s2w / s2b)

  def test_prompt_size_from_the_first_observation(self):
    def obs(key, step, tokens):
      return Observation(
          run="r0",
          step=step,
          process=0,
          key=key,
          prompt_chars=40,
          prompt_tokens=tokens,
          completion_lengths=(step + 1, 9),
          max_tokens=100,
      )

    cal = calib.build_calibration([obs("a", 0, 10), obs("a", 1, 30)])
    self.assertEqual(cal["tokens_per_char"], 0.25)
    self.assertEqual(cal["x_range"], [10.0, 10.0])

  def test_kappa_none_without_repeats(self):
    _, obs = _observations(num_runs=1)
    cal = calib.build_calibration(obs)
    self.assertIsNone(cal["kappa"])
    self.assertIsNone(cal["diagnostics"]["sigma2_within"])

  def test_scales_and_weights(self):
    prompts, obs = _observations(num_runs=2, max_tokens=200)
    cal = calib.build_calibration(obs)
    scale, weight = cal["scale"], cal["weight"]
    self.assertAlmostEqual(scale["t"], scale["p"] + scale["d"])
    self.assertEqual(weight["t"], 1.0)
    self.assertAlmostEqual(weight["p"], scale["p"] / scale["t"])
    self.assertAlmostEqual(weight["d"], scale["d"] / scale["t"])
    self.assertAlmostEqual(weight["p"] + weight["d"], 1.0)
    # The decode scale uses the in-sample prediction: each prompt's size
    # bin mean shrunk towards its own mean with n / (n + kappa).
    kappa = cal["kappa"]
    chars = {per_host_routing.prompt_key(p): len(p) for p in prompts}
    dfull = []
    for key, (n, mean, _) in cal["history"].items():
      x = round(chars[key] * cal["tokens_per_char"])
      prior = cal["dhat_bin"][sum(1 for e in cal["dbins"] if x > e)]
      dfull.append((n / (n + kappa)) * mean + (kappa / (n + kappa)) * prior)
    self.assertAlmostEqual(scale["d"], 4 * np.mean(dfull), delta=0.01)
    # Some groups reach the cap of 200: tail risk has a weight.
    self.assertTrue(any(h[2] > 0 for h in cal["history"].values()))
    self.assertGreater(max(cal["rhat_bin"]), 0.0)
    self.assertGreater(cal["weight"]["r"], 0.0)
    _, uncapped = _observations(num_runs=2, max_tokens=4096)
    cal = calib.build_calibration(uncapped)
    self.assertIsNone(cal["scale"]["r"])
    self.assertEqual(cal["weight"]["r"], 0.0)

  def test_reliability_gate(self):
    _, obs = _observations(num_runs=3)
    cal = calib.build_calibration(obs)
    self.assertTrue(cal["d_reliable"])
    self.assertEqual(calib.RELIABILITY_MIN, 0.2)
    self.assertEqual(cal["diagnostics"]["reliability_min"], 0.2)
    self.assertGreaterEqual(
        cal["diagnostics"]["reliability_spearman_median"], 0.2
    )
    # 3 runs x 2 steps of 32 groups.
    self.assertEqual(cal["diagnostics"]["n_batches_scored"], 6)
    self.assertEqual(
        cal["diagnostics"]["runs_with_all_processes"], ["run0", "run1", "run2"]
    )

  def test_reliability_gate_threshold(self):
    # A weak per-prompt effect: the median is between 0.1 and 0.2.
    _, obs = _observations(
        num_runs=4,
        num_prompts=128,
        groups_per_step=64,
        size_slope=0.0,
        prompt_effect=6.0,
        noise=40.0,
        max_tokens=4096,
    )
    cal = calib.build_calibration(obs)
    median = cal["diagnostics"]["reliability_spearman_median"]
    self.assertBetween(median, 0.1, 0.2)
    self.assertFalse(cal["d_reliable"])
    with mock.patch.object(calib, "RELIABILITY_MIN", 0.1):
      self.assertTrue(calib.build_calibration(obs)["d_reliable"])

  def test_spearman_uses_ranks(self):
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    b = [10.0**v for v in a]  # Monotone in a, far from linear.
    self.assertAlmostEqual(calib._spearman(a, b), 1.0)
    self.assertLess(np.corrcoef(a, b)[0, 1], 0.7)
    self.assertAlmostEqual(calib._spearman(a, [-v for v in a]), -1.0)
    # Ties get stable ordinal ranks.
    self.assertAlmostEqual(
        calib._spearman([1, 1, 2, 3, 4], [1, 2, 3, 4, 5]), 1.0
    )
    self.assertIsNone(calib._spearman([1, 2, 3, 4], [1, 2, 3, 4]))
    self.assertIsNone(calib._spearman([1] * 6, range(6)))

  def test_runs_must_cover_every_process(self):
    # One run recorded on two processes with a different run id on each:
    # holding one "run" out keeps the other half of the same run in the
    # history, so the gate must not count them as two runs.
    _, obs = _observations(num_runs=1)
    per_process = [
        dataclasses.replace(o, run=f"{o.run}-p{o.process}") for o in obs
    ]
    cal = calib.build_calibration(per_process)
    self.assertLen(cal["diagnostics"]["runs"], 2)
    self.assertEqual(cal["diagnostics"]["processes"], [0, 1])
    self.assertEmpty(cal["diagnostics"]["runs_with_all_processes"])
    self.assertGreater(cal["diagnostics"]["n_batches_scored"], 0)
    self.assertFalse(cal["d_reliable"])
    # Three runs, each split by process: still no run covers both processes.
    _, obs = _observations(num_runs=3)
    per_process = [
        dataclasses.replace(o, run=f"{o.run}-p{o.process}") for o in obs
    ]
    self.assertFalse(calib.build_calibration(per_process)["d_reliable"])
    self.assertTrue(calib.build_calibration(obs)["d_reliable"])

  def test_reliability_gate_off_with_one_run(self):
    _, obs = _observations(num_runs=1)
    cal = calib.build_calibration(obs)
    self.assertFalse(cal["d_reliable"])
    # The size predictor alone correlates, but one run cannot validate
    # history out of run.
    self.assertGreaterEqual(
        cal["diagnostics"]["reliability_spearman_median"], 0.2
    )
    self.assertEqual(cal["diagnostics"]["runs"], ["run0"])

  def test_reliability_gate_off_without_signal(self):
    _, obs = _observations(
        num_runs=4,
        num_prompts=128,
        groups_per_step=64,
        size_slope=0.0,
        prompt_effect=0.0,
        noise=40.0,
        max_tokens=4096,
    )
    flat = [
        dataclasses.replace(o, prompt_chars=100, prompt_tokens=28) for o in obs
    ]
    cal = calib.build_calibration(flat)
    self.assertFalse(cal["d_reliable"])
    self.assertLess(cal["diagnostics"]["reliability_spearman_median"], 0.2)

  def test_reliability_needs_16_groups_per_batch(self):
    _, obs = _observations(num_runs=3, groups_per_step=8)
    cal = calib.build_calibration(obs)
    self.assertEqual(cal["diagnostics"]["n_batches_scored"], 0)
    self.assertFalse(cal["d_reliable"])

  def test_trajectory_dedup(self):
    _, obs = _observations(num_runs=2)
    replay = [
        dataclasses.replace(o, run="replay", step=o.step + 7) for o in obs[:10]
    ]
    cal = calib.build_calibration(obs)
    cal_dup = calib.build_calibration(obs + replay)
    self.assertEqual(cal_dup["history"], cal["history"])
    self.assertEqual(cal_dup["diagnostics"]["n_duplicate_observations"], 10)
    self.assertEqual(cal_dup["diagnostics"]["runs"], ["run0", "run1"])
    # Same prompt, different lengths: a new trajectory.
    other = dataclasses.replace(
        obs[0], completion_lengths=(1, 2, 3, 4), run="run9"
    )
    cal_new = calib.build_calibration(obs + [other])
    self.assertEqual(
        cal_new["history"][obs[0].key][0], cal["history"][obs[0].key][0] + 1
    )

  def test_empty_bins_use_global_mean(self):
    _, obs = _observations(num_runs=2)
    tied = [
        dataclasses.replace(o, prompt_chars=100, prompt_tokens=25)
        if i % 9
        else o
        for i, o in enumerate(obs)
    ]
    cal = calib.build_calibration(tied)
    self.assertIn(cal["dhat_global"], cal["dhat_bin"])
    json.dumps(cal, allow_nan=False)
    per_host_routing.check_calibration(cal)

  def test_deterministic_and_hashed(self):
    _, obs = _observations(num_runs=2)
    cal = calib.build_calibration(obs)
    self.assertEqual(calib.build_calibration(obs), cal)
    self.assertEqual(cal["sha16"], per_host_routing.calibration_sha16(cal))

  def test_rejects_bad_input(self):
    with self.assertRaisesRegex(ValueError, "no observations"):
      calib.build_calibration([])
    _, obs = _observations(num_runs=1)
    mixed = obs + [dataclasses.replace(obs[0], completion_lengths=(5, 6))]
    with self.assertRaisesRegex(ValueError, "group sizes"):
      calib.build_calibration(mixed)
    sizeless = [dataclasses.replace(o, prompt_chars=0) for o in obs]
    with self.assertRaisesRegex(ValueError, "prompt_chars"):
      calib.build_calibration(sizeless)
    tokenless = [dataclasses.replace(o, prompt_tokens=0) for o in obs]
    with self.assertRaisesRegex(ValueError, "tokens_per_char"):
      calib.build_calibration(tokenless)

  def test_parse_observation(self):
    _, obs = _observations(num_runs=1)
    self.assertEqual(calib.parse_observation(_record(obs[0])), obs[0])
    for field, bad in (
        ("run", ""),
        ("step", -1),
        ("key", None),
        ("prompt_chars", 1.5),
        ("completion_lengths", []),
        ("completion_lengths", [1, True]),
        ("max_tokens", 0),
    ):
      record = _record(obs[0])
      record[field] = bad
      with self.assertRaises(ValueError, msg=field):
        calib.parse_observation(record)


class CalibratedPlanTest(absltest.TestCase):

  def test_router_uses_the_calibration(self):
    prompts, obs = _observations(num_runs=3)
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "cal.json")
      calib.write_calibration(calib.build_calibration(obs), path)
      cal = per_host_routing.load_calibration(path)
    shards, result = per_host_routing.route_indices(
        prompts[:32], 4, 4, cal, seed=0, policy="calibrated"
    )
    self.assertEqual(result.policy_used, "calibrated")
    self.assertEqual(result.n_history, 32)
    self.assertEqual(result.n_ood, 0)
    self.assertEqual(sorted(sum(shards, [])), list(range(32)))

  def test_router_falls_back_with_one_run(self):
    prompts, obs = _observations(num_runs=1)
    cal = calib.build_calibration(obs)
    _, result = per_host_routing.route_indices(
        prompts[:32], 4, 4, cal, seed=0, policy="calibrated"
    )
    self.assertEqual(result.policy_used, "balanced")
    self.assertNotEmpty(result.fallback_chain)


class CliTest(absltest.TestCase):

  def test_round_trip(self):
    _, obs = _observations(num_runs=2)
    half = len(obs) // 2
    with tempfile.TemporaryDirectory() as tmp:
      for process, part in ((0, obs[:half]), (1, obs[half:])):
        name = (
            f"{calib.OBSERVATIONS_PREFIX}{process}{calib.OBSERVATIONS_SUFFIX}"
        )
        with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
          for o in part:
            f.write(json.dumps(_record(o)) + "\n")
          f.write("\n")
          if process:
            f.write('{"run": "cut short", "st')  # A killed writer.
      out = os.path.join(tmp, "out", "cal.json")
      stdout = io.StringIO()
      with contextlib.redirect_stdout(stdout):
        self.assertEqual(
            calib.main(["--observations", tmp, "--output", out]), 0
        )
      summary = json.loads(stdout.getvalue())
      loaded = per_host_routing.load_calibration(out)
      with open(out, encoding="utf-8") as f:
        text = f.read()
    expected = calib.build_calibration(obs)
    self.assertEqual(loaded, expected)
    self.assertEqual(
        text, json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n"
    )
    self.assertEqual(summary["sha16"], expected["sha16"])
    self.assertEqual(summary["n_skipped_lines"], 1)
    self.assertEqual(summary["n_observations"], len(obs))
    self.assertEqual(summary["n_runs"], 2)
    # Without "sha16" the router derives the same one.
    del expected["sha16"]
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "cal.json")
      with open(path, "w", encoding="utf-8") as f:
        json.dump(expected, f)
      self.assertEqual(
          per_host_routing.load_calibration(path)["sha16"], summary["sha16"]
      )

  def test_no_observations_fails(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "empty.jsonl")
      open(path, "w", encoding="utf-8").close()
      with contextlib.redirect_stderr(io.StringIO()):
        code = calib.main(
            ["--observations", path, "--output", os.path.join(tmp, "c.json")]
        )
      self.assertEqual(code, 1)
      self.assertFalse(os.path.exists(os.path.join(tmp, "c.json")))


def _rollout_output(prompt_lengths, completion_lengths, width=6, pad=0):
  rows = len(completion_lengths)
  padded = np.full((rows, width), pad, np.int32)
  for row, n in enumerate(prompt_lengths):
    padded[row, width - n :] = 7
  return base_rollout.RolloutOutput(
      text=[f"c{row}" for row in range(rows)],
      logits=None,
      tokens=[np.full(n, 5, np.int32) for n in completion_lengths],
      left_padded_prompt_tokens=padded,
      logprobs=[np.full(n, -0.5, np.float32) for n in completion_lengths],
  )


class _Untouchable:
  """A rollout output that must not be read."""

  def __getattr__(self, name):
    raise AssertionError(f"rollout output read: {name}")


class RecorderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    calib._recorders.clear()
    self.tmp = self.create_tempdir().full_path

  def _lines(self, process=0):
    path = os.path.join(self.tmp, f"{calib.OBSERVATIONS_PREFIX}{process}.jsonl")
    with open(path, encoding="utf-8") as f:
      return [json.loads(line) for line in f]

  def test_group_observations(self):
    prompts = ["ab", "ab", "xyz", "xyz", ["m"], ["m"]]
    records = calib.group_observations(
        prompts,
        completion_lengths=[3, 9, 4, 4, 0, 2],
        prompt_tokens=[2, 2, 5, 5, 1, 1],
        num_generations=2,
        max_tokens=9,
        step=11,
        process=3,
        run="r",
    )
    self.assertEqual(
        records[0],
        {
            "run": "r",
            "step": 11,
            "process": 3,
            "key": per_host_routing.prompt_key("ab"),
            "prompt_chars": 2,
            "prompt_tokens": 2,
            "completion_lengths": [3, 9],
            "max_tokens": 9,
        },
    )
    self.assertEqual(records[1]["prompt_chars"], 3)
    self.assertEqual(records[2]["key"], per_host_routing.prompt_key(["m"]))
    for record in records:
      calib.parse_observation(record)
    with self.assertRaisesRegex(ValueError, "prompt group"):
      calib.group_observations(["a", "b"], [1, 1], [1, 1], 2, 9, 0, 0, "r")
    with self.assertRaisesRegex(ValueError, "groups of 2"):
      calib.group_observations(["a"] * 3, [1] * 3, [1] * 3, 2, 9, 0, 0, "r")

  def test_no_directory_is_a_no_op(self):
    for directory in (None, ""):
      calib.record_rollout(
          directory=directory,
          prompts=["a", "a"],
          rollout_output=_Untouchable(),
          num_generations=2,
          max_tokens=4,
          pad_id=0,
          step=0,
          per_host=True,
      )
    self.assertEmpty(os.listdir(self.tmp))
    self.assertEmpty(calib._recorders)

  def test_records_and_builds(self):
    output = _rollout_output([2, 2, 4, 4], [3, 8, 1, 2])
    for step in (0, 1):
      calib.record_rollout(
          directory=self.tmp,
          prompts=["ab", "ab", "wxyz", "wxyz"],
          rollout_output=output,
          num_generations=2,
          max_tokens=8,
          pad_id=0,
          step=step,
          per_host=True,
          run_id="job-1",
      )
    lines = self._lines()
    self.assertLen(lines, 4)
    self.assertEqual(
        lines[1],
        {
            "run": "job-1",
            "step": 0,
            "process": 0,
            "key": per_host_routing.prompt_key("wxyz"),
            "prompt_chars": 4,
            "prompt_tokens": 4,
            "completion_lengths": [1, 2],
            "max_tokens": 8,
        },
    )
    self.assertEqual(lines[2]["step"], 1)
    observations, skipped = calib.read_observations([self.tmp])
    self.assertEqual(skipped, 0)
    cal = calib.build_calibration(observations)
    # The second step replays the first: de-duplicated.
    self.assertEqual(cal["diagnostics"]["n_duplicate_observations"], 2)
    self.assertEqual(cal["history"][lines[0]["key"]], [1, 5.5, 1.0])

  def test_prompt_lengths_preferred(self):
    output = dataclasses.replace(
        _rollout_output([2, 2], [1, 1]), prompt_lengths=np.array([9, 9])
    )
    recorder = calib.ObservationRecorder(self.tmp, 0, "r")
    self.assertEqual(recorder.record_rollout(["a", "a"], output, 2, 4, 0, 0), 1)
    self.assertEqual(self._lines()[0]["prompt_tokens"], 9)

  def test_only_process_zero_without_per_host(self):
    output = _rollout_output([2, 2], [3, 8])
    with mock.patch.object(calib.jax, "process_index", return_value=1):
      calib.record_rollout(
          directory=self.tmp,
          prompts=["ab", "ab"],
          rollout_output=output,
          num_generations=2,
          max_tokens=8,
          pad_id=0,
          step=0,
          per_host=False,
      )
      self.assertEmpty(os.listdir(self.tmp))
      calib.record_rollout(
          directory=self.tmp,
          prompts=["ab", "ab"],
          rollout_output=output,
          num_generations=2,
          max_tokens=8,
          pad_id=0,
          step=0,
          per_host=True,
      )
    self.assertLen(self._lines(process=1), 1)
    self.assertEqual(self._lines(process=1)[0]["process"], 1)

  def test_errors_disable_and_never_raise(self):
    blocker = os.path.join(self.tmp, "not_a_dir")
    open(blocker, "w", encoding="utf-8").close()
    recorder = calib.ObservationRecorder(blocker, 0, "r")
    output = _rollout_output([2, 2], [3, 8])
    with self.assertLogs(level="WARNING") as logs:
      self.assertEqual(
          recorder.record_rollout(["a", "a"], output, 2, 8, 0, 0), 0
      )
    self.assertTrue(recorder.disabled)
    self.assertLen(logs.records, 1)
    self.assertEqual(recorder.record_rollout(["a", "a"], output, 2, 8, 0, 0), 0)
    # A malformed rollout output also only disables recording.
    with self.assertLogs(level="WARNING"):
      calib.record_rollout(
          directory=self.tmp,
          prompts=["a", "a"],
          rollout_output=object(),
          num_generations=2,
          max_tokens=8,
          pad_id=0,
          step=0,
          per_host=True,
      )
    self.assertTrue(all(r.disabled for r in calib._recorders.values()))

  def test_default_run_id_is_fixed_per_process(self):
    calib._process_run_id.cache_clear()
    self.addCleanup(calib._process_run_id.cache_clear)
    output = _rollout_output([2, 2], [3, 8])
    record = functools.partial(
        calib.record_rollout,
        directory=self.tmp,
        prompts=["ab", "ab"],
        rollout_output=output,
        num_generations=2,
        max_tokens=8,
        pad_id=0,
        per_host=False,
    )
    with mock.patch.object(
        calib.time, "time", side_effect=itertools.count(1000)
    ):
      record(step=0)
      record(step=1, run_id=None)
    record(step=2, run_id="job")
    runs = [line["run"] for line in self._lines()]
    self.assertEqual(runs[1], runs[0])
    self.assertIn(str(os.getpid()), runs[0])
    self.assertTrue(runs[0].endswith("-1000"), runs[0])
    self.assertEqual(runs[2], "job")

  def _record_on_process_one(self, broadcast, steps=(0,)):
    """Records on process 1 of 2 (per-host learner) with `broadcast`."""
    output = _rollout_output([2, 2], [3, 8])
    with (
        mock.patch.object(calib.jax, "process_index", return_value=1),
        mock.patch.object(calib.jax, "process_count", return_value=2),
        mock.patch.object(
            calib.multihost_utils, "broadcast_one_to_all", side_effect=broadcast
        ) as mocked,
    ):
      for step in steps:
        calib.record_rollout(
            directory=self.tmp,
            prompts=["ab", "ab"],
            rollout_output=output,
            num_generations=2,
            max_tokens=8,
            pad_id=0,
            step=step,
            per_host=True,
            run_id="host1-run",
        )
    return mocked

  def test_per_host_processes_record_the_run_id_of_process_zero(self):
    calib._run_id_of_process_zero.cache_clear()
    self.addCleanup(calib._run_id_of_process_zero.cache_clear)

    def from_process_zero(words):
      data = "host0-run".encode("utf-8")
      out = np.zeros_like(words)
      out[0] = len(data)
      out[1 : len(data) + 1] = list(data)
      return out

    broadcast = self._record_on_process_one(from_process_zero, steps=(0, 1))
    self.assertEqual(broadcast.call_count, 1)  # Once per process.
    (sent,) = broadcast.call_args.args
    self.assertEqual(
        bytes(sent[1 : sent[0] + 1].astype(np.uint8)), b"host1-run"
    )
    self.assertEqual(
        [line["run"] for line in self._lines(process=1)], ["host0-run"] * 2
    )

  def test_failed_run_id_broadcast_keeps_the_local_run_id(self):
    calib._run_id_of_process_zero.cache_clear()
    self.addCleanup(calib._run_id_of_process_zero.cache_clear)
    with self.assertLogs(level="WARNING"):
      self._record_on_process_one(RuntimeError("no collectives"))
    self.assertEqual(self._lines(process=1)[0]["run"], "host1-run")


class GrpoRecorderHookTest(absltest.TestCase):
  """The GRPO learner records train rollouts without changing its output."""

  def _learner(self, output, routing):
    """A GRPO learner whose stubbed engine rolls out `output`.

    Args:
      output: The rollout output of every `generate` call.
      routing: The `PerHostRoutingConfig` of the cluster config, or None for
        no host-local rollout config at all.
    """
    learner = object.__new__(grpo_learner.GRPOLearner)
    engine = mock.MagicMock()
    engine.cluster_config.rollout_config = types.SimpleNamespace(
        max_tokens_to_generate=8
    )
    engine.cluster_config.host_local_rollout = (
        None
        if routing is None
        else configs.HostLocalRolloutConfig(routing=routing)
    )
    engine.rollout.pad_id.return_value = 0
    engine.rollout.eos_id.return_value = 1
    engine.global_steps = 5
    engine.generate.return_value = output
    engine.get_actor_per_token_logps.return_value = jnp.zeros((4, 8))
    learner.rl_engine = engine
    learner.algo_config = grpo_learner.GRPOConfig(num_generations=2, beta=0.0)
    learner._rollout_micro_batch_size = 1
    learner._compute_logps_micro_batch_size = None
    learner.metric_fns = []
    learner._compute_rewards = lambda prompts, completions, mode, **kw: (
        np.arange(len(prompts), dtype=np.float32)
    )
    return learner

  def _run(self, routing, mode=rl_engine_lib.Mode.TRAIN):
    output = _rollout_output([2, 2, 4, 4], [3, 8, 1, 2])
    learner = self._learner(output, routing)
    example = learner._generate_and_compute_advantage(
        {"prompts": np.array(["ab", "ab", "wxyz", "wxyz"])}, mode
    )
    return example

  def test_records_without_changing_the_example(self):
    tmp = self.create_tempdir().full_path
    calib._recorders.clear()
    routing = configs.PerHostRoutingConfig(record_dir=tmp, run_id="job")
    with mock.patch.object(calib, "record_rollout") as record:
      baseline = self._run(None)
      self._run(configs.PerHostRoutingConfig())  # No record_dir.
    record.assert_not_called()
    recorded = self._run(routing)
    self._run(routing, mode=rl_engine_lib.Mode.EVAL)  # Not recorded.
    for field in (
        "prompt_ids",
        "prompt_mask",
        "completion_ids",
        "completion_mask",
        "advantages",
        "old_per_token_logps",
    ):
      np.testing.assert_array_equal(
          np.asarray(getattr(recorded, field)),
          np.asarray(getattr(baseline, field)),
          err_msg=field,
      )
    with open(
        os.path.join(tmp, "routing_observations.p0.jsonl"), encoding="utf-8"
    ) as f:
      lines = [json.loads(line) for line in f]
    self.assertEqual(
        [(l["key"], l["step"], l["completion_lengths"]) for l in lines],
        [
            (per_host_routing.prompt_key("ab"), 5, [3, 8]),
            (per_host_routing.prompt_key("wxyz"), 5, [1, 2]),
        ],
    )
    self.assertEqual([l["prompt_tokens"] for l in lines], [2, 4])
    self.assertEqual({l["max_tokens"] for l in lines}, {8})
    self.assertEqual({l["run"] for l in lines}, {"job"})

  def test_only_process_zero_records_without_the_per_host_learner(self):
    tmp = self.create_tempdir().full_path
    calib._recorders.clear()
    routing = configs.PerHostRoutingConfig(record_dir=tmp, run_id="job")
    with mock.patch.object(calib.jax, "process_index", return_value=1):
      self._run(routing)
    self.assertEmpty(os.listdir(tmp))
    with (
        mock.patch.object(calib.jax, "process_index", return_value=1),
        mock.patch.object(grpo_learner.GRPOLearner, "_per_host_learner", True),
    ):
      self._run(routing)
    self.assertEqual(os.listdir(tmp), ["routing_observations.p1.jsonl"])


if __name__ == "__main__":
  absltest.main()
