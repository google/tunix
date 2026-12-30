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

"""Tests for the calibrated per-host prompt-group router."""

# pylint: disable=protected-access

import copy
import hashlib
import json
import math
import multiprocessing
import os
import random
import string
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.rl import per_host_routing as routing
from tunix.rl import rl_learner

_GOLDEN = os.path.join(
    os.path.dirname(__file__), "testdata", "per_host_routing_golden.json"
)
_ALPHABET = string.digits + string.ascii_lowercase + string.ascii_uppercase
_MASK64 = (1 << 64) - 1


class _SplitMix64:
  """Tiny deterministic generator (SplitMix64) for synthetic golden inputs."""

  def __init__(self, seed: int):
    self._state = seed & _MASK64

  def next(self) -> int:
    self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
    z = self._state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)

  def uniform(self) -> float:
    return (self.next() >> 11) / float(1 << 53)

  def randint(self, lo: int, hi: int) -> int:
    return lo + self.next() % (hi - lo + 1)


def _encode_owners(owner_map):
  return "".join(_ALPHABET[o] for o in owner_map)


def _decode_owners(text):
  return [_ALPHABET.index(c) for c in text]


def _golden_inputs(case, calibrations):
  """Rebuilds the synthetic inputs of a golden case from its spec.

  Args:
    case: A case of the golden file.
    calibrations: The golden file's base calibrations (without history).

  Returns:
    A dict with "metadata" (api "plan") or "prompts" (api "route"), and
    "calibration" (with a generated history and the case's overrides).
  """
  rng = _SplitMix64(case["gen"])
  base = calibrations.get(case["calibration"]) or calibrations["default"]
  lo, hi = base["x_range"]
  tpc = base["tokens_per_char"] or 0.25
  margin = 1.0 + base.get("ood_margin", 0.1)
  dlo, dhi = min(base["dhat_bin"]) * 0.5, max(base["dhat_bin"]) * 1.5
  history = {}

  def size():
    u = rng.uniform()
    if u < case["ood_frac"]:  # Out of range, beyond the margin.
      if rng.uniform() < 0.5:
        x = rng.randint(int(hi * 1.25) + 1, int(hi * 3) + 1)
      else:
        x = rng.randint(0, max(0, int(lo / 1.25) - 1))
    elif u < case["ood_frac"] + case.get("margin_frac", 0.0):
      # Within 2 of an OOD bound lo / (1 + m) or hi * (1 + m): just inside
      # it is in range although outside [lo, hi], just outside it is OOD.
      bound = int(lo / margin if rng.uniform() < 0.5 else hi * margin)
      x = max(0, rng.randint(bound - 2, bound + 2))
    elif case.get("grid"):  # A coarse size grid: many equal costs.
      x = int(lo) + case["grid"] * rng.randint(0, int(hi - lo) // case["grid"])
    else:
      x = rng.randint(int(math.ceil(lo)), int(hi))
    return x, int(round(x / tpc))

  def maybe_history(key):
    if key is not None and rng.uniform() < case["hist_frac"]:
      history[key] = [
          rng.randint(0, 60),
          round(dlo + (dhi - dlo) * rng.uniform(), 3),
          round(rng.uniform() ** 3, 4),
      ]

  out = {}
  if case["api"] == "plan":
    bad_sizes = (-5, 3.5, "12", True, float("nan"), None)
    metadata = []
    for j in range(case["groups"]):
      group_id = "%x-%d" % (case["gen"] & 0xFFFF, j)
      if case["history_key"] == "group_id":
        history_key = group_id
      elif case["history_key"] == "prefixed":
        history_key = "h/" + group_id
      else:
        history_key = None if rng.uniform() < 0.1 else group_id
      x, chars = size()
      tokens = x
      mode = case["sizes"]
      if mode == "chars":
        tokens = None
      elif mode == "none":
        tokens = chars = None
      elif mode == "partial" and rng.uniform() < 0.15:
        tokens = chars = None
      elif mode == "partial_chars" and rng.uniform() < 0.15:
        tokens = None
      elif mode == "bad" and rng.uniform() < 0.15:
        tokens = bad_sizes[rng.randint(0, len(bad_sizes) - 1)]
      metadata.append({
          "group_id": group_id,
          "history_key": history_key,
          "G": case["G"],
          "prompt_tokens": tokens,
          "prompt_chars": chars,
      })
      maybe_history(history_key)
    out["metadata"] = metadata
  else:
    prompts = []
    for j in range(case["groups"]):
      if prompts and rng.uniform() < case["dup_frac"]:
        prompts.append(prompts[rng.randint(0, len(prompts) - 1)])
        continue
      _, chars = size()
      if case["prompt_kind"] == "mixed" and rng.uniform() < 0.1:
        prompt = rng.randint(0, 9)  # No len(): routed as 0 characters.
      elif case["prompt_kind"] == "mixed" and rng.uniform() < 0.2:
        prompt = [rng.randint(0, 50000) for _ in range(chars // 4)]
      else:
        prefix = "%d-%d|" % (case["gen"], j)
        prompt = prefix + "x" * max(0, chars - len(prefix))
      prompts.append(prompt)
      key = routing.prompt_key(prompt)
      if key not in history:
        maybe_history(key)
    out["prompts"] = prompts
  cal = None
  if case["calibration"] is not None:
    cal = copy.deepcopy(base)
    cal["history"] = history
    cal.update(copy.deepcopy(case["overrides"]))
    for key in case["drop"]:
      cal.pop(key, None)
  out["calibration"] = cal
  return out


def _inputs_digest(case, inputs):
  """Digest of a golden case's generated inputs."""
  text = json.dumps(
      [
          inputs.get("metadata"),
          [str(p) for p in inputs.get("prompts") or ()],
          inputs["calibration"],
          case["owners"],
          case["seed"],
          case["policy"],
      ],
      sort_keys=True,
  )
  return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _send_route_digest(calibration_json: str, sender) -> None:
  """Sends a digest of routing decisions and `hash("tunix")` (in a process)."""
  rng = random.Random(0)
  out = []
  for n in (2, 8, 32):
    hist = {}
    prompts = ["q%d " % i + "x" * rng.randint(400, 3600) for i in range(64)]
    for prompt in prompts:
      hist[routing.prompt_key(prompt)] = [3, rng.uniform(500, 6000), 0.0]
    cal = json.loads(calibration_json)
    cal["history"] = hist
    for policy in routing.POLICIES:
      out.append(routing.route_indices(prompts, n, 4, cal, 7, policy)[0])
  digest = hashlib.sha256(json.dumps(out).encode()).hexdigest()
  sender.send((digest, hash("tunix")))
  sender.close()


def _calibration(**overrides):
  """A small synthetic calibration with G=4 and decode-dominated cost."""
  cal = {
      "G": 4,
      "x_range": [100, 1000],
      "dbins": [200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
      "dhat_bin": [
          1000.0,
          1500.0,
          2000.0,
          2500.0,
          3000.0,
          3500.0,
          4000.0,
          4500.0,
      ],
      "rhat_bin": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
      "dhat_ood": 6000.0,
      "rhat_ood": 0.6,
      "ood_margin": 0.1,
      "ood_batch_frac_max": 0.25,
      "nohist_frac_max": 0.5,
      "kappa": 0.5,
      "history": {},
      "tokens_per_char": 0.25,
      "d_reliable": True,
      "kappa_prefill": 1.0,
      "scale": {"p": 2000.0, "d": 10000.0, "r": 0.2, "t": 12000.0},
      "weight": {"p": 0.2, "d": 0.8, "r": 0.5, "t": 1.0},
  }
  cal.update(overrides)
  return cal


def _metadata(num_groups, rng, history):
  """Synthetic G=4 metadata; adds a history entry per group to `history`."""
  metadata = []
  for j in range(num_groups):
    gid = "group-%d" % j
    metadata.append({
        "group_id": gid,
        "history_key": gid,
        "G": 4,
        "prompt_tokens": rng.randint(150, 900),
        "prompt_chars": rng.randint(600, 3600),
    })
    history[gid] = [rng.randint(1, 40), rng.uniform(500, 6000), 0.0]
  return metadata


def _random_case(rng, num_groups):
  """Synthetic metadata with history for every group, and a calibration."""
  history = {}
  metadata = _metadata(num_groups, rng, history)
  return metadata, _calibration(history=history)


class GoldenTest(absltest.TestCase):
  """Decisions match the evaluated LoCoJAX planner on synthetic inputs."""

  def test_golden_cases(self):
    with open(_GOLDEN, encoding="utf-8") as f:
      golden = json.load(f)
    self.assertGreaterEqual(len(golden["cases"]), 80)
    for case in golden["cases"]:
      with self.subTest(case=case["id"]):
        inputs = _golden_inputs(case, golden["calibrations"])
        self.assertEqual(_inputs_digest(case, inputs), case["inputs_sha16"])
        expect = case["expect"]
        want = _decode_owners(expect["owner_map"])
        if case["api"] == "plan":
          result = routing.plan(
              inputs["metadata"],
              case["owners"],
              inputs["calibration"],
              case["seed"],
              case["policy"],
          )
        else:
          shards, result = routing.route_indices(
              inputs["prompts"],
              case["owners"],
              case["G"],
              inputs["calibration"],
              case["seed"],
              case["policy"],
          )
          self.assertEqual(
              shards,
              [
                  [i for i, o in enumerate(want) if o == p]
                  for p in range(case["owners"])
              ],
          )
        self.assertEqual(result.owner_map, want)
        self.assertEqual(result.policy_used, expect["policy_used"])
        self.assertEqual(list(result.counts), expect["counts"])
        self.assertEqual(
            result.policy_used != case["policy"], bool(result.fallback_chain)
        )


class BalancedAndStrideTest(parameterized.TestCase):

  @parameterized.parameters(1, 2, 3, 4, 7, 8, 16, 32)
  def test_balanced_matches_balanced_shard_indices(self, process_count):
    rng = random.Random(process_count)
    for trial in range(40):
      num_rows = rng.choice([1, 2, 5, process_count, 3 * process_count, 128])
      prompts = []
      for _ in range(num_rows):
        u = rng.random()
        if u < 0.1:
          prompts.append(rng.randint(0, 9))  # No len().
        elif u < 0.3:
          prompts.append("x" * rng.choice([0, 10, 10, 50]))  # Ties.
        elif u < 0.4:
          prompts.append([rng.randint(0, 9)] * rng.randint(0, 30))
        else:
          prompts.append("p%d " % rng.randint(0, 5) + "y" * rng.randint(0, 99))
      # The length rule of rl_learner.RLLearner._shard_batch_for_process.
      lengths = []
      for prompt in prompts:
        try:
          lengths.append(len(prompt))
        except TypeError:
          lengths.append(0)
      want = rl_learner.balanced_shard_indices(lengths, process_count)
      for policy, cal in (
          ("balanced", None),
          ("calibrated", None),
          ("balanced", _calibration()),
      ):
        with self.subTest(trial=trial, policy=policy):
          shards, result = routing.route_indices(
              prompts, process_count, 4, cal, trial, policy
          )
          self.assertEqual(shards, want)
          self.assertEqual(result.policy_used, "balanced")

  @parameterized.parameters(1, 3, 8)
  def test_stride(self, process_count):
    prompts = ["p%d" % i for i in range(24)]
    shards, result = routing.route_indices(
        prompts, process_count, 8, None, 0, "stride"
    )
    self.assertEqual(
        shards,
        [list(range(p, 24, process_count)) for p in range(process_count)],
    )
    self.assertEqual(result.policy_used, "stride")
    self.assertEqual(result.fallback_chain, ())


class PlannerInvariantsTest(parameterized.TestCase):

  @parameterized.product(num_owners=[1, 2, 4, 8, 32], per_owner=[1, 3, 16])
  def test_exactly_once_and_equal_quotas(self, num_owners, per_owner):
    rng = random.Random(num_owners * 100 + per_owner)
    metadata, cal = _random_case(rng, num_owners * per_owner)
    for seed in range(3):
      result = routing.plan(metadata, num_owners, cal, seed)
      self.assertEqual(result.policy_used, "calibrated")
      self.assertLen(result.owner_map, len(metadata))
      self.assertTrue(all(0 <= o < num_owners for o in result.owner_map))
      self.assertEqual(result.counts, (per_owner,) * num_owners)

  def test_remainder_rotates_with_the_window(self):
    rng = random.Random(5)
    metadata, cal = _random_case(rng, 30)
    seen = set()
    for seed in range(30):
      result = routing.plan(metadata, 8, cal, seed)
      self.assertEqual(result.policy_used, "calibrated")
      self.assertLessEqual(max(result.counts) - min(result.counts), 1)
      self.assertEqual(sum(result.counts), 30)
      seen.add(result.counts)
    self.assertGreater(len(seen), 1)

  def test_route_indices_is_a_partition(self):
    rng = random.Random(11)
    history = {}
    prompts = []
    for i in range(96):
      prompt = "question %d " % (i % 80) + "z" * rng.randint(400, 3600)
      prompt = prompts[i - 80] if i >= 80 else prompt  # 16 repeats.
      prompts.append(prompt)
      history[routing.prompt_key(prompt)] = [5, rng.uniform(500, 6000), 0.1]
    cal = _calibration(history=history)
    for process_count in (2, 4, 8, 16, 32):
      shards, result = routing.route_indices(
          prompts, process_count, 4, cal, 3, "calibrated"
      )
      self.assertEqual(result.policy_used, "calibrated")
      self.assertEqual(result.n_history, 96)
      rows = sorted(i for shard in shards for i in shard)
      self.assertEqual(rows, list(range(96)))
      for shard in shards:
        self.assertEqual(shard, sorted(shard))
        self.assertLen(shard, 96 // process_count)

  def test_deterministic(self):
    rng = random.Random(2)
    metadata, cal = _random_case(rng, 64)
    for policy in routing.POLICIES:
      a = routing.plan(metadata, 4, cal, 9, policy)
      b = routing.plan(
          copy.deepcopy(metadata), 4, copy.deepcopy(cal), 9, policy
      )
      self.assertEqual(a, b)

  def test_deterministic_across_hash_seeds(self):
    # Every process gets its own fresh interpreter (spawn), started with its
    # own PYTHONHASHSEED, so string hashing differs between them.
    ctx = multiprocessing.get_context("spawn")
    results = []
    for hash_seed in ("0", "1", "12345"):
      receiver, sender = ctx.Pipe(duplex=False)
      with mock.patch.dict(os.environ, PYTHONHASHSEED=hash_seed):
        process = ctx.Process(
            target=_send_route_digest,
            args=(json.dumps(_calibration()), sender),
        )
        process.start()
      sender.close()
      results.append(receiver.recv())
      process.join(timeout=120)
      self.assertEqual(process.exitcode, 0)
    digests, hashes = zip(*results)
    self.assertGreater(len(set(hashes)), 1)  # The seeds did take effect.
    self.assertLen(set(digests), 1)

  def test_calibrated_ignores_batch_order(self):
    rng = random.Random(4)
    metadata, cal = _random_case(rng, 64)
    perm = list(range(64))
    rng.shuffle(perm)
    shuffled = [metadata[k] for k in perm]
    a = routing.plan(metadata, 4, cal, 1)
    b = routing.plan(shuffled, 4, cal, 1)
    self.assertEqual(
        {m["group_id"]: o for m, o in zip(metadata, a.owner_map)},
        {m["group_id"]: o for m, o in zip(shuffled, b.owner_map)},
    )

  def test_ignores_other_metadata_keys(self):
    rng = random.Random(6)
    metadata, cal = _random_case(rng, 32)
    noisy = [
        dict(m, reward=rng.random(), completion_lengths=[rng.randint(1, 9)])
        for m in metadata
    ]
    for policy in routing.POLICIES:
      self.assertEqual(
          routing.plan(metadata, 4, cal, 0, policy),
          routing.plan(noisy, 4, cal, 0, policy),
      )

  def test_spreads_groups_with_long_history(self):
    # Equal prompt sizes; groups 0, 7, 8 and 15 have a long recorded decode.
    # The snake deals all four of them to owner 0.
    heavy = (0, 7, 8, 15)
    history = {}
    metadata = []
    for j in range(16):
      gid = "g%d" % j
      metadata.append({
          "group_id": gid,
          "history_key": gid,
          "G": 4,
          "prompt_tokens": 500,
          "prompt_chars": 2000,
      })
      history[gid] = [50, 9000.0 if j in heavy else 1000.0, 0.0]
    cal = _calibration(history=history)
    for seed in range(5):
      result = routing.plan(metadata, 4, cal, seed)
      self.assertEqual(result.policy_used, "calibrated")
      self.assertCountEqual([result.owner_map[j] for j in heavy], range(4))
    balanced = routing.plan(metadata, 4, cal, 0, "balanced")
    self.assertEqual([balanced.owner_map[j] for j in heavy], [0] * 4)


class FallbackTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.history = {}
    self.metadata = _metadata(64, random.Random(1), self.history)
    self.cal = _calibration(history=self.history, sha16="00ff00ff00ff00ff")

  def _plan(self, metadata=None, cal="default", policy="calibrated"):
    return routing.plan(
        self.metadata if metadata is None else metadata,
        4,
        self.cal if cal == "default" else cal,
        0,
        policy,
    )

  def assert_fallback(self, result, used, reason):
    self.assertEqual(result.policy_requested, "calibrated")
    self.assertEqual(result.policy_used, used)
    self.assertTrue(result.fallback_chain, result)
    self.assertIn(reason, " ".join(result.fallback_chain))

  def test_calibrated(self):
    result = self._plan()
    self.assertEqual(result.policy_used, "calibrated")
    self.assertEqual(result.fallback_chain, ())
    self.assertEqual(result.n_history, 64)
    self.assertEqual(result.n_ood, 0)
    self.assertEqual(result.calibration_sha16, "00ff00ff00ff00ff")

  def test_no_calibration(self):
    result = self._plan(cal=None)
    self.assert_fallback(result, "balanced", "calibration unusable")
    self.assertIsNone(result.n_history)
    self.assertEqual(
        result.owner_map, self._plan(cal=None, policy="balanced").owner_map
    )

  def test_unusable_calibration(self):
    for cal in (
        {},
        _calibration(scale={"p": None, "d": 0.0}),
        _calibration(dhat_bin=[1.0]),
        _calibration(d_reliable="yes"),
        _calibration(kappa=10**400),
        _calibration(x_range=[100, 10**400]),
        _calibration(tokens_per_char=0.0),
        _calibration(tokens_per_char=-0.25),
        {k: v for k, v in self.cal.items() if k != "kappa_prefill"},
    ):
      self.assert_fallback(
          self._plan(cal=cal), "balanced", "calibration unusable"
      )
      with self.assertRaises(routing.PlanError):
        routing.check_calibration(cal)

  def test_unreliable_predictor(self):
    result = self._plan(cal=dict(self.cal, d_reliable=False))
    self.assert_fallback(result, "balanced", "reliability gate")

  def test_too_few_groups_with_history(self):
    history = dict(list(self.history.items())[:31])  # 33/64 without.
    result = self._plan(cal=dict(self.cal, history=history))
    self.assert_fallback(result, "balanced", "no calibration history")
    self.assertEqual(result.n_history, 31)
    history = dict(list(self.history.items())[:32])  # 32/64: still allowed.
    result = self._plan(cal=dict(self.cal, history=history))
    self.assertEqual(result.policy_used, "calibrated")
    self.assertEqual(result.n_history, 32)
    for kappa in (None, float("inf"), float("nan")):  # History off.
      result = self._plan(cal=dict(self.cal, kappa=kappa))
      self.assert_fallback(result, "balanced", "no calibration history")
      self.assertEqual(result.n_history, 0)

  def test_out_of_range_sizes(self):
    metadata = copy.deepcopy(self.metadata)
    for m in metadata[:16]:  # 16/64 = ood_batch_frac_max: still allowed.
      m["prompt_tokens"] = 5000
    result = self._plan(metadata)
    self.assertEqual(result.policy_used, "calibrated")
    self.assertEqual(result.n_ood, 16)
    self.assertGreaterEqual(len(set(result.owner_map[:16])), 3)
    metadata[16]["prompt_tokens"] = 1
    result = self._plan(metadata)
    self.assert_fallback(result, "balanced", "out of the calibrated size")
    self.assertEqual(result.n_ood, 17)

  def test_ood_margin(self):
    # x_range [100, 1000] with ood_margin 0.1: sizes in [100 / 1.1, 1100]
    # are in range.
    for size, ood in ((91, 0), (90, 1), (1100, 0), (1101, 1), (99, 0)):
      metadata = copy.deepcopy(self.metadata)
      metadata[0]["prompt_tokens"] = size
      with self.subTest(size=size):
        self.assertEqual(self._plan(metadata).n_ood, ood)
    # Out of range by a margin but not beyond it: the bin prior, not the
    # OOD prior, so the groups stay calibrated.
    metadata = copy.deepcopy(self.metadata)
    for m in metadata[:24]:  # 24/64 > ood_batch_frac_max without margin.
      m["prompt_tokens"] = 1050
    result = self._plan(metadata)
    self.assertEqual(result.policy_used, "calibrated")
    self.assertEqual(result.n_ood, 0)

  def test_missing_sizes(self):
    metadata = copy.deepcopy(self.metadata)
    metadata[3]["prompt_tokens"] = None  # Chars * tokens_per_char instead.
    self.assertEqual(self._plan(metadata).policy_used, "calibrated")
    result = self._plan(metadata, cal=dict(self.cal, tokens_per_char=None))
    self.assert_fallback(result, "balanced", "no prompt size")
    for bad in (-5, 3.5, "12", True, float("nan"), float("inf"), None):
      metadata[3]["prompt_chars"] = bad
      result = self._plan(metadata)
      self.assert_fallback(result, "stride", "needs prompt_chars")
      self.assertLen(result.fallback_chain, 2)
      self.assertEqual(result.owner_map, [j % 4 for j in range(64)])

  def test_generations_mismatch(self):
    metadata = [dict(m, G=8) for m in self.metadata]
    self.assert_fallback(self._plan(metadata), "balanced", "differs from")

  def test_malformed_history_entry(self):
    history = dict(self.history)
    history["group-0"] = ["many", 1.0, 0.0]
    result = self._plan(cal=dict(self.cal, history=history))
    self.assert_fallback(result, "balanced", "malformed calibration history")
    history["group-0"] = [1.0, 2.0]
    self.assertEqual(
        self._plan(cal=dict(self.cal, history=history)).policy_used,
        "balanced",
    )

  def test_invalid_input_raises(self):
    md = self.metadata
    for args in (
        ([], 4, 0, "calibrated"),
        (md + md[:1], 4, 0, "calibrated"),
        ([dict(md[0], group_id="")] + md[1:], 4, 0, "calibrated"),
        ([dict(md[0], group_id="\ud800")] + md[1:], 4, 0, "calibrated"),
        ([dict(md[0], history_key=3)] + md[1:], 4, 0, "calibrated"),
        ([dict(md[0], G=0)] + md[1:], 4, 0, "calibrated"),
        (["group"], 4, 0, "calibrated"),
        (md, 0, 0, "calibrated"),
        (md, 4, -1, "calibrated"),
        (md, 4, True, "calibrated"),
        (md, 4, 0, "R2"),
        (md, 4, 0, None),
    ):
      with self.subTest(args=repr(args[1:])):
        with self.assertRaises(routing.PlanError):
          routing.plan(args[0], args[1], self.cal, args[2], args[3])
    self.assertTrue(issubclass(routing.PlanError, ValueError))


class PromptKeyAndCalibrationFileTest(absltest.TestCase):

  def test_prompt_key(self):
    self.assertEqual(
        routing.prompt_key("hello"),
        hashlib.sha256(b"hello").hexdigest()[:16],
    )
    self.assertEqual(routing.prompt_key([1, 2]), routing.prompt_key("[1, 2]"))
    self.assertLen(routing.prompt_key("\ud800"), 16)

  def test_repeated_prompts_share_history(self):
    prompts = ["a" * 2000, "b" * 2400, "a" * 2000, "a" * 2000]
    history = {
        routing.prompt_key(prompts[0]): [10, 4000.0, 0.0],
        routing.prompt_key(prompts[1]): [10, 1000.0, 0.0],
    }
    cal = _calibration(history=history)
    _, result = routing.route_indices(prompts, 2, 4, cal, 0, "calibrated")
    self.assertEqual(result.n_history, 4)
    key = routing.prompt_key(prompts[0])
    metadata = [
        {
            "group_id": gid,
            "history_key": hkey,
            "G": 4,
            "prompt_chars": len(p),
            "prompt_tokens": None,
        }
        for gid, hkey, p in (
            (key, key, prompts[0]),
            (
                routing.prompt_key(prompts[1]),
                routing.prompt_key(prompts[1]),
                prompts[1],
            ),
            (key + "#1", key, prompts[2]),
            (key + "#2", key, prompts[3]),
        )
    ]
    self.assertEqual(result, routing.plan(metadata, 2, cal, 0))

  def test_load_calibration(self):
    cal = _calibration(history={"k": [3, 100.0, 0.0]}, extra_field=[1, 2])
    tmp = self.create_tempdir()
    path = os.path.join(tmp.full_path, "cal.json")
    with open(path, "w", encoding="utf-8") as f:
      json.dump(cal, f)
    loaded = routing.load_calibration(path)
    canonical = json.dumps(cal, sort_keys=True, separators=(",", ":"))
    self.assertEqual(
        loaded["sha16"],
        hashlib.sha256(canonical.encode()).hexdigest()[:16],
    )
    self.assertEqual({k: v for k, v in loaded.items() if k != "sha16"}, cal)
    with open(path, "w", encoding="utf-8") as f:
      json.dump(dict(cal, sha16="abc"), f)
    self.assertEqual(routing.load_calibration(path)["sha16"], "abc")
    with open(path, "w", encoding="utf-8") as f:
      json.dump(dict(cal, history={"k": [3, None, 0.0]}), f)
    with self.assertRaises(routing.PlanError):
      routing.load_calibration(path)


if __name__ == "__main__":
  absltest.main()
