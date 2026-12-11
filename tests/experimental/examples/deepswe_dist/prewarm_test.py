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

"""Unit tests for tunix.experimental.examples.deepswe_dist.prewarm."""

from __future__ import annotations

import asyncio
import collections
import math
import os
import threading
import types
import unittest
from unittest import mock

from absl.testing import absltest

# `r2egym` is an optional dependency in OSS (`swe_agent` requires it at import
# time); match `deepswe_test.py` so OSS CPU CI skips cleanly when absent.
try:
  import r2egym  # pylint: disable=unused-import,g-import-not-at-top
except ImportError as exc:
  raise unittest.SkipTest("r2egym is not installed") from exc

# pylint: disable=g-import-not-at-top
import grain
from tunix.dist_rl.examples.deepswe_dist import deepswe
from tunix.dist_rl.launch.common import resolve_config
from tunix.experimental.examples.deepswe_dist import prewarm
from tunix.experimental.examples.deepswe_dist import sandbox_utils
from tunix.rl.infra.orchestrator import dataset_utils

# pylint: enable=g-import-not-at-top

_JOB_ID = "tsbao-mlperf-35b-orch"
_REAL_PREWARM_ITER = sandbox_utils.PrewarmDatasetIterator


class PrewarmSandboxesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.dict(os.environ, {"ORCHESTRATOR_ID": _JOB_ID})
    )
    self.init_fleet = self.enter_context(
        mock.patch.object(sandbox_utils, "init_global_fleet", autospec=True)
    )
    self.iter_cls = self.enter_context(
        mock.patch.object(
            sandbox_utils, "PrewarmDatasetIterator", autospec=True
        )
    )
    self.teardown_fleet = self.enter_context(
        mock.patch.object(sandbox_utils, "teardown_global_fleet", autospec=True)
    )
    self.cleanup_calls: list[str] = []
    self.iter_cls.return_value.close.side_effect = (
        lambda: self.cleanup_calls.append("close")
    )
    self.teardown_fleet.side_effect = (
        lambda *, reap_run=False: self.cleanup_calls.append(
            f"teardown(reap={reap_run})"
        )
    )
    self.prompt_items: grain.MapDataset[dict[str, object]] = (
        grain.MapDataset.source([{"prompt": "p0"}])
    )

    class _FakeTask:

      def __init__(self, id: str, image: str, metadata: dict[str, object]):  # pylint: disable=redefined-builtin
        self.id = id
        self.image = image
        self.metadata = metadata

    class _FakeLookaheadWarmer:

      def __init__(
          self, fleet, *, cap=None, keep_finished=0, register_images=True
      ):
        del cap, register_images
        self._fleet = fleet
        self._live: dict[object, dict[str, int]] = {}
        self._finished: collections.deque[dict[str, int]] = collections.deque(
            maxlen=max(0, int(keep_finished)) or None
        )
        self._active: set[str] = set()

      def _reconcile(self):
        desired: dict[str, int] = {}
        for counts in list(self._finished) + list(self._live.values()):
          for img, n in counts.items():
            desired[img] = desired.get(img, 0) + n
        for img, n in desired.items():
          if img not in self._active:
            self._fleet.warm_image(img, replicas_override=n, wait=False)
        removed = sorted(self._active - set(desired))
        for img in removed:
          self._fleet.unwarm_image(img)
        self._active = set(desired)
        return types.SimpleNamespace(removed=removed)

      def add(self, batch_id, counts):
        self._live[batch_id] = dict(counts)
        return self._reconcile()

      def finish(self, batch_id):
        counts = self._live.pop(batch_id, None)
        if counts is None:
          return types.SimpleNamespace(removed=[])
        self._finished.append(counts)
        return self._reconcile()

      def close(self):
        self._live.clear()
        self._finished.clear()
        return self._reconcile()

    fake_sdk = types.ModuleType("agent_sandbox_rl")
    setattr(fake_sdk, "Task", _FakeTask)
    setattr(fake_sdk, "to_tasks", lambda src, **kw: [])
    setattr(fake_sdk, "LookaheadWarmer", _FakeLookaheadWarmer)
    self.enter_context(
        mock.patch.dict("sys.modules", {"agent_sandbox_rl": fake_sdk})
    )

  def _wrap(self, *, use_agent_sandbox: bool = True):
    return prewarm.prewarm_sandboxes(
        self.prompt_items,
        batch_size=16,
        num_generations=8,
        max_staleness=1,
        env_kwargs={
            "use_agent_sandbox": use_agent_sandbox,
            "scaffold": "openhands",
        },
        max_concurrency=1024,
        max_warmpool_replicas=4,
    )

  def test_data_module_loads_deepswe_records_and_prewarms_from_config(self):
    self.assertIs(prewarm.create_dataset, deepswe.create_dataset)
    hp = resolve_config.initialize([
        "batch_size=16",
        "agentic_grpo_config.num_generations=8",
        "agentic_grpo_config.off_policy_steps=1",
    ])
    with mock.patch.object(
        prewarm, "prewarm_sandboxes", autospec=True
    ) as prewarm_fn:
      self.assertIs(
          prewarm.prompt_items_context(hp, self.prompt_items),
          prewarm_fn.return_value,
      )
    prewarm_fn.assert_called_once_with(
        self.prompt_items,
        batch_size=16,
        num_generations=8,
        max_staleness=1,
        env_kwargs=hp.config_mapping("env_kwargs"),
        max_concurrency=1024,
        max_warmpool_replicas=8,
    )

  def test_prompt_items_context_rejects_drop_zero_variance_groups(self):
    hp = resolve_config.initialize([
        "batch_size=16",
        "agentic_grpo_config.num_generations=8",
        "agentic_grpo_config.drop_zero_variance_groups=true",
    ])
    with self.assertRaisesRegex(
        ValueError, "does not support.*drop_zero_variance_groups=True"
    ):
      prewarm.prompt_items_context(hp, self.prompt_items)

  def test_prompt_items_context_eval_config_sizing(self):
    cases = [
        # Large k8s eval: M=4096, a=4 -> B=1024, chunked to b=32 so
        # `2 * b * a = 256 <= 1024` keeps fleet concurrency at 1024.
        (
            [
                "run_mode=eval",
                "cluster_config.target=k8s",
                "cluster_config.rollout_replicas=16",
                "agentic_grpo_config.max_concurrency=256",
                "eval_config.attempts_per_prompt=4",
                "eval_config.temperature=0.7",
            ],
            32,
            4,
            32,
            64,
        ),
        # Greedy k8s eval: M=4096, a=1 -> B=4096, chunked to b=128.
        (
            [
                "run_mode=eval",
                "cluster_config.target=k8s",
                "cluster_config.rollout_replicas=16",
                "agentic_grpo_config.max_concurrency=256",
                "eval_config.attempts_per_prompt=1",
            ],
            128,
            1,
            32,
            64,
        ),
        # Non-divisible M // a: M=10, a=4 -> B=2, b=2, L0=1, R=2.
        (
            [
                "run_mode=eval",
                "cluster_config.target=k8s",
                "cluster_config.rollout_replicas=2",
                "agentic_grpo_config.max_concurrency=5",
                "eval_config.attempts_per_prompt=4",
                "eval_config.temperature=0.7",
            ],
            2,
            4,
            1,
            2,
        ),
        # Non-divisible B / b: M=320, a=64 -> B=5, b=2, L0=3, R=5.
        (
            [
                "run_mode=eval",
                "agentic_grpo_config.max_concurrency=320",
                "eval_config.attempts_per_prompt=64",
                "eval_config.temperature=0.7",
            ],
            2,
            64,
            3,
            5,
        ),
        # attempts > max_in_flight_attempts: M=2, a=4 -> B=1, b=1, L0=1, R=2.
        (
            [
                "run_mode=eval",
                "agentic_grpo_config.max_concurrency=2",
                "eval_config.attempts_per_prompt=4",
                "eval_config.temperature=0.7",
            ],
            1,
            4,
            1,
            2,
        ),
    ]
    for overrides, expected_b, expected_a, expected_l0, expected_r in cases:
      with self.subTest(
          batch_size=expected_b,
          attempts=expected_a,
          lookahead=expected_l0,
          retain=expected_r,
      ):
        hp = resolve_config.initialize(overrides)
        with mock.patch.object(
            prewarm, "prewarm_sandboxes", autospec=True
        ) as prewarm_fn:
          self.assertIs(
              prewarm.prompt_items_context(hp, self.prompt_items),
              prewarm_fn.return_value,
          )
        prewarm_fn.assert_called_once_with(
            self.prompt_items,
            batch_size=expected_b,
            num_generations=expected_a,
            env_kwargs=hp.config_mapping("env_kwargs"),
            max_concurrency=1024,
            max_warmpool_replicas=expected_a,
            initial_lookahead_steps=expected_l0,
            retained_previous_batches=expected_r,
        )

  def test_prompt_items_context_eval_allows_drop_zero_variance_groups(self):
    hp = resolve_config.initialize([
        "run_mode=eval",
        "agentic_grpo_config.drop_zero_variance_groups=true",
        "agentic_grpo_config.max_concurrency=8",
        "eval_config.attempts_per_prompt=4",
        "eval_config.temperature=0.7",
    ])
    with mock.patch.object(
        prewarm, "prewarm_sandboxes", autospec=True
    ) as prewarm_fn:
      self.assertIs(
          prewarm.prompt_items_context(hp, self.prompt_items),
          prewarm_fn.return_value,
      )
    prewarm_fn.assert_called_once_with(
        self.prompt_items,
        batch_size=2,
        num_generations=4,
        env_kwargs=hp.config_mapping("env_kwargs"),
        max_concurrency=1024,
        max_warmpool_replicas=4,
        initial_lookahead_steps=1,
        retained_previous_batches=2,
    )

  def test_prompt_items_context_eval_noop_when_agent_sandbox_disabled(self):
    del os.environ["ORCHESTRATOR_ID"]
    hp = resolve_config.initialize([
        "run_mode=eval",
        "env_kwargs.use_agent_sandbox=false",
        "agentic_grpo_config.max_concurrency=8",
        "eval_config.attempts_per_prompt=4",
        "eval_config.temperature=0.7",
    ])
    with prewarm.prompt_items_context(hp, self.prompt_items) as items:
      self.assertIs(items, self.prompt_items)
    self.init_fleet.assert_not_called()

  def test_eval_sliding_window_warm_set_and_dispatch_eviction(self):
    self.iter_cls.side_effect = _REAL_PREWARM_ITER
    # Cases covering `b < B` (divisible and non-divisible), `b == B`, and `B=1`.
    cases = [
        (384, 64, 6, 2, 3, 6),
        (320, 64, 5, 2, 3, 5),
        (8, 4, 2, 2, 1, 2),
        (2, 4, 1, 1, 1, 2),
    ]
    for max_conc, attempts, wave_b, chunk_b, lookahead_l0, retain_r in cases:
      with self.subTest(
          max_conc=max_conc,
          attempts=attempts,
          wave_b=wave_b,
          chunk_b=chunk_b,
          lookahead_l0=lookahead_l0,
          retain_r=retain_r,
      ):
        active_pools: set[str] = set()
        fleet = mock.create_autospec(
            sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
        )
        fleet.warm_image.side_effect = (
            lambda img, *, replicas_override=None, wait=True, s=active_pools: (
                s.add(img)
            )
        )
        fleet.unwarm_image.side_effect = (
            lambda img, s=active_pools: s.discard(img)
        )
        self.init_fleet.reset_mock()
        self.init_fleet.return_value = fleet
        self.teardown_fleet.reset_mock()

        num_batches = retain_r + 6
        items: grain.MapDataset[dict[str, object]] = grain.MapDataset.source([
            {
                "prompt": f"p{i}",
                "metadata": {
                    "env_config": {
                        "entry": {"docker_image": f"img_{i // chunk_b}"}
                    }
                },
            }
            for i in range(num_batches * chunk_b)
        ])
        hp = resolve_config.initialize([
            "run_mode=eval",
            "env_kwargs.use_agent_sandbox=true",
            "env_kwargs.scaffold=r2egym",
            f"agentic_grpo_config.max_concurrency={max_conc}",
            f"eval_config.attempts_per_prompt={attempts}",
            "eval_config.temperature=0.7",
        ])

        with prewarm.prompt_items_context(hp, items) as prewarm_items:
          # Startup (`p = 0`): strictly batches `0..L0` warmed.
          self.assertEqual(
              active_pools, {f"img_{k}" for k in range(lookahead_l0 + 1)}
          )

          it = iter(prewarm_items)
          reads = 0

          def _read_to(target: int, iterator=it) -> None:
            nonlocal reads
            while reads < target:
              next(iterator)
              reads += 1

          # After Wave 0 reads (`p = B`): active set matches `0..max(L0, k+1)`.
          _read_to(wave_b)
          k_at_b = (wave_b - 1) // chunk_b
          self.assertEqual(
              active_pools,
              {f"img_{m}" for m in range(max(lookahead_l0, k_at_b + 1) + 1)},
          )

          # After Wave 0 + `iter_dataset_async(prefetch_size=B)` + 1 parked
          # producer item (`p = 2 * B + 1`): bounded to `<= R + 2` batches and
          # retains every batch covering Wave 0 (`0..ceil(B/b)-1`).
          _read_to(2 * wave_b + 1)
          k_at_2b1 = (2 * wave_b) // chunk_b
          expected_warm_lo = max(0, k_at_2b1 - retain_r)
          expected_warm_hi = max(lookahead_l0, k_at_2b1 + 1)
          self.assertEqual(
              active_pools,
              {
                  f"img_{m}"
                  for m in range(expected_warm_lo, expected_warm_hi + 1)
              },
          )
          self.assertLessEqual(len(active_pools), retain_r + 2)
          for wave0_batch in range(math.ceil(wave_b / chunk_b)):
            self.assertIn(f"img_{wave0_batch}", active_pools)

          # Dispatch-relative eviction invariant for both `j = 0` and `j = 1`:
          # Batch `j` stays warm through `p = (j + R + 1) * b` and is unwarmed
          # on `p = (j + R + 1) * b + 1`, which requires `c >= (j + 1) * b + B`.
          for j in (0, 1):
            before_evict = (j + retain_r + 1) * chunk_b
            _read_to(before_evict)
            self.assertIn(f"img_{j}", active_pools)
            _read_to(before_evict + 1)
            self.assertNotIn(f"img_{j}", active_pools)
            self.assertIn(f"img_{j + 1}", active_pools)

          # Draining to EOF keeps final batch warm until context exit.
          remaining = list(it)
          self.assertLen(remaining, num_batches * chunk_b - reads)
          self.assertIn(f"img_{num_batches - 1}", active_pools)

        self.assertEmpty(active_pools)
        self.init_fleet.assert_called_once_with(
            tasks=None,
            max_concurrency=1024,
            num_generations=attempts,
            batch_size=chunk_b,
            max_warmpool_replicas=attempts,
            scaffold="r2egym",
            job_id=_JOB_ID,
            warm_on_init=False,
            teardown_on_exit=False,
        )
        self.teardown_fleet.assert_called_once_with(reap_run=True)

  def test_eval_iter_dataset_async_finite_dataset_and_error_unwinding(self):
    self.iter_cls.side_effect = _REAL_PREWARM_ITER

    async def _consume_all(dataset, prefetch_size):
      out = []
      async for idx, record in dataset_utils.iter_dataset_async(
          dataset, prefetch_size=prefetch_size
      ):
        out.append((idx, record["prompt"]))
      return out

    # Case 1: finite dataset smaller than a single wave (`len <= B`).
    active_small: set[str] = set()
    fleet_small = mock.create_autospec(
        sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
    )

    def _warm_small(img, *, replicas_override=None, wait=True):
      del replicas_override, wait
      active_small.add(img)

    fleet_small.warm_image.side_effect = _warm_small
    fleet_small.unwarm_image.side_effect = active_small.discard
    self.init_fleet.return_value = fleet_small
    small_items: grain.MapDataset[dict[str, object]] = grain.MapDataset.source([
        {"prompt": f"p{i}", "docker_image": f"img_{i}"} for i in range(3)
    ])
    hp_small = resolve_config.initialize([
        "run_mode=eval",
        "env_kwargs.use_agent_sandbox=true",
        "env_kwargs.scaffold=r2egym",
        "agentic_grpo_config.max_concurrency=24",
        "eval_config.attempts_per_prompt=4",
        "eval_config.temperature=0.7",
    ])
    with prewarm.prompt_items_context(hp_small, small_items) as prewarm_items:
      self.assertEqual(active_small, {"img_0", "img_1", "img_2"})
      consumed = asyncio.run(_consume_all(prewarm_items, prefetch_size=6))
      self.assertEqual(consumed, [(0, "p0"), (1, "p1"), (2, "p2")])
      # EOF does not unwarm final pools until context exit.
      self.assertEqual(active_small, {"img_0", "img_1", "img_2"})
    self.assertEmpty(active_small)

    # Case 2: multi-wave finite dataset + exception unwinding.
    active_multi: set[str] = set()
    fleet_multi = mock.create_autospec(
        sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
    )

    def _warm_multi(img, *, replicas_override=None, wait=True):
      del replicas_override, wait
      active_multi.add(img)

    fleet_multi.warm_image.side_effect = _warm_multi
    fleet_multi.unwarm_image.side_effect = active_multi.discard
    self.init_fleet.return_value = fleet_multi
    self.teardown_fleet.reset_mock()
    multi_items: grain.MapDataset[dict[str, object]] = grain.MapDataset.source([
        {"prompt": f"p{i}", "docker_image": f"img_{i // 4}"} for i in range(15)
    ])
    hp_multi = resolve_config.initialize([
        "run_mode=eval",
        "env_kwargs.use_agent_sandbox=true",
        "env_kwargs.scaffold=r2egym",
        "agentic_grpo_config.max_concurrency=16",
        "eval_config.attempts_per_prompt=4",
        "eval_config.temperature=0.7",
    ])
    consumed_multi: list[tuple[int, object]] = []
    warm_at_eof: set[str] = set()
    with self.assertRaisesRegex(RuntimeError, "eval failed"):
      with prewarm.prompt_items_context(hp_multi, multi_items) as prewarm_items:
        consumed_multi = asyncio.run(
            _consume_all(prewarm_items, prefetch_size=4)
        )
        warm_at_eof = set(active_multi)
        raise RuntimeError("eval failed")
    self.assertEqual(consumed_multi, [(i, f"p{i}") for i in range(15)])
    # Batch 0 slid out during multi-wave consumption, while the final batch
    # stayed warm at EOF until context exit unwound on the error.
    self.assertNotIn("img_0", warm_at_eof)
    self.assertIn("img_3", warm_at_eof)
    self.assertEmpty(active_multi)
    self.teardown_fleet.assert_called_once_with(reap_run=True)

  def test_noop_when_agent_sandbox_disabled(self):
    del os.environ["ORCHESTRATOR_ID"]
    with self._wrap(use_agent_sandbox=False) as items:
      self.assertIs(items, self.prompt_items)
    self.init_fleet.assert_not_called()

  def test_prewarm_sandboxes_rejects_invalid_window_bounds(self):
    for use_agent_sandbox in (True, False):
      for field in ("initial_lookahead_steps", "retained_previous_batches"):
        for invalid in (True, False, 0, -1):
          with self.subTest(
              use_agent_sandbox=use_agent_sandbox, field=field, invalid=invalid
          ):
            self.init_fleet.reset_mock()
            with self.assertRaisesRegex(
                ValueError, f"{field} must be positive when set"
            ):
              with prewarm.prewarm_sandboxes(
                  self.prompt_items,
                  batch_size=16,
                  num_generations=8,
                  env_kwargs={
                      "use_agent_sandbox": use_agent_sandbox,
                      "scaffold": "openhands",
                  },
                  max_concurrency=1024,
                  max_warmpool_replicas=4,
                  initial_lookahead_steps=(
                      invalid if field == "initial_lookahead_steps" else None
                  ),
                  retained_previous_batches=(
                      invalid if field == "retained_previous_batches" else None
                  ),
              ):
                pass
            self.init_fleet.assert_not_called()

  def test_lifecycle_and_error_unwinding(self):
    self.iter_cls.return_value.__iter__.return_value = iter(
        [{"prompt": "p0"}]
    )
    with self._wrap() as items:
      self.assertFalse(hasattr(items, "close"))
      self.assertEqual(list(items), [{"prompt": "p0"}])
      self.assertEqual(self.cleanup_calls, [])

    self.init_fleet.assert_called_once_with(
        tasks=None,
        max_concurrency=1024,
        num_generations=8,
        batch_size=16,
        max_warmpool_replicas=4,
        scaffold="openhands",
        job_id=_JOB_ID,
        warm_on_init=False,
        teardown_on_exit=False,
    )
    self.iter_cls.assert_called_once_with(
        self.prompt_items,
        fleet=self.init_fleet.return_value,
        num_generations=8,
        batch_size=16,
        max_warmpool_replicas=4,
        initial_lookahead_steps=2,
        retained_previous_batches=4,
        unwarm_on_exhaustion=False,
        scaffold="openhands",
    )
    self.assertEqual(self.cleanup_calls, ["close", "teardown(reap=True)"])

    self.cleanup_calls.clear()
    with self.assertRaisesRegex(RuntimeError, "boom"), self._wrap():
      raise RuntimeError("boom")
    self.assertEqual(self.cleanup_calls, ["close", "teardown(reap=True)"])

    self.cleanup_calls.clear()
    self.iter_cls.side_effect = RuntimeError("iterator init failed")
    with self.assertRaisesRegex(RuntimeError, "iterator init failed"):
      with self._wrap():
        pass
    self.assertEqual(self.cleanup_calls, ["teardown(reap=True)"])

    del os.environ["ORCHESTRATOR_ID"]
    with self.assertRaisesRegex(KeyError, "ORCHESTRATOR_ID"), self._wrap():
      pass

  def test_retains_in_flight_batches_until_close(self):
    self.iter_cls.side_effect = _REAL_PREWARM_ITER
    for batch_size, max_staleness in ((1, 0), (1, 1), (2, 1), (16, 1)):
      fleet = mock.create_autospec(
          sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
      )
      self.init_fleet.return_value = fleet
      retained = 2 * max_staleness + math.ceil(2 / batch_size)
      num_batches = retained + 4
      items: grain.MapDataset[dict[str, object]] = grain.MapDataset.source([
          {
              "prompt": f"p{i}",
              "metadata": {
                  "env_config": {
                      "entry": {"docker_image": f"img_{i // batch_size}"}
                  }
              },
          }
          for i in range(num_batches * batch_size)
      ])
      with prewarm.prewarm_sandboxes(
          items,
          batch_size=batch_size,
          num_generations=2,
          max_staleness=max_staleness,
          env_kwargs={"use_agent_sandbox": True, "scaffold": "r2egym"},
          max_concurrency=64,
          max_warmpool_replicas=4,
      ) as prewarm_items:
        # Startup warms strictly batches 0..max_staleness+1 upfront.
        warmed_at_startup = {
            c.args[0] for c in fleet.warm_image.call_args_list
        }
        self.assertEqual(
            warmed_at_startup,
            {f"img_{b}" for b in range(max_staleness + 2)},
        )

        it = iter(prewarm_items)
        # With `trajectory_completion`, `StandardRLProgram` can read
        # `2 * max_staleness + 1` batches plus 2 items past batch 0 while
        # batch 0 is still rolling out.
        in_flight_reads = (2 * max_staleness + 2) * batch_size + 2
        for _ in range(in_flight_reads):
          next(it)
        unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
        self.assertNotIn("img_0", unwarmed)
        evicting_reads = (retained + 2) * batch_size + 1
        for _ in range(evicting_reads - in_flight_reads):
          next(it)
        unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
        self.assertIn("img_0", unwarmed)

        last_image = f"img_{num_batches - 1}"
        self.assertLen(list(it), num_batches * batch_size - evicting_reads)
        unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
        self.assertNotIn(last_image, unwarmed)
      unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
      self.assertIn(last_image, unwarmed)

  def test_iter_dataset_async_eof_keeps_final_pools_until_context_exit(self):
    fleet = mock.create_autospec(
        sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
    )
    self.init_fleet.return_value = fleet
    self.iter_cls.side_effect = _REAL_PREWARM_ITER
    items: grain.MapDataset[dict[str, object]] = grain.MapDataset.source([
        {"prompt": "p0", "docker_image": "img_0"},
        {"prompt": "p1", "docker_image": "img_1"},
    ])

    async def _consume_all(dataset):
      out = []
      async for _, record in dataset_utils.iter_dataset_async(
          dataset, prefetch_size=1
      ):
        out.append(record["prompt"])
      return out

    with prewarm.prewarm_sandboxes(
        items,
        batch_size=1,
        num_generations=2,
        max_staleness=0,
        env_kwargs={"use_agent_sandbox": True, "scaffold": "r2egym"},
        max_concurrency=16,
        max_warmpool_replicas=4,
    ) as prewarm_items:
      consumed = asyncio.run(_consume_all(prewarm_items))
      self.assertEqual(consumed, ["p0", "p1"])
      # `iter_dataset_async` hit EOF, yet final-batch pools stay warm while
      # in-flight rollouts complete.
      fleet.unwarm_image.assert_not_called()
    unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
    self.assertEqual(unwarmed, {"img_0", "img_1"})

  def test_iter_dataset_async_resume_with_skip_count(self):
    fleet = mock.create_autospec(
        sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
    )
    self.init_fleet.return_value = fleet
    self.iter_cls.side_effect = _REAL_PREWARM_ITER
    items: grain.MapDataset[dict[str, object]] = grain.MapDataset.source([
        {"prompt": f"p{i}", "docker_image": f"img_{i}"} for i in range(5)
    ])

    async def _consume_after_skip(dataset):
      out = []
      async for idx, record in dataset_utils.iter_dataset_async(
          dataset, skip_count=2, prefetch_size=1
      ):
        out.append((idx, record["prompt"]))
      return out

    with prewarm.prewarm_sandboxes(
        items,
        batch_size=1,
        num_generations=2,
        max_staleness=0,
        env_kwargs={"use_agent_sandbox": True, "scaffold": "r2egym"},
        max_concurrency=16,
        max_warmpool_replicas=4,
    ) as prewarm_items:
      consumed = asyncio.run(_consume_after_skip(prewarm_items))
      self.assertEqual(consumed, [(2, "p2"), (3, "p3"), (4, "p4")])
    unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
    self.assertIn("img_4", unwarmed)

  def test_early_cancel_races_close_end_to_end_through_prewarm_sandboxes(self):
    entered_warm = threading.Event()
    release_warm = threading.Event()
    fleet = mock.create_autospec(
        sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
    )

    def _warm_image(image, *, replicas_override=None, wait=True):
      del replicas_override, wait
      if image == "img_3":
        entered_warm.set()
        release_warm.wait(timeout=5.0)

    fleet.warm_image.side_effect = _warm_image
    self.init_fleet.return_value = fleet
    self.iter_cls.side_effect = _REAL_PREWARM_ITER
    items: grain.MapDataset[dict[str, object]] = grain.MapDataset.source([
        {"prompt": f"p{i}", "docker_image": f"img_{i}"} for i in range(6)
    ])

    async def _consume_until_blocked(dataset):
      async for idx, rec in dataset_utils.iter_dataset_async(
          dataset, prefetch_size=1
      ):
        self.assertEqual((idx, rec["prompt"]), (0, "p0"))
        # Wait until prefetch thread blocks inside warm_image("img_3").
        await asyncio.to_thread(entered_warm.wait, 5.0)
        break

    release_timer = threading.Timer(0.05, release_warm.set)
    with prewarm.prewarm_sandboxes(
        items,
        batch_size=1,
        num_generations=2,
        max_staleness=0,
        env_kwargs={"use_agent_sandbox": True, "scaffold": "r2egym"},
        max_concurrency=16,
        max_warmpool_replicas=4,
    ) as prewarm_items:
      asyncio.run(_consume_until_blocked(prewarm_items))
      # Exiting the context now invokes close() while __next__() is still
      # blocked inside warm_image("img_3"); the timer unblocks it mid-close.
      release_timer.start()
    release_timer.join(timeout=5.0)
    unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
    self.assertIn("img_3", unwarmed)


if __name__ == "__main__":
  absltest.main()
