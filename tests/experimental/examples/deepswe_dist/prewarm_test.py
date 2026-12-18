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
from collections.abc import Callable
import os
import threading
import time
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
from tunix.deployment.launch import resolve_config
from tunix.examples.rl.deepswe import deepswe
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
            maxlen=max(0, int(keep_finished))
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

  def _wait_until(
      self, predicate: Callable[[], bool], timeout_s: float = 5.0
  ) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
      time.sleep(0.01)

  def _wait_for_unwarmed(
      self, fleet: mock.MagicMock, expected: set[str], timeout_s: float = 5.0
  ) -> set[str]:
    unwarmed: set[str] = set()

    def _ready() -> bool:
      nonlocal unwarmed
      unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
      return expected.issubset(unwarmed)

    self._wait_until(_ready, timeout_s=timeout_s)
    return unwarmed

  def test_prompt_items_context_supports_drop_zero_variance_groups(self):
    hp = resolve_config.initialize([
        "batch_size=16",
        "agentic_grpo_config.num_generations=8",
        "agentic_grpo_config.drop_zero_variance_groups=true",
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
        max_staleness=0,
        env_kwargs=hp.config_mapping("env_kwargs"),
        max_concurrency=1024,
        max_warmpool_replicas=8,
    )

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
        ),
        # Non-divisible M // a: M=10, a=4 -> B=2, b=2, L0=1.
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
        ),
        # Non-divisible B / b: M=320, a=64 -> B=5, b=2, L0=3.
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
        ),
        # attempts > max_in_flight_attempts: M=2, a=4 -> B=1, b=1, L0=1.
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
        ),
    ]
    for overrides, expected_b, expected_a, expected_l0 in cases:
      with self.subTest(
          batch_size=expected_b,
          attempts=expected_a,
          lookahead=expected_l0,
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
    )

  def test_prompt_items_context_uses_peak_adaptive_round_size(self):
    hp = resolve_config.initialize([
        "batch_size=4",
        "agentic_grpo_config.num_generations=8",
        "agentic_grpo_config.drop_zero_variance_groups=true",
        "agentic_grpo_config.adaptive_sampling_round_sizes=[4,12,16]",
    ])
    with mock.patch.object(
        prewarm, "prewarm_sandboxes", autospec=True
    ) as prewarm_fn:
      prewarm.prompt_items_context(hp, self.prompt_items)
    prewarm_fn.assert_called_once_with(
        self.prompt_items,
        batch_size=4,
        num_generations=16,
        max_staleness=0,
        env_kwargs=hp.config_mapping("env_kwargs"),
        max_concurrency=1024,
        max_warmpool_replicas=16,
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
    with prewarm.prompt_items_context(hp, self.prompt_items) as scope:
      self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
      self.assertIs(scope.items, self.prompt_items)
      self.assertIsNone(scope.on_prompt_finished)
    self.init_fleet.assert_not_called()

  def test_eval_prewarm_warm_set_and_completion_retirement(self):
    self.iter_cls.side_effect = _REAL_PREWARM_ITER
    # Cases covering `b < B` (divisible and non-divisible), `b == B`, and `B=1`.
    cases = [
        (384, 64, 6, 2, 3),
        (320, 64, 5, 2, 3),
        (8, 4, 2, 2, 1),
        (2, 4, 1, 1, 1),
    ]
    for max_conc, attempts, wave_b, chunk_b, lookahead_l0 in cases:
      with self.subTest(
          max_conc=max_conc,
          attempts=attempts,
          wave_b=wave_b,
          chunk_b=chunk_b,
          lookahead_l0=lookahead_l0,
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

        num_batches = lookahead_l0 + 4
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

        with prewarm.prompt_items_context(hp, items) as scope:
          self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
          assert scope.on_prompt_finished is not None
          # Startup (`p = 0`): strictly batches `0..L0` warmed.
          self.assertEqual(
              active_pools, {f"img_{k}" for k in range(lookahead_l0 + 1)}
          )

          it = iter(scope.items)
          reads = 0

          def _read_to(target: int, iterator=it) -> None:
            nonlocal reads
            while reads < target:
              next(iterator)
              reads += 1

          # Reading through Wave 0 and beyond retains batch 0 until its items
          # explicitly complete via `on_prompt_finished`.
          _read_to(min(num_batches * chunk_b, 2 * wave_b + 1))
          self.assertIn("img_0", active_pools)

          # Finishing all items in batch 0 retires `img_0` while keeping batch 1
          # active.
          for idx in range(chunk_b):
            scope.on_prompt_finished(idx)
          self._wait_until(lambda s=active_pools: "img_0" not in s)
          unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
          self.assertIn("img_0", unwarmed)
          self.assertNotIn("img_0", active_pools)
          self.assertIn("img_1", active_pools)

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
    with prewarm.prompt_items_context(hp_small, small_items) as scope:
      self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
      self.assertEqual(active_small, {"img_0", "img_1", "img_2"})
      consumed = asyncio.run(_consume_all(scope.items, prefetch_size=6))
      self.assertEqual(consumed, [(0, "p0"), (1, "p1"), (2, "p2")])
      # EOF does not unwarm final pools until context exit.
      self.assertEqual(active_small, {"img_0", "img_1", "img_2"})
    self.assertEmpty(active_small)

    # Case 2: multi-wave finite dataset + completion retirement + unwinding.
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
      with prewarm.prompt_items_context(hp_multi, multi_items) as scope:
        assert scope.on_prompt_finished is not None
        consumed_multi = asyncio.run(_consume_all(scope.items, prefetch_size=4))
        for idx in range(4):
          scope.on_prompt_finished(idx)
        self._wait_until(lambda: "img_0" not in active_multi)
        warm_at_eof = set(active_multi)
        raise RuntimeError("eval failed")
    self.assertEqual(consumed_multi, [(i, f"p{i}") for i in range(15)])
    # Batch 0 retired once its prompts finished, while the final batch stayed
    # warm at EOF until context exit unwound on the error.
    self.assertNotIn("img_0", warm_at_eof)
    self.assertIn("img_3", warm_at_eof)
    self.assertEmpty(active_multi)
    self.teardown_fleet.assert_called_once_with(reap_run=True)

  def test_noop_when_agent_sandbox_disabled(self):
    del os.environ["ORCHESTRATOR_ID"]
    with self._wrap(use_agent_sandbox=False) as scope:
      self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
      self.assertIs(scope.items, self.prompt_items)
      self.assertIsNone(scope.on_prompt_finished)
    self.init_fleet.assert_not_called()

  def test_prewarm_sandboxes_rejects_invalid_window_bounds(self):
    for use_agent_sandbox in (True, False):
      for invalid in (True, False, 0, -1):
        with self.subTest(use_agent_sandbox=use_agent_sandbox, invalid=invalid):
          self.init_fleet.reset_mock()
          with self.assertRaisesRegex(
              ValueError, "initial_lookahead_steps must be positive when set"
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
                initial_lookahead_steps=invalid,
            ):
              pass
          self.init_fleet.assert_not_called()

  def test_lifecycle_and_error_unwinding(self):
    self.iter_cls.return_value.__iter__.return_value = iter(
        [{"prompt": "p0"}]
    )
    with self._wrap() as scope:
      self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
      self.assertFalse(hasattr(scope.items, "close"))
      self.assertEqual(
          scope.on_prompt_finished, self.iter_cls.return_value.finish_item
      )
      self.assertEqual(list(scope.items), [{"prompt": "p0"}])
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

  def test_retains_in_flight_items_until_on_prompt_finished_or_close(self):
    self.iter_cls.side_effect = _REAL_PREWARM_ITER
    for batch_size, max_staleness in ((1, 0), (1, 1), (2, 1)):
      fleet = mock.create_autospec(
          sandbox_utils.SandboxFleetLike, instance=True, tasks=[], plan_=None
      )
      self.init_fleet.return_value = fleet
      num_batches = max_staleness + 6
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
      ) as scope:
        self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
        assert scope.on_prompt_finished is not None
        # Startup warms strictly batches 0..max_staleness+1 upfront.
        warmed_at_startup = {
            c.args[0] for c in fleet.warm_image.call_args_list
        }
        self.assertEqual(
            warmed_at_startup,
            {f"img_{b}" for b in range(max_staleness + 2)},
        )

        # Reading all items ahead (e.g. under dynamic ZVF resampling) keeps
        # straggler batch 0 warm until its items explicitly finish.
        self.assertLen(list(scope.items), num_batches * batch_size)
        fleet.unwarm_image.assert_not_called()

        for idx in range(batch_size):
          scope.on_prompt_finished(idx)
        unwarmed = self._wait_for_unwarmed(fleet, {"img_0"})
        self.assertIn("img_0", unwarmed)
        last_image = f"img_{num_batches - 1}"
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
    ) as scope:
      self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
      consumed = asyncio.run(_consume_all(scope.items))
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

    async def _consume_after_skip(dataset, on_skip):
      out = []
      async for idx, record in dataset_utils.iter_dataset_async(
          dataset, skip_count=2, prefetch_size=1, on_skip=on_skip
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
    ) as scope:
      self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
      consumed = asyncio.run(
          _consume_after_skip(scope.items, scope.on_prompt_finished)
      )
      self.assertEqual(consumed, [(2, "p2"), (3, "p3"), (4, "p4")])
      unwarmed_during = self._wait_for_unwarmed(fleet, {"img_0", "img_1"})
      self.assertEqual(unwarmed_during, {"img_0", "img_1"})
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
    ) as scope:
      self.assertIsInstance(scope, dataset_utils.PromptItemsScope)
      asyncio.run(_consume_until_blocked(scope.items))
      # Exiting the context now invokes close() while __next__() is still
      # blocked inside warm_image("img_3"); the timer unblocks it mid-close.
      release_timer.start()
    release_timer.join(timeout=5.0)
    unwarmed = {c.args[0] for c in fleet.unwarm_image.call_args_list}
    self.assertIn("img_3", unwarmed)


if __name__ == "__main__":
  absltest.main()
