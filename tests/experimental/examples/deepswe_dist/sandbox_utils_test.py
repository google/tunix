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

"""Unit tests for tunix.experimental.examples.deepswe_dist.sandbox_utils."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import hashlib
import threading
from unittest import mock

from absl.testing import absltest
import numpy as np
from tunix.experimental.examples.deepswe_dist import sandbox_utils


@dataclasses.dataclass
class FakeTask:
  id: str
  image: str
  metadata: dict[str, object]


@dataclasses.dataclass
class FakePlanEntry:
  image: str
  replicas: int


class FakeFleetPlan:

  def __init__(self, entries: list[FakePlanEntry]):
    self.entries = entries
    self._by_image = {e.image: e for e in entries}

  def for_image(self, image: str) -> FakePlanEntry | None:
    return self._by_image.get(image)


@dataclasses.dataclass
class FakeFleetConfig:
  clusters: list[object] = dataclasses.field(default_factory=list)
  max_concurrent: int = 1
  window_size: int | None = None
  max_warmpool_size: int = 8
  warm_per_task: bool = False
  install_teardown_hooks: bool = True
  run_id: str | None = None
  template_name_prefix: str = "r2e-img-"
  labels: dict[str, str] = dataclasses.field(
      default_factory=lambda: {"app": "agent-sandbox-rl"}
  )
  pod_template: dict[str, object] | None = None


@dataclasses.dataclass
class FakeClusterConfig:
  name: str = "default"
  namespace: str = "default"
  node_selector: dict[str, str] | None = None
  tolerations: list[dict[str, object]] | None = None
  in_cluster: bool = False


class FakeSandboxFleet:
  """Typed fake matching `agent_sandbox_rl.fleet.SandboxFleet` at 9afee7039342."""

  def __init__(self, config: FakeFleetConfig | None = None):
    self._lock = threading.Lock()
    self.config = config or FakeFleetConfig()
    self.run_id = self.config.run_id or "default-run"
    self.plan_: FakeFleetPlan | None = None
    self.tasks: list[object] = []
    self.warm_calls: list[tuple[str, int | None, bool]] = []
    self.warm_images_calls: list[tuple[list[str], int | None, bool]] = []
    self.set_replicas_calls: list[tuple[str, int]] = []
    self.unwarm_calls: list[str] = []
    self.active_pools: dict[str, int] = {}
    self.preflight_called = False
    self.teardown_hooks_installed = False

  def load_tasks(
      self,
      source: list[object],
      *,
      image_rewrite: Callable[[str], str] | None = None,
  ) -> list[object]:
    del image_rewrite
    with self._lock:
      self.tasks = list(source)
      return self.tasks

  def preflight(self) -> dict[str, object]:
    self.preflight_called = True
    return {"default": True}

  def plan(self) -> FakeFleetPlan:
    with self._lock:
      seen: list[str] = []
      for t in self.tasks:
        img = t.image if isinstance(t, FakeTask) else str(t)
        if img not in seen:
          seen.append(img)
      entries = [
          FakePlanEntry(image=img, replicas=self.config.max_warmpool_size)
          for img in seen
      ]
      self.plan_ = FakeFleetPlan(entries)
      return self.plan_

  def warm_images(
      self,
      images: list[str],
      *,
      replicas_override: int | None = None,
      wait: bool = True,
  ) -> None:
    with self._lock:
      self.warm_images_calls.append((list(images), replicas_override, wait))
      reps = (
          replicas_override
          if replicas_override is not None
          else self.config.max_warmpool_size
      )
      for img in images:
        self.active_pools[img] = reps

  def warm_image(
      self,
      image: str,
      *,
      replicas_override: int | None = None,
      wait: bool = True,
  ) -> None:
    with self._lock:
      if self.plan_ is None or self.plan_.for_image(image) is None:
        raise KeyError(f"image not in plan: {image}")
      self.warm_calls.append((image, replicas_override, wait))
      self.active_pools[image] = (
          replicas_override
          if replicas_override is not None
          else self.config.max_warmpool_size
      )

  def set_pool_replicas(self, image: str, replicas: int) -> None:
    with self._lock:
      self.set_replicas_calls.append((image, replicas))
      self.active_pools[image] = replicas

  def unwarm_image(self, image: str) -> None:
    with self._lock:
      self.unwarm_calls.append(image)
      self.active_pools.pop(image, None)

  def teardown(self) -> dict[str, object] | None:
    with self._lock:
      self.active_pools.clear()
      return None

  def _install_teardown_hooks(self) -> None:
    self.teardown_hooks_installed = True


class FakeAgentSandboxRLModule:
  Task = FakeTask  # pylint: disable=invalid-name
  FleetConfig = FakeFleetConfig  # pylint: disable=invalid-name
  ClusterConfig = FakeClusterConfig  # pylint: disable=invalid-name
  SandboxFleet = FakeSandboxFleet  # pylint: disable=invalid-name


class SandboxUtilsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._modules_patch = mock.patch.dict(
        "sys.modules", {"agent_sandbox_rl": FakeAgentSandboxRLModule}
    )
    self._modules_patch.start()
    self.addCleanup(self._modules_patch.stop)
    sandbox_utils._GLOBAL_FLEET = None
    sandbox_utils._GLOBAL_IMAGE_REWRITE_FN = None

  def test_prewarm_iterator_registers_plan_and_warms_pools(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_A"},
        {"prompt": "p1", "docker_image": "img_A"},
        {"prompt": "p2", "docker_image": "img_B"},
        {"prompt": "p3", "docker_image": "img_B"},
        {"prompt": "p4", "docker_image": "img_C"},
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=4,
        batch_size=2,
    )

    self.assertIsNotNone(fleet.plan_)
    self.assertIsNotNone(fleet.plan_.for_image("img_A"))
    self.assertIsNotNone(fleet.plan_.for_image("img_B"))
    self.assertCountEqual(
        fleet.warm_calls,
        [("img_A", 8, False), ("img_B", 8, False)],
    )
    self.assertEqual(fleet.active_pools, {"img_A": 8, "img_B": 8})

    # Consume batch 0 (p0, p1)
    self.assertEqual(next(iterator)["prompt"], "p0")
    self.assertEqual(next(iterator)["prompt"], "p1")

    # Step 2 transitions batch 0 -> previous, batch 1 -> current,
    # and batch 2 (img_C: 4) -> next.
    self.assertEqual(next(iterator)["prompt"], "p2")
    self.assertIsNotNone(fleet.plan_.for_image("img_C"))
    self.assertEqual(fleet.warm_calls[-1], ("img_C", 4, False))
    self.assertLen(fleet.warm_calls, 3)
    self.assertEqual(
        fleet.active_pools, {"img_A": 8, "img_B": 8, "img_C": 4}
    )
    self.assertEqual(next(iterator)["prompt"], "p3")

    # Step 4 retires img_A (since max_staleness=0 retains 1 previous batch)
    self.assertEqual(next(iterator)["prompt"], "p4")
    self.assertIn("img_A", fleet.unwarm_calls)
    self.assertEqual(fleet.active_pools, {"img_B": 8, "img_C": 4})

    with self.assertRaises(StopIteration):
      next(iterator)

    iterator.close()
    self.assertEqual(fleet.active_pools, {})

  def test_initial_lookahead_and_retained_previous_batches(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_A"},
        {"prompt": "p1", "docker_image": "img_B"},
        {"prompt": "p2", "docker_image": "img_C"},
        {"prompt": "p3", "docker_image": "img_D"},
    ]
    # Default initial_lookahead_steps follows lookahead_steps (1) even when
    # retained_previous_batches > 1.
    default_iter = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=4,
        batch_size=1,
        retained_previous_batches=2,
    )
    self.assertEqual(default_iter.initial_lookahead_batches, 1)
    self.assertEqual(fleet.active_pools, {"img_A": 4, "img_B": 4})
    default_iter.close()

    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=4))
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=4,
        batch_size=1,
        initial_lookahead_steps=2,
        retained_previous_batches=2,
    )
    # Explicit initial_lookahead_steps=2 warms batches 0..2 upfront.
    self.assertEqual(
        fleet.active_pools, {"img_A": 4, "img_B": 4, "img_C": 4}
    )
    self.assertEmpty([call for call in fleet.warm_calls if call[2]])
    self.assertEqual(next(iterator)["prompt"], "p0")
    self.assertEqual(next(iterator)["prompt"], "p1")
    self.assertNotIn("img_A", fleet.unwarm_calls)
    self.assertEqual(next(iterator)["prompt"], "p2")
    self.assertEqual(fleet.active_pools.get("img_D"), 4)
    self.assertNotIn("img_A", fleet.unwarm_calls)
    self.assertEqual(next(iterator)["prompt"], "p3")
    self.assertIn("img_A", fleet.unwarm_calls)
    self.assertNotIn("img_B", fleet.unwarm_calls)
    iterator.close()

  def test_scales_pool_replicas_when_shared_image_count_changes(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=16))
    dataset = [
        {"prompt": "p0", "docker_image": "img_A"},
        {"prompt": "p1", "docker_image": "img_B"},
        {"prompt": "p2", "docker_image": "img_A"},
        {"prompt": "p3", "docker_image": "img_C"},
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=4,
        batch_size=1,
        retained_previous_batches=1,
    )
    self.assertEqual(fleet.active_pools, {"img_A": 4, "img_B": 4})

    # Batch 0 consumed; Batch 1 becomes current and Batch 2 (img_A) enters
    # lookahead while Batch 0 (img_A) is retained in previous -> scales 4 -> 8.
    self.assertEqual(next(iterator)["prompt"], "p0")
    self.assertEqual(next(iterator)["prompt"], "p1")
    self.assertEqual(fleet.set_replicas_calls, [("img_A", 8)])
    self.assertEqual(fleet.active_pools["img_A"], 8)

    # Batch 0 retires from previous while Batch 2 (img_A) is current -> 8 -> 4.
    self.assertEqual(next(iterator)["prompt"], "p2")
    self.assertEqual(fleet.set_replicas_calls, [("img_A", 8), ("img_A", 4)])
    self.assertEqual(fleet.active_pools["img_A"], 4)
    iterator.close()

  def test_lookahead_steps_clamping_and_validation_guards(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": f"p{i}", "docker_image": f"img_{i}"} for i in range(5)
    ]
    with self.assertRaisesRegex(ValueError, "lookahead_steps must be positive"):
      sandbox_utils.PrewarmDatasetIterator(
          dataset, fleet=fleet, batch_size=1, lookahead_steps=0
      )
    with self.assertRaisesRegex(
        ValueError, "initial_lookahead_steps must be positive"
    ):
      sandbox_utils.PrewarmDatasetIterator(
          dataset, fleet=fleet, batch_size=1, initial_lookahead_steps=0
      )
    with self.assertRaisesRegex(
        ValueError, "retained_previous_batches must be positive"
    ):
      sandbox_utils.PrewarmDatasetIterator(
          dataset, fleet=fleet, batch_size=1, retained_previous_batches=0
      )

    # lookahead_steps=3 overrides smaller initial_lookahead_steps=1.
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=2,
        batch_size=1,
        lookahead_steps=3,
        initial_lookahead_steps=1,
        retained_previous_batches=1,
    )
    self.assertEqual(iterator.lookahead_batches, 3)
    self.assertEqual(iterator.initial_lookahead_batches, 3)
    self.assertEqual(
        set(fleet.active_pools), {"img_0", "img_1", "img_2", "img_3"}
    )
    # Advancing refills back up to lookahead_steps=3 (img_4 warmed).
    self.assertEqual(next(iterator)["prompt"], "p0")
    self.assertEqual(next(iterator)["prompt"], "p1")
    self.assertIn("img_4", fleet.active_pools)
    iterator.close()

  def test_init_warm_failure_cleans_up_already_warmed_pools(self):
    class InitFailingFleet(FakeSandboxFleet):

      def warm_image(
          self,
          image: str,
          *,
          replicas_override: int | None = None,
          wait: bool = True,
      ) -> None:
        if image == "img_bad":
          raise RuntimeError("init warm failed for img_bad")
        super().warm_image(
            image, replicas_override=replicas_override, wait=wait
        )

    fleet = InitFailingFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_ok"},
        {"prompt": "p1", "docker_image": "img_bad"},
    ]
    with self.assertRaisesRegex(RuntimeError, "init warm failed for img_bad"):
      sandbox_utils.PrewarmDatasetIterator(
          dataset, fleet=fleet, num_generations=2, batch_size=1
      )
    self.assertIn("img_ok", fleet.unwarm_calls)
    self.assertEqual(fleet.active_pools, {})

  def test_fleet_ops_run_concurrently(self):
    barrier = threading.Barrier(2, timeout=5.0)

    class BarrierFleet(FakeSandboxFleet):

      def warm_image(
          self,
          image: str,
          *,
          replicas_override: int | None = None,
          wait: bool = True,
      ) -> None:
        # Both images must enter warm_image concurrently to pass the barrier.
        barrier.wait()
        super().warm_image(
            image, replicas_override=replicas_override, wait=wait
        )

    fleet = BarrierFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_0"},
        {"prompt": "p1", "docker_image": "img_1"},
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=2, batch_size=1
    )
    self.assertEqual(set(fleet.active_pools), {"img_0", "img_1"})
    iterator.close()

  def test_multiple_failures_logged_and_next_marks_closed(self):
    class MultiFailingFleet(FakeSandboxFleet):

      def warm_image(
          self,
          image: str,
          *,
          replicas_override: int | None = None,
          wait: bool = True,
      ) -> None:
        if image in ("img_bad_1", "img_bad_2"):
          raise RuntimeError(f"warm failed for {image}")
        super().warm_image(
            image, replicas_override=replicas_override, wait=wait
        )

    fleet = MultiFailingFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_0"},
        {"prompt": "p1", "docker_image": "img_0"},
        {"prompt": "p2", "docker_image": "img_ok"},
        {"prompt": "p3", "docker_image": "img_ok"},
        {"prompt": "p4", "docker_image": "img_bad_1"},
        {"prompt": "p5", "docker_image": "img_bad_2"},
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=2,
        batch_size=2,
        retained_previous_batches=1,
    )
    self.assertEqual(next(iterator)["prompt"], "p0")
    self.assertEqual(next(iterator)["prompt"], "p1")
    self.assertIn("img_ok", fleet.active_pools)

    # Batch transition fails on both img_bad_1 and img_bad_2 in one pass.
    with self.assertLogs(level="ERROR") as logs:
      with self.assertRaisesRegex(RuntimeError, "warm failed for img_bad"):
        next(iterator)
    joined_logs = "\n".join(logs.output)
    self.assertIn("img_bad_1", joined_logs)
    self.assertIn("img_bad_2", joined_logs)
    # Iterator is marked closed after error, while close() cleans up live pools.
    with self.assertRaises(StopIteration):
      next(iterator)
    self.assertNotIn("img_bad_1", iterator._active_replicas)  # pylint: disable=protected-access
    self.assertIn("img_ok", iterator._active_replicas)  # pylint: disable=protected-access
    iterator.close()
    self.assertIn("img_ok", fleet.unwarm_calls)
    self.assertEqual(fleet.active_pools, {})

  def test_close_unwarms_remaining_pools_when_one_unwarm_fails(self):
    class FailingUnwarmFleet(FakeSandboxFleet):

      def unwarm_image(self, image: str) -> None:
        if image == "img_0":
          raise RuntimeError("unwarm failed for img_0")
        super().unwarm_image(image)

    fleet = FailingUnwarmFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_0"},
        {"prompt": "p1", "docker_image": "img_1"},
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=2, batch_size=1
    )
    with self.assertLogs(level="ERROR") as logs:
      with self.assertRaisesRegex(RuntimeError, "unwarm failed for img_0"):
        iterator.close()
    self.assertIn("img_0", "\n".join(logs.output))
    self.assertIn("img_1", fleet.unwarm_calls)
    self.assertEqual(iterator._active_replicas, {})  # pylint: disable=protected-access

  def test_close_serializes_with_in_flight_next(self):
    entered_warm = threading.Event()
    release_warm = threading.Event()

    class BlockingWarmFleet(FakeSandboxFleet):

      def warm_image(
          self,
          image: str,
          *,
          replicas_override: int | None = None,
          wait: bool = True,
      ) -> None:
        if image == "img_2":
          entered_warm.set()
          release_warm.wait(timeout=5.0)
        super().warm_image(
            image, replicas_override=replicas_override, wait=wait
        )

    fleet = BlockingWarmFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_0"},
        {"prompt": "p1", "docker_image": "img_1"},
        {"prompt": "p2", "docker_image": "img_2"},
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=2,
        batch_size=1,
        retained_previous_batches=1,
    )
    self.assertEqual(next(iterator)["prompt"], "p0")

    next_results: list[object] = []
    next_thread = threading.Thread(
        target=lambda: next_results.append(next(iterator))
    )
    next_thread.start()
    self.assertTrue(entered_warm.wait(timeout=5.0))

    close_done = threading.Event()

    def _run_close() -> None:
      iterator.close()
      close_done.set()

    close_thread = threading.Thread(target=_run_close)
    close_thread.start()
    # close() must block until the in-flight __next__() finishes _interact_fleet
    self.assertFalse(close_done.wait(timeout=0.05))

    release_warm.set()
    next_thread.join(timeout=5.0)
    close_thread.join(timeout=5.0)
    self.assertTrue(close_done.is_set())
    self.assertEqual(next_results[0]["prompt"], "p1")
    self.assertIn("img_2", fleet.unwarm_calls)
    self.assertEqual(fleet.active_pools, {})
    with self.assertRaises(StopIteration):
      next(iterator)

  def test_init_global_fleet_rollout_worker_registers_plan_on_singleton_reuse(
      self,
  ):
    fleet1 = sandbox_utils.init_global_fleet(
        tasks=[{"instance_id": "id_1", "docker_image": "img_1"}],
        num_generations=16,
        job_id="tsbao-mlperf-35b-orch",
        warm_on_init=False,
        teardown_on_exit=False,
    )
    expected_run_id = hashlib.sha256(
        b"tsbao-mlperf-35b-orch"
    ).hexdigest()[:8]
    self.assertEqual(fleet1.run_id, expected_run_id)
    self.assertEqual(
        fleet1.config.template_name_prefix, "r2e-tsbao-mlperf-35b-"
    )
    self.assertEqual(
        fleet1.config.labels["agent-sandbox-rl-run"],
        expected_run_id,
    )
    self.assertEqual(
        fleet1.config.labels["app.kubernetes.io/created-by"],
        "tsbao-mlperf-35b-orch",
    )
    self.assertIsNotNone(fleet1.plan_)
    self.assertIsNotNone(fleet1.plan_.for_image("img_1"))
    self.assertEqual(fleet1.warm_images_calls, [])
    self.assertFalse(fleet1.preflight_called)
    self.assertFalse(getattr(fleet1, "_torndown", True))
    self.assertFalse(fleet1.teardown_hooks_installed)

    # Episode 2+ reuses the singleton and registers the new task image in plan_
    # via load_tasks + plan().
    fleet2 = sandbox_utils.init_global_fleet(
        tasks=[{"instance_id": "id_2", "docker_image": "img_2"}],
        num_generations=16,
        job_id="tsbao-mlperf-35b-orch",
        warm_on_init=False,
        teardown_on_exit=False,
    )
    self.assertIs(fleet2, fleet1)
    self.assertIsNotNone(fleet2.plan_.for_image("img_1"))
    self.assertIsNotNone(fleet2.plan_.for_image("img_2"))

  def test_init_global_fleet_raises_when_fleet_ignores_shared_run_id(self):
    class BrokenSandboxFleet(FakeSandboxFleet):

      def __init__(self, config: FakeFleetConfig | None = None):
        super().__init__(config)
        self.run_id = "random-uuid-ignored-config"

    with mock.patch.object(
        FakeAgentSandboxRLModule, "SandboxFleet", BrokenSandboxFleet
    ):
      with self.assertRaisesRegex(
          RuntimeError, "did not honor shared run_id/template_name_prefix"
      ):
        sandbox_utils.init_global_fleet(
            tasks=[{"instance_id": "id_1", "docker_image": "img_1"}],
            job_id="tsbao-mlperf-35b-orch",
        )

  def test_numpy_array_and_nested_metadata_extraction(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=3))
    dataset = [
        {
            "prompt": np.array(["p0", "p1"]),
            "docker_image": np.array(["array_img_A", "array_img_A"]),
        },
        {
            "prompt": "p2",
            "metadata": {
                "env_config": {"entry": {"docker_image": "nested_img_B"}}
            },
        },
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=3, batch_size=2
    )
    self.assertEqual(fleet.active_pools.get("array_img_A"), 6)
    self.assertEqual(fleet.active_pools.get("nested_img_B"), 3)
    iterator.close()

  def test_track_active_items_retains_straggler_and_releases_completed(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=2))
    dataset = [
        {"prompt": f"p{i}", "docker_image": f"img_{i}"} for i in range(10)
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=2,
        batch_size=2,
        retained_previous_batches=1,
        track_active_items=True,
    )

    # Pull item 0 (straggler: never released) and items 1..7 (released as we go).
    _ = next(iterator)  # idx 0 (straggler)
    for idx in range(1, 8):
      _ = next(iterator)
      self.assertTrue(iterator.release_item(idx))
    # Releasing an already-released item is a no-op.
    self.assertFalse(iterator.release_item(1))

    # Even after advancing 4 batches past retained_previous_batches=1, straggler
    # img_0 is still warm, while earlier released items (img_1..img_5) have been
    # unwarmed.
    self.assertIn("img_0", fleet.active_pools)
    for released_idx in range(1, 6):
      self.assertNotIn(f"img_{released_idx}", fleet.active_pools)

    # Releasing straggler idx 0 with reconcile=True unwarmes img_0 immediately.
    self.assertTrue(iterator.release_item(0, reconcile=True))
    self.assertNotIn("img_0", fleet.active_pools)
    iterator.close()


class SetRuntimeContainerTest(absltest.TestCase):

  def test_updates_target_container_container_and_client(self):
    class FakeClient:

      def __init__(self):
        self._default_container = "agent-runtime"

    class FakeRuntime:

      def __init__(self):
        self._target_container = "agent-runtime"
        self._container = "agent-runtime"
        self.client = FakeClient()

    class FakeEnv:

      def __init__(self):
        self.runtime = FakeRuntime()

    env = FakeEnv()
    sandbox_utils.set_runtime_container(env, sandbox_utils.EVAL_CONTAINER_NAME)
    self.assertEqual(env.runtime._target_container, "eval")
    self.assertEqual(env.runtime._container, "eval")
    self.assertEqual(env.runtime.client._default_container, "eval")

  def test_handles_missing_container_attr_and_none_target(self):
    class MinimalRuntime:

      def __init__(self):
        self._target_container = "agent-runtime"

    runtime = MinimalRuntime()
    sandbox_utils.set_runtime_container(runtime, "eval")
    self.assertEqual(runtime._target_container, "eval")
    self.assertFalse(hasattr(runtime, "_container"))

    sandbox_utils.set_runtime_container(None, "eval")


if __name__ == "__main__":
  absltest.main()
