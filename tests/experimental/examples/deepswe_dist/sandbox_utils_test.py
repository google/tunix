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

"""Unit tests for DeepSWE Agent Sandbox templates, runtime routing, and fleet."""

from __future__ import annotations

import builtins
from collections.abc import Callable
import dataclasses
import hashlib
import threading
import time
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.experimental.examples.deepswe_dist import openhands_template
from tunix.experimental.examples.deepswe_dist import sandbox_utils

try:
  from tunix.experimental.examples.deepswe_dist import deepswe  # pylint: disable=g-import-not-at-top
except ImportError:
  deepswe = None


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
class FakeResourceSpec:
  cpu: str = "250m"
  memory: str = "512Mi"
  cpu_limit: str | None = None
  memory_limit: str | None = None


@dataclasses.dataclass
class FakeTemplateSpec:
  resources: FakeResourceSpec = dataclasses.field(
      default_factory=FakeResourceSpec
  )
  keepalive_command: list[str] = dataclasses.field(
      default_factory=lambda: ["sleep", "infinity"]
  )
  runtime_class: str | None = None
  node_selector: dict[str, str] | None = None
  image_pull_secret: str | None = None
  image_pull_policy: str = "IfNotPresent"
  colocate_replicas: bool = False
  extra_pod_spec: dict[str, object] = dataclasses.field(default_factory=dict)
  network_policy_management: str | None = None
  automount_service_account_token: bool = False
  share_process_namespace: bool = False


@dataclasses.dataclass
class FakeFleetConfig:
  clusters: list[object] = dataclasses.field(default_factory=list)
  max_concurrent: int = 1
  window_size: int | None = None
  max_warmpool_size: int = 8
  warm_per_task: bool = False
  run_isolation: str = "none"
  install_teardown_hooks: bool = True
  run_id: str | None = None
  template_name_prefix: str = "r2e-img-"
  labels: dict[str, str] = dataclasses.field(
      default_factory=lambda: {"app": "agent-sandbox-rl"}
  )
  template: FakeTemplateSpec | None = None
  ready_timeout: int | None = None


@dataclasses.dataclass
class FakeClusterConfig:
  name: str = "default"
  namespace: str = "default"
  node_selector: dict[str, str] | None = None
  in_cluster: bool = False


@dataclasses.dataclass
class FakeSandboxHandle:
  task: FakeTask
  pod_name: str = "sandbox-pod-0"
  runtime_container: str = "agent-runtime"
  target_container: str | None = None
  _defer_setup_env: bool = False


class _FakeFleetRuntime:
  """Typed fake runtime recording container routing per command."""

  def __init__(self, container: str = "agent-runtime"):
    self._container: str | None = container
    self._defer_setup_env = False
    self._handle: FakeSandboxHandle | None = None
    self.repo_path = "/testbed"
    self.executed_commands: list[tuple[str | None, str]] = []
    self.setup_env_containers: list[str | None] = []

  def run(self, cmd: str, timeout: float = 30.0) -> tuple[str, str]:
    del timeout
    self.executed_commands.append((self._container, cmd))
    if "git diff --no-color --cached" in cmd:
      return (
          "diff --git a/app.py b/app.py\n"
          "--- a/app.py\n"
          "+++ b/app.py\n"
          "@@ -1 +1 @@\n"
          "-old\n"
          "+new\n"
      ), "0"
    if "rev-parse HEAD" in cmd:
      return "deadbeef1234567\n", "0"
    return "", "0"

  def setup_env(self) -> None:
    self.setup_env_containers.append(self._container)


class FakeRepoEnv:
  """Typed fake RepoEnv wrapping `_FakeFleetRuntime`."""

  def __init__(self, runtime: _FakeFleetRuntime):
    self.runtime = runtime
    self.entry: dict[str, object] = {}

  def get_task_instruction(self) -> str:
    return "Fix bug in app.py"

  def reset(self) -> str:
    return "Environment reset"

  def close(self) -> None:
    self.closed = True

  def compute_reward(self) -> float:
    return 1.0


class FakeSandboxFleet:
  """Typed fake matching `agent_sandbox_rl.fleet.SandboxFleet` at 1b7d5336539b."""

  def __init__(self, config: FakeFleetConfig | None = None):
    self._lock = threading.Lock()
    self.config = config or FakeFleetConfig()
    self.run_id = self.config.run_id or "default-run"
    if self.config.run_isolation == "names" and (
        f"{self.run_id}-" not in self.config.template_name_prefix
    ):
      self.config.template_name_prefix = (
          f"{self.config.template_name_prefix}{self.run_id}-"
      )
    self.plan_: FakeFleetPlan | None = None
    self.tasks: list[object] = []
    self.add_tasks_calls: list[list[object]] = []
    self.warm_calls: list[tuple[str, int | None, bool]] = []
    self.warm_images_calls: list[tuple[list[str], int | None, bool]] = []
    self.set_replicas_calls: list[tuple[str, int]] = []
    self.unwarm_calls: list[str] = []
    self.active_pools: dict[str, int] = {}
    self.preflight_called = False
    self.teardown_hooks_installed = False
    self.acquired_handles: list[FakeSandboxHandle] = []
    self.released_handles: list[FakeSandboxHandle] = []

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

  def add_tasks(
      self,
      source: list[object],
      *,
      image_rewrite: Callable[[str], str] | None = None,
  ) -> list[object]:
    del image_rewrite
    new_items = list(source)
    self.add_tasks_calls.append(new_items)
    self.tasks.extend(new_items)
    if self.plan_ is not None:
      self.plan()
    return new_items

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

  def acquire(self, task: FakeTask) -> FakeSandboxHandle:
    handle = FakeSandboxHandle(task=task)
    self.acquired_handles.append(handle)
    return handle

  def release(self, handle: FakeSandboxHandle) -> None:
    self.released_handles.append(handle)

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


def _fake_agent_server_template(**kwargs: object) -> FakeTemplateSpec:
  """Lightweight stub recording kwargs passed to `agent_server_template`."""
  FakeOpenHandsAdapterModule.last_kwargs = dict(kwargs)
  extra = dict(kwargs.get("extra_pod_spec") or {})
  if kwargs.get("tolerations") is not None:
    extra["tolerations"] = list(kwargs["tolerations"])
  return FakeTemplateSpec(
      resources=kwargs.get("resources") or FakeResourceSpec(),
      image_pull_policy=str(kwargs.get("image_pull_policy", "IfNotPresent")),
      node_selector=kwargs.get("node_selector"),
      extra_pod_spec=extra,
      automount_service_account_token=True,
      share_process_namespace=True,
  )


class FakeOpenHandsAdapterModule:
  last_kwargs: dict[str, object] = {}
  agent_server_template = staticmethod(_fake_agent_server_template)


class FakeAdaptersPackage:
  openhands = FakeOpenHandsAdapterModule


class FakeConstantsModule:
  TASK_IMAGE_PLACEHOLDER = "{task_image}"


def _fake_to_tasks(
    source: list[object],
    *,
    image_field: object = None,
    id_field: tuple[str, ...] | str | None = None,
) -> list[FakeTask]:
  del image_field
  id_keys = (
      (id_field,)
      if isinstance(id_field, str)
      else tuple(id_field or ("id", "instance_id", "task_id"))
  )
  out: list[FakeTask] = []
  for item in source:
    if isinstance(item, FakeTask):
      out.append(item)
    elif isinstance(item, dict):
      raw_img = sandbox_utils.extract_task_image(item)
      if raw_img is None:
        raise KeyError("no image field")
      img = sandbox_utils._coerce_str(raw_img)
      task_id = None
      for k in id_keys:
        if item.get(k):
          task_id = sandbox_utils._coerce_str(item[k])
          break
      if task_id is None:
        raise KeyError("no id field")
      out.append(FakeTask(id=task_id, image=img, metadata=dict(item)))
  return out


class FakeLookaheadWarmer:
  """Lightweight recording stub for `agent_sandbox_rl.LookaheadWarmer`."""

  last_instance: FakeLookaheadWarmer | None = None

  def __init__(
      self,
      fleet: FakeSandboxFleet,
      *,
      cap: int | None = None,
      keep_finished: int = 0,
      register_images: bool = True,
  ):
    self.fleet = fleet
    self.cap = cap
    self.keep_finished = keep_finished
    self.register_images = register_images
    self.events: list[tuple[str, object]] = []
    self._batches: dict[object, dict[str, int]] = {}
    FakeLookaheadWarmer.last_instance = self

  def add(self, batch_id: object, counts: dict[str, int]):
    self.events.append(("add", (batch_id, dict(counts))))
    prev = self._batches.get(batch_id, {})
    self._batches[batch_id] = dict(counts)
    still_active = set().union(*self._batches.values())
    removed = sorted(set(prev) - still_active)
    return types.SimpleNamespace(removed=removed)

  def finish(self, batch_id: object):
    self.events.append(("finish", batch_id))
    counts = self._batches.pop(batch_id, {})
    return types.SimpleNamespace(removed=list(counts.keys()))

  def close(self):
    self.events.append(("close", None))
    removed: list[str] = []
    for counts in self._batches.values():
      removed.extend(counts)
    self._batches.clear()
    return types.SimpleNamespace(removed=removed)


class FakeAgentSandboxRLModule:
  Task = FakeTask  # pylint: disable=invalid-name
  ResourceSpec = FakeResourceSpec  # pylint: disable=invalid-name
  TemplateSpec = FakeTemplateSpec  # pylint: disable=invalid-name
  FleetConfig = FakeFleetConfig  # pylint: disable=invalid-name
  ClusterConfig = FakeClusterConfig  # pylint: disable=invalid-name
  SandboxFleet = FakeSandboxFleet  # pylint: disable=invalid-name
  LookaheadWarmer = FakeLookaheadWarmer  # pylint: disable=invalid-name
  to_tasks = staticmethod(_fake_to_tasks)
  reap = staticmethod(lambda **kw: {})
  constants = FakeConstantsModule
  adapters = FakeAdaptersPackage


class SandboxUtilsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._modules_patch = mock.patch.dict(
        "sys.modules",
        {
            "agent_sandbox_rl": FakeAgentSandboxRLModule,
            "agent_sandbox_rl.constants": FakeConstantsModule,
            "agent_sandbox_rl.adapters": FakeAdaptersPackage,
            "agent_sandbox_rl.adapters.openhands": FakeOpenHandsAdapterModule,
        },
    )
    self._modules_patch.start()
    self.addCleanup(self._modules_patch.stop)
    sandbox_utils._GLOBAL_FLEET = None
    sandbox_utils._GLOBAL_FLEET_KEY = None
    sandbox_utils._GLOBAL_FLEET_NS = None
    sandbox_utils._GLOBAL_FLEET_IN_CLUSTER = False
    sandbox_utils._GLOBAL_IMAGE_REWRITE_FN = None

  def _wait_until(
      self, predicate: Callable[[], bool], timeout_s: float = 5.0
  ) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
      time.sleep(0.01)
    self.assertTrue(predicate())

  def test_prewarm_iterator_registers_plan_and_delegates_to_warmer(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=8))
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
        max_warmpool_replicas=8,
    )
    warmer = FakeLookaheadWarmer.last_instance
    self.assertIsNotNone(warmer)
    assert warmer is not None
    self.assertEqual(
        (warmer.fleet, warmer.cap, warmer.keep_finished), (fleet, 8, 0)
    )
    self.assertFalse(warmer.register_images)
    self.assertIsNotNone(fleet.plan_)
    self.assertIsNotNone(fleet.plan_.for_image("img_A"))
    self.assertIsNotNone(fleet.plan_.for_image("img_B"))
    # Startup reconciles all initial lookahead batches in a single batched add.
    self.assertEqual(
        warmer.events,
        [("add", ("demand", {"img_A": 8, "img_B": 8}))],
    )

    self.assertEqual(next(iterator)["prompt"], "p0")
    self.assertEqual(next(iterator)["prompt"], "p1")
    self.assertEqual(next(iterator)["prompt"], "p2")
    self.assertIsNotNone(fleet.plan_.for_image("img_C"))
    self.assertIn(
        ("add", ("demand", {"img_A": 8, "img_B": 8, "img_C": 4})),
        warmer.events,
    )
    self.assertEqual(next(iterator)["prompt"], "p3")
    self.assertEqual(next(iterator)["prompt"], "p4")

    with self.assertRaises(StopIteration):
      next(iterator)

    iterator.close()
    self.assertEqual(warmer.events[-1], ("close", None))
    self.assertIn("img_A", iterator.unwarm_calls)
    self.assertIn("img_C", iterator.unwarm_calls)

  def test_prewarm_iterator_finish_item_is_non_blocking_and_reconciles_off_thread(
      self,
  ):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=8))
    dataset = [
        {"prompt": f"p{i}", "docker_image": f"img_{i}"} for i in range(5)
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=2,
        batch_size=2,
        max_warmpool_replicas=8,
    )
    warmer = FakeLookaheadWarmer.last_instance
    assert warmer is not None
    self.assertEqual(
        warmer.events,
        [("add", ("demand", {"img_0": 2, "img_1": 2, "img_2": 2, "img_3": 2}))],
    )

    # Reading through subsequent batches keeps straggler 0 active.
    for i in range(5):
      self.assertEqual(next(iterator)["prompt"], f"p{i}")
    self.assertEqual(iterator.unwarm_calls, [])

    # Out-of-order completion retires only item 1 off-thread; straggler 0 stays.
    iterator.finish_item(1)
    self._wait_until(lambda: "img_1" in iterator.unwarm_calls)
    self.assertNotIn("img_0", iterator.unwarm_calls)

    # Duplicate finish_item is a no-op; finishing straggler 0 retires it.
    events_before = len(warmer.events)
    iterator.finish_item(1)
    self.assertLen(warmer.events, events_before)
    iterator.finish_item(0)
    self._wait_until(lambda: "img_0" in iterator.unwarm_calls)

    iterator.close()
    events_after_close = len(warmer.events)
    iterator.finish_item(2)
    self.assertLen(warmer.events, events_after_close)

    # finish_item never blocks while a warmer reconcile is in flight.
    entered_add = threading.Event()
    release_add = threading.Event()

    class _BlockingDemandWarmer(FakeLookaheadWarmer):

      def add(self, batch_id: object, counts: dict[str, int]):
        if "img_2" in counts:
          entered_add.set()
          release_add.wait(timeout=5.0)
        return super().add(batch_id, counts)

    with mock.patch.object(
        FakeAgentSandboxRLModule, "LookaheadWarmer", _BlockingDemandWarmer
    ):
      blocked_iter = sandbox_utils.PrewarmDatasetIterator(
          dataset[:3], fleet=fleet, num_generations=2, batch_size=1
      )
      self.assertEqual(next(blocked_iter)["prompt"], "p0")
      next_thread = threading.Thread(target=lambda: next(blocked_iter))
      next_thread.start()
      self.assertTrue(entered_add.wait(timeout=5.0))
      # Must return immediately without waiting on _warmer_lock.
      blocked_iter.finish_item(0)
      release_add.set()
      next_thread.join(timeout=5.0)
      self._wait_until(lambda: "img_0" in blocked_iter.unwarm_calls)
      blocked_iter.close()

  def test_prewarm_iterator_finish_item_refcounts_shared_image(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=8))
    dataset = [
        {"prompt": "p0", "docker_image": "img_shared"},
        {"prompt": "p1", "docker_image": "img_shared"},
        {"prompt": "p2", "docker_image": "img_other"},
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=2,
        batch_size=1,
        lookahead_steps=2,
        max_warmpool_replicas=8,
    )
    warmer = FakeLookaheadWarmer.last_instance
    assert warmer is not None
    self.assertEqual(
        warmer.events,
        [("add", ("demand", {"img_shared": 4, "img_other": 2}))],
    )

    for i in range(3):
      self.assertEqual(next(iterator)["prompt"], f"p{i}")

    # Finishing one of two active items sharing img_shared reduces demand
    # without unwarming the shared pool.
    iterator.finish_item(0)
    self._wait_until(
        lambda: (
            "add",
            ("demand", {"img_shared": 2, "img_other": 2}),
        )
        in warmer.events
    )
    self.assertNotIn("img_shared", iterator.unwarm_calls)

    # Finishing the second active item drops img_shared demand to 0 and
    # unwarms it.
    iterator.finish_item(1)
    self._wait_until(lambda: "img_shared" in iterator.unwarm_calls)
    self.assertIn(("add", ("demand", {"img_other": 2})), warmer.events)
    iterator.close()

  def test_initial_lookahead_and_clamping_validation_guards(self):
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

    # Explicit initial_lookahead_steps=2 registers batches 0..2 in one add.
    init_iter = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=4,
        batch_size=1,
        initial_lookahead_steps=2,
    )
    warmer = FakeLookaheadWarmer.last_instance
    assert warmer is not None
    self.assertEqual(
        warmer.events,
        [("add", ("demand", {"img_0": 4, "img_1": 4, "img_2": 4}))],
    )
    init_iter.close()

    # lookahead_steps=3 overrides smaller initial_lookahead_steps=1.
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=2,
        batch_size=1,
        lookahead_steps=3,
        initial_lookahead_steps=1,
    )
    warmer = FakeLookaheadWarmer.last_instance
    assert warmer is not None
    self.assertEqual(iterator.lookahead_batches, 3)
    self.assertEqual(iterator.initial_lookahead_batches, 3)
    self.assertEqual(
        warmer.events,
        [("add", ("demand", {"img_0": 2, "img_1": 2, "img_2": 2, "img_3": 2}))],
    )
    # Advancing refills back up to lookahead_steps=3 (img_4 registered).
    self.assertEqual(next(iterator)["prompt"], "p0")
    self.assertEqual(next(iterator)["prompt"], "p1")
    self.assertIn(
        (
            "add",
            (
                "demand",
                {"img_0": 2, "img_1": 2, "img_2": 2, "img_3": 2, "img_4": 2},
            ),
        ),
        warmer.events,
    )
    iterator.close()

  def test_init_warm_failure_cleans_up_already_warmed_pools(self):
    class _InitFailingWarmer(FakeLookaheadWarmer):

      def add(self, batch_id: object, counts: dict[str, int]):
        if "img_bad" in counts:
          raise RuntimeError("init warm failed for img_bad")
        return super().add(batch_id, counts)

    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=4))
    dataset = [
        {"prompt": "p0", "docker_image": "img_ok"},
        {"prompt": "p1", "docker_image": "img_bad"},
    ]
    with mock.patch.object(
        FakeAgentSandboxRLModule, "LookaheadWarmer", _InitFailingWarmer
    ):
      with self.assertRaisesRegex(RuntimeError, "init warm failed for img_bad"):
        sandbox_utils.PrewarmDatasetIterator(
            dataset, fleet=fleet, num_generations=2, batch_size=1
        )
    warmer = FakeLookaheadWarmer.last_instance
    assert warmer is not None
    self.assertEqual(warmer.events[-1], ("close", None))

  def test_next_failure_marks_closed_and_close_serializes_with_in_flight_next(
      self,
  ):
    class _NextFailingWarmer(FakeLookaheadWarmer):

      def add(self, batch_id: object, counts: dict[str, int]):
        if "img_bad" in counts:
          raise RuntimeError("warm failed for img_bad")
        return super().add(batch_id, counts)

    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=4))
    with mock.patch.object(
        FakeAgentSandboxRLModule, "LookaheadWarmer", _NextFailingWarmer
    ):
      iterator = sandbox_utils.PrewarmDatasetIterator(
          [
              {"prompt": "p0", "docker_image": "img_0"},
              {"prompt": "p1", "docker_image": "img_ok"},
              {"prompt": "p2", "docker_image": "img_bad"},
          ],
          fleet=fleet,
          num_generations=2,
          batch_size=1,
      )
      self.assertEqual(next(iterator)["prompt"], "p0")
      with self.assertRaisesRegex(RuntimeError, "warm failed for img_bad"):
        next(iterator)
      with self.assertRaises(StopIteration):
        next(iterator)
      iterator.close()

    entered_add = threading.Event()
    release_add = threading.Event()

    class _BlockingWarmer(FakeLookaheadWarmer):

      def add(self, batch_id: object, counts: dict[str, int]):
        if "img_2" in counts:
          entered_add.set()
          release_add.wait(timeout=5.0)
        return super().add(batch_id, counts)

    with mock.patch.object(
        FakeAgentSandboxRLModule, "LookaheadWarmer", _BlockingWarmer
    ):
      iterator = sandbox_utils.PrewarmDatasetIterator(
          [
              {"prompt": "p0", "docker_image": "img_0"},
              {"prompt": "p1", "docker_image": "img_1"},
              {"prompt": "p2", "docker_image": "img_2"},
          ],
          fleet=fleet,
          num_generations=2,
          batch_size=1,
      )
      self.assertEqual(next(iterator)["prompt"], "p0")
      next_results: list[object] = []
      next_thread = threading.Thread(
          target=lambda: next_results.append(next(iterator))
      )
      next_thread.start()
      self.assertTrue(entered_add.wait(timeout=5.0))

      close_done = threading.Event()

      def _run_close() -> None:
        iterator.close()
        close_done.set()

      close_thread = threading.Thread(target=_run_close)
      close_thread.start()
      self.assertFalse(close_done.wait(timeout=0.05))

      release_add.set()
      next_thread.join(timeout=5.0)
      close_thread.join(timeout=5.0)
      self.assertTrue(close_done.is_set())
      self.assertEqual(next_results[0]["prompt"], "p1")
      with self.assertRaises(StopIteration):
        next(iterator)

  def test_init_global_fleet_rollout_worker_registers_plan_on_singleton_reuse(
      self,
  ):
    fleet1 = sandbox_utils.init_global_fleet(
        tasks=[{"instance_id": "id_1", "docker_image": "img_1"}],
        num_generations=16,
        job_id="jdoe-mlperf-35b-orch",
        warm_on_init=False,
        teardown_on_exit=False,
    )
    expected_run_id = hashlib.sha256(b"jdoe-mlperf-35b-orch").hexdigest()[:8]
    self.assertEqual(fleet1.run_id, expected_run_id)
    self.assertEqual(fleet1.config.run_isolation, "names")
    self.assertEqual(
        fleet1.config.template_name_prefix,
        f"r2e-jdoe-mlperf-35b-{expected_run_id}-",
    )
    self.assertIsNotNone(fleet1.config.template)
    self.assertEqual(
        fleet1.config.template.network_policy_management, "Unmanaged"
    )
    self.assertEqual(
        fleet1.config.labels["agent-sandbox-rl-run"],
        expected_run_id,
    )
    self.assertEqual(
        fleet1.config.labels["app.kubernetes.io/created-by"],
        "jdoe-mlperf-35b-orch",
    )
    self.assertIsNotNone(fleet1.plan_)
    self.assertIsNotNone(fleet1.plan_.for_image("img_1"))
    self.assertEqual(fleet1.warm_images_calls, [])
    self.assertFalse(fleet1.preflight_called)
    self.assertFalse(getattr(fleet1, "_torndown", True))
    self.assertFalse(fleet1.teardown_hooks_installed)

    fleet2 = sandbox_utils.init_global_fleet(
        tasks=[{"instance_id": "id_2", "docker_image": "img_2"}],
        num_generations=16,
        job_id="jdoe-mlperf-35b-orch",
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
            job_id="jdoe-mlperf-35b-orch",
        )

  def test_numpy_array_and_nested_metadata_extraction(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=6))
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
    warmer = FakeLookaheadWarmer.last_instance
    assert warmer is not None
    self.assertEqual(
        warmer.events,
        [("add", ("demand", {"array_img_A": 6, "nested_img_B": 3}))],
    )
    iterator.close()

  @parameterized.named_parameters(
      dict(
          testcase_name="openhands",
          scaffold="openhands",
          expect_agent_server_template=True,
      ),
      dict(
          testcase_name="r2egym",
          scaffold="r2egym",
          expect_agent_server_template=False,
      ),
      dict(
          testcase_name="sweagent",
          scaffold="sweagent",
          expect_agent_server_template=False,
      ),
  )
  def test_get_template_uses_direct_sdk_fields_and_task_image_sidecar(
      self,
      scaffold: str,
      expect_agent_server_template: bool,
  ):
    self.assertFalse(hasattr(sandbox_utils, "patch_agent_sandbox_rl_templates"))
    FakeOpenHandsAdapterModule.last_kwargs = {}
    with mock.patch.dict(
        "os.environ",
        {
            "SANDBOX_IMAGE_PULL_POLICY": "Always",
            "SANDBOX_CPU": "",
            "SANDBOX_CPU_LIMIT": "",
        },
        clear=False,
    ):
      tmpl = openhands_template.get_template(
          scaffold,
          node_selector={"cloud.google.com/gke-nodepool": "sandbox-np"},
      )

    self.assertIsInstance(tmpl, FakeTemplateSpec)
    self.assertEqual(tmpl.image_pull_policy, "Always")
    self.assertEqual(tmpl.network_policy_management, "Unmanaged")
    self.assertFalse(tmpl.automount_service_account_token)
    self.assertFalse(tmpl.share_process_namespace)
    self.assertEqual(tmpl.resources.cpu, "500m")
    self.assertEqual(tmpl.resources.memory, "1Gi")
    self.assertEqual(tmpl.resources.cpu_limit, "2")
    self.assertEqual(tmpl.resources.memory_limit, "4Gi")
    expected_tolerations = [{
        "key": "workload",
        "operator": "Equal",
        "value": "sandbox",
        "effect": "NoSchedule",
    }]
    self.assertEqual(tmpl.extra_pod_spec["tolerations"], expected_tolerations)

    containers = tmpl.extra_pod_spec["containers"]
    self.assertIsInstance(containers, list)
    self.assertEqual([c["name"] for c in containers], ["eval"])

    eval_ctr = containers[-1]
    self.assertEqual(eval_ctr["name"], "eval")
    self.assertEqual(eval_ctr["image"], "{task_image}")
    self.assertEqual(eval_ctr["imagePullPolicy"], "Always")
    self.assertEqual(eval_ctr["command"], ["sleep", "infinity"])
    self.assertTrue(eval_ctr["stdin"])
    self.assertTrue(eval_ctr["tty"])
    self.assertNotIn("volumeMounts", eval_ctr)

    if expect_agent_server_template:
      kw = FakeOpenHandsAdapterModule.last_kwargs
      self.assertEqual(
          kw["server_image"], openhands_template.DEFAULT_OPENHANDS_SERVER_IMAGE
      )
      self.assertIsNone(kw["session_key"])
      self.assertIsNone(kw["session_key_secret"])
      self.assertTrue(kw["allow_unauthenticated"])
      self.assertEqual(kw["server_port"], 8000)
      self.assertEqual(kw["limits"], {"cpu": "2", "memory": "4Gi"})
      self.assertEqual(kw["tolerations"], expected_tolerations)
      self.assertEqual(kw["image_pull_policy"], "Always")
    else:
      self.assertEqual(FakeOpenHandsAdapterModule.last_kwargs, {})

  def test_get_template_fails_fast_when_sdk_lacks_task_image_placeholder(self):
    empty_constants = types.ModuleType("agent_sandbox_rl.constants")
    with mock.patch.dict(
        "sys.modules", {"agent_sandbox_rl.constants": empty_constants}
    ):
      with self.assertRaisesRegex(ImportError, "1b7d5336539b"):
        openhands_template.get_template("openhands")

  def test_get_template_clamps_limits_to_at_least_requests(self):
    with mock.patch.dict(
        "os.environ",
        {
            "SANDBOX_CPU": "4",
            "SANDBOX_MEM": "8Gi",
            "SANDBOX_CPU_LIMIT": "",
            "SANDBOX_MEM_LIMIT": "",
            "SANDBOX_EVAL_MEM": "256Mi",
        },
        clear=False,
    ):
      tmpl = openhands_template.get_template("r2egym")
    self.assertEqual(tmpl.resources.cpu, "4")
    self.assertEqual(tmpl.resources.cpu_limit, "4")
    self.assertEqual(tmpl.resources.memory, "8Gi")
    self.assertEqual(tmpl.resources.memory_limit, "8Gi")
    eval_ctr = tmpl.extra_pod_spec["containers"][-1]
    self.assertEqual(eval_ctr["resources"]["requests"]["memory"], "256Mi")

  def test_get_template_rejects_malformed_sandbox_tolerations(self):
    with mock.patch.dict(
        "os.environ", {"SANDBOX_TOLERATIONS": "not-valid-json"}, clear=False
    ):
      with self.assertRaisesRegex(ValueError, "SANDBOX_TOLERATIONS"):
        openhands_template.get_template("r2egym")

  def test_get_template_honors_custom_cpu_and_memory_limits(self):
    with mock.patch.dict(
        "os.environ",
        {
            "SANDBOX_CPU": "500m",
            "SANDBOX_MEM": "1Gi",
            "SANDBOX_CPU_LIMIT": "4",
            "SANDBOX_MEM_LIMIT": "8Gi",
            "SANDBOX_EVAL_CPU": "100m",
            "SANDBOX_TOLERATIONS": "",
        },
        clear=False,
    ):
      tmpl = openhands_template.get_template("r2egym")
      other_np_tmpl = openhands_template.get_template(
          "r2egym",
          node_selector={"cloud.google.com/gke-nodepool": "other-np"},
      )
    self.assertEqual(tmpl.resources.cpu_limit, "4")
    self.assertEqual(tmpl.resources.memory_limit, "8Gi")
    self.assertNotIn("tolerations", tmpl.extra_pod_spec)
    self.assertNotIn("tolerations", other_np_tmpl.extra_pod_spec)
    eval_ctr = tmpl.extra_pod_spec["containers"][-1]
    self.assertEqual(eval_ctr["resources"]["requests"]["cpu"], "100m")

  def test_get_openhands_template_validates_agent_server_command(self):
    with mock.patch.dict(
        "os.environ",
        {"AGENT_SERVER_COMMAND": '["python", "-m", "agent_server"]'},
        clear=False,
    ):
      tmpl = openhands_template.get_template("openhands")
    self.assertEqual(tmpl.keepalive_command, ["python", "-m", "agent_server"])

    with mock.patch.dict(
        "os.environ",
        {"AGENT_SERVER_COMMAND": "python -m agent_server"},
        clear=False,
    ):
      tmpl = openhands_template.get_template("openhands")
    self.assertEqual(tmpl.keepalive_command, ["python", "-m", "agent_server"])

    for bad_cmd in ("123", '["python", 1]', '{"cmd": "sleep"}'):
      with mock.patch.dict(
          "os.environ", {"AGENT_SERVER_COMMAND": bad_cmd}, clear=False
      ):
        with self.assertRaisesRegex(ValueError, "AGENT_SERVER_COMMAND"):
          openhands_template.get_template("openhands")

  def test_patch_r2egym_for_agent_sandbox_defers_setup_env(self):
    class _StubDockerRuntime:

      def __init__(self, backend: str = "docker"):
        self.backend = backend
        self.setup_calls = 0

      def _start_kubernetes_sandbox(self) -> str:
        return "bound-pod"

      def start_container(
          self, docker_image: str, command: object, ctr_name: str
      ) -> str:
        del docker_image, command, ctr_name
        return "local-docker"

      def setup_env(self) -> str:
        self.setup_calls += 1
        return "setup-ok"

    r2egym_pkg = types.ModuleType("r2egym")
    agenthub_pkg = types.ModuleType("r2egym.agenthub")
    runtime_pkg = types.ModuleType("r2egym.agenthub.runtime")
    docker_mod = types.ModuleType("r2egym.agenthub.runtime.docker")
    docker_mod.DockerRuntime = _StubDockerRuntime

    with mock.patch.dict(
        "sys.modules",
        {
            "r2egym": r2egym_pkg,
            "r2egym.agenthub": agenthub_pkg,
            "r2egym.agenthub.runtime": runtime_pkg,
            "r2egym.agenthub.runtime.docker": docker_mod,
        },
    ):
      sandbox_utils._R2EGYM_PATCHED = False
      sandbox_utils.patch_r2egym_for_agent_sandbox()

      rt = _StubDockerRuntime(backend="kubernetes-sandbox")
      self.assertEqual(rt.backend, "kubernetes")
      handle = FakeSandboxHandle(
          task=FakeTask(id="t1", image="img:v1", metadata={}),
          _defer_setup_env=True,
      )
      rt._handle = handle
      self.assertEqual(
          rt.start_container("img:v1", ["/bin/bash"], "pod-0"), "bound-pod"
      )
      with mock.patch.object(sandbox_utils.logging, "debug") as mock_debug:
        self.assertIsNone(rt.setup_env())
      mock_debug.assert_called_once_with(
          "[SandboxFleet] Deferring setup_env on container '%s' until"
          " evaluation",
          sandbox_utils.EVAL_CONTAINER_NAME,
      )
      self.assertEqual(rt.setup_calls, 0)

      handle._defer_setup_env = False
      self.assertEqual(rt.setup_env(), "setup-ok")
      self.assertEqual(rt.setup_calls, 1)

      rt._handle = None
      rt._container = None
      rt._defer_setup_env = True
      with mock.patch.object(sandbox_utils.logging, "debug") as mock_debug:
        self.assertIsNone(rt.setup_env())
      mock_debug.assert_called_once_with(
          "[SandboxFleet] Deferring setup_env on container '%s' until"
          " evaluation",
          sandbox_utils.EVAL_CONTAINER_NAME,
      )
      rt._container = sandbox_utils.RUNTIME_CONTAINER_NAME
      with mock.patch.object(sandbox_utils.logging, "debug") as mock_debug:
        self.assertIsNone(rt.setup_env())
      mock_debug.assert_called_once_with(
          "[SandboxFleet] Deferring setup_env on container '%s' until"
          " evaluation",
          sandbox_utils.RUNTIME_CONTAINER_NAME,
      )
      self.assertEqual(rt.setup_calls, 1)
      rt._defer_setup_env = False
      self.assertEqual(rt.setup_env(), "setup-ok")
      self.assertEqual(rt.setup_calls, 2)

  @parameterized.named_parameters(
      dict(
          testcase_name="openhands",
          scaffold="openhands",
          expected_env_container="eval",
          expected_defer_during_init=True,
      ),
      dict(
          testcase_name="r2egym",
          scaffold="r2egym",
          expected_env_container="agent-runtime",
          expected_defer_during_init=False,
      ),
  )
  @absltest.skipIf(deepswe is None, "r2egym is not installed")
  def test_deepswe_env_agent_sandbox_passes_direct_container_and_grades_in_eval(
      self,
      scaffold: str,
      expected_env_container: str,
      expected_defer_during_init: bool,
  ):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=2))
    captured_init: dict[str, object] = {}

    def _fake_make_fleet_repo_env(
        handle: FakeSandboxHandle,
        *,
        command_files: list[str] | None = None,
        step_timeout: int = 90,
        reward_timeout: int = 300,
        verbose: bool = False,
        container: str | None = None,
    ) -> FakeRepoEnv:
      del command_files, step_timeout, reward_timeout, verbose
      captured_init["container"] = container
      captured_init["handle_target_container"] = handle.target_container
      captured_init["defer_setup_env"] = handle._defer_setup_env
      rt = _FakeFleetRuntime(container=container or "agent-runtime")
      rt._handle = handle
      return FakeRepoEnv(runtime=rt)

    class _FakeWorkspace:

      def execute_command(
          self, cmd: str, timeout: float = 60.0
      ) -> types.SimpleNamespace:
        del timeout
        if "git diff --no-color --cached" in cmd:
          return types.SimpleNamespace(
              exit_code=0,
              stdout=(
                  "diff --git a/app.py b/app.py\n"
                  "--- a/app.py\n"
                  "+++ b/app.py\n"
                  "@@ -1 +1 @@\n"
                  "-old\n"
                  "+new\n"
              ),
              stderr="",
          )
        return types.SimpleNamespace(
            exit_code=0, stdout="deadbeef1234567\n", stderr=""
        )

    r2egym_adapter = types.ModuleType("agent_sandbox_rl.adapters.r2egym")
    r2egym_adapter.make_fleet_repo_env = _fake_make_fleet_repo_env
    r2egym_adapter.r2egym_command_files = lambda: ["/tools/finish.py"]
    oh_adapter = types.ModuleType("agent_sandbox_rl.adapters.openhands")
    oh_adapter.make_handle_workspace = lambda handle, **kw: _FakeWorkspace()
    adapters_pkg = types.ModuleType("agent_sandbox_rl.adapters")
    adapters_pkg.r2egym = r2egym_adapter
    adapters_pkg.openhands = oh_adapter

    with mock.patch.dict(
        "sys.modules",
        {
            "agent_sandbox_rl.adapters": adapters_pkg,
            "agent_sandbox_rl.adapters.r2egym": r2egym_adapter,
            "agent_sandbox_rl.adapters.openhands": oh_adapter,
        },
    ):
      env = deepswe.DeepSWEEnv(
          entry={
              "instance_id": "inst-1",
              "docker_image": "repo-img:v1",
              "problem_statement": "Fix bug in app.py",
          },
          scaffold=scaffold,
          use_agent_sandbox=True,
          fleet=fleet,
      )
      obs, info = env.reset()
      self.assertEqual(obs, "Fix bug in app.py")
      if scaffold == "openhands":
        self.assertEqual(info["base_commit"], "deadbeef1234567")

      self.assertEqual(captured_init["container"], expected_env_container)
      self.assertIsNone(captured_init["handle_target_container"])
      self.assertEqual(
          captured_init["defer_setup_env"], expected_defer_during_init
      )
      self.assertIsNone(env.handle.target_container)
      self.assertFalse(env.handle._defer_setup_env)
      self.assertEqual(env.env.runtime._container, expected_env_container)

      reward = env.env.compute_reward()
      self.assertEqual(reward, 1.0)
      if scaffold == "openhands":
        self.assertEqual(
            env.env.runtime.setup_env_containers,
            [sandbox_utils.EVAL_CONTAINER_NAME],
        )
        self.assertEqual(
            env.env.runtime._container, sandbox_utils.EVAL_CONTAINER_NAME
        )
      else:
        # r2egym builds a separate eval-bound grading env without mutating the
        # rollout runtime's container.
        self.assertEqual(
            env.env.runtime._container, sandbox_utils.RUNTIME_CONTAINER_NAME
        )
        self.assertEqual(
            captured_init["container"], sandbox_utils.EVAL_CONTAINER_NAME
        )
      env.close()

  def test_patch_r2egym_stop_container_and_skips_global_kubeconfig(self):
    kube_calls: list[str] = []

    class _StubConfig:

      @staticmethod
      def load_incluster_config():
        kube_calls.append("incluster")

      @staticmethod
      def load_kube_config():
        kube_calls.append("kubeconfig")

    class _StubClient:

      @staticmethod
      def CoreV1Api():  # pylint: disable=invalid-name
        kube_calls.append("core_v1")
        return "raw-api"

    docker_mod = types.ModuleType("r2egym.agenthub.runtime.docker")
    docker_mod.config = _StubConfig
    docker_mod.client = _StubClient

    class _StubDockerRuntime:

      def __init__(self, backend: str = "docker"):
        self.backend = backend
        self.stopped: list[str] = []
        if self.backend == "kubernetes":
          docker_mod.config.load_incluster_config()
          self.client = docker_mod.client.CoreV1Api()

      def _start_kubernetes_sandbox(self) -> str:
        return "bound-pod"

      def _stop_kubernetes_sandbox(self) -> str:
        self.stopped.append("sandbox")
        return "stopped-sandbox"

      def _stop_kubernetes_pod(self) -> str:
        self.stopped.append("pod")
        return "stopped-pod"

      def start_container(
          self, docker_image: str, command: object, ctr_name: str
      ) -> str:
        del docker_image, command, ctr_name
        return "local-docker"

      def stop_container(self) -> str:
        return self._stop_kubernetes_pod()

    docker_mod.DockerRuntime = _StubDockerRuntime
    with mock.patch.dict(
        "sys.modules",
        {
            "r2egym": types.ModuleType("r2egym"),
            "r2egym.agenthub": types.ModuleType("r2egym.agenthub"),
            "r2egym.agenthub.runtime": types.ModuleType(
                "r2egym.agenthub.runtime"
            ),
            "r2egym.agenthub.runtime.docker": docker_mod,
        },
    ):
      sandbox_utils._R2EGYM_PATCHED = False
      sandbox_utils.patch_r2egym_for_agent_sandbox()

      rt = _StubDockerRuntime(backend="kubernetes-sandbox")
      self.assertEqual(kube_calls, [])
      self.assertEqual(rt.stop_container(), "stopped-sandbox")
      self.assertEqual(rt.stopped, ["sandbox"])

      plain_k8s = _StubDockerRuntime(backend="kubernetes")
      self.assertEqual(kube_calls, ["incluster", "core_v1"])
      self.assertEqual(plain_k8s.stop_container(), "stopped-pod")

      default_rt = _StubDockerRuntime()
      self.assertEqual(default_rt.backend, "docker")
      self.assertEqual(default_rt.stop_container(), "stopped-pod")
      self.assertFalse(sandbox_utils._is_k8s_sandbox_runtime(default_rt))
      self.assertFalse(sandbox_utils._is_k8s_sandbox_runtime(object()))
      self.assertFalse(
          sandbox_utils._is_k8s_sandbox_runtime(
              types.SimpleNamespace(_actual_backend="docker")
          )
      )
      self.assertTrue(
          sandbox_utils._is_k8s_sandbox_runtime(
              types.SimpleNamespace(backend="kubernetes-sandbox")
          )
      )

  def test_patch_r2egym_sets_default_namespace_and_guards_fleet_pod_stop(self):
    def _make_docker_mod():
      mod = types.ModuleType("r2egym.agenthub.runtime.docker")
      mod.DEFAULT_NAMESPACE = "default"

      class _StubRuntime:

        def __init__(self, backend: str = "kubernetes"):
          self.backend = backend
          self.pod_stop_calls = 0

        def _stop_kubernetes_pod(self) -> str:
          self.pod_stop_calls += 1
          return "deleted-pod"

      mod.DockerRuntime = _StubRuntime
      return mod

    # SANDBOX_NAMESPACE takes precedence over NAMESPACE.
    docker_mod = _make_docker_mod()
    with mock.patch.dict(
        "os.environ",
        {"SANDBOX_NAMESPACE": "custom-sbx-ns", "NAMESPACE": "pod-ns"},
        clear=True,
    ):
      sandbox_utils._patch_docker_runtime(docker_mod)
      self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "custom-sbx-ns")

      # Plain kubernetes runtime without _handle still deletes pods.
      plain = docker_mod.DockerRuntime(backend="kubernetes")
      self.assertEqual(plain._stop_kubernetes_pod(), "deleted-pod")
      self.assertEqual(plain.pod_stop_calls, 1)

      # Fleet-owned handle skips direct pod deletion.
      fleet_owned = docker_mod.DockerRuntime(backend="kubernetes")
      fleet_owned._handle = object()
      self.assertIsNone(fleet_owned._stop_kubernetes_pod())
      self.assertEqual(fleet_owned.pod_stop_calls, 0)

      # kubernetes-sandbox runtime skips direct pod deletion.
      sbx_rt = docker_mod.DockerRuntime(backend="kubernetes-sandbox")
      self.assertIsNone(sbx_rt._stop_kubernetes_pod())
      self.assertEqual(sbx_rt.pod_stop_calls, 0)

    # Process-wide USE_AGENT_SANDBOX does not suppress raw-pod deletion without
    # per-instance fleet ownership markers.
    for env_val in ("1", "true"):
      with mock.patch.dict(
          "os.environ", {"USE_AGENT_SANDBOX": env_val}, clear=True
      ):
        rt = docker_mod.DockerRuntime(backend="kubernetes")
        self.assertEqual(rt._stop_kubernetes_pod(), "deleted-pod")
        self.assertEqual(rt.pod_stop_calls, 1)

    # Falls back to NAMESPACE when SANDBOX_NAMESPACE is unset or whitespace,
    # and leaves DEFAULT_NAMESPACE untouched when neither is set.
    ns_mod = _make_docker_mod()
    with mock.patch.dict(
        "os.environ",
        {"SANDBOX_NAMESPACE": "   ", "NAMESPACE": "fallback-ns"},
        clear=True,
    ):
      sandbox_utils._patch_docker_runtime(ns_mod)
      self.assertEqual(ns_mod.DEFAULT_NAMESPACE, "fallback-ns")

    unset_mod = _make_docker_mod()
    with mock.patch.dict("os.environ", {}, clear=True):
      sandbox_utils._patch_docker_runtime(unset_mod)
      self.assertEqual(unset_mod.DEFAULT_NAMESPACE, "default")

    padded_mod = _make_docker_mod()
    with mock.patch.dict(
        "os.environ", {"NAMESPACE": "  padded-ns  "}, clear=True
    ):
      sandbox_utils._patch_docker_runtime(padded_mod)
      self.assertEqual(padded_mod.DEFAULT_NAMESPACE, "padded-ns")

  def test_init_global_fleet_namespace_precedence_label_sanitization_and_reuse_validation(
      self,
  ):
    with mock.patch.dict(
        "os.environ",
        {"SANDBOX_NAMESPACE": "sandbox-ns", "NAMESPACE": "pod-ns"},
        clear=False,
    ):
      fleet = sandbox_utils.init_global_fleet(
          tasks=None,
          job_id="  jdoe/run:2026!@#  ",
          scaffold="r2egym",
          warm_on_init=False,
          teardown_on_exit=False,
      )
      self.assertEqual(fleet.config.clusters[0].namespace, "sandbox-ns")
      self.assertEqual(
          fleet.config.labels["app.kubernetes.io/created-by"],
          "jdoe-run-2026",
      )

      with self.assertRaisesRegex(ValueError, "already initialized"):
        sandbox_utils.init_global_fleet(
            tasks=None,
            namespace="other-ns",
            job_id="jdoe/run:2026!@#",
            scaffold="r2egym",
        )
      with self.assertRaisesRegex(ValueError, "already initialized"):
        sandbox_utils.init_global_fleet(
            tasks=None,
            job_id="other-job",
            scaffold="r2egym",
        )
      with self.assertRaisesRegex(ValueError, "already initialized"):
        sandbox_utils.init_global_fleet(
            tasks=None,
            job_id="jdoe/run:2026!@#",
            scaffold="openhands",
        )

    sandbox_utils.teardown_global_fleet()
    with mock.patch.dict(
        "os.environ",
        {"SANDBOX_NAMESPACE": "   ", "NAMESPACE": "fallback-ns"},
        clear=True,
    ):
      fallback_fleet = sandbox_utils.init_global_fleet(
          tasks=None,
          job_id="jdoe-fallback-test",
          scaffold="r2egym",
          warm_on_init=False,
          teardown_on_exit=False,
      )
      self.assertEqual(
          fallback_fleet.config.clusters[0].namespace, "fallback-ns"
      )
      sandbox_utils.teardown_global_fleet()

  def test_init_global_fleet_propagates_explicit_namespace_when_already_patched(
      self,
  ):
    docker_mod = types.ModuleType("r2egym.agenthub.runtime.docker")
    docker_mod.DEFAULT_NAMESPACE = "default"

    class _StubRuntime:

      def __init__(self, backend: str = "kubernetes"):
        self.backend = backend

      def _stop_kubernetes_pod(self) -> str:
        return "deleted-pod"

    docker_mod.DockerRuntime = _StubRuntime
    self.addCleanup(
        setattr,
        sandbox_utils,
        "_R2EGYM_PATCHED",
        sandbox_utils._R2EGYM_PATCHED,
    )
    self.addCleanup(sandbox_utils.teardown_global_fleet)

    with (
        mock.patch.dict(
            "sys.modules",
            {
                "r2egym": types.ModuleType("r2egym"),
                "r2egym.agenthub": types.ModuleType("r2egym.agenthub"),
                "r2egym.agenthub.runtime": types.ModuleType(
                    "r2egym.agenthub.runtime"
                ),
                "r2egym.agenthub.runtime.docker": docker_mod,
            },
        ),
        mock.patch.dict("os.environ", {}, clear=True),
    ):
      sandbox_utils._R2EGYM_PATCHED = False
      sandbox_utils.patch_r2egym_for_agent_sandbox()
      self.assertTrue(sandbox_utils._R2EGYM_PATCHED)
      self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "default")
      orig_init = _StubRuntime._orig_init
      wrapped_init = _StubRuntime.__init__

      fleet = sandbox_utils.init_global_fleet(
          tasks=None,
          namespace="  custom-ns  ",
          job_id="jdoe-ns-prop-test",
          scaffold="r2egym",
          warm_on_init=False,
          teardown_on_exit=False,
      )
      self.assertEqual(fleet.config.clusters[0].namespace, "custom-ns")
      self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "custom-ns")
      self.assertIs(_StubRuntime._orig_init, orig_init)
      self.assertIs(_StubRuntime.__init__, wrapped_init)

      sandbox_utils.teardown_global_fleet()
      fallback_fleet = sandbox_utils.init_global_fleet(
          tasks=None,
          namespace="   ",
          job_id="jdoe-ns-default-test",
          scaffold="r2egym",
          warm_on_init=False,
          teardown_on_exit=False,
      )
      self.assertEqual(
          fallback_fleet.config.clusters[0].namespace, "rl-tunix-swebench"
      )
      self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "rl-tunix-swebench")

      # Padded NAMESPACE (with SANDBOX_NAMESPACE unset) is trimmed.
      sandbox_utils.teardown_global_fleet()
      with mock.patch.dict(
          "os.environ", {"NAMESPACE": "  padded-ns  "}, clear=True
      ):
        padded_fleet = sandbox_utils.init_global_fleet(
            tasks=None,
            job_id="jdoe-ns-padded-test",
            scaffold="r2egym",
            warm_on_init=False,
            teardown_on_exit=False,
        )
        self.assertEqual(
            padded_fleet.config.clusters[0].namespace, "padded-ns"
        )
        self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "padded-ns")

      # Repeating a bare call with empty env takes the fast path without
      # re-importing r2egym or re-patching DockerRuntime.
      docker_mod.DEFAULT_NAMESPACE = "default"
      sandbox_utils._R2EGYM_PATCHED = False
      sandbox_utils.patch_r2egym_for_agent_sandbox()
      self.assertTrue(sandbox_utils._R2EGYM_PATCHED)
      with (
          mock.patch.object(
              builtins, "__import__", wraps=builtins.__import__
          ) as mock_import,
          mock.patch.object(
              sandbox_utils,
              "_patch_docker_runtime",
              wraps=sandbox_utils._patch_docker_runtime,
          ) as mock_patch_rt,
      ):
        sandbox_utils.patch_r2egym_for_agent_sandbox()
        sandbox_utils.patch_r2egym_for_agent_sandbox(namespace="   ")
      mock_import.assert_not_called()
      mock_patch_rt.assert_not_called()
      self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "default")

      # A bare patch_r2egym_for_agent_sandbox() call after
      # init_global_fleet(namespace="b") with env namespace set must take the
      # fast path and keep "b" instead of reverting to the env value.
      sandbox_utils.teardown_global_fleet()
      with mock.patch.dict(
          "os.environ",
          {"SANDBOX_NAMESPACE": "a", "NAMESPACE": "env-ns"},
          clear=True,
      ):
        sandbox_utils._R2EGYM_PATCHED = False
        explicit_fleet = sandbox_utils.init_global_fleet(
            tasks=None,
            namespace="b",
            job_id="jdoe-ns-preserve-test",
            scaffold="r2egym",
            warm_on_init=False,
            teardown_on_exit=False,
        )
        self.assertEqual(explicit_fleet.config.clusters[0].namespace, "b")
        self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "b")
        with (
            mock.patch.object(
                builtins, "__import__", wraps=builtins.__import__
            ) as mock_import,
            mock.patch.object(
                sandbox_utils,
                "_patch_docker_runtime",
                wraps=sandbox_utils._patch_docker_runtime,
            ) as mock_patch_rt,
        ):
          sandbox_utils.patch_r2egym_for_agent_sandbox()
        mock_import.assert_not_called()
        mock_patch_rt.assert_not_called()
        self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "b")

  def test_teardown_global_fleet_reaps_shared_run(self):
    reap_calls: list[dict[str, object]] = []

    def _fake_reap(*, run_id: str, namespace: str, in_cluster: bool):
      reap_calls.append({
          "run_id": run_id,
          "namespace": namespace,
          "in_cluster": in_cluster,
      })
      return {}

    with mock.patch.object(
        FakeAgentSandboxRLModule, "reap", staticmethod(_fake_reap), create=True
    ):
      fleet = sandbox_utils.init_global_fleet(
          tasks=None,
          namespace="sandbox-ns",
          job_id="jdoe-reap-test-orch",
          warm_on_init=False,
          teardown_on_exit=False,
      )
      expected_run_id = fleet.run_id
      fleet.teardown = mock.Mock(side_effect=RuntimeError("teardown failed"))
      with self.assertRaisesRegex(RuntimeError, "teardown failed"):
        sandbox_utils.teardown_global_fleet(reap_run=True)

    self.assertEqual(
        reap_calls,
        [{
            "run_id": expected_run_id,
            "namespace": "sandbox-ns",
            "in_cluster": False,
        }],
    )

  def test_get_image_rewrite_fn_flattens_prefix_and_pull_policy_default(
      self,
  ):
    with mock.patch.dict("os.environ", {}, clear=True):
      self.assertEqual(
          openhands_template.get_image_pull_policy(), "IfNotPresent"
      )
    with mock.patch.dict(
        "os.environ",
        {"IMAGE_REWRITE_PREFIX": "us-docker.pkg.dev/proj/repo/"},
        clear=False,
    ):
      fn = sandbox_utils.get_image_rewrite_fn()
      self.assertIsNotNone(fn)
      assert fn is not None
      self.assertEqual(
          fn("namanjain12/pillow_final:abc123"),
          "us-docker.pkg.dev/proj/repo/pillow_final:abc123",
      )
      self.assertEqual(
          fn("docker.io/namanjain12/numpy_final:def456"),
          "us-docker.pkg.dev/proj/repo/numpy_final:def456",
      )

  @absltest.skipIf(deepswe is None, "r2egym is not installed")
  def test_deepswe_env_releases_handle_on_post_acquire_setup_failure(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=2))

    def _failing_make_fleet_repo_env(*args, **kwargs):
      del args, kwargs
      raise RuntimeError("pod bind failed")

    r2egym_adapter = types.ModuleType("agent_sandbox_rl.adapters.r2egym")
    r2egym_adapter.make_fleet_repo_env = _failing_make_fleet_repo_env
    r2egym_adapter.r2egym_command_files = lambda: []
    adapters_pkg = types.ModuleType("agent_sandbox_rl.adapters")
    adapters_pkg.r2egym = r2egym_adapter

    with mock.patch.dict(
        "sys.modules",
        {
            "agent_sandbox_rl.adapters": adapters_pkg,
            "agent_sandbox_rl.adapters.r2egym": r2egym_adapter,
        },
    ):
      env = deepswe.DeepSWEEnv(
          entry={
              "instance_id": "inst-fail",
              "docker_image": "repo-img:v1",
              "problem_statement": "Fix bug",
          },
          scaffold="r2egym",
          use_agent_sandbox=True,
          fleet=fleet,
      )
      with self.assertRaisesRegex(RuntimeError, "pod bind failed"):
        env.reset()
      self.assertIsNone(env.handle)
      self.assertIsNone(env.env)
      self.assertLen(fleet.acquired_handles, 1)
      self.assertEqual(fleet.released_handles, fleet.acquired_handles)

  @absltest.skipIf(deepswe is None, "r2egym is not installed")
  def test_deepswe_env_closes_env_and_releases_handle_on_post_env_setup_error(
      self,
  ):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=2))
    created_envs: list[FakeRepoEnv] = []

    def _make_env(handle, **kwargs):
      del kwargs
      rt = _FakeFleetRuntime()
      rt._handle = handle
      repo_env = FakeRepoEnv(runtime=rt)
      repo_env.closed = False
      created_envs.append(repo_env)
      return repo_env

    r2egym_adapter = types.ModuleType("agent_sandbox_rl.adapters.r2egym")
    r2egym_adapter.make_fleet_repo_env = _make_env
    r2egym_adapter.r2egym_command_files = lambda: []
    adapters_pkg = types.ModuleType("agent_sandbox_rl.adapters")
    adapters_pkg.r2egym = r2egym_adapter

    with (
        mock.patch.dict(
            "sys.modules",
            {
                "agent_sandbox_rl.adapters": adapters_pkg,
                "agent_sandbox_rl.adapters.r2egym": r2egym_adapter,
            },
        ),
        mock.patch.object(
            deepswe.openhands_utils,
            "hide_r2e_tests_for_rollout",
            side_effect=RuntimeError("hide tests failed"),
        ),
    ):
      env = deepswe.DeepSWEEnv(
          entry={
              "instance_id": "inst-fail-2",
              "docker_image": "repo-img:v1",
              "problem_statement": "Fix bug",
          },
          scaffold="r2egym",
          use_agent_sandbox=True,
          fleet=fleet,
      )
      with self.assertRaisesRegex(RuntimeError, "hide tests failed"):
        env.reset()
      self.assertIsNone(env.handle)
      self.assertIsNone(env.env)
      self.assertLen(created_envs, 1)
      self.assertTrue(created_envs[0].closed)
      self.assertEqual(fleet.released_handles, fleet.acquired_handles)

  @absltest.skipIf(deepswe is None, "r2egym is not installed")
  def test_deepswe_env_empty_patch_skips_eval_env_setup(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=2))
    init_calls: list[str | None] = []

    def _make_env(handle, *, container: str | None = None, **kwargs):
      del kwargs
      init_calls.append(container)
      rt = _FakeFleetRuntime(container=container or "agent-runtime")
      rt._handle = handle
      return FakeRepoEnv(runtime=rt)

    r2egym_adapter = types.ModuleType("agent_sandbox_rl.adapters.r2egym")
    r2egym_adapter.make_fleet_repo_env = _make_env
    r2egym_adapter.r2egym_command_files = lambda: []
    adapters_pkg = types.ModuleType("agent_sandbox_rl.adapters")
    adapters_pkg.r2egym = r2egym_adapter

    with (
        mock.patch.dict(
            "sys.modules",
            {
                "agent_sandbox_rl.adapters": adapters_pkg,
                "agent_sandbox_rl.adapters.r2egym": r2egym_adapter,
            },
        ),
        mock.patch.object(
            deepswe.openhands_utils, "extract_agent_patch", return_value=""
        ),
    ):
      env = deepswe.DeepSWEEnv(
          entry={
              "instance_id": "inst-empty-patch",
              "docker_image": "repo-img:v1",
              "problem_statement": "Fix bug",
          },
          scaffold="r2egym",
          use_agent_sandbox=True,
          fleet=fleet,
      )
      env.reset()
      self.assertEqual(init_calls, [sandbox_utils.RUNTIME_CONTAINER_NAME])
      self.assertEqual(env.env.compute_reward(), 0.0)
      self.assertEqual(init_calls, [sandbox_utils.RUNTIME_CONTAINER_NAME])
      env.close()

  @absltest.skipIf(deepswe is None, "r2egym is not installed")
  def test_deepswe_env_propagates_extract_patch_infra_error(self):
    fleet = FakeSandboxFleet(FakeFleetConfig(max_warmpool_size=2))

    def _make_env(handle, *, container: str | None = None, **kwargs):
      del kwargs
      rt = _FakeFleetRuntime(container=container or "agent-runtime")
      rt._handle = handle
      return FakeRepoEnv(runtime=rt)

    class _FailingWorkspace:

      def execute_command(self, cmd: str, timeout: float = 60.0):
        del timeout
        if "git diff --no-color --cached" in cmd:
          raise TimeoutError("sandbox exec timed out")
        return types.SimpleNamespace(
            exit_code=0, stdout="deadbeef1234567\n", stderr=""
        )

    r2egym_adapter = types.ModuleType("agent_sandbox_rl.adapters.r2egym")
    r2egym_adapter.make_fleet_repo_env = _make_env
    r2egym_adapter.r2egym_command_files = lambda: []
    oh_adapter = types.ModuleType("agent_sandbox_rl.adapters.openhands")
    oh_adapter.make_handle_workspace = lambda handle, **kw: _FailingWorkspace()
    adapters_pkg = types.ModuleType("agent_sandbox_rl.adapters")
    adapters_pkg.r2egym = r2egym_adapter
    adapters_pkg.openhands = oh_adapter

    with mock.patch.dict(
        "sys.modules",
        {
            "agent_sandbox_rl.adapters": adapters_pkg,
            "agent_sandbox_rl.adapters.r2egym": r2egym_adapter,
            "agent_sandbox_rl.adapters.openhands": oh_adapter,
        },
    ):
      env = deepswe.DeepSWEEnv(
          entry={
              "instance_id": "inst-infra-err",
              "docker_image": "repo-img:v1",
              "problem_statement": "Fix bug",
          },
          scaffold="openhands",
          use_agent_sandbox=True,
          fleet=fleet,
      )
      env.reset()
      with self.assertRaisesRegex(TimeoutError, "sandbox exec timed out"):
        env.env.compute_reward()
      env.close()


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


class OpenhandsOptionalToolsTest(absltest.TestCase):

  def test_format_system_prompt_prunes_disabled_tools(self):
    default_prompt = openhands_template.OPENHANDS_SYSTEM_PROMPT
    self.assertIn('"name": "think"', default_prompt)
    self.assertNotIn('"name": "task_tracker"', default_prompt)
    self.assertNotIn("<TASK_MANAGEMENT>", default_prompt)
    self.assertNotIn("<TASK_TRACKING_PERSISTENCE>", default_prompt)
    self.assertEqual(
        default_prompt,
        openhands_template.format_qwen_tools_system_prompt(),
    )

    no_think_prompt = openhands_template.format_openhands_system_prompt(
        enable_think=False
    )
    self.assertNotIn('"name": "think"', no_think_prompt)
    self.assertNotIn('"name": "task_tracker"', no_think_prompt)

    tracker_prompt = openhands_template.format_openhands_system_prompt(
        enable_task_tracker=True
    )
    self.assertIn('"name": "task_tracker"', tracker_prompt)
    self.assertIn("<TASK_MANAGEMENT>", tracker_prompt)
    self.assertIn("<TASK_TRACKING_PERSISTENCE>", tracker_prompt)

    custom_body = (
        "CUSTOM\n<TASK_MANAGEMENT>keep</TASK_MANAGEMENT>\n"
        "<TASK_TRACKING_PERSISTENCE>keep</TASK_TRACKING_PERSISTENCE>"
    )
    custom_prompt = openhands_template.format_qwen_tools_system_prompt(
        system_prompt=custom_body,
    )
    self.assertIn(custom_body, custom_prompt)

  @absltest.skipIf(deepswe is None, "r2egym is not installed")
  def test_default_disables_task_tracker_and_allows_think_toggle(self):
    default_agent = deepswe.CodeActAgent()
    default_prompt = default_agent.chat_completions[0]["content"]
    self.assertIn('"name": "think"', default_prompt)
    self.assertNotIn('"name": "task_tracker"', default_prompt)
    self.assertNotIn("<TASK_MANAGEMENT>", default_prompt)
    self.assertNotIn("<TASK_TRACKING_PERSISTENCE>", default_prompt)
    self.assertEqual(default_prompt, openhands_template.OPENHANDS_SYSTEM_PROMPT)

    no_think_agent = deepswe.CodeActAgent(enable_think=False)
    no_think_prompt = no_think_agent.chat_completions[0]["content"]
    self.assertNotIn('"name": "think"', no_think_prompt)
    self.assertNotIn('"name": "task_tracker"', no_think_prompt)

    tracker_agent = deepswe.CodeActAgent(enable_task_tracker=True)
    tracker_prompt = tracker_agent.chat_completions[0]["content"]
    self.assertIn('"name": "task_tracker"', tracker_prompt)
    self.assertIn("<TASK_MANAGEMENT>", tracker_prompt)
    self.assertIn("<TASK_TRACKING_PERSISTENCE>", tracker_prompt)


if __name__ == "__main__":
  absltest.main()
