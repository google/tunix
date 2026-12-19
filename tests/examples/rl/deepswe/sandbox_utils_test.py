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

"""Unit tests for tunix.examples.rl.deepswe.sandbox_utils."""

import builtins
import os
import types
from unittest import mock
from absl.testing import absltest
import numpy as np
from tunix.examples.rl.deepswe import sandbox_utils


class FakeFleet:
  """Fake SandboxFleet that records calls and tracks active pool replica state."""

  def __init__(self):
    self.warm_calls: list[tuple[str, int | None, bool]] = []
    self.set_replicas_calls: list[tuple[str, int]] = []
    self.unwarm_calls: list[str] = []
    self.active_pools: dict[str, int] = {}

  def warm_image(
      self, image: str, replicas_override: int | None = None, wait: bool = False
  ) -> None:
    self.warm_calls.append((image, replicas_override, wait))
    self.active_pools[image] = replicas_override or 1

  def set_pool_replicas(self, image: str, replicas: int) -> None:
    self.set_replicas_calls.append((image, replicas))
    self.active_pools[image] = replicas

  def unwarm_image(self, image: str) -> None:
    self.unwarm_calls.append(image)
    self.active_pools.pop(image, None)


class SandboxUtilsTest(absltest.TestCase):

  def test_two_queue_batch_prewarming(self):
    fleet = FakeFleet()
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

    # 1. Verification at __init__:
    # current_batch has p0, p1 (img_A: 2).
    # Dict maintains samples of both queues:
    # img_A: 2 (8 reps), img_B: 2 (8 reps).
    # Fleet warms both with wait=False.
    self.assertEqual(
        fleet.warm_calls, [("img_A", 8, False), ("img_B", 8, False)]
    )
    self.assertEqual(fleet.active_pools, {"img_A": 8, "img_B": 8})
    self.assertLen(iterator.current_batch, 2)
    self.assertLen(iterator.next_batch, 2)

    # 2. Step 0: pop p0 (img_A). current_batch has p1 left.
    item0 = next(iterator)
    self.assertEqual(item0["prompt"], "p0")
    self.assertEqual(fleet.active_pools, {"img_A": 8, "img_B": 8})
    self.assertLen(iterator.current_batch, 1)

    # 3. Step 1: pop p1 (img_A). current_batch is now empty. Fleet untouched.
    item1 = next(iterator)
    self.assertEqual(item1["prompt"], "p1")
    self.assertEqual(fleet.active_pools, {"img_A": 8, "img_B": 8})
    self.assertEmpty(iterator.current_batch)

    # 4. Step 2: current_batch was empty -> batch transition!
    item2 = next(iterator)
    self.assertEqual(item2["prompt"], "p2")
    self.assertNotIn("img_A", fleet.unwarm_calls)
    self.assertEqual(fleet.active_pools, {"img_A": 8, "img_B": 8, "img_C": 4})

    # 5. Step 3: pop p3 (img_B).
    item3 = next(iterator)
    self.assertEqual(item3["prompt"], "p3")
    self.assertEqual(fleet.active_pools, {"img_A": 8, "img_B": 8, "img_C": 4})

    # 6. Step 4: batch transition -> img_A retired and unwarmed!
    item4 = next(iterator)
    self.assertEqual(item4["prompt"], "p4")
    self.assertIn("img_A", fleet.unwarm_calls)
    self.assertEqual(fleet.active_pools, {"img_B": 8, "img_C": 4})

    # 7. Exhaustion
    with self.assertRaises(StopIteration):
      next(iterator)
    self.assertEqual(fleet.active_pools, {"img_B": 8, "img_C": 4})

    iterator.close()
    self.assertEqual(fleet.active_pools, {})

  def test_batched_items_format_preserved(self):
    fleet = FakeFleet()
    dataset = [
        [
            {"prompt": "b0_0", "docker_image": "img_A"},
            {"prompt": "b0_1", "docker_image": "img_A"},
        ],
        [
            {"prompt": "b1_0", "docker_image": "img_B"},
            {"prompt": "b1_1", "docker_image": "img_B"},
        ],
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=4,
        batch_size=2,
    )

    batch0 = next(iterator)
    self.assertIsInstance(batch0, list)
    self.assertLen(batch0, 2)
    self.assertEqual(batch0[0]["prompt"], "b0_0")

    batch1 = next(iterator)
    self.assertIsInstance(batch1, list)
    self.assertLen(batch1, 2)
    self.assertEqual(batch1[0]["prompt"], "b1_0")

    with self.assertRaises(StopIteration):
      next(iterator)

    iterator.close()
    self.assertEqual(fleet.active_pools, {})

  def test_nested_metadata_image_extraction(self):
    fleet = FakeFleet()
    dataset = [{
        "prompt": "p0",
        "metadata": {
            "env_config": {"entry": {"docker_image": "nested_docker_image"}}
        },
    }]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=2, batch_size=1
    )
    self.assertIn("nested_docker_image", fleet.active_pools)
    item = next(iterator)
    self.assertEqual(item["prompt"], "p0")

  def test_defensive_nested_metadata_with_none(self):
    fleet = FakeFleet()
    # Test items where metadata or env_config or entry has explicit None
    dataset = [
        {"prompt": "p0", "metadata": None},
        {"prompt": "p1", "metadata": {"env_config": None}},
        {"prompt": "p2", "metadata": {"env_config": {"entry": None}}},
        {
            "prompt": "p3",
            "metadata": {
                "env_config": {"entry": {"docker_image": "valid_img"}}
            },
        },
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=2, batch_size=2
    )
    self.assertIn("valid_img", fleet.active_pools)
    p0 = next(iterator)
    self.assertEqual(p0["prompt"], "p0")

  def test_fallback_to_image_field(self):
    fleet = FakeFleet()
    dataset = [
        {"prompt": "p0", "image": "fallback_image_A"},
        {
            "prompt": "p1",
            "metadata": {
                "env_config": {"entry": {"image": "fallback_image_B"}}
            },
        },
    ]
    _ = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=3, batch_size=2
    )
    self.assertIn("fallback_image_A", fleet.active_pools)
    self.assertIn("fallback_image_B", fleet.active_pools)

  def test_none_docker_image_falls_back_to_metadata(self):
    fleet = FakeFleet()
    # item has docker_image=None; should check metadata instead of skipping
    dataset = [{
        "prompt": "p0",
        "docker_image": None,
        "metadata": {"docker_image": "meta_image"},
    }]
    _ = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=2, batch_size=1
    )
    self.assertIn("meta_image", fleet.active_pools)

  def test_batched_items_without_docker_image_sequence_length(self):
    fleet = FakeFleet()
    # Batched list containing 3 items without docker_image
    dataset = [
        [{"prompt": "t0"}, {"prompt": "t1"}, {"prompt": "t2"}],
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=2, batch_size=3
    )
    # The batch should have 3 samples, satisfying batch_size=3 in a single step
    self.assertEqual(fleet.active_pools, {})
    item = next(iterator)
    self.assertLen(item, 3)

  def test_numpy_array_docker_image_extraction(self):
    fleet = FakeFleet()
    dataset = [{
        "prompt": np.array(["p0", "p1"]),
        "docker_image": np.array(["array_img_A", "array_img_A"]),
    }]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset, fleet=fleet, num_generations=3, batch_size=2
    )
    self.assertEqual(fleet.active_pools.get("array_img_A"), 6)
    item = next(iterator)
    self.assertIsInstance(item["docker_image"], np.ndarray)

  def test_max_warmpool_replicas_capping(self):
    fleet = FakeFleet()
    dataset = [
        {"prompt": f"p{i}", "docker_image": "capped_img"} for i in range(4)
    ]
    iterator = sandbox_utils.PrewarmDatasetIterator(
        dataset,
        fleet=fleet,
        num_generations=8,
        batch_size=4,
        max_warmpool_replicas=10,
    )
    self.assertEqual(fleet.active_pools.get("capped_img"), 10)
    for _ in range(4):
      next(iterator)
    with self.assertRaises(StopIteration):
      next(iterator)

  def test_empty_dataset(self):
    fleet = FakeFleet()
    iterator = sandbox_utils.PrewarmDatasetIterator(
        [], fleet=fleet, num_generations=4, batch_size=2
    )
    with self.assertRaises(StopIteration):
      next(iterator)
    self.assertEqual(fleet.active_pools, {})

  def test_init_global_fleet_registers_subsequent_task_images_in_plan(self):
    class _FakeTask:

      def __init__(self, id, image, metadata=None):  # pylint: disable=redefined-builtin
        self.id = id
        self.image = image
        self.metadata = metadata or {}

    mock_fleet = mock.MagicMock()
    mock_fleet.tasks = []
    mock_fleet._image_rewrite_fn = None
    planned_images = set()

    def _load_tasks(tasks, **kwargs):
      del kwargs
      mock_fleet.tasks = list(tasks)

    def _plan():
      planned_images.clear()
      for t in mock_fleet.tasks:
        planned_images.add(t.image)

    mock_fleet.load_tasks.side_effect = _load_tasks
    mock_fleet.plan.side_effect = _plan
    mock_fleet.plan_.for_image.side_effect = (
        lambda img: img if img in planned_images else None
    )

    mock_as_rl = mock.MagicMock()
    mock_as_rl.Task = _FakeTask
    mock_as_rl.SandboxFleet.return_value = mock_fleet

    with mock.patch.dict("sys.modules", {"agent_sandbox_rl": mock_as_rl}):
      with mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", None):
        fleet1 = sandbox_utils.init_global_fleet(
            tasks=[{"docker_image": "img_A"}],
            num_generations=4,
        )
        self.assertEqual(planned_images, {"img_A"})
        self.assertEqual(mock_fleet.plan.call_count, 1)

        # Second call with a new image updates the singleton's plan
        fleet2 = sandbox_utils.init_global_fleet(
            tasks=[{"docker_image": "img_B"}],
            num_generations=4,
        )
        self.assertIs(fleet1, fleet2)
        self.assertEqual(planned_images, {"img_A", "img_B"})
        self.assertEqual(mock_fleet.plan.call_count, 2)

        # Third call with an already-planned image is a no-op
        _ = sandbox_utils.init_global_fleet(
            tasks=[{"docker_image": "img_B"}],
            num_generations=4,
        )
        self.assertEqual(mock_fleet.plan.call_count, 2)

  def test_get_global_fleet_uninitialized_raises(self):
    sandbox_utils._GLOBAL_FLEET = None
    with self.assertRaises(RuntimeError):
      sandbox_utils.get_global_fleet()

  def test_image_rewrite_fn(self):
    rewrite = sandbox_utils.get_image_rewrite_fn(
        lambda img: f"gcr.io/rewritten/{img}"
    )
    self.assertEqual(
        rewrite("my-image:latest"), "gcr.io/rewritten/my-image:latest"
    )

  def test_init_global_fleet_plans_without_warming_or_preflight(self):
    mock_fleet = mock.MagicMock()
    mock_entry = mock.MagicMock()
    mock_entry.image = "test-image:v1"
    mock_fleet.plan_.entries = [mock_entry]

    mock_as_rl = mock.MagicMock()
    mock_as_rl.SandboxFleet.return_value = mock_fleet
    with mock.patch.dict("sys.modules", {"agent_sandbox_rl": mock_as_rl}):
      with mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", None):
        with mock.patch.object(
            sandbox_utils.atexit, "register"
        ) as mock_register:
          fleet = sandbox_utils.init_global_fleet(
              tasks=[{"docker_image": "test-image:v1"}],
              num_generations=4,
          )
          self.assertEqual(fleet, mock_fleet)
          mock_fleet.plan.assert_called_once()
          mock_fleet.preflight.assert_not_called()
          mock_fleet.warm_images.assert_not_called()
          mock_register.assert_any_call(sandbox_utils.teardown_global_fleet)

  def test_warm_global_fleet_warms_planned_images_and_waits(self):
    mock_fleet = mock.MagicMock()
    mock_entry = mock.MagicMock()
    mock_entry.image = "test-image:v1"
    mock_fleet.plan_.entries = [mock_entry]
    mock_fleet.config.max_warmpool_size = 4

    with mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", mock_fleet):
      sandbox_utils.warm_global_fleet()
      mock_fleet.warm_images.assert_called_once_with(
          ["test-image:v1"],
          replicas_override=4,
          wait=True,
      )

  def test_warm_global_fleet_can_skip_the_readiness_wait(self):
    mock_fleet = mock.MagicMock()
    mock_fleet.plan_.entries = [mock.MagicMock(image="test-image:v1")]
    mock_fleet.config.max_warmpool_size = 4

    with mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", mock_fleet):
      sandbox_utils.warm_global_fleet(wait=False)
    mock_fleet.warm_images.assert_called_once_with(
        ["test-image:v1"], replicas_override=4, wait=False
    )

  def test_build_template_spec_sets_unmanaged_network_policy_and_pod_hardening(
      self,
  ):
    mock_as_rl = mock.MagicMock()
    mock_as_rl.ResourceSpec.side_effect = lambda **kw: kw
    mock_as_rl.TemplateSpec.side_effect = lambda **kw: kw

    with (
        mock.patch.dict("sys.modules", {"agent_sandbox_rl": mock_as_rl}),
        mock.patch.dict(os.environ, {}, clear=True),
    ):
      spec = sandbox_utils._build_template_spec()

    self.assertEqual(spec["network_policy_management"], "Unmanaged")
    self.assertEqual(
        spec["resources"],
        {
            "cpu": "500m",
            "memory": "1Gi",
            "cpu_limit": "2",
            "memory_limit": "4Gi",
        },
    )
    self.assertEqual(
        spec["extra_pod_spec"],
        {
            "automountServiceAccountToken": False,
            "shareProcessNamespace": False,
        },
    )

  def test_teardown_global_fleet_verifies_teardown_and_resets_singleton(self):
    mock_fleet = mock.MagicMock()
    with mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", mock_fleet):
      sandbox_utils.teardown_global_fleet()
      mock_fleet.teardown.assert_called_once_with(verify=True)
      self.assertIsNone(sandbox_utils._GLOBAL_FLEET)

  def test_patch_r2egym_sets_default_namespace_and_guards_fleet_pod_stop(self):
    docker_mod = types.ModuleType("r2egym.agenthub.runtime.docker")
    docker_mod.DEFAULT_NAMESPACE = "default"

    class _StubRuntime:

      def __init__(self, backend: str = "kubernetes"):
        self.backend = backend
        self.pod_stop_calls = 0

      def _start_kubernetes_sandbox(self) -> str:
        return "started-sandbox"

      def start_container(
          self, docker_image: str, command: object, ctr_name: str
      ) -> str:
        del docker_image, command, ctr_name
        return "started-docker"

      def _stop_kubernetes_pod(self) -> str:
        self.pod_stop_calls += 1
        return "deleted-pod"

    docker_mod.DockerRuntime = _StubRuntime
    self.addCleanup(
        setattr,
        sandbox_utils,
        "_R2EGYM_PATCHED",
        sandbox_utils._R2EGYM_PATCHED,
    )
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
        mock.patch.dict(
            os.environ,
            {"SANDBOX_NAMESPACE": "sbx-ns", "NAMESPACE": "pod-ns"},
            clear=True,
        ),
    ):
      sandbox_utils._R2EGYM_PATCHED = False
      sandbox_utils.patch_r2egym_for_agent_sandbox()
      self.assertEqual(docker_mod.DEFAULT_NAMESPACE, "sbx-ns")

      plain = _StubRuntime(backend="kubernetes")
      self.assertEqual(plain._stop_kubernetes_pod(), "deleted-pod")
      self.assertEqual(plain.pod_stop_calls, 1)

      fleet_owned = _StubRuntime(backend="kubernetes")
      fleet_owned._handle = object()
      self.assertIsNone(fleet_owned._stop_kubernetes_pod())
      self.assertEqual(fleet_owned.pod_stop_calls, 0)

      sbx_rt = _StubRuntime(backend="kubernetes-sandbox")
      self.assertEqual(
          sbx_rt.start_container("img", "cmd", "ctr"), "started-sandbox"
      )
      self.assertIsNone(sbx_rt._stop_kubernetes_pod())
      self.assertEqual(sbx_rt.pod_stop_calls, 0)

    # Whitespace-only SANDBOX_NAMESPACE falls back to NAMESPACE.
    ws_mod = types.ModuleType("r2egym.agenthub.runtime.docker")
    ws_mod.DEFAULT_NAMESPACE = "default"
    ws_mod.DockerRuntime = _StubRuntime
    with mock.patch.dict(
        os.environ,
        {"SANDBOX_NAMESPACE": "   ", "NAMESPACE": "fallback-ns"},
        clear=True,
    ):
      sandbox_utils._patch_docker_runtime(ws_mod)
      self.assertEqual(ws_mod.DEFAULT_NAMESPACE, "fallback-ns")

    # Process-wide USE_AGENT_SANDBOX does not suppress raw-pod deletion without
    # per-instance fleet ownership markers.
    for env_val in ("1", "true"):
      with mock.patch.dict(
          os.environ, {"USE_AGENT_SANDBOX": env_val}, clear=True
      ):
        rt = _StubRuntime(backend="kubernetes")
        self.assertEqual(rt._stop_kubernetes_pod(), "deleted-pod")
        self.assertEqual(rt.pod_stop_calls, 1)

  def test_init_global_fleet_namespace_precedence_and_r2egym_propagation(self):
    docker_mod = types.ModuleType("r2egym.agenthub.runtime.docker")
    docker_mod.DEFAULT_NAMESPACE = "default"

    class _StubRuntime:

      def __init__(self, backend: str = "kubernetes"):
        self.backend = backend

      def _stop_kubernetes_pod(self) -> str:
        return "deleted-pod"

    docker_mod.DockerRuntime = _StubRuntime
    fake_r2egym_modules = {
        "r2egym": types.ModuleType("r2egym"),
        "r2egym.agenthub": types.ModuleType("r2egym.agenthub"),
        "r2egym.agenthub.runtime": types.ModuleType("r2egym.agenthub.runtime"),
        "r2egym.agenthub.runtime.docker": docker_mod,
    }
    self.addCleanup(
        setattr,
        sandbox_utils,
        "_R2EGYM_PATCHED",
        sandbox_utils._R2EGYM_PATCHED,
    )
    self.addCleanup(
        setattr,
        sandbox_utils,
        "_GLOBAL_FLEET",
        sandbox_utils._GLOBAL_FLEET,
    )

    cases = [
        (
            "  custom-ns  ",
            {"SANDBOX_NAMESPACE": "sbx-ns", "NAMESPACE": "pod-ns"},
            "custom-ns",
        ),
        (
            "   ",
            {"SANDBOX_NAMESPACE": "sbx-ns", "NAMESPACE": "pod-ns"},
            "sbx-ns",
        ),
        (
            None,
            {"SANDBOX_NAMESPACE": "sbx-ns", "NAMESPACE": "pod-ns"},
            "sbx-ns",
        ),
        (
            None,
            {"SANDBOX_NAMESPACE": "   ", "NAMESPACE": "fallback-ns"},
            "fallback-ns",
        ),
        (None, {"NAMESPACE": "  padded-ns  "}, "padded-ns"),
        (None, {}, "rl-tunix-swebench"),
    ]

    for explicit_ns, env, expected_ns in cases:
      mock_as_rl = mock.MagicMock()
      mock_as_rl.SandboxFleet.return_value = mock.MagicMock()
      docker_mod.DEFAULT_NAMESPACE = "default"

      with (
          mock.patch.dict(
              "sys.modules",
              {"agent_sandbox_rl": mock_as_rl, **fake_r2egym_modules},
          ),
          mock.patch.dict(os.environ, env, clear=True),
          mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", None),
          mock.patch.object(sandbox_utils.atexit, "register"),
      ):
        sandbox_utils._R2EGYM_PATCHED = False
        sandbox_utils.init_global_fleet(namespace=explicit_ns)
        mock_as_rl.ClusterConfig.assert_called_once()
        self.assertEqual(
            mock_as_rl.ClusterConfig.call_args.kwargs["namespace"], expected_ns
        )
        self.assertEqual(docker_mod.DEFAULT_NAMESPACE, expected_ns)

    # Even when method hooks are already patched (_R2EGYM_PATCHED=True),
    # explicit init_global_fleet(namespace=...) still updates DEFAULT_NAMESPACE
    # without double-wrapping DockerRuntime methods.
    docker_mod2 = types.ModuleType("r2egym.agenthub.runtime.docker")
    docker_mod2.DEFAULT_NAMESPACE = "default"

    class _PrepatchedRuntime:

      def __init__(self, backend: str = "kubernetes"):
        self.backend = backend

      def _stop_kubernetes_pod(self) -> str:
        return "deleted-pod"

    docker_mod2.DockerRuntime = _PrepatchedRuntime
    prepatched_modules = {
        "r2egym": types.ModuleType("r2egym"),
        "r2egym.agenthub": types.ModuleType("r2egym.agenthub"),
        "r2egym.agenthub.runtime": types.ModuleType("r2egym.agenthub.runtime"),
        "r2egym.agenthub.runtime.docker": docker_mod2,
    }
    mock_as_rl = mock.MagicMock()
    mock_as_rl.SandboxFleet.return_value = mock.MagicMock()

    with (
        mock.patch.dict(
            "sys.modules",
            {"agent_sandbox_rl": mock_as_rl, **prepatched_modules},
        ),
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", None),
        mock.patch.object(sandbox_utils.atexit, "register"),
    ):
      sandbox_utils._R2EGYM_PATCHED = False
      sandbox_utils.patch_r2egym_for_agent_sandbox()
      self.assertTrue(sandbox_utils._R2EGYM_PATCHED)
      self.assertEqual(docker_mod2.DEFAULT_NAMESPACE, "default")
      orig_init = _PrepatchedRuntime._orig_init
      wrapped_init = _PrepatchedRuntime.__init__

      sandbox_utils.init_global_fleet(namespace="custom-ns")
      mock_as_rl.ClusterConfig.assert_called_once()
      self.assertEqual(
          mock_as_rl.ClusterConfig.call_args.kwargs["namespace"], "custom-ns"
      )
      self.assertEqual(docker_mod2.DEFAULT_NAMESPACE, "custom-ns")
      self.assertIs(_PrepatchedRuntime._orig_init, orig_init)
      self.assertIs(_PrepatchedRuntime.__init__, wrapped_init)

    # Repeating a bare call with empty env takes the fast path without
    # re-importing r2egym or re-patching DockerRuntime.
    with (
        mock.patch.dict("sys.modules", prepatched_modules),
        mock.patch.dict(os.environ, {}, clear=True),
    ):
      docker_mod2.DEFAULT_NAMESPACE = "default"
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
      self.assertEqual(docker_mod2.DEFAULT_NAMESPACE, "default")

    # A bare patch_r2egym_for_agent_sandbox() call after
    # init_global_fleet(namespace="b") with NAMESPACE/SANDBOX_NAMESPACE set
    # must take the fast path and preserve "b" instead of reverting to env.
    mock_as_rl = mock.MagicMock()
    mock_as_rl.SandboxFleet.return_value = mock.MagicMock()
    docker_mod2.DEFAULT_NAMESPACE = "default"
    with (
        mock.patch.dict(
            "sys.modules",
            {"agent_sandbox_rl": mock_as_rl, **prepatched_modules},
        ),
        mock.patch.dict(
            os.environ,
            {"SANDBOX_NAMESPACE": "a", "NAMESPACE": "env-ns"},
            clear=True,
        ),
        mock.patch.object(sandbox_utils, "_GLOBAL_FLEET", None),
        mock.patch.object(sandbox_utils.atexit, "register"),
    ):
      sandbox_utils._R2EGYM_PATCHED = False
      sandbox_utils.init_global_fleet(namespace="b")
      self.assertEqual(docker_mod2.DEFAULT_NAMESPACE, "b")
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
      self.assertEqual(docker_mod2.DEFAULT_NAMESPACE, "b")


if __name__ == "__main__":
  absltest.main()
