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

"""Utilities for managing Kubernetes Agent Sandboxes and lookahead pre-warming."""

# pylint: disable=g-import-not-at-top,protected-access

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Iterator
import concurrent.futures
import dataclasses
import hashlib
import logging
import os
import re
import threading
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from tunix.experimental.examples.deepswe_dist import openhands_template

RUNTIME_CONTAINER_NAME = "agent-runtime"
EVAL_CONTAINER_NAME = "eval"
_LEGACY_ACQUIRE_RETRIES = 5
_PREWARM_MAX_WORKERS = 32


def set_runtime_container(target: Any, container_name: str) -> None:
  """Configures an R2E-Gym runtime (or RepoEnv) to exec in `container_name`."""
  if target is None:
    return
  runtime = getattr(target, "runtime", None) or target
  try:
    runtime._target_container = container_name
    # agent_sandbox_rl's FleetRuntime._run_kubernetes passes `self._container`
    # to `exec_container_kwargs`, so update `_container` as well.
    if hasattr(runtime, "_container"):
      runtime._container = container_name
    client = getattr(runtime, "client", None)
    if client is not None:
      client._default_container = container_name
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.debug("[SandboxFleet] set_runtime_container note: %s", e)


@dataclasses.dataclass(frozen=True)
class SandboxFailFastConfig:
  """Sandbox-side fail-fast settings (`FT_SANDBOX_*` rollout env vars)."""

  enabled: bool
  ready_timeout_s: int | None
  acquire_retries: int

  @classmethod
  def from_env(cls) -> SandboxFailFastConfig:
    """Builds the config from the rollout worker's FT_SANDBOX_* variables."""
    flag = os.environ.get("FT_SANDBOX_FAIL_FAST")
    if flag is None:
      return cls(
          enabled=False,
          ready_timeout_s=None,
          acquire_retries=_LEGACY_ACQUIRE_RETRIES,
      )
    if flag != "true":
      raise ValueError(
          f"FT_SANDBOX_FAIL_FAST must be 'true' or unset, got {flag!r}"
      )
    ready_timeout_s = int(os.environ["FT_SANDBOX_READY_TIMEOUT_S"])
    acquire_retries = int(os.environ["FT_SANDBOX_ACQUIRE_RETRIES"])
    config = cls(
        enabled=True,
        ready_timeout_s=ready_timeout_s,
        acquire_retries=acquire_retries,
    )
    if ready_timeout_s <= 0 or acquire_retries < 1:
      raise ValueError(f"Invalid sandbox fail-fast settings: {config}")
    return config


@runtime_checkable
class PlanEntryLike(Protocol):
  """Typed protocol for `agent_sandbox_rl.fleet.PlanEntry`."""

  image: str
  replicas: int


@runtime_checkable
class FleetPlanLike(Protocol):
  """Typed protocol for `agent_sandbox_rl.fleet.FleetPlan`."""

  entries: list[PlanEntryLike]

  def for_image(self, image: str) -> PlanEntryLike | None:
    ...


@runtime_checkable
class FleetConfigLike(Protocol):
  """Typed protocol for `agent_sandbox_rl.config.FleetConfig`."""

  max_warmpool_size: int
  install_teardown_hooks: bool
  template_name_prefix: str
  labels: dict[str, str]


@runtime_checkable
class SandboxFleetLike(Protocol):
  """Typed protocol for `agent_sandbox_rl.fleet.SandboxFleet`.

  `warm_image`, `set_pool_replicas`, and `unwarm_image` guard internal `_warmed`
  state under `SandboxFleet._lock` and are thread-safe across distinct images
  (matching `SandboxFleet.warm_images` / `unwarm_images`).
  """

  config: FleetConfigLike
  run_id: str
  tasks: list[object]
  plan_: FleetPlanLike | None

  def load_tasks(
      self,
      source: list[object],
      *,
      image_rewrite: Callable[[str], str] | None = None,
  ) -> list[object]:
    ...

  def preflight(self) -> dict[str, object]:
    ...

  def plan(self) -> FleetPlanLike:
    ...

  def warm_images(
      self,
      images: list[str],
      *,
      replicas_override: int | None = None,
      wait: bool = True,
  ) -> None:
    ...

  def warm_image(
      self,
      image: str,
      *,
      replicas_override: int | None = None,
      wait: bool = True,
  ) -> None:
    ...

  def set_pool_replicas(self, image: str, replicas: int) -> None:
    ...

  def unwarm_image(self, image: str) -> None:
    ...

  def teardown(self) -> dict[str, object] | None:
    ...

  def _install_teardown_hooks(self) -> None:
    ...


_GLOBAL_FLEET: SandboxFleetLike | None = None
_GLOBAL_IMAGE_REWRITE_FN: Callable[[str], str] | None = None
_FLEET_LOCK = threading.Lock()
_PATCH_LOCK = threading.Lock()
_R2EGYM_PATCHED = False


def patch_r2egym_for_agent_sandbox() -> None:
  """In-memory compatibility patch for r2egym to route 'kubernetes-sandbox' backend."""
  global _R2EGYM_PATCHED
  with _PATCH_LOCK:
    if _R2EGYM_PATCHED:
      return
    _R2EGYM_PATCHED = True
  try:
    import huggingface_hub  # pyrefly: ignore[missing-import]

    if not hasattr(huggingface_hub, "HfFolder"):
      try:
        from huggingface_hub._login import HfFolder  # pyrefly: ignore[missing-import]

        huggingface_hub.HfFolder = HfFolder
      except Exception:  # pylint: disable=broad-exception-caught

        class DummyHfFolder:

          @staticmethod
          def get_token() -> None:
            return None

        huggingface_hub.HfFolder = DummyHfFolder
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.debug("[SandboxFleet] HfFolder patch note: %s", e)

  try:
    from kubernetes import client as k8s_client  # pyrefly: ignore[missing-import]

    orig_exec = getattr(
        k8s_client.CoreV1Api, "_orig_connect_get_namespaced_pod_exec", None
    )
    if orig_exec is None and hasattr(
        k8s_client.CoreV1Api, "connect_get_namespaced_pod_exec"
    ):
      k8s_client.CoreV1Api._orig_connect_get_namespaced_pod_exec = (
          k8s_client.CoreV1Api.connect_get_namespaced_pod_exec
      )

      def _patched_connect_get_namespaced_pod_exec(self, *args, **kwargs):
        if not kwargs.get("container"):
          kwargs["container"] = getattr(
              self, "_default_container", RUNTIME_CONTAINER_NAME
          )
        return self._orig_connect_get_namespaced_pod_exec(*args, **kwargs)

      k8s_client.CoreV1Api.connect_get_namespaced_pod_exec = (
          _patched_connect_get_namespaced_pod_exec
      )
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.debug("[SandboxFleet] CoreV1Api exec patch note: %s", e)

  try:
    from r2egym.agenthub.runtime import docker as docker_mod  # pyrefly: ignore[missing-import]

    if not hasattr(docker_mod.DockerRuntime, "_orig_init"):
      docker_mod.DockerRuntime._orig_init = docker_mod.DockerRuntime.__init__

      def _patched_init(self, *args, **kwargs):
        if "backend" in kwargs and kwargs["backend"] == "kubernetes-sandbox":
          kwargs["backend"] = "kubernetes"
          self._actual_backend = "kubernetes-sandbox"
        return self._orig_init(*args, **kwargs)

      docker_mod.DockerRuntime.__init__ = _patched_init

    if not hasattr(docker_mod.DockerRuntime, "_orig_start_container"):
      docker_mod.DockerRuntime._orig_start_container = (
          docker_mod.DockerRuntime.start_container
      )

      def _patched_start_container(
          self, docker_image, command, ctr_name, **kwargs
      ):
        if (
            hasattr(self, "_actual_backend")
            and self._actual_backend == "kubernetes-sandbox"
        ) or (
            hasattr(self, "backend") and self.backend == "kubernetes-sandbox"
        ):
          res = self._start_kubernetes_sandbox()
          target_ctr = (
              getattr(self, "_target_container", None)
              or getattr(
                  getattr(self, "_handle", None),
                  "_target_container",
                  None,
              )
              or RUNTIME_CONTAINER_NAME
          )
          self._target_container = target_ctr
          if getattr(self, "client", None) is not None:
            self.client._default_container = target_ctr
          return res
        return self._orig_start_container(
            docker_image, command, ctr_name, **kwargs
        )

      docker_mod.DockerRuntime.start_container = _patched_start_container

    orig_setup_env = getattr(
        docker_mod.DockerRuntime, "_orig_setup_env", None
    )
    if orig_setup_env is None and hasattr(
        docker_mod.DockerRuntime, "setup_env"
    ):
      docker_mod.DockerRuntime._orig_setup_env = (
          docker_mod.DockerRuntime.setup_env
      )

      def _patched_setup_env(self, *args, **kwargs):
        if getattr(self, "_defer_setup_env", False) or getattr(
            getattr(self, "_handle", None), "_defer_setup_env", False
        ):
          self._needs_deferred_setup_env = True
          logging.debug(
              "[SandboxFleet] Deferring setup_env on container '%s' until"
              " evaluation",
              getattr(self, "_target_container", EVAL_CONTAINER_NAME),
          )
          return None
        self._needs_deferred_setup_env = False
        return self._orig_setup_env(*args, **kwargs)

      docker_mod.DockerRuntime.setup_env = _patched_setup_env
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.debug("[SandboxFleet] r2egym in-memory patch note: %s", e)

  patch_agent_sandbox_rl_templates()


def patch_agent_sandbox_rl_templates() -> None:
  """Patches generated SandboxTemplates for network policy and fresh eval sidecar."""
  try:
    from agent_sandbox_rl import resources as asrl_resources  # pyrefly: ignore[missing-import]

    if not hasattr(asrl_resources.Resources, "_orig_template_manifest") and (
        hasattr(asrl_resources.Resources, "_template_manifest")
    ):
      asrl_resources.Resources._orig_template_manifest = (
          asrl_resources.Resources._template_manifest
      )

      def _patched_template_manifest(self, image, template_name, template):
        manifest = self._orig_template_manifest(image, template_name, template)
        spec = manifest["spec"]
        spec["networkPolicyManagement"] = "Unmanaged"
        pod_spec = spec["podTemplate"]["spec"]
        pod_spec["automountServiceAccountToken"] = False
        pod_spec["shareProcessNamespace"] = False
        containers = pod_spec["containers"]
        if containers:
          containers[0]["name"] = RUNTIME_CONTAINER_NAME
        if not any(
            "name" in c and c["name"] == EVAL_CONTAINER_NAME
            for c in containers
        ):
          pull_policy = (
              template.image_pull_policy
              if template is not None and template.image_pull_policy
              else "IfNotPresent"
          )
          containers.append({
              "name": EVAL_CONTAINER_NAME,
              "image": image,
              "imagePullPolicy": pull_policy,
              "command": ["sleep", "infinity"],
              "stdin": True,
              "tty": True,
              "resources": {
                  "requests": {
                      "cpu": os.getenv("SANDBOX_EVAL_CPU", "50m"),
                      "memory": os.getenv("SANDBOX_EVAL_MEM", "128Mi"),
                  },
                  "limits": {
                      "cpu": os.getenv("SANDBOX_CPU_LIMIT", "2"),
                      "memory": os.getenv("SANDBOX_MEM_LIMIT", "4Gi"),
                  },
              },
          })
        return manifest

      asrl_resources.Resources._template_manifest = _patched_template_manifest
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.debug(
        "[SandboxFleet] agent_sandbox_rl template patch note: %s", e
    )


def get_image_rewrite_fn(
    image_rewrite: Callable[[str], str] | None = None,
) -> Callable[[str], str] | None:
  """Retrieve or construct the image rewrite function from prefix if configured."""
  if image_rewrite is not None:
    return image_rewrite
  prefix = os.getenv("IMAGE_REWRITE_PREFIX")
  if prefix:
    prefix = prefix.rstrip("/")
    return lambda img: f"{prefix}/{img.split('/')[-1]}"
  return None


def _coerce_str(val: object) -> str:
  if isinstance(val, (list, tuple, np.ndarray)):
    flat = list(np.asarray(val).reshape(-1))
    val = flat[0] if flat else "default"
  if isinstance(val, bytes):
    return val.decode("utf-8")
  return str(val)


def extract_task_image(item: dict[str, object]) -> object | None:
  """Extract `docker_image` or `image` from a dataset item dictionary."""
  if "docker_image" in item and item["docker_image"] is not None:
    return item["docker_image"]
  if "image" in item and item["image"] is not None:
    return item["image"]

  if "metadata" in item and isinstance(item["metadata"], dict):
    meta = item["metadata"]
    if "docker_image" in meta and meta["docker_image"] is not None:
      return meta["docker_image"]
    if "image" in meta and meta["image"] is not None:
      return meta["image"]
    if "env_config" in meta and isinstance(meta["env_config"], dict):
      env_cfg = meta["env_config"]
      if "entry" in env_cfg and isinstance(env_cfg["entry"], dict):
        entry = env_cfg["entry"]
        if "docker_image" in entry and entry["docker_image"] is not None:
          return entry["docker_image"]
        if "image" in entry and entry["image"] is not None:
          return entry["image"]

  if "env_config" in item and isinstance(item["env_config"], dict):
    env_cfg = item["env_config"]
    if "entry" in env_cfg and isinstance(env_cfg["entry"], dict):
      entry = env_cfg["entry"]
      if "docker_image" in entry and entry["docker_image"] is not None:
        return entry["docker_image"]
      if "image" in entry and entry["image"] is not None:
        return entry["image"]

  return None


def normalize_tasks_for_fleet(
    tasks: Iterable[object],
    scaffold: str = "r2egym",
    image_rewrite: Callable[[str], str] | None = None,
) -> list[object]:
  """Normalize dataset entries into `Task` objects for `SandboxFleet`."""
  del scaffold
  try:
    from agent_sandbox_rl import Task  # pyrefly: ignore[missing-import]
  except ImportError:
    return list(tasks)

  rewrite_fn = get_image_rewrite_fn(image_rewrite)
  normalized: list[object] = []
  for item in tasks:
    if isinstance(item, dict):
      raw_img = extract_task_image(item)
      str_img = _coerce_str(raw_img) if raw_img is not None else "default"
      if rewrite_fn is not None:
        str_img = rewrite_fn(str_img)

      raw_id: object = str_img
      for key in ("instance_id", "id", "prompt_id"):
        if key in item and item[key]:
          raw_id = item[key]
          break
      str_id = _coerce_str(raw_id)
      normalized.append(Task(id=str_id, image=str_img, metadata={"ds": item}))
    else:
      normalized.append(item)
  return normalized


def derive_job_run_id_and_prefix(
    job_id: str, scaffold: str = "r2egym"
) -> tuple[str, str]:
  """Derives a deterministic 8-char hex `run_id` and DNS-1123 `template_name_prefix`."""
  stripped = job_id.strip()
  if not stripped:
    raise ValueError("job_id must be a non-empty string when provided.")
  clean_job = (
      re.sub(r"[^a-z0-9-]+", "-", stripped.removesuffix("-orch").lower())
      .strip("-")[:24]
      .rstrip("-")
  )
  if not clean_job:
    raise ValueError(
        f"job_id {job_id!r} produced an empty DNS-1123 prefix after"
        " sanitization."
    )
  shared_run_id = hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:8]
  scaffold_prefix = (
      "oh" if scaffold in openhands_template.OPENHANDS_SCAFFOLDS else "r2e"
  )
  return shared_run_id, f"{scaffold_prefix}-{clean_job}-"


def _task_image_str(task: object) -> str | None:
  """Extracts the normalized image string from a `Task` object or dict."""
  if hasattr(task, "image"):
    img = getattr(task, "image")
    return str(img) if img is not None else None
  if isinstance(task, dict):
    raw = extract_task_image(task)
    return _coerce_str(raw) if raw is not None else None
  return None


def ensure_tasks_in_fleet_plan(
    fleet: SandboxFleetLike,
    tasks: Iterable[object],
    *,
    scaffold: str = "r2egym",
    image_rewrite: Callable[[str], str] | None = None,
) -> None:
  """Registers `tasks` in `fleet.plan_` so `acquire()` hits warm pools (`on_demand=False`)."""
  rewrite_fn = get_image_rewrite_fn(image_rewrite or _GLOBAL_IMAGE_REWRITE_FN)
  normalized_tasks = normalize_tasks_for_fleet(
      tasks, scaffold=scaffold, image_rewrite=rewrite_fn
  )
  if not normalized_tasks:
    return
  needs_replan = fleet.plan_ is None
  if not needs_replan and fleet.plan_ is not None:
    for t in normalized_tasks:
      img = _task_image_str(t)
      if img and fleet.plan_.for_image(img) is None:
        needs_replan = True
        break
  if needs_replan:
    existing = list(fleet.tasks) if fleet.tasks else []
    fleet.load_tasks(existing + normalized_tasks)
    fleet.plan()


def init_global_fleet(
    tasks: list[object] | None = None,
    max_concurrency: int = 128,
    num_generations: int = 8,
    batch_size: int = 8,
    max_warmpool_replicas: int | None = None,
    namespace: str | None = None,
    scaffold: str = "r2egym",
    image_rewrite: Callable[[str], str] | None = None,
    node_selector: dict[str, str] | None = None,
    job_id: str | None = None,
    warm_on_init: bool = True,
    teardown_on_exit: bool = True,
) -> SandboxFleetLike:
  """Initialize or reuse the process-wide `SandboxFleet` instance."""
  global _GLOBAL_FLEET, _GLOBAL_IMAGE_REWRITE_FN
  with _FLEET_LOCK:
    if _GLOBAL_FLEET is not None:
      if tasks is not None:
        ensure_tasks_in_fleet_plan(
            _GLOBAL_FLEET,
            tasks,
            scaffold=scaffold,
            image_rewrite=image_rewrite,
        )
      return _GLOBAL_FLEET

    patch_r2egym_for_agent_sandbox()

    try:
      from agent_sandbox_rl import ClusterConfig  # pyrefly: ignore[missing-import]
      from agent_sandbox_rl import FleetConfig  # pyrefly: ignore[missing-import]
      from agent_sandbox_rl import SandboxFleet  # pyrefly: ignore[missing-import]
    except ImportError as e:
      raise ImportError(
          "use_agent_sandbox=True strictly requires the 'agent_sandbox_rl'"
          " package. Install via: pip install"
          " git+https://github.com/kubernetes-sigs/agent-sandbox.git@9afee7039342f18fa9ad402929cabf8b66eebaa7#subdirectory=examples/agent-sandbox-rl"
      ) from e

    fleet_ns = namespace or os.getenv("NAMESPACE", "rl-tunix-swebench")
    if node_selector is None:
      key = os.environ.get("NODE_SELECTOR_KEY")
      val = os.environ.get("NODE_SELECTOR_VAL")
      node_sel = {key: val} if (key and val) else None
    else:
      node_sel = node_selector

    in_cluster = os.getenv("KUBERNETES_SERVICE_HOST") is not None
    effective_max_concurrent = max(
        max_concurrency, batch_size * num_generations * 2
    )
    target_warmpool_size = (
        max_warmpool_replicas
        if max_warmpool_replicas is not None
        else num_generations
    )

    fleet_kwargs: dict[str, object] = {
        "clusters": [
            ClusterConfig(
                name="default",
                namespace=fleet_ns,
                node_selector=node_sel,
                in_cluster=in_cluster,
            )
        ],
        "max_concurrent": effective_max_concurrent,
        "window_size": batch_size,
        "max_warmpool_size": target_warmpool_size,
        "warm_per_task": True,
        "install_teardown_hooks": teardown_on_exit,
    }
    shared_run_id = ""
    template_prefix = ""
    if job_id is not None:
      shared_run_id, template_prefix = derive_job_run_id_and_prefix(
          job_id, scaffold=scaffold
      )
      fleet_kwargs["run_id"] = shared_run_id
      fleet_kwargs["template_name_prefix"] = template_prefix
      fleet_kwargs["labels"] = {
          "app": "agent-sandbox-rl",
          "agent-sandbox-rl-run": shared_run_id,
          "app.kubernetes.io/created-by": job_id.strip(),
      }
      logging.info(
          "[SandboxFleet] Initializing job-scoped SandboxFleet in namespace"
          " '%s' (job_id=%s, run_id=%s, template_name_prefix=%s,"
          " node_selector=%s, warm_on_init=%s, teardown_on_exit=%s)",
          fleet_ns,
          job_id,
          shared_run_id,
          template_prefix,
          node_sel,
          warm_on_init,
          teardown_on_exit,
      )
    else:
      logging.info(
          "[SandboxFleet] Initializing SandboxFleet in namespace '%s' with"
          " node_selector=%s",
          fleet_ns,
          node_sel,
      )

    fail_fast = SandboxFailFastConfig.from_env()
    if fail_fast.ready_timeout_s is not None:
      fleet_kwargs["ready_timeout"] = fail_fast.ready_timeout_s

    template = openhands_template.get_template(scaffold, node_sel)
    if template is not None:
      fleet_kwargs["template"] = template

    fleet_cfg = FleetConfig(**fleet_kwargs)
    fleet_inst: SandboxFleetLike = SandboxFleet(fleet_cfg)
    if job_id is not None and (
        fleet_inst.run_id != shared_run_id
        or fleet_inst.config.template_name_prefix != template_prefix
    ):
      raise RuntimeError(
          "SandboxFleet did not honor shared run_id/template_name_prefix:"
          f" got run_id={fleet_inst.run_id!r} (expected {shared_run_id!r}),"
          " template_name_prefix="
          f"{fleet_inst.config.template_name_prefix!r} (expected"
          f" {template_prefix!r})."
      )

    image_rewrite_fn = get_image_rewrite_fn(image_rewrite)
    _GLOBAL_IMAGE_REWRITE_FN = image_rewrite_fn
    # Exposed for `SWEEnv._init_agent_sandbox_env` in `oss/examples/deepswe`.
    setattr(fleet_inst, "_image_rewrite_fn", image_rewrite_fn)

    if tasks is not None:
      normalized_tasks = normalize_tasks_for_fleet(
          tasks, scaffold=scaffold, image_rewrite=image_rewrite_fn
      )
      fleet_inst.load_tasks(normalized_tasks)

    if fleet_cfg.install_teardown_hooks:
      fleet_inst._install_teardown_hooks()
    setattr(fleet_inst, "_torndown", False)

    if tasks is not None:
      plan = fleet_inst.plan()
      if warm_on_init:
        images = [e.image for e in plan.entries]
        if images:
          fleet_inst.warm_images(
              images, replicas_override=target_warmpool_size, wait=False
          )
          logging.info(
              "[SandboxFleet] Started initial warmpools for %d image(s) (%d"
              " replicas each).",
              len(images),
              target_warmpool_size,
          )

    _GLOBAL_FLEET = fleet_inst
    return _GLOBAL_FLEET


def get_global_fleet() -> SandboxFleetLike:
  """Retrieve the active process-wide SandboxFleet instance."""
  if _GLOBAL_FLEET is None:
    raise RuntimeError(
        "SandboxFleet has not been initialized. Call init_global_fleet() first."
    )
  return _GLOBAL_FLEET


def teardown_global_fleet() -> None:
  """Atexit handler to cleanly tear down warm pools on process exit."""
  global _GLOBAL_FLEET
  if _GLOBAL_FLEET is not None:
    logging.info(
        "[SandboxFleet] Automatically tearing down warm pools on exit..."
    )
    try:
      _GLOBAL_FLEET.teardown()
    finally:
      _GLOBAL_FLEET = None


@dataclasses.dataclass
class _LookaheadBatch:
  items: collections.deque[tuple[object, dict[str, int], int]] = (
      dataclasses.field(default_factory=collections.deque)
  )
  counts: dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class _PoolOp:
  kind: Literal["warm", "scale", "unwarm"]
  image: str
  replicas: int = 0
  prev_replicas: int = 0


class PrewarmDatasetIterator:
  """Lookahead dataset iterator: pre-warms Agent Sandboxes on Kubernetes.

  Maintains:
    - current_batch: samples for the batch currently being dispatched (Batch 0).
    - _lookahead: upcoming batches (`initial_lookahead_steps` warmed upfront at
      startup, defaulting to `lookahead_steps`, then topped up to
      `lookahead_steps` on each batch transition).
    - _previous_batches: up to `retained_previous_batches` in-flight previous
      batches whose warm pools stay alive while workers claim sandboxes.
  Cleans up all warm pools upon iteration completion or close().
  If a fleet operation fails during `__next__()`, the iterator is marked closed
  and unusable for further iteration (call `close()` to clean up remaining
  active pools).
  """

  def __init__(
      self,
      dataset: Iterable[object],
      fleet: SandboxFleetLike | None = None,
      num_generations: int = 8,
      batch_size: int = 8,
      lookahead_steps: int = 1,
      initial_lookahead_steps: int | None = None,
      max_warmpool_replicas: int | None = None,
      retained_previous_batches: int = 1,
      unwarm_on_exhaustion: bool = False,
      scaffold: str = "r2egym",
      image_rewrite: Callable[[str], str] | None = None,
      track_active_items: bool = False,
  ):
    if lookahead_steps <= 0:
      raise ValueError(
          f"lookahead_steps must be positive, got {lookahead_steps}."
      )
    if initial_lookahead_steps is not None and initial_lookahead_steps <= 0:
      raise ValueError(
          "initial_lookahead_steps must be positive when set, got"
          f" {initial_lookahead_steps}."
      )
    if retained_previous_batches <= 0:
      raise ValueError(
          "retained_previous_batches must be positive, got"
          f" {retained_previous_batches}."
      )
    self.scaffold = scaffold
    self.dataset_iter: Iterator[object] = iter(dataset)
    self.fleet: SandboxFleetLike = (
        fleet if fleet is not None else get_global_fleet()
    )
    self.num_generations = num_generations
    self.batch_size = max(1, batch_size)
    self.max_warmpool_replicas = max_warmpool_replicas
    self.retained_previous_batches = retained_previous_batches
    self.lookahead_batches = lookahead_steps
    self.initial_lookahead_batches = max(
        self.lookahead_batches,
        self.lookahead_batches
        if initial_lookahead_steps is None
        else initial_lookahead_steps,
    )
    self.unwarm_on_exhaustion = unwarm_on_exhaustion
    self.track_active_items = track_active_items
    self._lifecycle_lock = threading.RLock()
    self._lock = threading.Lock()
    self._closed = False
    self._next_item_idx = 0
    self._in_flight_items: dict[int, dict[str, int]] = {}
    self._in_flight_counts: dict[str, int] = {}
    self.image_rewrite = get_image_rewrite_fn(
        image_rewrite or _GLOBAL_IMAGE_REWRITE_FN
    )

    self.current_batch: collections.deque[
        tuple[object, dict[str, int], int]
    ] = collections.deque()
    self._lookahead: collections.deque[_LookaheadBatch] = collections.deque()
    self._current_batch_counts: dict[str, int] = {}
    self._previous_batches: collections.deque[dict[str, int]] = (
        collections.deque(maxlen=self.retained_previous_batches)
    )
    self._previous_batch_counts: dict[str, int] = {}
    self._image_counts: dict[str, int] = {}
    self._active_replicas: dict[str, int] = {}
    self.unwarm_calls: list[str] = []
    self._exhausted = False

    # 1. Fill current_batch queue up to batch_size (Batch 0).
    self._fill_batch(self.current_batch, self._current_batch_counts)

    # 2. Fill startup lookahead window (Batches 1..initial_lookahead_batches).
    self._refill_lookahead(self.initial_lookahead_batches)

    # 3. Dict maintains the samples of active batches.
    self._update_image_counts()

    # 4. Create all startup warm pools concurrently (wait=False). Clean up any
    # already-warmed pools if startup fails before __init__ returns.
    if self._image_counts:
      logging.info(
          "[PrewarmDatasetIterator] Priming initial sandboxes on K8s"
          " (pools=%d, initial_lookahead_batches=%d)...",
          len(self._image_counts),
          self.initial_lookahead_batches,
      )
      try:
        self._interact_fleet()
      except BaseException:
        self.close()
        raise

  def _extract_item_image_counts(self, item: object) -> dict[str, int]:
    """Extracts a dict mapping docker_image -> count for a dataset item."""
    counts: dict[str, int] = {}
    if item is None:
      return counts
    if isinstance(item, (list, tuple)):
      for sub in item:
        for img, cnt in self._extract_item_image_counts(sub).items():
          counts[img] = counts.get(img, 0) + cnt
      return counts

    raw_images: list[object] = []
    if isinstance(item, dict):
      found = extract_task_image(item)
      if found is not None:
        if isinstance(found, (list, tuple, np.ndarray)):
          raw_images.extend(np.asarray(found).reshape(-1).tolist())
        elif isinstance(found, (str, bytes)):
          raw_images.append(found)

    rewrite_fn = self.image_rewrite or get_image_rewrite_fn()
    for img in raw_images:
      if img is not None:
        str_img = _coerce_str(img)
        if rewrite_fn is not None:
          str_img = rewrite_fn(str_img)
        counts[str_img] = counts.get(str_img, 0) + 1
    return counts

  def _extract_images(self, batch: object) -> list[str]:
    """Extracts unique docker image strings from a batch."""
    counts = self._extract_item_image_counts(batch)
    return list(counts.keys())

  def _fill_batch(
      self,
      queue: collections.deque[tuple[object, dict[str, int], int]],
      counts_dict: dict[str, int],
  ) -> int:
    """Consumes from dataset and adds item(s) to queue until samples >= batch_size."""
    current_samples = sum(s_cnt for _, _, s_cnt in queue)
    new_items: list[object] = []
    while current_samples < self.batch_size and not self._exhausted:
      try:
        item = next(self.dataset_iter)
      except StopIteration:
        self._exhausted = True
        break
      new_items.append(item)
      item_counts = self._extract_item_image_counts(item)
      img_count_sum = sum(item_counts.values())
      if img_count_sum > 0:
        sample_count = img_count_sum
      elif isinstance(item, (list, tuple)):
        sample_count = max(1, len(item))
      else:
        sample_count = 1
      queue.append((item, item_counts, sample_count))
      for img, count in item_counts.items():
        counts_dict[img] = counts_dict.get(img, 0) + count
      current_samples += sample_count
    if new_items:
      flat_items: list[object] = []
      for it in new_items:
        if isinstance(it, (list, tuple)):
          flat_items.extend(it)
        else:
          flat_items.append(it)
      ensure_tasks_in_fleet_plan(
          self.fleet,
          flat_items,
          scaffold=self.scaffold,
          image_rewrite=self.image_rewrite,
      )
    return current_samples

  def _refill_lookahead(self, target_batches: int) -> None:
    """Fills `_lookahead` up to `target_batches` upcoming batches."""
    while len(self._lookahead) < target_batches and not self._exhausted:
      batch = _LookaheadBatch()
      if self._fill_batch(batch.items, batch.counts) <= 0:
        break
      self._lookahead.append(batch)

  def _update_image_counts(self) -> None:
    """Updates dict to maintain samples of active batches."""
    totals: collections.Counter[str] = collections.Counter()
    if self.track_active_items:
      with self._lock:
        totals.update(self._in_flight_counts)
    else:
      totals.update(self._previous_batch_counts)
    totals.update(self._current_batch_counts)
    for batch in self._lookahead:
      totals.update(batch.counts)
    self._image_counts = dict(totals)

  def _reconcile_pool(self, op: _PoolOp) -> None:
    """Applies a single warm, scale, or unwarm operation on K8s."""
    if op.kind == "unwarm":
      self.fleet.unwarm_image(op.image)
      with self._lock:
        self._active_replicas.pop(op.image, None)
        self.unwarm_calls.append(op.image)
      logging.info(
          "[PrewarmDatasetIterator] Unwarmed retired pool on K8s: %s", op.image
      )
    elif op.kind == "warm":
      self.fleet.warm_image(
          op.image, replicas_override=op.replicas, wait=False
      )
      with self._lock:
        self._active_replicas[op.image] = op.replicas
      logging.info(
          "[PrewarmDatasetIterator] Warmed new pool on K8s: %s (replicas=%d)",
          op.image,
          op.replicas,
      )
    else:
      self.fleet.set_pool_replicas(op.image, op.replicas)
      with self._lock:
        self._active_replicas[op.image] = op.replicas
      logging.info(
          "[PrewarmDatasetIterator] Scaled pool on K8s: %s (replicas %d -> %d)",
          op.image,
          op.prev_replicas,
          op.replicas,
      )

  def _run_pool_ops(self, ops: list[_PoolOp]) -> None:
    """Executes pool operations concurrently, logging every failure."""
    if not ops:
      return
    workers = min(len(ops), _PREWARM_MAX_WORKERS)
    errors: list[BaseException] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
      future_to_op = {
          pool.submit(self._reconcile_pool, op): op for op in ops
      }
      for fut, op in future_to_op.items():
        try:
          fut.result()
        except BaseException as exc:  # pylint: disable=broad-exception-caught
          logging.error(
              "[PrewarmDatasetIterator] Fleet op %s failed for %s: %s",
              op.kind,
              op.image,
              exc,
          )
          errors.append(exc)
    if errors:
      raise errors[0]

  def _interact_fleet(self) -> None:
    """Reconciles active warm pools concurrently across distinct images."""
    desired: dict[str, int] = {}
    for img, count in self._image_counts.items():
      reps = count * self.num_generations
      if self.max_warmpool_replicas is not None:
        reps = min(reps, self.max_warmpool_replicas)
      desired[img] = reps

    with self._lock:
      active = dict(self._active_replicas)
    ops: list[_PoolOp] = []
    for img, reps in desired.items():
      if img not in active:
        ops.append(_PoolOp("warm", img, replicas=reps))
      elif active[img] != reps:
        ops.append(
            _PoolOp("scale", img, replicas=reps, prev_replicas=active[img])
        )
    for img in active:
      if img not in desired:
        ops.append(_PoolOp("unwarm", img))
    self._run_pool_ops(ops)

  def release_item(self, item_idx: int, *, reconcile: bool = False) -> bool:
    """Marks a yielded item as finished so its warm pool may be retired.

    When `track_active_items` is True, each yielded item keeps its image(s)
    pinned in `_in_flight_items` until `release_item(item_idx)` is called.
    By default this only updates in-memory counts under `_lock` (O(1), never
    blocking on K8s I/O) and lets the next batch shift in `__next__` reconcile
    with K8s; pass `reconcile=True` to update the fleet immediately.

    Args:
      item_idx: 0-based index of the item returned by `__next__`.
      reconcile: If True, immediately reconcile warm pools with the fleet.

    Returns:
      True if `item_idx` was tracked and released, False otherwise.
    """
    if not self.track_active_items:
      return False
    with self._lock:
      item_counts = self._in_flight_items.pop(item_idx, None)
      if item_counts is None:
        return False
      for img, count in item_counts.items():
        remaining = self._in_flight_counts.get(img, 0) - count
        if remaining > 0:
          self._in_flight_counts[img] = remaining
        else:
          self._in_flight_counts.pop(img, None)
    if reconcile:
      with self._lifecycle_lock:
        if not self._closed:
          self._update_image_counts()
          self._interact_fleet()
    return True

  def __iter__(self) -> PrewarmDatasetIterator:
    return self

  def __next__(self) -> object:
    with self._lifecycle_lock:
      if self._closed:
        raise StopIteration
      if not self.current_batch:
        if not self._lookahead:
          if self.unwarm_on_exhaustion:
            self.close()
          raise StopIteration

        if not self.track_active_items:
          # The previous current_batch is now in-flight/running on the cluster.
          # Retain up to `retained_previous_batches` so their warm pools stay
          # alive while workers connect and claim sandboxes.
          if self._current_batch_counts:
            self._previous_batches.append(self._current_batch_counts)
          prev_totals: collections.Counter[str] = collections.Counter()
          for prev_counts in self._previous_batches:
            prev_totals.update(prev_counts)
          self._previous_batch_counts = dict(prev_totals)

        # Shift head of _lookahead to current_batch and refill lookahead window.
        next_ready = self._lookahead.popleft()
        self.current_batch = next_ready.items
        self._current_batch_counts = next_ready.counts
        self._refill_lookahead(self.lookahead_batches)

        # Reconcile active warm pools; mark closed on error so the iterator
        # cannot be half-advanced by subsequent reads.
        self._update_image_counts()
        try:
          self._interact_fleet()
        except BaseException:
          self._closed = True
          raise

      item, item_counts, _ = self.current_batch.popleft()
      idx = self._next_item_idx
      self._next_item_idx += 1
      if self.track_active_items:
        with self._lock:
          self._in_flight_items[idx] = item_counts
          for img, count in item_counts.items():
            self._in_flight_counts[img] = (
                self._in_flight_counts.get(img, 0) + count
            )
        for img, count in item_counts.items():
          remaining = self._current_batch_counts.get(img, 0) - count
          if remaining > 0:
            self._current_batch_counts[img] = remaining
          else:
            self._current_batch_counts.pop(img, None)
      return item

  def close(self) -> None:
    """Explicitly tears down active warm pools managed by this iterator."""
    with self._lifecycle_lock:
      self._closed = True
      with self._lock:
        to_unwarm = [_PoolOp("unwarm", img) for img in self._active_replicas]
      try:
        self._run_pool_ops(to_unwarm)
      finally:
        with self._lock:
          self._active_replicas.clear()
          self._in_flight_items.clear()
          self._in_flight_counts.clear()
        self._image_counts.clear()
        self._previous_batches.clear()
        self._previous_batch_counts.clear()
        self._current_batch_counts.clear()
        self.current_batch.clear()
        self._lookahead.clear()
