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
import dataclasses
import hashlib
import logging
import os
import re
import threading
import types
from typing import Any, Protocol, runtime_checkable

import numpy as np
from tunix.experimental.examples.deepswe_dist import openhands_template

RUNTIME_CONTAINER_NAME = openhands_template.RUNTIME_CONTAINER_NAME
EVAL_CONTAINER_NAME = openhands_template.EVAL_CONTAINER_NAME
_LEGACY_ACQUIRE_RETRIES = 5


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
  template: openhands_template.TemplateSpecLike | None


@runtime_checkable
class SandboxFleetLike(Protocol):
  """Typed protocol for `agent_sandbox_rl.fleet.SandboxFleet` at commit 1b7d5336539b.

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

  def add_tasks(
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
_GLOBAL_FLEET_KEY: tuple[str, str | None, str] | None = None
_GLOBAL_FLEET_NS: str | None = None
_GLOBAL_FLEET_IN_CLUSTER: bool = False
_GLOBAL_IMAGE_REWRITE_FN: Callable[[str], str] | None = None
_FLEET_LOCK = threading.Lock()
_PATCH_LOCK = threading.Lock()
_R2EGYM_PATCHED = False
_K8S_SANDBOX_INIT_TLS = threading.local()


def _is_k8s_sandbox_runtime(obj: object) -> bool:
  """Returns whether `obj` is an R2E-Gym runtime using `kubernetes-sandbox`."""
  return (
      getattr(obj, "_actual_backend", None) == "kubernetes-sandbox"
      or getattr(obj, "backend", None) == "kubernetes-sandbox"
  )


def _is_fleet_owned_runtime(obj: object) -> bool:
  """Returns whether `obj` is owned by `SandboxFleet` rather than a raw pod."""
  return (
      _is_k8s_sandbox_runtime(obj) or getattr(obj, "_handle", None) is not None
  )


def _env_sandbox_namespace(default: str = "") -> str:
  """Returns the stripped sandbox namespace from env, or `default`."""
  return (
      os.environ.get("SANDBOX_NAMESPACE", "").strip()
      or os.environ.get("NAMESPACE", "").strip()
      or default
  )


class _K8sInitSkipProxy:
  """Module proxy that no-ops selected attributes during sandbox init."""

  def __init__(self, target: Any, noop_attrs: frozenset[str]):
    self._target = target
    self._noop_attrs = noop_attrs

  def __getattr__(self, name: str) -> Any:
    attr = getattr(self._target, name)
    if name not in self._noop_attrs:
      return attr

    def _guarded(*args: Any, **kwargs: Any) -> Any:
      if (
          not args
          and not kwargs
          and getattr(_K8S_SANDBOX_INIT_TLS, "skip_global_k8s_config", False)
      ):
        return None
      return attr(*args, **kwargs)

    return _guarded


def _r2egym_patched_init(
    self: object, *args: object, **kwargs: object
) -> object:
  """Routes `kubernetes-sandbox` backend initialization on `DockerRuntime`."""
  is_sandbox = "backend" in kwargs and kwargs["backend"] == "kubernetes-sandbox"
  if not is_sandbox:
    return getattr(self, "_orig_init")(*args, **kwargs)
  kwargs["backend"] = "kubernetes"
  setattr(self, "_actual_backend", "kubernetes-sandbox")
  prev = getattr(_K8S_SANDBOX_INIT_TLS, "skip_global_k8s_config", False)
  _K8S_SANDBOX_INIT_TLS.skip_global_k8s_config = True
  try:
    return getattr(self, "_orig_init")(*args, **kwargs)
  finally:
    _K8S_SANDBOX_INIT_TLS.skip_global_k8s_config = prev


def _r2egym_patched_start_container(
    self: object,
    docker_image: str,
    command: object,
    ctr_name: str,
    **kwargs: object,
) -> object:
  """Routes `kubernetes-sandbox` backend start to `_start_kubernetes_sandbox`."""
  if not _is_k8s_sandbox_runtime(self):
    return getattr(self, "_orig_start_container")(
        docker_image, command, ctr_name, **kwargs
    )
  return getattr(self, "_start_kubernetes_sandbox")()


def _r2egym_patched_stop_container(
    self: object, *args: object, **kwargs: object
):
  """Routes `kubernetes-sandbox` backend stop to `_stop_kubernetes_sandbox`."""
  if not _is_k8s_sandbox_runtime(self):
    return getattr(self, "_orig_stop_container")(*args, **kwargs)
  return getattr(self, "_stop_kubernetes_sandbox")()


def _r2egym_patched_stop_kubernetes_pod(
    self: object, *args: object, **kwargs: object
) -> object:
  """Skips direct pod deletion when `SandboxFleet` owns the claim lifecycle."""
  if _is_fleet_owned_runtime(self):
    return None
  return getattr(self, "_orig_stop_kubernetes_pod")(*args, **kwargs)


def _r2egym_patched_setup_env(self: object, *args: object, **kwargs: object):
  """Defers `setup_env` on OpenHands `eval` sidecars until reward grading."""
  defer_self = bool(getattr(self, "_defer_setup_env", False))
  handle = getattr(self, "_handle", None)
  defer_handle = bool(getattr(handle, "_defer_setup_env", False))
  if defer_self or defer_handle:
    setattr(self, "_needs_deferred_setup_env", True)
    ctr = getattr(self, "_container", None) or EVAL_CONTAINER_NAME
    logging.debug(
        "[SandboxFleet] Deferring setup_env on container '%s' until evaluation",
        ctr,
    )
    return None
  setattr(self, "_needs_deferred_setup_env", False)
  return getattr(self, "_orig_setup_env")(*args, **kwargs)


def _patch_docker_runtime(
    docker_mod: types.ModuleType, namespace: str | None = None
) -> None:
  """Applies `kubernetes-sandbox` init/start/stop/setup_env hooks on `docker_mod`."""
  target_ns = (namespace or "").strip() or _env_sandbox_namespace()
  if target_ns:
    setattr(docker_mod, "DEFAULT_NAMESPACE", target_ns)

  for mod_attr, skip_attrs in (
      ("config", frozenset({"load_incluster_config", "load_kube_config"})),
      ("client", frozenset({"CoreV1Api"})),
  ):
    raw_mod = getattr(docker_mod, mod_attr, None)
    if raw_mod is not None and not isinstance(raw_mod, _K8sInitSkipProxy):
      setattr(docker_mod, mod_attr, _K8sInitSkipProxy(raw_mod, skip_attrs))

  runtime_cls = docker_mod.DockerRuntime
  for method_name, orig_attr, replacement in (
      ("__init__", "_orig_init", _r2egym_patched_init),
      (
          "start_container",
          "_orig_start_container",
          _r2egym_patched_start_container,
      ),
      (
          "stop_container",
          "_orig_stop_container",
          _r2egym_patched_stop_container,
      ),
      (
          "_stop_kubernetes_pod",
          "_orig_stop_kubernetes_pod",
          _r2egym_patched_stop_kubernetes_pod,
      ),
      ("setup_env", "_orig_setup_env", _r2egym_patched_setup_env),
  ):
    if not hasattr(runtime_cls, orig_attr) and hasattr(
        runtime_cls, method_name
    ):
      setattr(runtime_cls, orig_attr, getattr(runtime_cls, method_name))
      setattr(runtime_cls, method_name, replacement)


def patch_r2egym_for_agent_sandbox(namespace: str | None = None) -> None:
  """In-memory compatibility patch for r2egym to route 'kubernetes-sandbox' backend."""
  global _R2EGYM_PATCHED
  explicit_ns = (namespace or "").strip()
  with _PATCH_LOCK:
    already_patched = _R2EGYM_PATCHED
    if already_patched and not explicit_ns:
      return
    target_ns = explicit_ns or _env_sandbox_namespace()
    _R2EGYM_PATCHED = True
    if not already_patched:
      try:
        import huggingface_hub  # pyrefly: ignore[missing-import]

        if not hasattr(huggingface_hub, "HfFolder"):
          try:
            from huggingface_hub._login import HfFolder  # pyrefly: ignore[missing-import]

            huggingface_hub.HfFolder = HfFolder
          except ImportError:

            class DummyHfFolder:

              @staticmethod
              def get_token() -> None:
                return None

            huggingface_hub.HfFolder = DummyHfFolder
      except ImportError as e:
        logging.debug("[SandboxFleet] HfFolder patch note: %s", e)

    try:
      from r2egym.agenthub.runtime import docker as docker_mod  # pyrefly: ignore[missing-import]
    except ImportError as e:
      logging.debug(
          "[SandboxFleet] r2egym not installed, skipping patch: %s", e
      )
      return

    if already_patched:
      docker_mod.DEFAULT_NAMESPACE = target_ns
    else:
      _patch_docker_runtime(docker_mod, namespace=target_ns)


def get_image_rewrite_fn(
    image_rewrite: Callable[[str], str] | None = None,
) -> Callable[[str], str] | None:
  """Retrieve or construct the image rewrite function from prefix if configured."""
  if image_rewrite is not None:
    return image_rewrite
  prefix = os.getenv("IMAGE_REWRITE_PREFIX")
  if not prefix:
    return None
  clean_prefix = prefix.strip().rstrip("/")
  if not clean_prefix:
    return None
  return lambda img: f"{clean_prefix}/{img.split('/')[-1]}"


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


def _normalize_dict_task(
    item: dict[str, object],
    task_cls: Any,
    to_tasks_fn: Callable[..., list[Any]],
    rewrite_fn: Callable[[str], str] | None,
) -> object:
  """Converts a single dataset dict into a `Task` with `metadata={'ds': item}`."""
  try:
    converted = to_tasks_fn([item], id_field=("instance_id", "id", "prompt_id"))
  except KeyError:
    converted = []
  if converted:
    str_img = str(converted[0].image)
    if rewrite_fn is not None:
      str_img = rewrite_fn(str_img)
    return task_cls(
        id=str(converted[0].id), image=str_img, metadata={"ds": item}
    )

  raw_img = extract_task_image(item)
  str_img = _coerce_str(raw_img) if raw_img is not None else "default"
  if rewrite_fn is not None:
    str_img = rewrite_fn(str_img)
  raw_id: object = str_img
  for key in ("instance_id", "id", "prompt_id"):
    if key in item and item[key]:
      raw_id = item[key]
      break
  return task_cls(id=_coerce_str(raw_id), image=str_img, metadata={"ds": item})


def normalize_tasks_for_fleet(
    tasks: Iterable[object],
    scaffold: str = "r2egym",
    image_rewrite: Callable[[str], str] | None = None,
) -> list[object]:
  """Normalize dataset entries into `Task` objects for `SandboxFleet`."""
  del scaffold
  from agent_sandbox_rl import Task  # pyrefly: ignore[missing-import]
  from agent_sandbox_rl import to_tasks  # pyrefly: ignore[missing-import]

  rewrite_fn = get_image_rewrite_fn(image_rewrite)
  normalized: list[object] = []
  for item in tasks:
    if isinstance(item, dict):
      normalized.append(_normalize_dict_task(item, Task, to_tasks, rewrite_fn))
    else:
      normalized.append(item)
  return normalized


def _sanitize_k8s_label_value(raw: str) -> str:
  """Sanitizes `raw` to a valid Kubernetes label value (<= 63 chars)."""
  cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw.strip())
  cleaned = cleaned[:63]
  cleaned = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", cleaned)
  return cleaned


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
  if fleet.plan_ is not None:
    unseen = [
        t
        for t in normalized_tasks
        if (img := _task_image_str(t)) is not None
        and fleet.plan_.for_image(img) is None
    ]
    if not unseen:
      return
    tasks_to_add = unseen
  else:
    tasks_to_add = normalized_tasks

  fleet.add_tasks(tasks_to_add)
  if fleet.plan_ is None:
    fleet.plan()


def _configure_job_scope(
    fleet_kwargs: dict[str, object],
    job_id: str,
    scaffold: str,
    fleet_ns: str,
    node_sel: dict[str, str] | None,
    warm_on_init: bool,
    teardown_on_exit: bool,
) -> tuple[str, str]:
  """Populates shared `run_id`, prefix, and sanitized labels on `fleet_kwargs`."""
  shared_run_id, template_prefix = derive_job_run_id_and_prefix(
      job_id, scaffold=scaffold
  )
  fleet_kwargs["run_id"] = shared_run_id
  fleet_kwargs["template_name_prefix"] = template_prefix
  labels: dict[str, str] = {
      "app": "agent-sandbox-rl",
      "agent-sandbox-rl-run": shared_run_id,
  }
  created_by = _sanitize_k8s_label_value(job_id)
  if created_by:
    labels["app.kubernetes.io/created-by"] = created_by
  fleet_kwargs["labels"] = labels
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
  return shared_run_id, template_prefix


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
  global _GLOBAL_FLEET, _GLOBAL_FLEET_KEY, _GLOBAL_FLEET_NS
  global _GLOBAL_FLEET_IN_CLUSTER, _GLOBAL_IMAGE_REWRITE_FN
  with _FLEET_LOCK:
    fleet_ns = (namespace or "").strip() or _env_sandbox_namespace(
        "rl-tunix-swebench"
    )
    requested_key = (
        fleet_ns,
        job_id.strip() if job_id is not None else None,
        scaffold,
    )
    if _GLOBAL_FLEET is not None:
      if _GLOBAL_FLEET_KEY is not None and _GLOBAL_FLEET_KEY != requested_key:
        raise ValueError(
            "Global SandboxFleet already initialized with"
            f" (namespace, job_id, scaffold)={_GLOBAL_FLEET_KEY!r}; cannot"
            f" reuse for {requested_key!r}."
        )
      if tasks is not None:
        ensure_tasks_in_fleet_plan(
            _GLOBAL_FLEET,
            tasks,
            scaffold=scaffold,
            image_rewrite=image_rewrite,
        )
      return _GLOBAL_FLEET

    patch_r2egym_for_agent_sandbox(namespace=fleet_ns)

    try:
      from agent_sandbox_rl import ClusterConfig  # pyrefly: ignore[missing-import]
      from agent_sandbox_rl import FleetConfig  # pyrefly: ignore[missing-import]
      from agent_sandbox_rl import SandboxFleet  # pyrefly: ignore[missing-import]
    except ImportError as e:
      raise ImportError(openhands_template._AGENT_SANDBOX_INSTALL_HINT) from e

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
        "run_isolation": "names",
        "install_teardown_hooks": teardown_on_exit,
    }
    shared_run_id = ""
    template_prefix = ""
    if job_id is not None:
      shared_run_id, template_prefix = _configure_job_scope(
          fleet_kwargs,
          job_id,
          scaffold,
          fleet_ns,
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

    fleet_kwargs["template"] = openhands_template.get_template(
        scaffold, node_sel
    )

    fleet_cfg = FleetConfig(**fleet_kwargs)
    fleet_inst: SandboxFleetLike = SandboxFleet(fleet_cfg)
    resolved_prefix = fleet_inst.config.template_name_prefix
    if job_id is not None and (
        fleet_inst.run_id != shared_run_id
        or not resolved_prefix.startswith(template_prefix)
    ):
      raise RuntimeError(
          "SandboxFleet did not honor shared run_id/template_name_prefix:"
          f" got run_id={fleet_inst.run_id!r} (expected {shared_run_id!r}),"
          f" template_name_prefix={resolved_prefix!r} (expected prefix"
          f" {template_prefix!r})."
      )

    image_rewrite_fn = get_image_rewrite_fn(image_rewrite)
    _GLOBAL_IMAGE_REWRITE_FN = image_rewrite_fn
    # Exposed for `SWEEnv._init_agent_sandbox_env` in `examples/rl/deepswe`.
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
    _GLOBAL_FLEET_KEY = requested_key
    _GLOBAL_FLEET_NS = fleet_ns
    _GLOBAL_FLEET_IN_CLUSTER = in_cluster
    return _GLOBAL_FLEET


def get_global_fleet() -> SandboxFleetLike:
  """Retrieve the active process-wide SandboxFleet instance."""
  if _GLOBAL_FLEET is None:
    raise RuntimeError(
        "SandboxFleet has not been initialized. Call init_global_fleet() first."
    )
  return _GLOBAL_FLEET


def teardown_global_fleet(*, reap_run: bool = False) -> None:
  """Cleanly tears down the active fleet, optionally reaping its shared run."""
  global _GLOBAL_FLEET, _GLOBAL_FLEET_KEY, _GLOBAL_FLEET_NS
  global _GLOBAL_FLEET_IN_CLUSTER
  fleet = _GLOBAL_FLEET
  fleet_ns = _GLOBAL_FLEET_NS
  in_cluster = _GLOBAL_FLEET_IN_CLUSTER
  if fleet is None:
    return
  logging.info(
      "[SandboxFleet] Automatically tearing down warm pools on exit..."
  )
  try:
    try:
      fleet.teardown()
    finally:
      if reap_run and getattr(fleet, "run_id", None) and fleet_ns:
        from agent_sandbox_rl import reap  # pyrefly: ignore[missing-import]

        try:
          reap(
              run_id=fleet.run_id,
              namespace=fleet_ns,
              in_cluster=in_cluster,
          )
        except Exception as exc:  # pylint: disable=broad-exception-caught
          logging.warning(
              "[SandboxFleet] Failed to reap run %s in namespace %s: %s",
              fleet.run_id,
              fleet_ns,
              exc,
          )
  finally:
    _GLOBAL_FLEET = None
    _GLOBAL_FLEET_KEY = None
    _GLOBAL_FLEET_NS = None
    _GLOBAL_FLEET_IN_CLUSTER = False


_DEMAND_BATCH_ID = "demand"


@dataclasses.dataclass
class _LookaheadBatch:
  items: collections.deque[tuple[object, int]] = dataclasses.field(
      default_factory=collections.deque
  )


class PrewarmDatasetIterator:
  """Lookahead dataset iterator backed by `agent_sandbox_rl.LookaheadWarmer`.

  Maintains:
    - current_batch: samples for the batch currently being dispatched (Batch 0).
    - _lookahead: upcoming batches (`initial_lookahead_steps` warmed upfront at
      startup, defaulting to `lookahead_steps`, then topped up to
      `lookahead_steps` on each batch transition).
    - Active per-item demand: each buffered prompt's image demand stays live
      until `finish_item(item_idx)` retires it, and demand diffs are reconciled
      concurrently off the event loop via a single `"demand"` entry in
      `LookaheadWarmer(keep_finished=0)`.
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
      unwarm_on_exhaustion: bool = False,
      scaffold: str = "r2egym",
      image_rewrite: Callable[[str], str] | None = None,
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
    from agent_sandbox_rl import LookaheadWarmer  # pyrefly: ignore[missing-import]

    self.scaffold = scaffold
    self.dataset_iter: Iterator[object] = iter(dataset)
    self.fleet: SandboxFleetLike = (
        fleet if fleet is not None else get_global_fleet()
    )
    self.num_generations = num_generations
    self.batch_size = max(1, batch_size)
    self.max_warmpool_replicas = max_warmpool_replicas
    self.lookahead_batches = lookahead_steps
    self.initial_lookahead_batches = max(
        self.lookahead_batches,
        self.lookahead_batches
        if initial_lookahead_steps is None
        else initial_lookahead_steps,
    )
    self.unwarm_on_exhaustion = unwarm_on_exhaustion
    self._iter_lock = threading.RLock()
    self._state_lock = threading.Lock()
    self._warmer_lock = threading.Lock()
    self._reconcile_event = threading.Event()
    self._reconciler_thread: threading.Thread | None = None
    self._closed = False
    self.image_rewrite = get_image_rewrite_fn(
        image_rewrite or _GLOBAL_IMAGE_REWRITE_FN
    )

    self.current_batch: collections.deque[tuple[object, int]] = (
        collections.deque()
    )
    self._lookahead: collections.deque[_LookaheadBatch] = collections.deque()
    self._active_items: dict[int, dict[str, int]] = {}
    self._demand_version = 0
    self._reconciled_version = 0
    self.unwarm_calls: list[str] = []
    self._exhausted = False
    self._warmer: Any = LookaheadWarmer(
        self.fleet,
        cap=self.max_warmpool_replicas,
        keep_finished=0,
        register_images=False,
    )
    self._next_item_idx = 0

    self._fill_batch(self.current_batch)
    self._refill_lookahead(self.initial_lookahead_batches)
    try:
      self._reconcile_demand()
    except BaseException:
      self.close()
      raise
    self._reconciler_thread = threading.Thread(
        target=self._reconciler_loop,
        name="tunix-prewarm-reconcile",
        daemon=True,
    )
    self._reconciler_thread.start()

  def _scale_counts(self, counts: dict[str, int]) -> dict[str, int]:
    return {
        img: cnt * self.num_generations
        for img, cnt in counts.items()
        if cnt > 0
    }

  def _snapshot_demand(self) -> tuple[int, dict[str, int]]:
    with self._state_lock:
      if self._closed:
        return -1, {}
      total: dict[str, int] = {}
      for counts in self._active_items.values():
        for img, cnt in counts.items():
          total[img] = total.get(img, 0) + cnt
      return self._demand_version, total

  def _reconcile_demand(self) -> None:
    """Reconciles aggregate active-item demand with `LookaheadWarmer`."""
    with self._warmer_lock:
      version, demand = self._snapshot_demand()
      if version < 0 or version == self._reconciled_version:
        return
      report = self._warmer.add(_DEMAND_BATCH_ID, demand)
      self.unwarm_calls.extend(report.removed)
      self._reconciled_version = version

  def _reconciler_loop(self) -> None:
    """Background worker that reconciles demand changes off the event loop."""
    while True:
      self._reconcile_event.wait()
      self._reconcile_event.clear()
      with self._state_lock:
        if self._closed:
          return
      try:
        self._reconcile_demand()
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("[Prewarm] Background demand reconcile failed")

  def finish_item(self, item_idx: int) -> None:
    """Retires warm-pool demand for 0-based `item_idx` without blocking."""
    with self._state_lock:
      if self._closed or item_idx not in self._active_items:
        return
      del self._active_items[item_idx]
      self._demand_version += 1
    self._reconcile_event.set()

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
      queue: collections.deque[tuple[object, int]],
  ) -> int:
    """Consumes from dataset and adds item(s) to queue until samples >= batch_size."""
    current_samples = sum(s_cnt for _, s_cnt in queue)
    new_items: list[object] = []
    new_active: list[tuple[int, dict[str, int]]] = []
    while current_samples < self.batch_size and not self._exhausted:
      try:
        item = next(self.dataset_iter)
      except StopIteration:
        self._exhausted = True
        break
      item_idx = self._next_item_idx
      self._next_item_idx += 1
      new_items.append(item)
      item_counts = self._extract_item_image_counts(item)
      scaled = self._scale_counts(item_counts)
      if scaled:
        new_active.append((item_idx, scaled))
      img_count_sum = sum(item_counts.values())
      if img_count_sum > 0:
        sample_count = img_count_sum
      elif isinstance(item, (list, tuple)):
        sample_count = max(1, len(item))
      else:
        sample_count = 1
      queue.append((item, sample_count))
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
    if new_active:
      with self._state_lock:
        for item_idx, scaled in new_active:
          self._active_items[item_idx] = scaled
        self._demand_version += 1
    return current_samples

  def _refill_lookahead(self, target_batches: int) -> None:
    """Fills `_lookahead` up to `target_batches` upcoming batches."""
    while len(self._lookahead) < target_batches and not self._exhausted:
      batch = _LookaheadBatch()
      if self._fill_batch(batch.items) <= 0:
        break
      self._lookahead.append(batch)

  def __iter__(self) -> PrewarmDatasetIterator:
    return self

  def _advance_batch(self) -> None:
    """Shifts head of `_lookahead` to `current_batch`, refills, and reconciles."""
    next_ready = self._lookahead.popleft()
    self.current_batch = next_ready.items
    self._refill_lookahead(self.lookahead_batches)
    try:
      self._reconcile_demand()
    except BaseException:
      with self._state_lock:
        self._closed = True
      self._reconcile_event.set()
      raise

  def __next__(self) -> object:
    with self._iter_lock:
      with self._state_lock:
        if self._closed:
          raise StopIteration
      if not self.current_batch:
        if not self._lookahead:
          if self.unwarm_on_exhaustion:
            self.close()
          raise StopIteration
        self._advance_batch()

      item, _ = self.current_batch.popleft()
      return item

  def close(self) -> None:
    """Explicitly tears down active warm pools managed by this iterator."""
    with self._state_lock:
      self._closed = True
    self._reconcile_event.set()
    with self._iter_lock:
      if (
          self._reconciler_thread is not None
          and self._reconciler_thread.is_alive()
          and threading.current_thread() is not self._reconciler_thread
      ):
        self._reconciler_thread.join(timeout=30.0)
      with self._warmer_lock:
        try:
          report = self._warmer.close()
          self.unwarm_calls.extend(report.removed)
        finally:
          with self._state_lock:
            self._active_items.clear()
          self.current_batch.clear()
          self._lookahead.clear()
