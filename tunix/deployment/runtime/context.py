# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The context API provides a platform-agnostic way for a process to interact with its runtime environment."""

from collections.abc import Callable
import enum
import importlib
import os
import sys
from typing import Any

from tunix.common import datatypes as common_datatypes
from tunix.rl.common import datatypes as rl_datatypes
from tunix.rl.common import env_utils
from tunix.rl.common import execution_target

_TARGET_ENV_DEFAULTS: dict[
    execution_target.ExecutionTarget, tuple[tuple[str, str], ...]
] = {
    execution_target.JAX_TPU: (),
    execution_target.JAX_GPU: (
        ("JAX_PLATFORMS", "cuda,cpu"),
        ("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
        ("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85"),
    ),
    execution_target.TORCH_TPU: (
        # Do not force `JAX_PLATFORMS=cpu`: `vllm-torchtpu` traces Pallas TPU
        # kernels via `pltpu.get_tpu_info()`, which fails when JAX is forced to
        # CPU (`initialize_runtime(TORCH_TPU)` already skips JAX runtime init).
        ("PJRT_DEVICE", "TPU"),
    ),
}


class JaxContext:
  """Abstract interface for initializing and managing the JAX distributed runtime."""

  def initialize(self) -> None:
    """Initializes the JAX distributed runtime for this process."""
    pass


class SessionProbeStatus(enum.Enum):
  """Outcome of probing the discovery server for restarts or worker eviction.

  Attributes:
    OK: Session matches and worker is not evicted, or server is transiently
      unreachable (positive-evidence-only: never abort on transient errors).
    SESSION_CHANGED: Discovery server returned a different session identifier
      (orchestrator restarted).
    WORKER_EVICTED: Discovery server explicitly reported this worker incarnation
      as evicted or unregistered.
  """

  OK = "ok"
  SESSION_CHANGED = "session_changed"
  WORKER_EVICTED = "worker_evicted"


class DiscoveryContext:
  """Abstract interface for peer discovery registration and callbacks."""

  def on_register(
      self,
      callback: Callable[[str, int, bytes], None],
      *,
      is_worker_evicted: Callable[[str], bool] | None = None,
  ) -> None:
    """Registers a callback invoked when a peer node registers itself.

    Args:
      callback: A function accepting (hostname, port, metadata) from registering
        peers.
      is_worker_evicted: Optional read-only predicate `instance_id -> bool`
        returning True only when that worker incarnation has been explicitly
        evicted or unregistered.
    """
    pass

  def register(self, metadata: bytes) -> None:
    """Registers this process with the discovery service.

    Args:
      metadata: Serialized metadata bytes describing this worker node.
    """
    pass

  def probe_session(self, *, instance_id: str = "") -> SessionProbeStatus:
    """Probes the discovery server for a session change or worker eviction.

    Args:
      instance_id: Optional per-process incarnation identifier to check for
        explicit eviction.

    Returns:
      `SessionProbeStatus.OK` when the session is unchanged and the worker is
      not evicted, when the discovery server is transiently unreachable, or
      when this context does not track server sessions.
    """
    del instance_id
    return SessionProbeStatus.OK


class IpcContext:
  """Abstract interface providing inter-process communication contexts."""

  @property
  def discovery(self) -> DiscoveryContext:
    """Returns the discovery context associated with this IPC context."""
    return DiscoveryContext()


class ProcessContext:
  """Abstract interface representing the combined execution context of a worker process."""

  def __enter__(self) -> "ProcessContext":
    """Enters the process context manager scope."""
    return self

  def __exit__(
      self,
      exc_type: Any | None,
      exc: Any | None,
      tb: Any | None,
  ) -> None:
    """Exits the process context manager scope."""
    pass

  @property
  def jax(self) -> JaxContext:
    """Returns the JAX context for this process."""
    return JaxContext()

  @property
  def ipc(self) -> IpcContext:
    """Returns the IPC context for this process."""
    return IpcContext()

  def prepare_env(
      self,
      target: execution_target.ExecutionTarget,
      *,
      weight_sync_mode: common_datatypes.WeightSyncMode = (
          common_datatypes.WeightSyncMode.NONE
      ),
  ) -> None:
    """Applies pre-import runtime environment defaults for `target`."""
    if target not in _TARGET_ENV_DEFAULTS:
      raise ValueError(
          f"Unsupported execution target '{target}' for runtime"
          " environment preparation."
      )
    for key, default in _TARGET_ENV_DEFAULTS[target]:
      if key not in os.environ:
        os.environ[key] = default
    if target == execution_target.JAX_TPU and (
        env_utils.parse_env_bool("USE_RAIDEN")
        or weight_sync_mode == common_datatypes.WeightSyncMode.RAIDEN
    ):
      mod_name = "tunix.rl.weight_sync.raiden_preload"
      preload = (
          sys.modules[mod_name]
          if mod_name in sys.modules
          else importlib.import_module(mod_name)
      )
      preload.import_raiden()

  def allocated_chips(self) -> int | None:
    """Returns allocated physical chip count from `TUNIX_ALLOCATED_CHIPS`."""
    raw = os.environ.get(rl_datatypes.ALLOCATED_CHIPS_ENV, "").strip()
    if not raw:
      return None
    try:
      chips = int(raw, 10)
    except ValueError as exc:
      raise ValueError(
          f"Invalid {rl_datatypes.ALLOCATED_CHIPS_ENV}={raw!r}: expected"
          " a non-negative integer."
      ) from exc
    return rl_datatypes.validate_allocated_chips(chips)

  def initialize_runtime(
      self, target: execution_target.ExecutionTarget
  ) -> None:
    """Initializes the runtime backend for `target`."""
    if target not in execution_target.SUPPORTED_EXECUTION_TARGETS:
      raise ValueError(
          f"Unsupported execution target '{target}' for runtime"
          " initialization."
      )
    if target.framework == execution_target.Framework.JAX:
      self.jax.initialize()
      return
    importlib.import_module("torch")
