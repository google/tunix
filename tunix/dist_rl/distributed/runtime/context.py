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
import importlib
import os
import sys
from typing import Any

from tunix.common import datatypes as common_datatypes
from tunix.dist_rl.common import datatypes as dist_rl_datatypes
from tunix.dist_rl.common import env_utils
from tunix.dist_rl.common import execution_target

_EXPECTED_JAX_PLATFORMS: dict[execution_target.Accelerator, frozenset[str]] = {
    execution_target.Accelerator.TPU: frozenset({"tpu"}),
    execution_target.Accelerator.GPU: frozenset({"gpu", "cuda"}),
}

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


class DiscoveryContext:
  """Abstract interface for peer discovery registration and callbacks."""

  def on_register(self, callback: Callable[[str, int, bytes], None]) -> None:
    """Registers a callback invoked when a peer node registers itself.

    Args:
      callback: A function accepting (hostname, port, metadata) from registering
        peers.
    """
    pass

  def register(self, metadata: bytes) -> None:
    """Registers this process with the discovery service.

    Args:
      metadata: Serialized metadata bytes describing this worker node.
    """
    pass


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
      mod_name = "tunix.dist_rl.weight_sync.raiden_preload"
      preload = (
          sys.modules[mod_name]
          if mod_name in sys.modules
          else importlib.import_module(mod_name)
      )
      preload.import_raiden()

  def allocated_chips(self) -> int | None:
    """Returns allocated physical chip count from the platform env.

    Reads `TUNIX_ALLOCATED_CHIPS` (a non-negative base-10 integer, e.g. `"4"`),
    populated by the platform launcher (GKE YAML templates, Borg job builders,
    or local/custom callers). Returns `None` when unset or whitespace-only;
    subclasses may override to query native scheduler metadata.

    Raises:
      ValueError: If `TUNIX_ALLOCATED_CHIPS` is set but malformed.
    """
    raw = os.environ.get(dist_rl_datatypes.ALLOCATED_CHIPS_ENV, "").strip()
    if not raw:
      return None
    return dist_rl_datatypes.parse_allocated_chips_env(raw)

  def _verify_jax_accelerator(
      self, expected: execution_target.Accelerator
  ) -> None:
    """Fails fast if JAX silently initialized onto a mismatched backend."""
    # Dynamic import keeps `:context` free of static ML runtime dependencies.
    jax_mod = importlib.import_module("jax")
    devices = jax_mod.local_devices()
    allowed = _EXPECTED_JAX_PLATFORMS[expected]
    observed = sorted({str(d.platform).lower() for d in devices})
    if not any(platform in allowed for platform in observed):
      raise RuntimeError(
          f"Expected JAX runtime accelerator {expected.value!r}, but"
          f" jax.local_devices() reported platforms {observed!r} (possible"
          " silent fallback to CPU)."
      )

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
      self._verify_jax_accelerator(target.accelerator)
      return
    importlib.import_module("torch")
