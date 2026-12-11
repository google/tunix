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

"""Tunix RL rollout package.

Holds the rollout engines (`base_rollout`, `vanilla_rollout`, `vllm_rollout`)
and the distributed rollout stack: the rollout manager, the trajectory
collector, and the samplers. The package-level names below resolve lazily on
first access, so importing `tunix.rl.rollout` does not load JAX or Flax.
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib
from typing import Any, Final, TYPE_CHECKING

if TYPE_CHECKING:
  # pylint: disable=g-importing-member, g-import-not-at-top
  from tunix.rl.common.datatypes import RolloutRequest
  from tunix.rl.rollout.collector import TrajectoryCollectorEngine
  from tunix.rl.rollout.inprocess_vllm_sampler import InprocessVllmSampler
  from tunix.rl.rollout.manager import RolloutManager
  from tunix.rl.rollout.sampler import Sampler
  from tunix.rl.rollout.vanilla_sampler import VanillaSampler
  from tunix.rl.rollout.vllm_sampler import VllmSampler
  from tunix.trajectory.trajectory import Trajectory
  from tunix.trajectory.trajectory import TrajectoryError
  # pylint: enable=g-importing-member, g-import-not-at-top

_LAZY_EXPORTS: Final[Mapping[str, tuple[str, str]]] = {
    "RolloutRequest": ("tunix.rl.common.datatypes", "RolloutRequest"),
    "TrajectoryCollectorEngine": (
        "tunix.rl.rollout.collector",
        "TrajectoryCollectorEngine",
    ),
    "InprocessVllmSampler": (
        "tunix.rl.rollout.inprocess_vllm_sampler",
        "InprocessVllmSampler",
    ),
    "RolloutManager": ("tunix.rl.rollout.manager", "RolloutManager"),
    "Sampler": ("tunix.rl.rollout.sampler", "Sampler"),
    "VanillaSampler": (
        "tunix.rl.rollout.vanilla_sampler",
        "VanillaSampler",
    ),
    "VllmSampler": ("tunix.rl.rollout.vllm_sampler", "VllmSampler"),
    "Trajectory": ("tunix.trajectory.trajectory", "Trajectory"),
    "TrajectoryError": (
        "tunix.trajectory.trajectory",
        "TrajectoryError",
    ),
}

__all__ = tuple(_LAZY_EXPORTS)


if not TYPE_CHECKING:

  def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    if name not in _LAZY_EXPORTS:
      raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    val = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:  # pylint: disable=invalid-name
  return sorted(set(globals()) | set(__all__))
