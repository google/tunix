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

"""Tunix RL package with lazy attribute lookup for shimmed submodules."""

from __future__ import annotations

import importlib
import types
from typing import Final, TYPE_CHECKING

# Deprecated `tunix.rl.<name>` modules that now alias their new homes. Code that
# only ran `import tunix` can still read `tunix.rl.<name>` for these names.
_SHIMMED_SUBMODULES: Final[frozenset[str]] = frozenset({
    "advantages",
    "algo_core",
    "algorithm_config",
    "common",
    "function_registry",
    "packing",
    "reshard",
    "reward_manager",
})


if not TYPE_CHECKING:
  # Hidden from type checkers, so `tunix.rl.<typo>` still fails type checking.

  def __getattr__(name: str) -> types.ModuleType:  # pylint: disable=invalid-name
    if name in _SHIMMED_SUBMODULES:
      return importlib.import_module(f"tunix.rl.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
