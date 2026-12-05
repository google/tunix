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

"""Tests for the deprecated module aliases (shims) kept after a module moves.

A shim keeps a moved module importable under its old path by making the old
name the same module object as the new one (see `tunix/rl/reshard.py`). To
cover a new shim, add one entry to `_SHIMS`; every test below then checks it.
"""

import importlib
import types
from typing import NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized


class _Shim(NamedTuple):
  """A deprecated import path and the module it aliases.

  Attributes:
    old: The deprecated import path, e.g. `tunix.rl.reshard`.
    new: The import path of the module that now holds the code.
    attr: A public attribute of the new module, used to probe the alias.
  """

  old: str
  new: str
  attr: str


_SHIMS: tuple[_Shim, ...] = (
    _Shim(
        old='tunix.rl.reshard',
        new='tunix.utils.reshard',
        attr='reshard_pytree',
    ),
)


def _cases() -> list[dict[str, str | _Shim]]:
  return [
      dict(testcase_name=shim.old.replace('.', '_'), shim=shim)
      for shim in _SHIMS
  ]


def _import(path: str) -> types.ModuleType:
  return importlib.import_module(path)


def _from_import(path: str, name: str) -> types.ModuleType:
  """Returns the module that `from <path> import <name>` reads `name` from."""
  return __import__(path, fromlist=[name])


class ShimTest(parameterized.TestCase):

  @parameterized.named_parameters(*_cases())
  def test_old_path_is_the_new_module(self, shim: _Shim):
    self.assertIs(_import(shim.old), _import(shim.new))

  @parameterized.named_parameters(*_cases())
  def test_from_imports_of_old_path_resolve(self, shim: _Shim):
    new_module = _import(shim.new)
    package, _, name = shim.old.rpartition('.')
    # `from <package> import <name>`, which imports the shim if needed.
    self.assertIs(getattr(_from_import(package, name), name), new_module)
    # `from <old> import <attr>`
    self.assertIs(
        getattr(_from_import(shim.old, shim.attr), shim.attr),
        getattr(new_module, shim.attr),
    )

  @parameterized.named_parameters(*_cases())
  def test_patching_old_path_patches_the_new_module(self, shim: _Shim):
    new_module = _import(shim.new)
    with mock.patch(f'{shim.old}.{shim.attr}') as patched:
      self.assertIs(getattr(new_module, shim.attr), patched)


if __name__ == '__main__':
  absltest.main()
