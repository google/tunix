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

"""Tests for PEP 562 lazy exports on the root `tunix` package."""

import ast
import inspect
import os
import subprocess
import sys

if os.environ.get("_TUNIX_LAZY_SUBPROCESS") == "1":
  import tunix  # pylint: disable=g-import-not-at-top

  bad = [
      m
      for m in sys.modules
      if m == "jax"
      or m.startswith("jax.")
      or m == "flax"
      or m.startswith("flax.")
  ]
  if bad:
    raise AssertionError(f"Unexpected eager imports: {bad}")
  assert isinstance(tunix.__version__, str)
  sys.exit(0)

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
import tunix  # pylint: disable=g-import-not-at-top


class TunixLazyImportTest(absltest.TestCase):

  def test_import_tunix_does_not_pull_jax_or_flax(self):
    if sys.executable:
      code = (
          "import sys; "
          f"sys.path[:] = {sys.path!r}; "
          "import tunix; "
          "bad = [m for m in sys.modules if m == 'jax' or m.startswith('jax.') "
          "or m == 'flax' or m.startswith('flax.')]; "
          "assert not bad, f'unexpected eager imports: {bad}'; "
          "assert isinstance(tunix.__version__, str)"
      )
      cmd = [sys.executable, "-c", code]
      env = os.environ
    else:
      cmd = [sys.argv[0]]
      env = {**os.environ, "_TUNIX_LAZY_SUBPROCESS": "1"}
    proc = subprocess.run(
        cmd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    self.assertEqual(
        proc.returncode,
        0,
        msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
    )

  def test_all_exports_resolve_and_unknown_attr_raises(self):
    self.assertNotEmpty(tunix.__all__)
    directory = dir(tunix)
    for name in tunix.__all__:
      self.assertIn(name, directory)
      val = getattr(tunix, name)
      self.assertIsNotNone(val)
      self.assertIn(name, vars(tunix))

    with self.assertRaisesRegex(AttributeError, "has no attribute"):
      _ = getattr(tunix, "_definitely_missing_tunix_attr")

  def test_type_checking_imports_match_lazy_exports(self):
    tree = ast.parse(inspect.getsource(tunix))
    type_checking_exports: dict[str, tuple[str, str]] = {}
    for node in tree.body:
      if (
          isinstance(node, ast.If)
          and isinstance(node.test, ast.Name)
          and node.test.id == "TYPE_CHECKING"
      ):
        for stmt in node.body:
          if isinstance(stmt, ast.ImportFrom) and stmt.module is not None:
            for alias in stmt.names:
              type_checking_exports[alias.asname or alias.name] = (
                  stmt.module,
                  alias.name,
              )

    self.assertNotEmpty(type_checking_exports)
    self.assertEqual(type_checking_exports, dict(tunix._LAZY_EXPORTS))


if __name__ == "__main__":
  absltest.main()
