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

"""Tests for PEP 562 lazy exports on `tunix.rl.rollout`."""

import ast
import inspect
import os
import subprocess
import sys

_LAZY_SUBPROCESS_TARGET = os.environ.get("_ROLLOUT_LAZY_SUBPROCESS")
if _LAZY_SUBPROCESS_TARGET:
  import importlib  # pylint: disable=g-import-not-at-top

  if _LAZY_SUBPROCESS_TARGET == "1":
    _target_module = "tunix.rl.rollout"
    _forbidden_roots = ("jax", "flax")
  elif _LAZY_SUBPROCESS_TARGET == "vllm_sampler":
    _target_module = "tunix.rl.rollout.vllm_sampler"
    _forbidden_roots = ("jax", "flax", "orbax", "torch")
  else:
    raise ValueError(
        f"Unknown _ROLLOUT_LAZY_SUBPROCESS target: {_LAZY_SUBPROCESS_TARGET!r}"
    )

  importlib.import_module(_target_module)
  bad = [
      m
      for m in sys.modules
      if any(m == root or m.startswith(f"{root}.") for root in _forbidden_roots)
  ]
  if bad:
    raise AssertionError(
        f"Unexpected eager imports for {_target_module}: {bad}"
    )
  sys.exit(0)

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
from tunix.rl import rollout  # pylint: disable=g-import-not-at-top


class RolloutLazyImportTest(absltest.TestCase):

  def _assert_lazy_import_in_subprocess(
      self,
      target_module: str,
      forbidden_roots: tuple[str, ...],
      fallback_env_value: str,
  ) -> None:
    if sys.executable:
      roots_cond = " or ".join(
          f"m == {r!r} or m.startswith({f'{r}.'!r})"
          for r in forbidden_roots
      )
      code = (
          "import importlib, sys; "
          f"sys.path[:] = {sys.path!r}; "
          f"importlib.import_module({target_module!r}); "
          f"bad = [m for m in sys.modules if {roots_cond}]; "
          f"assert not bad, f'unexpected eager imports: {{bad}}'"
      )
      cmd = [sys.executable, "-c", code]
      env = os.environ
    else:
      cmd = [sys.argv[0]]
      env = {**os.environ, "_ROLLOUT_LAZY_SUBPROCESS": fallback_env_value}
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

  def test_import_rollout_does_not_pull_jax_or_flax(self):
    self._assert_lazy_import_in_subprocess(
        "tunix.rl.rollout", ("jax", "flax"), "1"
    )

  def test_import_vllm_sampler_does_not_pull_ml_frameworks(self):
    self._assert_lazy_import_in_subprocess(
        "tunix.rl.rollout.vllm_sampler",
        ("jax", "flax", "orbax", "torch"),
        "vllm_sampler",
    )

  def test_all_exports_resolve_and_unknown_attr_raises(self):
    self.assertNotEmpty(rollout.__all__)
    directory = dir(rollout)
    for name in rollout.__all__:
      self.assertIn(name, directory)
      val = getattr(rollout, name)
      self.assertIsNotNone(val)
      self.assertIn(name, vars(rollout))

    with self.assertRaisesRegex(AttributeError, "has no attribute"):
      _ = getattr(rollout, "_definitely_missing_rollout_attr")

  def test_type_checking_imports_match_lazy_exports(self):
    tree = ast.parse(inspect.getsource(rollout))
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
    self.assertEqual(type_checking_exports, dict(rollout._LAZY_EXPORTS))


if __name__ == "__main__":
  absltest.main()
