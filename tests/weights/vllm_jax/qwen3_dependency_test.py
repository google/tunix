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

"""Import-isolation tests for `tunix.weights.vllm_jax.qwen3`.

Checks import-time zero-dependency isolation.
TODO(b/599846230): Extend to also call `build_manifest()` once the stdlib
manifest schema/rendering helpers move out of `tunix.models.hf_mapping`.
"""

from __future__ import annotations

import subprocess
import sys

from absl.testing import absltest
from tunix.weights.vllm_jax import qwen3

_FORBIDDEN_IMPORT_PREFIXES = (
    "jax",
    "flax",
    "tunix.models",
    "tunix.generate",
    "tunix.rl",
)


class Qwen3DependencyTest(absltest.TestCase):

  def test_import_is_zero_dependency_leaf(self):
    self.assertIsNotNone(qwen3)
    if sys.executable:
      # Run in a fresh interpreter so shared-process pytest workers do not
      # pollute `sys.modules` from earlier test files.
      code = (
          "import sys; "
          f"sys.path[:] = {sys.path!r}; "
          "import tunix.weights.vllm_jax.qwen3; "
          f"prefixes = {_FORBIDDEN_IMPORT_PREFIXES!r}; "
          "bad = [m for m in sys.modules if any("
          "m == p or m.startswith(p + '.') for p in prefixes)]; "
          "assert not bad, f'unexpected eager imports: {bad}'"
      )
      proc = subprocess.run(
          [sys.executable, "-c", code],
          check=False,
          capture_output=True,
          text=True,
      )
      self.assertEqual(
          proc.returncode,
          0,
          msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
      )
      return

    # Standalone Blaze test binary: this target has no JAX/Flax/model deps
    # and already runs in its own isolated process.
    bad = [
        m
        for m in sys.modules
        if any(
            m == prefix or m.startswith(f"{prefix}.")
            for prefix in _FORBIDDEN_IMPORT_PREFIXES
        )
    ]
    self.assertEmpty(bad, msg=f"Unexpected eager imports: {bad}")


if __name__ == "__main__":
  absltest.main()
