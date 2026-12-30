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

"""Import- and call-time isolation tests for `tunix.weights.vllm_jax.qwen3`."""

from __future__ import annotations

import subprocess
import sys

from absl.testing import absltest
from tunix.weights.vllm_jax import qwen3

_FORBIDDEN_IMPORT_PREFIXES = (
    "jax",
    "flax",
    "numpy",
    "ml_dtypes",
    "tunix.models",
    "tunix.generate",
    "tunix.rl",
)


class Qwen3DependencyTest(absltest.TestCase):

  def test_import_and_build_manifest_are_zero_dependency_leaf(self):
    config = qwen3.Qwen3ManifestConfig(
        vocab_size=1003,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    if sys.executable:
      # Run in a fresh interpreter so shared-process pytest workers do not
      # pollute `sys.modules` from earlier test files.
      code = (
          "import sys; "
          f"sys.path[:] = {sys.path!r}; "
          "from tunix.weights.vllm_jax import qwen3; "
          "cfg = qwen3.Qwen3ManifestConfig("
          "vocab_size=1003, hidden_size=64, intermediate_size=128, "
          "num_layers=2, num_heads=4, num_kv_heads=2, head_dim=32, "
          "tie_word_embeddings=True); "
          "m1 = qwen3.build_manifest(cfg, tp_size=4); "
          "m2 = qwen3.build_manifest("
          "cfg, tp_size=4, q_proj_as_ndh=True, "
          "materialize_tied_lm_head=True); "
          "assert m1['model_type'] == 'qwen3' and m1['rules']; "
          "assert m2['model_type'] == 'qwen3' and m2['rules']; "
          f"prefixes = {_FORBIDDEN_IMPORT_PREFIXES!r}; "
          "bad = [m for m in sys.modules if any("
          "m == p or m.startswith(p + '.') for p in prefixes)]; "
          "assert not bad, f'unexpected imports: {bad}'"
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

    # Standalone Blaze test binary: this target has no JAX/Flax/NumPy/model
    # deps and already runs in its own isolated process.
    built_default = qwen3.build_manifest(config, tp_size=4)
    built_ndh = qwen3.build_manifest(
        config,
        tp_size=4,
        q_proj_as_ndh=True,
        materialize_tied_lm_head=True,
    )
    self.assertEqual(built_default["model_type"], "qwen3")
    self.assertNotEmpty(built_default["rules"])
    self.assertEqual(built_ndh["model_type"], "qwen3")
    self.assertNotEmpty(built_ndh["rules"])
    bad = [
        m
        for m in sys.modules
        if any(
            m == prefix or m.startswith(f"{prefix}.")
            for prefix in _FORBIDDEN_IMPORT_PREFIXES
        )
    ]
    self.assertEmpty(bad, msg=f"Unexpected imports: {bad}")


if __name__ == "__main__":
  absltest.main()
