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

"""Tests for `tunix.rl.rollout.base_rollout` neutral contract and imports."""

import os
import subprocess
import sys
from typing import Any

_SUBPROCESS_ENV = "_BASE_ROLLOUT_IMPORT_SUBPROCESS"
if os.environ.get(_SUBPROCESS_ENV) == "1":
  import importlib  # pylint: disable=g-import-not-at-top

  importlib.import_module("tunix.rl.rollout.base_rollout")
  _forbidden = ("jax", "flax", "optax", "jaxtyping", "orbax", "torch")
  _bad = [
      m
      for m in sys.modules
      if any(m == root or m.startswith(f"{root}.") for root in _forbidden)
  ]
  if _bad:
    raise AssertionError(
        f"Unexpected ML imports on base_rollout import: {_bad}"
    )
  sys.exit(0)

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import base_rollout  # pylint: disable=g-import-not-at-top


class _NumpyRollout(
    base_rollout.BaseRollout[np.ndarray, dict[str, np.ndarray]]
):
  """Minimal generic subclass parameterized with host numpy types."""

  def __init__(self, **kwargs):
    del kwargs
    self.updated_params: dict[str, np.ndarray] | None = None
    self.released_src: dict[str, np.ndarray] | None = None

  def generate(
      self,
      prompts: list[str],
      rollout_config: base_rollout.RolloutConfig,
      **kwargs,
  ) -> base_rollout.RolloutOutput:
    del rollout_config, kwargs
    return base_rollout.RolloutOutput(
        text=[f"out:{p}" for p in prompts],
        logits=[np.zeros((2, 4), dtype=np.float32) for _ in prompts],
        tokens=[np.array([1, 2], dtype=np.int32) for _ in prompts],
        left_padded_prompt_tokens=np.zeros(
            (len(prompts), 3), dtype=np.int32
        ),
        logprobs=[np.zeros((2,), dtype=np.float32) for _ in prompts],
    )

  def get_per_token_logps(
      self,
      prompt_tokens: np.ndarray,
      completion_tokens: np.ndarray,
  ) -> np.ndarray:
    del prompt_tokens
    return np.zeros_like(completion_tokens, dtype=np.float32)

  def update_params(
      self,
      params: dict[str, np.ndarray],
      filter_types: tuple[Any, ...] | None = None,
  ) -> None:
    del filter_types
    self.updated_params = params

  def release_for_training(
      self,
      free_weights: bool = True,
      src_state: dict[str, np.ndarray] | None = None,
  ) -> None:
    del free_weights
    self.released_src = src_state

  def pad_id(self) -> int:
    return 0

  def eos_id(self) -> int:
    return 1

  def model(self) -> Any:
    return None


class BaseRolloutTest(absltest.TestCase):

  def test_clean_subprocess_import_pulls_no_ml_frameworks(self):
    forbidden_roots = ("jax", "flax", "optax", "jaxtyping", "orbax", "torch")
    if sys.executable:
      roots_cond = " or ".join(
          f"m == {r!r} or m.startswith({f'{r}.'!r})"
          for r in forbidden_roots
      )
      code = (
          "import importlib, sys; "
          f"sys.path[:] = {sys.path!r}; "
          "importlib.import_module('tunix.rl.rollout.base_rollout'); "
          f"bad = [m for m in sys.modules if {roots_cond}]; "
          "assert not bad, f'unexpected ML imports: {bad}'"
      )
      cmd = [sys.executable, "-c", code]
      env = os.environ
    else:
      cmd = [sys.argv[0]]
      env = {**os.environ, _SUBPROCESS_ENV: "1"}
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

  def test_generic_numpy_subclass_and_rollout_output_contract(self):
    worker = _NumpyRollout()
    cfg = base_rollout.RolloutConfig(
        max_prompt_length=3, max_tokens_to_generate=2
    )
    output = worker.generate(["hi"], cfg)

    self.assertEqual(output.text, ["out:hi"])
    self.assertIsNotNone(output.logits)
    assert output.logits is not None
    self.assertIsInstance(output.logits[0], np.ndarray)
    self.assertEqual(output.logits[0].shape, (2, 4))

    logps = worker.get_per_token_logps(
        np.zeros((1, 3), dtype=np.int32),
        np.ones((1, 2), dtype=np.int32),
    )
    self.assertIsInstance(logps, np.ndarray)
    self.assertEqual(logps.shape, (1, 2))

    params = {"layer": np.ones((2, 2), dtype=np.float32)}
    worker.update_params(params)
    self.assertIs(worker.updated_params, params)

    worker.release_for_training(free_weights=True, src_state=params)
    self.assertIs(worker.released_src, params)


if __name__ == "__main__":
  absltest.main()
