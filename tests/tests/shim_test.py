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

import ast
import importlib
import inspect
import os
import runpy
import subprocess
import sys
import types
from typing import NamedTuple
from unittest import mock

# Run in a fresh interpreter: importing `tunix.rl.common` loads neither
# `train_common` nor JAX/Flax, `dir()` still lists the exports, and a cold
# `tunix.rl.common.train_common` read returns the real submodule.
_LAZY_COMMON_CHECK = """
import sys
import tunix.rl.common as common_pkg

assert 'aggregate_loss' in dir(common_pkg), dir(common_pkg)
# `dir()` lists the public exports only, not forwarded private names.
assert '_metric_scalar' not in dir(common_pkg), dir(common_pkg)
loaded = [
    m for m in sys.modules
    if m == 'tunix.rl.common.train_common'
    or m.split('.')[0] in ('jax', 'flax')
]
assert not loaded, f'unexpected eager imports: {loaded}'
assert (
    common_pkg.train_common is sys.modules['tunix.rl.common.train_common']
)
"""

# Run in a fresh interpreter, where no `tunix.rl.<name>` shim is bound yet: after
# only `import tunix`, `tunix.rl.<name>` imports each shim on first read and
# returns its new module.
_LAZY_RL_CHECK = """
import sys
import tunix

# `tunix.rl` itself loads lazily and imports nothing heavy.
rl_pkg = tunix.rl
loaded = [m for m in sys.modules if m.split('.')[0] in ('jax', 'flax')]
assert not loaded, f'unexpected eager imports: {loaded}'

# Ordered so that no read binds a later name as a side effect: reading
# `algo_core` imports `tunix.rl.common.train_common`, which binds `common`.
new_modules = {
    'common': 'tunix.rl.common',
    'packing': 'tunix.rl.common.packing',
    'reshard': 'tunix.utils.reshard',
    'function_registry': 'tunix.rl.algo.function_registry',
    'advantages': 'tunix.rl.algo.advantages',
    'algorithm_config': 'tunix.rl.algo.algorithm_config',
    'reward_manager': 'tunix.rl.algo.reward_manager',
    'algo_core': 'tunix.rl.algo.algo_core',
}
assert set(new_modules) == rl_pkg._SHIMMED_SUBMODULES, rl_pkg._SHIMMED_SUBMODULES
for name, new_module in new_modules.items():
  # Not yet bound, so this read goes through `tunix.rl.__getattr__`.
  assert name not in vars(rl_pkg), f'{name} bound before its first read'
  assert getattr(rl_pkg, name) is sys.modules[new_module], name
try:
  getattr(rl_pkg, '_definitely_missing_rl_attr')
except AttributeError:
  pass
else:
  raise AssertionError('missing tunix.rl attribute did not raise')
"""

_SUBPROCESS_CHECKS = {
    '_TUNIX_SHIM_LAZY_COMMON_SUBPROCESS': _LAZY_COMMON_CHECK,
    '_TUNIX_SHIM_LAZY_RL_SUBPROCESS': _LAZY_RL_CHECK,
}

for _env_flag, _check in _SUBPROCESS_CHECKS.items():
  if os.environ.get(_env_flag) == '1':
    exec(_check)  # pylint: disable=exec-used
    sys.exit(0)

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
from absl.testing import parameterized  # pylint: disable=g-import-not-at-top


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
    _Shim(
        old='tunix.rl.advantages',
        new='tunix.rl.algo.advantages',
        attr='compute_rloo_advantages',
    ),
    _Shim(
        old='tunix.rl.algorithm_config',
        new='tunix.rl.algo.algorithm_config',
        attr='AlgorithmConfig',
    ),
    _Shim(
        old='tunix.rl.algo_core',
        new='tunix.rl.algo.algo_core',
        attr='ppo_policy_loss_fn',
    ),
    _Shim(
        old='tunix.rl.function_registry',
        new='tunix.rl.algo.function_registry',
        attr='FunctionRegistry',
    ),
    _Shim(
        old='tunix.rl.reward_manager',
        new='tunix.rl.algo.reward_manager',
        attr='SequenceRewardManager',
    ),
    _Shim(
        old='tunix.rl.queue.data_queue',
        new='tunix.rl.infra.queue.data_queue',
        attr='SimpleDataQueue',
    ),
    _Shim(
        old='tunix.rl.agentic.trajectory.trajectory_collect_engine',
        new='tunix.rl.rollout.trajectory_collect_engine',
        attr='TrajectoryCollectEngine',
    ),
    _Shim(
        old='tunix.dist_rl.common.datatypes',
        new='tunix.rl.common.datatypes',
        attr='RolloutRequest',
    ),
    _Shim(
        old='tunix.dist_rl.train.abstract_trainer',
        new='tunix.rl.train.abstract_trainer',
        attr='AbstractTrainer',
    ),
    _Shim(
        old='tunix.dist_rl.weight_sync.raiden_synchronizer',
        new='tunix.rl.weight_sync.raiden_synchronizer',
        attr='RaidenSynchronizer',
    ),
    _Shim(
        old='tunix.dist_rl.worker.trainer_worker',
        new='tunix.rl.infra.worker.trainer_worker',
        attr='TrainerWorker',
    ),
    _Shim(
        old='tunix.dist_rl.orchestrator.batch_assembly',
        new='tunix.rl.infra.orchestrator.batch_assembly',
        attr='PaddedBatchAssembler',
    ),
    _Shim(
        old='tunix.dist_rl.orchestrator.payload_builder',
        new='tunix.rl.infra.orchestrator.payload_builder',
        attr='create_trainer_payloads',
    ),
    _Shim(
        old='tunix.dist_rl.launch.common.resolve_config',
        new='tunix.deployment.launch.resolve_config',
        attr='initialize',
    ),
    _Shim(
        old='tunix.dist_rl.launch.nodes.node_utils',
        new='tunix.deployment.nodes.node_utils',
        attr='ensure_repo_root_on_path',
    ),
    _Shim(
        old='tunix.dist_rl.launch.nodes.orchestrator',
        new='tunix.deployment.nodes.orchestrator',
        attr='build_grpo_config',
    ),
    _Shim(
        old='tunix.dist_rl.launch.nodes.trainer',
        new='tunix.deployment.nodes.trainer',
        attr='main',
    ),
    _Shim(
        old='tunix.dist_rl.distributed.runtime.main',
        new='tunix.deployment.runtime.main',
        attr='split_process_argv',
    ),
    _Shim(
        old='tunix.rl.packing',
        new='tunix.rl.common.packing',
        attr='align_offset',
    ),
    _Shim(
        old='tunix.rl.metrics.mldiag_backend',
        new='tunix.rl.infra.metrics.mldiag_backend',
        attr='MLDiagScalarBackend',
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

  def test_running_old_runtime_main_runs_the_new_entry_point(self):
    # MaxText launches `python -m tunix.dist_rl.distributed.runtime.main`.
    old = 'tunix.dist_rl.distributed.runtime.main'
    new_main = _import('tunix.deployment.runtime.main')
    with (
        mock.patch.object(new_main, 'main') as patched,
        mock.patch.dict(sys.modules),
    ):
      # Drop the alias so `runpy` runs the shim file itself, as `python -m`
      # does in a fresh interpreter.
      sys.modules.pop(old, None)
      runpy.run_module(old, run_name='__main__')
    patched.assert_called_once_with(sys.argv)

  def test_rl_package_resolves_shims_on_first_read(self):
    self._run_in_fresh_interpreter('_TUNIX_SHIM_LAZY_RL_SUBPROCESS')

  def test_rl_common_package_shim_resolves_attributes(self):
    common_pkg = _import('tunix.rl.common')
    train_common = _import('tunix.rl.common.train_common')
    for attr in ('TrainExample', 'compute_per_token_logps', 'aggregate_loss'):
      self.assertIs(getattr(common_pkg, attr), getattr(train_common, attr))
      self.assertIs(
          getattr(_from_import('tunix.rl.common', attr), attr),
          getattr(train_common, attr),
      )
    # A private name that code outside Tunix reads.
    self.assertIs(common_pkg._metric_scalar, train_common._metric_scalar)  # pylint: disable=protected-access
    with self.assertRaisesRegex(AttributeError, 'has no attribute'):
      _ = getattr(common_pkg, '_definitely_missing_rl_common_attr')

  def test_rl_common_package_shim_does_not_forward_imported_modules(self):
    common_pkg = _import('tunix.rl.common')
    train_common = _import('tunix.rl.common.train_common')
    # `train_common` imports these modules; the package must not expose them,
    # so a future sibling module of `train_common` can use any of the names.
    for name in ('utils', 'jax', 'np'):
      self.assertTrue(hasattr(train_common, name), name)
      with self.assertRaisesRegex(AttributeError, 'has no attribute'):
        _ = getattr(common_pkg, name)
    # `train_common.datatypes` is `tunix.common.datatypes`; the package's
    # `datatypes` is its own sibling module, not the one `train_common` imports.
    sibling = _import('tunix.rl.common.datatypes')
    self.assertIs(common_pkg.datatypes, sibling)
    self.assertIsNot(common_pkg.datatypes, train_common.datatypes)
    # `packing` is a sibling module that `train_common` itself imports.
    self.assertIs(common_pkg.packing, _import('tunix.rl.common.packing'))
    self.assertIs(train_common.packing, common_pkg.packing)

  def test_rl_common_exports_match_train_common(self):
    common_pkg = _import('tunix.rl.common')
    train_common = _import('tunix.rl.common.train_common')
    defined: set[str] = set()
    for node in ast.parse(inspect.getsource(train_common)).body:
      if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        defined.add(node.name)
      elif isinstance(node, ast.Assign):
        defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
      elif isinstance(node, ast.AnnAssign) and isinstance(
          node.target, ast.Name
      ):
        defined.add(node.target.id)
    public = {name for name in defined if not name.startswith('_')}
    self.assertEqual(common_pkg._FORWARDED, defined)  # pylint: disable=protected-access
    self.assertEqual(common_pkg._EXPORTS, public)  # pylint: disable=protected-access
    self.assertEqual(set(common_pkg.__all__), public)

    type_checking_names: set[str] = set()
    for node in ast.parse(inspect.getsource(common_pkg)).body:
      if (
          isinstance(node, ast.If)
          and isinstance(node.test, ast.Name)
          and node.test.id == 'TYPE_CHECKING'
      ):
        for stmt in node.body:
          if isinstance(stmt, ast.ImportFrom):
            type_checking_names.update(a.asname or a.name for a in stmt.names)
    self.assertEqual(type_checking_names, public | {'train_common'})

  def test_rl_common_patching_reaches_train_common(self):
    common_pkg = _import('tunix.rl.common')
    train_common = _import('tunix.rl.common.train_common')
    original = train_common.aggregate_loss
    with mock.patch('tunix.rl.common.aggregate_loss') as patched:
      self.assertIs(train_common.aggregate_loss, patched)
    self.assertIs(train_common.aggregate_loss, original)
    with mock.patch.object(common_pkg, 'aggregate_loss') as patched:
      self.assertIs(train_common.aggregate_loss, patched)
    self.assertIs(train_common.aggregate_loss, original)
    self.assertNotIn('aggregate_loss', vars(common_pkg))

  def test_rl_common_assignment_reaches_train_common(self):
    common_pkg = _import('tunix.rl.common')
    train_common = _import('tunix.rl.common.train_common')
    original = train_common.make_causal_attn_mask

    def replacement(input_mask):
      return original(input_mask)

    # `common_pkg = ...; common_pkg.<name> = ...` as callers write it.
    setattr(common_pkg, 'make_causal_attn_mask', replacement)
    try:
      self.assertIs(train_common.make_causal_attn_mask, replacement)
      self.assertNotIn('make_causal_attn_mask', vars(common_pkg))
    finally:
      setattr(common_pkg, 'make_causal_attn_mask', original)
    self.assertIs(train_common.make_causal_attn_mask, original)

  def test_rl_common_patching_private_forwarded_name_reaches_train_common(
      self,
  ):
    common_pkg = _import('tunix.rl.common')
    train_common = _import('tunix.rl.common.train_common')
    original = train_common._metric_scalar  # pylint: disable=protected-access
    with mock.patch('tunix.rl.common._metric_scalar') as patched:
      self.assertIs(train_common._metric_scalar, patched)  # pylint: disable=protected-access
    self.assertIs(train_common._metric_scalar, original)  # pylint: disable=protected-access
    self.assertNotIn('_metric_scalar', vars(common_pkg))

  def test_rl_common_non_forwarded_names_stay_on_package(self):
    common_pkg = _import('tunix.rl.common')
    train_common = _import('tunix.rl.common.train_common')
    # `utils` is a module `train_common` imports, so it is not forwarded.
    original_utils = train_common.utils
    marker = object()
    setattr(common_pkg, 'utils', marker)
    try:
      self.assertIs(vars(common_pkg)['utils'], marker)
      self.assertIs(train_common.utils, original_utils)
    finally:
      delattr(common_pkg, 'utils')
    self.assertNotIn('utils', vars(common_pkg))
    self.assertIs(train_common.utils, original_utils)

  def test_rl_common_package_shim_is_lazy(self):
    self._run_in_fresh_interpreter('_TUNIX_SHIM_LAZY_COMMON_SUBPROCESS')

  def _run_in_fresh_interpreter(self, env_flag: str) -> None:
    """Runs `_SUBPROCESS_CHECKS[env_flag]` in a new Python process."""
    if sys.executable:
      code = f'import sys; sys.path[:] = {sys.path!r}\n'
      cmd = [sys.executable, '-c', code + _SUBPROCESS_CHECKS[env_flag]]
      env = os.environ
    else:
      cmd = [sys.argv[0]]
      env = {**os.environ, env_flag: '1'}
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
        msg=f'stdout={proc.stdout}\nstderr={proc.stderr}',
    )


if __name__ == '__main__':
  absltest.main()
