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

"""Unit tests for tunix.experimental.examples.deepswe_dist.openhands_utils."""

from __future__ import annotations

import base64
import dataclasses
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from tunix.experimental.examples.deepswe_dist import openhands_utils


@dataclasses.dataclass
class _FakeClient:
  _default_container: str = "agent-runtime"


class _FakeRuntime:

  def __init__(self, existing_paths: set[str] | None = None):
    self.repo_path = "/testbed"
    self._target_container = "agent-runtime"
    self._container = "agent-runtime"
    self.client = _FakeClient()
    self._defer_setup_env = True
    self.existing_paths = existing_paths or set()
    self.commands: list[tuple[str, str]] = []
    self.applied_patches: list[str] = []
    self.setup_env_calls = 0

  def run(self, cmd: str, timeout: int = 30) -> tuple[str, int]:
    del timeout
    self.commands.append((self._container, cmd))
    argv = shlex.split(cmd)
    inner = argv[2] if len(argv) >= 3 and argv[:2] == ["/bin/sh", "-c"] else cmd

    if "for p in " in inner:
      m = re.search(r"for p in (.+?); do", inner)
      if m:
        candidates = shlex.split(m.group(1))
        found = [p for p in candidates if p in self.existing_paths]
        return "\n".join(found), 0

    if "git apply" in inner:
      m = re.search(r"printf '%s' (\S+) \| base64 -d > /tmp/model\.patch", inner)
      if m:
        b64_text = shlex.split(m.group(1))[0]
        self.applied_patches.append(
            base64.b64decode(b64_text).decode("utf-8")
        )
      return "", 0
    return "", 0

  def setup_env(self) -> None:
    self.setup_env_calls += 1


class _FakeEvalEnv:

  def __init__(self, runtime: _FakeRuntime):
    self.runtime = runtime


class OpenhandsUtilsTest(absltest.TestCase):

  def test_new_file_paths_in_patch_standard_empty_and_escaped(self):
    patch = "\n".join([
        "diff --git a/mod.py b/mod.py",
        "index 1111111..2222222 100644",
        "--- a/mod.py",
        "+++ b/mod.py",
        "@@ -1 +1 @@",
        "-a",
        "+b",
        "diff --git a/del.py b/del.py",
        "deleted file mode 100644",
        "--- a/del.py",
        "+++ /dev/null",
        "diff --git a/added.py b/added.py",
        "new file mode 100644",
        "index 0000000..1111111",
        "--- /dev/null",
        "+++ b/added.py",
        "@@ -0,0 +1 @@",
        "+x = 1",
        "diff --git a/empty_file.txt b/empty_file.txt",
        "new file mode 100644",
        "index 0000000..e69de29",
        'diff --git "a/dir/caf\\303\\251\\tfile.txt" "b/dir/caf\\303\\251\\tfile.txt"',
        "new file mode 100644",
        "index 0000000..1111111",
        "--- /dev/null",
        '+++ "b/dir/caf\\303\\251\\tfile.txt"',
        "@@ -0,0 +1 @@",
        "+hi",
        "diff --git a/trailing_empty.txt b/trailing_empty.txt",
        "new file mode 100644",
        "index 0000000..e69de29",
    ])
    self.assertEqual(
        openhands_utils._new_file_paths_in_patch(patch),
        [
            "added.py",
            "empty_file.txt",
            "dir/café\tfile.txt",
            "trailing_empty.txt",
        ],
    )

  def test_find_existing_paths_chunks_large_path_lists(self):
    runtime = _FakeRuntime(existing_paths={"path_0005.txt", "path_0045.txt"})
    paths = [f"path_{i:04d}.txt" for i in range(50)]
    found = openhands_utils._find_existing_paths_in_container(
        runtime, "/testbed", paths, chunk_max_bytes=200
    )
    self.assertEqual(found, ["path_0005.txt", "path_0045.txt"])
    self.assertGreater(len(runtime.commands), 1)

  def test_evaluate_patch_in_fresh_container_switches_container_and_drops_existing(
      self,
  ):
    runtime = _FakeRuntime(existing_paths={"existing.py"})
    env = _FakeEvalEnv(runtime)
    patch = "\n".join([
        "diff --git a/existing.py b/existing.py",
        "new file mode 100644",
        "--- /dev/null",
        "+++ b/existing.py",
        "@@ -0,0 +1 @@",
        "+1",
        "diff --git a/fresh.py b/fresh.py",
        "new file mode 100644",
        "--- /dev/null",
        "+++ b/fresh.py",
        "@@ -0,0 +1 @@",
        "+2",
    ])

    reward = openhands_utils.evaluate_patch_in_fresh_container(
        env, patch, orig_compute_reward=lambda: 1.0
    )
    self.assertEqual(reward, 1.0)
    self.assertEqual(runtime._target_container, "agent-runtime")
    self.assertEqual(runtime._container, "agent-runtime")
    self.assertEqual(runtime.setup_env_calls, 1)

    self.assertTrue(all(c == "eval" for c, _ in runtime.commands))
    self.assertLen(runtime.applied_patches, 1)
    self.assertNotIn("existing.py", runtime.applied_patches[0])
    self.assertIn("fresh.py", runtime.applied_patches[0])
    apply_cmds = [cmd for _, cmd in runtime.commands if "git apply" in cmd]
    self.assertLen(apply_cmds, 1)
    self.assertNotIn("--exclude", apply_cmds[0])
    self.assertNotIn("git ls-files", "".join(cmd for _, cmd in runtime.commands))

  def test_evaluate_patch_skips_git_apply_when_all_new_files_exist(self):
    num_files = 2500
    existing = {f"artifact_dir/existing_{i:04d}.txt" for i in range(num_files)}
    runtime = _FakeRuntime(existing_paths=existing)
    env = _FakeEvalEnv(runtime)
    patch = "\n".join(
        f"diff --git a/{p} b/{p}\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        f"+++ b/{p}\n"
        "@@ -0,0 +1 @@\n"
        "+x"
        for p in sorted(existing)
    )

    reward = openhands_utils.evaluate_patch_in_fresh_container(
        env, patch, orig_compute_reward=lambda: 1.0
    )
    self.assertEqual(reward, 1.0)
    self.assertEqual(runtime.setup_env_calls, 1)
    self.assertEmpty(runtime.applied_patches)
    self.assertFalse(any("git apply" in cmd for _, cmd in runtime.commands))


@dataclasses.dataclass
class _FakeCommandResult:
  stdout: str
  stderr: str
  exit_code: int


class _RewrittenPathWorkspace:
  """Runs OpenHands commands locally, mapping `/testbed` to a temp repo."""

  def __init__(
      self, repo_dir: str, home_dir: str, path_prefix: str | None = None
  ):
    self._repo_dir = repo_dir
    self._env = {**os.environ, "HOME": home_dir}
    if path_prefix:
      self._env["PATH"] = f"{path_prefix}:{self._env.get('PATH', '')}"

  def execute_command(
      self, command: str, timeout: float = 60.0
  ) -> _FakeCommandResult:
    proc = subprocess.run(
        ["/bin/sh", "-c", command.replace("/testbed", self._repo_dir)],
        env=self._env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return _FakeCommandResult(proc.stdout, proc.stderr, proc.returncode)


class _FailingWorkspace:
  """Workspace whose commands all fail."""

  def execute_command(
      self, command: str, timeout: float = 60.0
  ) -> _FakeCommandResult:
    del command, timeout
    return _FakeCommandResult(stdout="", stderr="permission denied", exit_code=1)


@dataclasses.dataclass
class _TaskRepo:
  path: str
  old_sha: str
  base_sha: str
  future_sha: str


def _git(cwd: str, *args: str) -> str:
  return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _create_task_repo(root_dir: str) -> _TaskRepo:
  """Builds a clone checked out at base_commit, like an R2E-Gym task image."""
  upstream = os.path.join(root_dir, "upstream")
  clone = os.path.join(root_dir, "clone")
  os.makedirs(upstream)
  _git(upstream, "init", "-q", "-b", "main")
  _git(upstream, "config", "user.email", "jdoe@example.com")
  _git(upstream, "config", "user.name", "John Doe")
  module = pathlib.Path(upstream, "module.py")

  module.write_text("VALUE = 0\n", encoding="utf-8")
  _git(upstream, "add", ".")
  _git(upstream, "commit", "-qm", "old")
  _git(upstream, "tag", "v0.9")
  old_sha = _git(upstream, "rev-parse", "HEAD")

  module.write_text("VALUE = 1\n", encoding="utf-8")
  _git(upstream, "commit", "-qam", "base")
  base_sha = _git(upstream, "rev-parse", "HEAD")

  module.write_text("VALUE = 42  # FUTURE_GOLD_SENTINEL\n", encoding="utf-8")
  _git(upstream, "commit", "-qam", "FUTURE_COMMIT_MESSAGE_SENTINEL")
  _git(upstream, "tag", "v2.0")
  future_sha = _git(upstream, "rev-parse", "HEAD")
  _git(upstream, "gc", "--quiet")

  subprocess.run(
      ["git", "clone", "--quiet", f"file://{upstream}", clone], check=True
  )
  _git(clone, "branch", "old", old_sha)
  _git(clone, "checkout", "--quiet", base_sha)
  return _TaskRepo(clone, old_sha, base_sha, future_sha)


def _write_git_shim_failing_once_on(shim_dir: str, subcommand: str) -> None:
  """Writes a `git` wrapper that fails the first `subcommand` call only."""
  real_git = shutil.which("git")
  os.makedirs(shim_dir, exist_ok=True)
  marker = os.path.join(shim_dir, "failed_once")
  shim = pathlib.Path(shim_dir, "git")
  shim.write_text(
      "#!/bin/sh\n"
      f'for a in "$@"; do if [ "$a" = "{subcommand}" ] && [ ! -e {marker} ];'
      f" then touch {marker}; exit 1; fi; done\n"
      f'exec {real_git} "$@"\n',
      encoding="utf-8",
  )
  shim.chmod(0o755)


class DeepResetToBaseCommitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if shutil.which("git") is None:
      self.skipTest("git binary is unavailable in test environment")
    self._tmpdir = tempfile.TemporaryDirectory()
    self.addCleanup(self._tmpdir.cleanup)
    self.root_dir = self._tmpdir.name
    self.repo = _create_task_repo(self.root_dir)
    self.home = os.path.join(self.root_dir, "home")
    os.makedirs(self.home)

  def _refs(self) -> dict[str, str]:
    out = _git(
        self.repo.path, "for-each-ref", "--format=%(refname) %(objectname)"
    )
    return dict(line.split() for line in out.splitlines())

  def _assert_future_unreachable(self):
    path, future = self.repo.path, self.repo.future_sha
    self.assertNotIn(
        "FUTURE_COMMIT_MESSAGE_SENTINEL", _git(path, "log", "--all")
    )
    self.assertNotIn(future, _git(path, "reflog", "--all"))
    cat = subprocess.run(
        ["git", "-C", path, "cat-file", "-e", future], check=False
    )
    self.assertNotEqual(cat.returncode, 0)
    self.assertEqual(_git(path, "rev-parse", "HEAD"), self.repo.base_sha)
    self.assertEqual(_git(path, "symbolic-ref", "HEAD"), "refs/heads/main")

  @parameterized.named_parameters(
      ("setup_openhands_workspace", "openhands"),
      ("hide_r2e_tests_for_rollout", "r2egym"),
  )
  def test_workspace_init_removes_history_after_base_commit(self, mode: str):
    ws = _RewrittenPathWorkspace(self.repo.path, self.home)
    entry = {"base_commit": self.repo.base_sha}

    if mode == "openhands":
      openhands_utils.setup_openhands_workspace(ws, entry)
    else:
      openhands_utils.hide_r2e_tests_for_rollout(ws, entry)

    self._assert_future_unreachable()
    self.assertEqual(
        self._refs(),
        {
            "refs/heads/main": self.repo.base_sha,
            "refs/heads/old": self.repo.old_sha,
            "refs/tags/v0.9": self.repo.old_sha,
        },
    )

    pathlib.Path(self.repo.path, "module.py").write_text(
        "VALUE = 7\n", encoding="utf-8"
    )
    patch = openhands_utils.extract_agent_patch(
        ws, base_commit=self.repo.base_sha, workspace_path=self.repo.path
    )
    self.assertIn("-VALUE = 1", patch)
    self.assertIn("+VALUE = 7", patch)
    self.assertNotIn("FUTURE_GOLD_SENTINEL", patch)

  def test_falls_back_to_batch_delete_when_careful_pass_fails(self):
    shim_dir = os.path.join(self.root_dir, "shim")
    _write_git_shim_failing_once_on(shim_dir, "repack")
    ws = _RewrittenPathWorkspace(self.repo.path, self.home, shim_dir)

    openhands_utils.deep_reset_to_base_commit(ws, self.repo.base_sha)

    self._assert_future_unreachable()
    self.assertEqual(self._refs(), {"refs/heads/main": self.repo.base_sha})


class DeepResetErrorTest(absltest.TestCase):

  def test_raises_when_removing_remotes_fails(self):
    with self.assertRaisesRegex(RuntimeError, "remove git remotes"):
      openhands_utils.setup_openhands_workspace(_FailingWorkspace(), {})


if __name__ == "__main__":
  absltest.main()
