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
import types
from unittest import mock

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
      m = re.search(
          r"printf '%s' (\S+) \| base64 -d > /tmp/model\.patch", inner
      )
      if m:
        b64_text = shlex.split(m.group(1))[0]
        self.applied_patches.append(base64.b64decode(b64_text).decode("utf-8"))
      return "", 0
    return "", 0

  def setup_env(self) -> None:
    self.setup_env_calls += 1


class _FakeWorkspace:

  def __init__(self, result: object = None, exc: BaseException | None = None):
    self._result = result
    self._exc = exc

  def execute_command(self, cmd: str, timeout: float = 60.0) -> object:
    del cmd, timeout
    if self._exc is not None:
      raise self._exc
    return self._result


class _FakeEvalEnv:

  def __init__(self, runtime: _FakeRuntime):
    self.runtime = runtime


class _FakeSandboxLostError(RuntimeError):
  pass


class _FakeApiError(RuntimeError):
  pass


class OpenhandsUtilsTest(parameterized.TestCase):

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
        (
            'diff --git "a/dir/caf\\303\\251\\tfile.txt"'
            ' "b/dir/caf\\303\\251\\tfile.txt"'
        ),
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
    self.assertNotIn(
        "git ls-files", "".join(cmd for _, cmd in runtime.commands)
    )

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

  def test_evaluate_patch_reraises_sandbox_lost_error(self):
    class FakeSandboxLostError(RuntimeError):
      pass

    fake_sdk = types.ModuleType("agent_sandbox_rl")
    setattr(fake_sdk, "SandboxLostError", FakeSandboxLostError)

    runtime = _FakeRuntime()
    env = _FakeEvalEnv(runtime)
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    def _raise_error():
      raise FakeSandboxLostError("pod preempted")

    with mock.patch.dict("sys.modules", {"agent_sandbox_rl": fake_sdk}):
      with self.assertRaisesRegex(FakeSandboxLostError, "pod preempted"):
        openhands_utils.evaluate_patch_in_fresh_container(
            env, patch, orig_compute_reward=_raise_error
        )

  def test_evaluate_patch_reraises_k8s_api_exception(self):
    class FakeApiError(RuntimeError):
      pass

    k8s_pkg = types.ModuleType("kubernetes")
    k8s_client = types.ModuleType("kubernetes.client")
    k8s_exc = types.ModuleType("kubernetes.client.exceptions")
    setattr(k8s_exc, "ApiException", FakeApiError)

    runtime = _FakeRuntime()
    env = _FakeEvalEnv(runtime)
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    def _raise_error():
      raise FakeApiError("k8s exec failed")

    with mock.patch.dict(
        "sys.modules",
        {
            "kubernetes": k8s_pkg,
            "kubernetes.client": k8s_client,
            "kubernetes.client.exceptions": k8s_exc,
        },
    ):
      with self.assertRaisesRegex(FakeApiError, "k8s exec failed"):
        openhands_utils.evaluate_patch_in_fresh_container(
            env, patch, orig_compute_reward=_raise_error
        )

  @parameterized.named_parameters(
      dict(
          testcase_name="timeout_error",
          exc=TimeoutError("exec timed out"),
          expected_cls=TimeoutError,
          expected_msg="exec timed out",
      ),
      dict(
          testcase_name="connection_error",
          exc=ConnectionError("connection reset"),
          expected_cls=ConnectionError,
          expected_msg="connection reset",
      ),
      dict(
          testcase_name="os_error",
          exc=OSError("socket closed"),
          expected_cls=OSError,
          expected_msg="socket closed",
      ),
      dict(
          testcase_name="sandbox_lost_error",
          exc=_FakeSandboxLostError("pod gone"),
          expected_cls=_FakeSandboxLostError,
          expected_msg="pod gone",
      ),
      dict(
          testcase_name="k8s_api_error",
          exc=_FakeApiError("k8s 500"),
          expected_cls=_FakeApiError,
          expected_msg="k8s 500",
      ),
  )
  def test_extract_agent_patch_propagates_infra_exceptions(
      self,
      exc: BaseException,
      expected_cls: type[BaseException],
      expected_msg: str,
  ):
    ws = _FakeWorkspace(exc=exc)
    with self.assertRaisesRegex(expected_cls, expected_msg):
      openhands_utils.extract_agent_patch(ws, base_commit="HEAD")

  @parameterized.named_parameters(
      dict(
          testcase_name="workspace_none_result",
          target_factory=lambda: _FakeWorkspace(result=None),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg="returned no result",
      ),
      dict(
          testcase_name="workspace_transport_minus_one",
          target_factory=lambda: _FakeWorkspace(
              result=types.SimpleNamespace(
                  exit_code=-1,
                  stdout="",
                  stderr="connection lost",
                  timeout_occurred=False,
              )
          ),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg="connection lost",
      ),
      dict(
          testcase_name="workspace_timeout_occurred",
          target_factory=lambda: _FakeWorkspace(
              result=types.SimpleNamespace(
                  exit_code=-1,
                  stdout="partial",
                  stderr="",
                  timeout_occurred=True,
              )
          ),
          expected_cls=TimeoutError,
          expected_msg="timed out",
      ),
      dict(
          testcase_name="runtime_run_timeout_tuple",
          target_factory=lambda: _FakeEvalEnv(
              type(
                  "_TimeoutRuntime",
                  (),
                  {
                      "run": lambda self, cmd, timeout=30: (
                          "The command took too long to execute (>300s)",
                          "-1",
                      )
                  },
              )()
          ),
          expected_cls=TimeoutError,
          expected_msg="took too long",
      ),
      dict(
          testcase_name="runtime_run_k8s_error_tuple",
          target_factory=lambda: _FakeEvalEnv(
              type(
                  "_ErrorRuntime",
                  (),
                  {
                      "run": lambda self, cmd, timeout=30: (
                          "Error executing command in pod: ApiException(500)",
                          "-1",
                      )
                  },
              )()
          ),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg="ApiException",
      ),
      dict(
          testcase_name="workspace_malformed_string",
          target_factory=lambda: _FakeWorkspace(result="unexpected string"),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg="malformed result",
      ),
      dict(
          testcase_name="workspace_malformed_three_tuple",
          target_factory=lambda: _FakeWorkspace(result=("out", 0, "extra")),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg="malformed result",
      ),
      dict(
          testcase_name="workspace_missing_exit_code",
          target_factory=lambda: _FakeWorkspace(
              result=types.SimpleNamespace(stdout="ok")
          ),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg="malformed result",
      ),
      dict(
          testcase_name="runtime_tuple_none_output",
          target_factory=lambda: _FakeEvalEnv(
              type(
                  "_NoneOutRuntime",
                  (),
                  {"run": lambda self, cmd, timeout=30: (None, -1)},
              )()
          ),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg=r"\(exit=-1\):\s*$",
      ),
      dict(
          testcase_name="workspace_none_stderr",
          target_factory=lambda: _FakeWorkspace(
              result=types.SimpleNamespace(exit_code=-1, stdout="", stderr=None)
          ),
          expected_cls=openhands_utils.SandboxInfraError,
          expected_msg=r"\(exit=-1\):\s*$",
      ),
  )
  def test_extract_agent_patch_raises_on_transport_or_timeout_result(
      self,
      target_factory,
      expected_cls: type[BaseException],
      expected_msg: str,
  ):
    with self.assertRaisesRegex(expected_cls, expected_msg):
      openhands_utils.extract_agent_patch(target_factory(), base_commit="HEAD")

  @parameterized.named_parameters(
      dict(
          testcase_name="workspace_git_exit_128",
          target_factory=lambda: _FakeWorkspace(
              result=types.SimpleNamespace(
                  exit_code=128,
                  stdout="",
                  stderr="fatal: not a git repository",
              )
          ),
      ),
      dict(
          testcase_name="runtime_git_exit_128_string",
          target_factory=lambda: _FakeEvalEnv(
              type(
                  "_GitErrRuntime",
                  (),
                  {
                      "run": lambda self, cmd, timeout=30: (
                          "fatal: bad object HEAD",
                          "Error: Exit code 128",
                      )
                  },
              )()
          ),
      ),
  )
  def test_extract_agent_patch_returns_empty_on_git_error_exit(
      self, target_factory
  ):
    with self.assertLogs(level="WARNING") as logs:
      patch = openhands_utils.extract_agent_patch(
          target_factory(), base_commit="HEAD"
      )
    self.assertEqual(patch, "")
    self.assertIn("exit=128", "\n".join(logs.output))

  def test_extract_agent_patch_returns_empty_when_target_is_none(self):
    self.assertEqual(openhands_utils.extract_agent_patch(None), "")

  @parameterized.named_parameters(
      dict(
          testcase_name="adds_missing_trailing_newline",
          stdout=(
              "diff --git a/app.py b/app.py\n"
              "--- a/app.py\n"
              "+++ b/app.py\n"
              "@@ -1 +1 @@\n"
              "-old\n"
              "+new"
          ),
          expected=(
              "diff --git a/app.py b/app.py\n"
              "--- a/app.py\n"
              "+++ b/app.py\n"
              "@@ -1 +1 @@\n"
              "-old\n"
              "+new\n"
          ),
      ),
      dict(
          testcase_name="preserves_single_trailing_newline",
          stdout=(
              "diff --git a/app.py b/app.py\n"
              "--- a/app.py\n"
              "+++ b/app.py\n"
              "@@ -1 +1 @@\n"
              "-old\n"
              "+new\n"
          ),
          expected=(
              "diff --git a/app.py b/app.py\n"
              "--- a/app.py\n"
              "+++ b/app.py\n"
              "@@ -1 +1 @@\n"
              "-old\n"
              "+new\n"
          ),
      ),
      dict(
          testcase_name="whitespace_only_returns_empty",
          stdout="   \n  \n",
          expected="",
      ),
  )
  def test_extract_agent_patch_normalizes_output(
      self, stdout: str, expected: str
  ):
    ws = _FakeWorkspace(
        result=types.SimpleNamespace(exit_code=0, stdout=stdout, stderr="")
    )
    self.assertEqual(
        openhands_utils.extract_agent_patch(ws, base_commit="HEAD"), expected
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="timeout_error",
          exc=TimeoutError("grading timed out"),
          expected_cls=TimeoutError,
          expected_msg="grading timed out",
      ),
      dict(
          testcase_name="connection_error",
          exc=ConnectionError("k8s stream dropped"),
          expected_cls=ConnectionError,
          expected_msg="k8s stream dropped",
      ),
  )
  def test_evaluate_patch_reraises_timeout_and_connection_errors(
      self,
      exc: BaseException,
      expected_cls: type[BaseException],
      expected_msg: str,
  ):
    runtime = _FakeRuntime()
    env = _FakeEvalEnv(runtime)
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    def _raise_error():
      raise exc

    with self.assertRaisesRegex(expected_cls, expected_msg):
      openhands_utils.evaluate_patch_in_fresh_container(
          env, patch, orig_compute_reward=_raise_error
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="transport_error",
          probe_result=("transport failure", -1),
          expected_msg="transport/infra failure",
      ),
      dict(
          testcase_name="nonzero_exit",
          probe_result=("find failed", 1),
          expected_msg="check existing patch paths.*find failed",
      ),
  )
  def test_evaluate_patch_propagates_find_existing_paths_failure(
      self, probe_result: tuple[str, int], expected_msg: str
  ):
    class _FailingFindRuntime(_FakeRuntime):

      def run(self, cmd: str, timeout: int = 30):
        if "for p in " in cmd:
          return probe_result
        return super().run(cmd, timeout=timeout)

    patch = (
        "diff --git a/added.py b/added.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/added.py\n"
        "@@ -0,0 +1 @@\n"
        "+x = 1\n"
    )
    env = _FakeEvalEnv(_FailingFindRuntime())
    with self.assertRaisesRegex(
        openhands_utils.SandboxInfraError, expected_msg
    ):
      openhands_utils.evaluate_patch_in_fresh_container(
          env, patch, orig_compute_reward=lambda: 1.0
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="chunk_write_fails_with_cleanup_error",
          fail_on="printf ",
          expected_msg=r"Failed to write /tmp/model\.patch.*disk write error",
      ),
      dict(
          testcase_name="chunk_decode_fails_with_cleanup_error",
          fail_on="base64 -d",
          expected_msg=r"Failed to write /tmp/model\.patch.*decode error",
      ),
  )
  def test_evaluate_patch_propagates_write_file_in_chunks_failure(
      self, fail_on: str, expected_msg: str
  ):
    class _FailingChunkRuntime(_FakeRuntime):

      def run(self, cmd: str, timeout: int = 30):
        if cmd.startswith("rm -f"):
          raise RuntimeError("cleanup failed")
        if "model.patch.b64" in cmd and fail_on in cmd:
          err_msg = (
              "disk write error" if fail_on == "printf " else "decode error"
          )
          return err_msg, 1
        return super().run(cmd, timeout=timeout)

    large_body = "\n".join(f"+line_{i:05d}" for i in range(6000))
    patch = (
        "diff --git a/big.py b/big.py\n"
        "--- a/big.py\n"
        "+++ b/big.py\n"
        "@@ -1 +1,6000 @@\n"
        "-old\n"
        f"{large_body}\n"
    )
    env = _FakeEvalEnv(_FailingChunkRuntime())
    with self.assertRaisesRegex(
        openhands_utils.SandboxInfraError, expected_msg
    ):
      openhands_utils.evaluate_patch_in_fresh_container(
          env, patch, orig_compute_reward=lambda: 1.0
      )

  @parameterized.named_parameters(
      dict(testcase_name="missing_repo_dir", fail_write=False),
      dict(testcase_name="patch_write_error", fail_write=True),
  )
  def test_evaluate_patch_propagates_small_patch_staging_failure(
      self, fail_write: bool
  ):
    tmpdir = self.create_tempdir().full_path
    repo_dir = (
        tmpdir if fail_write else os.path.join(tmpdir, "missing_repo_dir")
    )
    local_patch_path = (
        os.path.join(tmpdir, "missing_parent", "model.patch")
        if fail_write
        else os.path.join(tmpdir, "model.patch")
    )
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    class _FailingStageRuntime(_FakeRuntime):

      def __init__(self):
        super().__init__()
        self.repo_path = repo_dir

      def run(self, cmd: str, timeout: int = 30):
        if "git apply" in cmd:
          inner = shlex.split(cmd)[2].replace(
              "/tmp/model.patch", shlex.quote(local_patch_path)
          )
          proc = subprocess.run(
              ["/bin/sh", "-c", inner],
              capture_output=True,
              text=True,
              timeout=timeout,
              check=False,
          )
          return proc.stdout + proc.stderr, proc.returncode
        return super().run(cmd, timeout=timeout)

    with self.assertRaisesRegex(
        openhands_utils.SandboxInfraError, "Failed to stage /tmp/model.patch"
    ):
      openhands_utils.evaluate_patch_in_fresh_container(
          _FakeEvalEnv(_FailingStageRuntime()),
          patch,
          orig_compute_reward=lambda: 1.0,
      )

  def test_evaluate_patch_apply_conflict_returns_zero(self):
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    class _ConflictRuntime(_FakeRuntime):

      def run(self, cmd: str, timeout: int = 30):
        if "git apply" in cmd:
          return "error: patch failed: app.py:1", "Error: Exit code 1"
        return super().run(cmd, timeout=timeout)

    with self.assertLogs(level="WARNING") as logs:
      reward = openhands_utils.evaluate_patch_in_fresh_container(
          _FakeEvalEnv(_ConflictRuntime()),
          patch,
          orig_compute_reward=lambda: 1.0,
      )
    self.assertEqual(reward, 0.0)
    self.assertIn("Failed to apply patch", "\n".join(logs.output))

  def test_evaluate_patch_apply_timeout_raises(self):
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    class _TransportFailRuntime(_FakeRuntime):

      def run(self, cmd: str, timeout: int = 30):
        if "git apply" in cmd:
          return "The command took too long to execute (>60s)", "-1"
        return super().run(cmd, timeout=timeout)

    with self.assertRaisesRegex(TimeoutError, "took too long"):
      openhands_utils.evaluate_patch_in_fresh_container(
          _FakeEvalEnv(_TransportFailRuntime()),
          patch,
          orig_compute_reward=lambda: 1.0,
      )

  def test_evaluate_patch_empty_returns_zero(self):
    self.assertEqual(
        openhands_utils.evaluate_patch_in_fresh_container(
            _FakeEvalEnv(_FakeRuntime()), "", orig_compute_reward=lambda: 1.0
        ),
        0.0,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="missing_eval_env",
          eval_env=None,
          expected_msg="Missing eval environment",
      ),
      dict(
          testcase_name="missing_runtime",
          eval_env=types.SimpleNamespace(runtime=None),
          expected_msg="Missing runtime",
      ),
  )
  def test_evaluate_patch_raises_on_missing_env_or_runtime(
      self, eval_env: object, expected_msg: str
  ):
    patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    with self.assertRaisesRegex(
        openhands_utils.SandboxInfraError, expected_msg
    ):
      openhands_utils.evaluate_patch_in_fresh_container(
          eval_env, patch, orig_compute_reward=lambda: 1.0
      )


@dataclasses.dataclass
class _FakeCommandResult:
  stdout: str
  stderr: str
  exit_code: int


class _RewrittenPathWorkspace:
  """Runs OpenHands commands locally, mapping container paths to temp dirs."""

  def __init__(
      self,
      repo_dir: str,
      root_dir: str,
      home_dir: str,
      path_prefix: str | None = None,
  ):
    self._repo_dir = repo_dir
    self._workspace_link = os.path.join(root_dir, "workspace")
    self._var_tmp = os.path.join(root_dir, "var_tmp")
    self._r2e_tests = os.path.join(root_dir, "r2e_tests")
    self._root_home = os.path.join(root_dir, "root_home")
    os.makedirs(self._var_tmp, exist_ok=True)
    os.makedirs(self._root_home, exist_ok=True)
    self._env = {
        **os.environ,
        "HOME": home_dir,
        "GIT_CONFIG_GLOBAL": os.path.join(home_dir, ".gitconfig"),
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    if path_prefix:
      self._env["PATH"] = f"{path_prefix}:{self._env.get('PATH', '')}"

  def _rewrite(self, command: str) -> str:
    return (
        command.replace("/testbed", self._repo_dir)
        .replace("/workspace", self._workspace_link)
        .replace("/var/tmp", self._var_tmp)
        .replace("/r2e_tests", self._r2e_tests)
        .replace("/run_tests.sh", os.path.join(self._var_tmp, "run_tests.sh"))
        .replace("/root/", f"{self._root_home}/")
    )

  def execute_command(
      self, command: str, timeout: float = 60.0
  ) -> _FakeCommandResult:
    proc = subprocess.run(
        ["/bin/sh", "-c", self._rewrite(command)],
        env=self._env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return _FakeCommandResult(proc.stdout, proc.stderr, proc.returncode)


class _RewrittenPathR2ERuntime:
  """Faithful R2E-Gym runtime fake implementing `runtime.run(cmd, timeout)`."""

  def __init__(self, ws: _RewrittenPathWorkspace):
    self._ws = ws

  def run(self, command: str, timeout: int = 60) -> tuple[str, str]:
    res = self._ws.execute_command(command, timeout=float(timeout))
    out = res.stdout if res.exit_code == 0 else (res.stderr or res.stdout)
    status = "0" if res.exit_code == 0 else f"Error: Exit code {res.exit_code}"
    return out, status


class _RewrittenPathR2EEnv:

  def __init__(self, ws: _RewrittenPathWorkspace):
    self.runtime = _RewrittenPathR2ERuntime(ws)


class _FailingWorkspace:
  """Workspace whose commands all fail."""

  def execute_command(
      self, command: str, timeout: float = 60.0
  ) -> _FakeCommandResult:
    del command, timeout
    return _FakeCommandResult(
        stdout="", stderr="permission denied", exit_code=1
    )


@dataclasses.dataclass
class _TaskRepo:
  path: str
  old_sha: str
  base_sha: str
  future_sha: str
  backport_sha: str


def _git(cwd: str, *args: str, env: dict[str, str] | None = None) -> str:
  return subprocess.check_output(
      ["git", *args], cwd=cwd, env=env, text=True
  ).strip()


def _create_task_repo(root_dir: str, home_dir: str) -> _TaskRepo:
  """Builds a clone checked out at base_commit, like an R2E-Gym task image."""
  git_env = {
      **os.environ,
      "HOME": home_dir,
      "GIT_CONFIG_GLOBAL": "/dev/null",
      "GIT_CONFIG_NOSYSTEM": "1",
  }
  upstream = os.path.join(root_dir, "upstream")
  clone = os.path.join(root_dir, "clone")
  os.makedirs(upstream)
  _git(upstream, "init", "-q", "-b", "main", env=git_env)
  _git(upstream, "config", "user.email", "jdoe@example.com", env=git_env)
  _git(upstream, "config", "user.name", "John Doe", env=git_env)
  module = pathlib.Path(upstream, "module.py")

  module.write_text("VALUE = 0\n", encoding="utf-8")
  _git(upstream, "add", ".", env=git_env)
  _git(upstream, "commit", "-qm", "old", env=git_env)
  _git(upstream, "tag", "v0.9", env=git_env)
  old_sha = _git(upstream, "rev-parse", "HEAD", env=git_env)

  # Diverged maintenance/backport branch forked before BASE.
  _git(upstream, "checkout", "-q", "-b", "maint-1.x", old_sha, env=git_env)
  module.write_text("VALUE = 99  # BACKPORT_GOLD_SENTINEL\n", encoding="utf-8")
  _git(upstream, "commit", "-qam", "BACKPORT_COMMIT_SENTINEL", env=git_env)
  _git(upstream, "tag", "v1.1-backport", env=git_env)
  backport_sha = _git(upstream, "rev-parse", "HEAD", env=git_env)

  _git(upstream, "checkout", "-q", "main", env=git_env)
  module.write_text("VALUE = 1\n", encoding="utf-8")
  _git(upstream, "commit", "-qam", "base", env=git_env)
  base_sha = _git(upstream, "rev-parse", "HEAD", env=git_env)

  module.write_text("VALUE = 42  # FUTURE_GOLD_SENTINEL\n", encoding="utf-8")
  _git(
      upstream,
      "commit",
      "-qam",
      "FUTURE_COMMIT_MESSAGE_SENTINEL",
      env=git_env,
  )
  _git(upstream, "tag", "v2.0", env=git_env)
  future_sha = _git(upstream, "rev-parse", "HEAD", env=git_env)
  _git(upstream, "gc", "--quiet", env=git_env)

  subprocess.run(
      ["git", "clone", "--quiet", f"file://{upstream}", clone],
      env=git_env,
      check=True,
  )
  _git(clone, "branch", "old", old_sha, env=git_env)
  _git(clone, "branch", "maint-1.x", backport_sha, env=git_env)
  _git(clone, "checkout", "--quiet", base_sha, env=git_env)
  return _TaskRepo(clone, old_sha, base_sha, future_sha, backport_sha)


class DeepResetToBaseCommitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if shutil.which("git") is None:
      self.skipTest("git binary is unavailable in test environment")
    self._tmpdir = tempfile.TemporaryDirectory()
    self.addCleanup(self._tmpdir.cleanup)
    self.root_dir = self._tmpdir.name
    self.home = os.path.join(self.root_dir, "home")
    os.makedirs(self.home)
    self.repo = _create_task_repo(self.root_dir, self.home)

  def _refs(self) -> dict[str, str]:
    out = _git(
        self.repo.path, "for-each-ref", "--format=%(refname) %(objectname)"
    )
    return dict(line.split() for line in out.splitlines())

  def _assert_future_unreachable(self):
    path = self.repo.path
    self.assertEqual(_git(path, "remote"), "")
    log_all = _git(path, "log", "--all")
    self.assertNotIn("FUTURE_COMMIT_MESSAGE_SENTINEL", log_all)
    self.assertNotIn("BACKPORT_COMMIT_SENTINEL", log_all)
    for sha in (self.repo.future_sha, self.repo.backport_sha):
      self.assertNotIn(sha, _git(path, "reflog", "--all"))
      cat = subprocess.run(
          ["git", "-C", path, "cat-file", "-e", sha], check=False
      )
      self.assertNotEqual(cat.returncode, 0)
    self.assertEqual(_git(path, "rev-parse", "HEAD"), self.repo.base_sha)
    self.assertEqual(_git(path, "symbolic-ref", "HEAD"), "refs/heads/main")

  @parameterized.named_parameters(
      ("setup_openhands_workspace", "openhands"),
      ("hide_r2e_tests_for_rollout", "r2egym"),
  )
  def test_workspace_init_removes_history_after_base_commit(self, mode: str):
    ws = _RewrittenPathWorkspace(self.repo.path, self.root_dir, self.home)
    entry = {"base_commit": self.repo.base_sha}

    if mode == "openhands":
      openhands_utils.setup_openhands_workspace(ws, entry)
    else:
      openhands_utils.hide_r2e_tests_for_rollout(
          _RewrittenPathR2EEnv(ws), entry
      )

    self._assert_future_unreachable()
    # Branches/tags that are ancestors of BASE are kept; descendants and
    # diverged maintenance branches are reset/deleted.
    self.assertEqual(
        self._refs(),
        {
            "refs/heads/main": self.repo.base_sha,
            "refs/heads/maint-1.x": self.repo.base_sha,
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

  def test_resets_when_head_has_dirty_tracked_files_and_whitespace_base(self):
    _git(self.repo.path, "checkout", "--quiet", self.repo.future_sha)
    pathlib.Path(self.repo.path, "module.py").write_text(
        "VALUE = 999  # dirty tracked change\n", encoding="utf-8"
    )
    ws = _RewrittenPathWorkspace(self.repo.path, self.root_dir, self.home)

    openhands_utils.deep_reset_to_base_commit(ws, f"  {self.repo.base_sha}\n")

    self._assert_future_unreachable()
    self.assertEqual(
        pathlib.Path(self.repo.path, "module.py").read_text(encoding="utf-8"),
        "VALUE = 1\n",
    )

  def test_deletes_non_commit_tag_and_fails_on_missing_repo_path(self):
    blob_sha = subprocess.check_output(
        ["git", "-C", self.repo.path, "hash-object", "-w", "--stdin"],
        input="SECRET_BLOB\n",
        text=True,
    ).strip()
    _git(self.repo.path, "tag", "blob-tag", blob_sha)
    ws = _RewrittenPathWorkspace(self.repo.path, self.root_dir, self.home)

    openhands_utils.deep_reset_to_base_commit(ws, self.repo.base_sha)

    self.assertNotIn("refs/tags/blob-tag", self._refs())
    missing_dir = os.path.join(self.root_dir, "does_not_exist")
    with self.assertRaisesRegex(RuntimeError, "Failed to remove git remotes"):
      openhands_utils.deep_reset_to_base_commit(
          ws, self.repo.base_sha, repo_path=missing_dir
      )

  def test_handles_annotated_tags_symbolic_refs_and_transient_files(self):
    path = self.repo.path
    identity = ("-c", "user.name=John Doe", "-c", "user.email=jdoe@example.com")
    _git(
        path,
        *identity,
        "tag",
        "-a",
        "v0.9-ann",
        "-m",
        "ancestor annotated",
        self.repo.old_sha,
    )
    _git(
        path,
        *identity,
        "tag",
        "-a",
        "v2.0-ann",
        "-m",
        "future annotated",
        self.repo.future_sha,
    )
    future_ann_sha = _git(path, "rev-parse", "refs/tags/v2.0-ann")
    # Point a non-branch symbolic ref outside refs/remotes/ at an ancestor
    # branch so neither `git remote remove` nor `--no-merged` removes it.
    _git(path, "symbolic-ref", "refs/custom/sym", "refs/heads/old")
    git_dir = pathlib.Path(path, ".git")
    (git_dir / "FETCH_HEAD").write_text(
        f"{self.repo.future_sha}\t\tbranch 'main'\n", encoding="utf-8"
    )
    (git_dir / "ORIG_HEAD").write_text(
        f"{self.repo.future_sha}\n", encoding="utf-8"
    )
    ws = _RewrittenPathWorkspace(path, self.root_dir, self.home)

    openhands_utils.deep_reset_to_base_commit(ws, self.repo.base_sha)

    self._assert_future_unreachable()
    refs = self._refs()
    self.assertIn("refs/tags/v0.9-ann", refs)
    self.assertEqual(
        _git(path, "rev-parse", "refs/tags/v0.9-ann^{commit}"),
        self.repo.old_sha,
    )
    self.assertNotIn("refs/tags/v2.0-ann", refs)
    self.assertNotEqual(
        subprocess.run(
            ["git", "-C", path, "cat-file", "-e", future_ann_sha], check=False
        ).returncode,
        0,
    )
    self.assertNotIn("refs/custom/sym", refs)
    self.assertEqual(refs["refs/heads/old"], self.repo.old_sha)
    self.assertFalse((git_dir / "FETCH_HEAD").exists())
    self.assertFalse((git_dir / "ORIG_HEAD").exists())


class DeepResetUnitTest(absltest.TestCase):
  """Non-git unit tests that always execute in Forge/TAP."""

  def test_raises_with_stderr_when_removing_remotes_fails(self):
    with self.assertRaisesRegex(
        RuntimeError, "remove git remotes.*permission denied"
    ):
      openhands_utils.setup_openhands_workspace(_FailingWorkspace(), {})

  def test_r2egym_runtime_preserves_orig_branch_and_batches_updates(self):
    cmds: list[str] = []

    class _RecordingRuntime:

      def run(self, cmd: str, timeout: int = 60) -> tuple[str, str]:
        del timeout
        cmds.append(cmd)
        if "git symbolic-ref --short -q HEAD" in cmd:
          return "master\n", "0"
        return "", "0"

    class _Env:
      runtime = _RecordingRuntime()

    openhands_utils.deep_reset_to_base_commit(_Env(), "  \n")
    # Single pre-reset RPC + single batched reset RPC.
    self.assertLen(cmds, 2)
    # Whitespace-only base_commit falls back to HEAD^{commit}.
    self.assertIn("HEAD^{commit}", cmds[1])
    # Uses batched `--no-merged` + `update-ref --no-deref --stdin`.
    self.assertIn('--no-merged="$BASE"', cmds[1])
    self.assertIn("update-ref --no-deref --stdin", cmds[1])
    self.assertIn("ORIG_BRANCH=master", cmds[1])
    # Redundant git gc is omitted after repack + prune.
    self.assertFalse(any("git gc" in c for c in cmds))

  def test_raises_when_deep_reset_fails(self):
    class _FailResetWorkspace:

      def execute_command(
          self, cmd: str, timeout: float = 60.0
      ) -> _FakeCommandResult:
        del timeout
        if "git remote" in cmd and "git symbolic-ref --short -q HEAD" in cmd:
          return _FakeCommandResult("main\n", "", 0)
        return _FakeCommandResult("", "bad base_commit", 128)

    with self.assertRaisesRegex(
        RuntimeError,
        "deep_reset_cmd failed.*bad base_commit",
    ):
      openhands_utils.deep_reset_to_base_commit(
          _FailResetWorkspace(), "deadbeef"
      )


if __name__ == "__main__":
  absltest.main()
