# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for distributed runtime main entry point."""

import faulthandler
import io
import logging
import logging.handlers
import os
import subprocess
import sys
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.deployment.runtime import context
from tunix.deployment.runtime import main as distributed_main
from tunix.rl.common import execution_target


def dummy_process_main(argv, context):
  pass


def _run_main_with_mock_executor(
    run_side_effect: Any, *, num_processes: int = 1
) -> mock.MagicMock:
  """Invokes `distributed_main.main` with a mocked executor."""
  mock_executor = mock.MagicMock()
  mock_executor.return_value.run.side_effect = run_side_effect
  argv = [
      "prog",
      "--process_executor=tunix.deployment.runtime.executor.LocalExecutor",
  ]
  if num_processes == 1:
    argv.append(f"--process_main={__name__}.dummy_process_main")
  else:
    for i in range(1, num_processes + 1):
      argv.extend([
          "--process",
          f"--process_main={__name__}.dummy_process_main",
          f"--p={i}",
      ])
  with mock.patch.object(
      distributed_main,
      "import_symbol",
      side_effect=lambda fqn: (
          mock_executor if "Executor" in fqn else dummy_process_main
      ),
  ):
    distributed_main.main(argv)
  return mock_executor


def _run_child_scenario(scenario: str) -> None:
  """Executes a real-process exit scenario inside a fresh test subprocess."""
  blocker = threading.Event()
  if scenario == "single_hanging_thread":
    threading.Thread(target=blocker.wait, args=(20.0,), daemon=False).start()

    def _run(main_fn, argv, context_args):
      del main_fn, argv, context_args
      nonroot = logging.getLogger("tunix.test.nonroot")
      nonroot.propagate = False
      nonroot.setLevel(logging.INFO)
      nonroot.addHandler(
          logging.handlers.MemoryHandler(
              capacity=100, target=logging.StreamHandler(sys.stderr)
          )
      )
      nonroot.info("buffered-nonroot-log")
      print("unflushed-stdout-marker")
      raise RuntimeError("simulated orchestrator crash")

    _run_main_with_mock_executor(_run, num_processes=1)
  elif scenario == "multi_blocked_peer":

    def _run(main_fn, argv, context_args):
      del main_fn, context_args
      if "--p=1" in argv:
        raise RuntimeError("worker boom")
      blocker.wait(timeout=20.0)

    _run_main_with_mock_executor(_run, num_processes=2)
  else:
    raise ValueError(f"Unknown test scenario: {scenario!r}")


class MainTest(parameterized.TestCase):

  def _run_in_subprocess(
      self, scenario: str, *, timeout: float = 10.0
  ) -> subprocess.CompletedProcess[str]:
    """Runs `_run_child_scenario(scenario)` in a fresh OS process."""
    cmd = (
        [sys.executable, os.path.abspath(__file__)]
        if sys.executable
        else [sys.argv[0]]
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in (
            "PYTHONUNBUFFERED",
            "TEST_PREMATURE_EXIT_FILE",
            "XML_OUTPUT_FILE",
        )
    }
    env["_TUNIX_MAIN_TEST_SCENARIO"] = scenario
    if sys.executable:
      env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    try:
      return subprocess.run(
          cmd,
          env=env,
          timeout=timeout,
          check=False,
          capture_output=True,
          text=True,
      )
    except subprocess.TimeoutExpired as exc:
      self.fail(
          f"Subprocess hung for >{timeout}s instead of exiting promptly:\n"
          f"stdout={exc.stdout!r}\nstderr={exc.stderr!r}"
      )

  def test_import_symbol_valid(self):
    fn = distributed_main.import_symbol(
        "tunix.deployment.runtime.main.split_process_argv"
    )
    self.assertIs(fn, distributed_main.split_process_argv)

  def test_import_symbol_invalid_no_dot(self):
    with self.assertRaises(ValueError):
      distributed_main.import_symbol("nodotsymbol")

  def test_import_symbol_module_not_found(self):
    with self.assertRaises(ModuleNotFoundError):
      distributed_main.import_symbol(
          "tunix.deployment.nonexistent.module.symbol"
      )

  def test_import_symbol_attribute_error(self):
    with self.assertRaises(AttributeError):
      distributed_main.import_symbol(
          "tunix.deployment.runtime.main.NonexistentSymbol"
      )

  def test_split_process_argv_no_process_flag(self):
    argv = ["--foo=bar", "--baz=123"]
    slices = distributed_main.split_process_argv(argv)
    self.assertEqual(slices, [["--foo=bar", "--baz=123"]])

  def test_split_process_argv_multiple_processes(self):
    argv = [
        "--process",
        "--process_main=foo.main",
        "--port=123",
        "--process",
        "--process_main=bar.main",
        "--port=456",
    ]
    slices = distributed_main.split_process_argv(argv)
    self.assertEqual(
        slices,
        [
            ["--process_main=foo.main", "--port=123"],
            ["--process_main=bar.main", "--port=456"],
        ],
    )

  def test_prepare_process_success(self):
    argv = [
        f"--process_main={__name__}.dummy_process_main",
        "--discovery_id=worker-0",
        "--discovery_port=8080",
        "--discovery_addrs=leader:8080",
        "--custom_flag=hello",
    ]
    prepared = distributed_main.prepare_process(argv)
    self.assertEqual(prepared.main_fn.__name__, dummy_process_main.__name__)
    self.assertEqual(prepared.context_args.discovery_id, "worker-0")
    self.assertEqual(prepared.context_args.discovery_port, 8080)
    self.assertEqual(prepared.context_args.discovery_addrs, "leader:8080")
    self.assertEqual(prepared.argv, ["--custom_flag=hello"])

  def test_prepare_process_invalid_main(self):
    argv = [f"--process_main={__name__}.nonexistent_fn"]
    with self.assertRaises(ValueError):
      distributed_main.prepare_process(argv)

  @mock.patch.object(context.ProcessContext, "prepare_env")
  @mock.patch.object(distributed_main, "import_symbol")
  def test_prepare_process_applies_framework_spec_before_import(
      self, mock_import_symbol, mock_prepare_env
  ):
    events: list[str] = []
    mock_prepare_env.side_effect = lambda target: events.append(
        f"prepare:{target}"
    )

    def _import(fqn: str):
      events.append(f"import:{fqn}")
      return dummy_process_main

    mock_import_symbol.side_effect = _import
    prepared = distributed_main.prepare_process([
        f"--process_main={__name__}.dummy_process_main",
        "--process_framework_spec=jax:gpu",
    ])
    self.assertIs(prepared.main_fn, dummy_process_main)
    self.assertEqual(
        events,
        [f"prepare:jax:gpu", f"import:{__name__}.dummy_process_main"],
    )
    mock_prepare_env.assert_called_once_with(execution_target.JAX_GPU)

  @mock.patch.object(distributed_main, "import_symbol")
  def test_main_single_process(self, mock_import_symbol):
    mock_executor = mock.MagicMock()
    mock_import_symbol.side_effect = lambda fqn: (
        mock_executor if "Executor" in fqn else dummy_process_main
    )

    argv = [
        "prog",
        "--process_executor=tunix.deployment.runtime.executor.LocalExecutor",
        f"--process_main={__name__}.dummy_process_main",
        "--custom_arg=abc",
    ]
    distributed_main.main(argv)
    mock_executor.return_value.run.assert_called_once()

  @mock.patch.object(distributed_main, "import_symbol")
  def test_main_multi_process(self, mock_import_symbol):
    mock_executor = mock.MagicMock()
    mock_import_symbol.side_effect = lambda fqn: (
        mock_executor if "Executor" in fqn else dummy_process_main
    )

    argv = [
        "prog",
        "--process_executor=tunix.deployment.runtime.executor.LocalExecutor",
        "--process",
        f"--process_main={__name__}.dummy_process_main",
        "--p=1",
        "--process",
        f"--process_main={__name__}.dummy_process_main",
        "--p=2",
    ]
    distributed_main.main(argv)
    self.assertEqual(mock_executor.return_value.run.call_count, 2)

  @parameterized.named_parameters(
      ("single_system_exit_zero", 1, SystemExit(0), None),
      ("single_system_exit_none", 1, SystemExit(None), None),
      ("single_system_exit_false", 1, SystemExit(False), None),
      ("single_system_exit_true", 1, SystemExit(True), 1),
      ("single_system_exit_nonzero_int", 1, SystemExit(2), 2),
      ("single_system_exit_str", 1, SystemExit("fatal"), 1),
      ("single_runtime_error", 1, RuntimeError("boom"), 1),
      ("single_keyboard_interrupt", 1, KeyboardInterrupt(), 1),
      ("multi_system_exit_zero", 2, SystemExit(0), 0),
      ("multi_system_exit_none", 2, SystemExit(None), 0),
      ("multi_system_exit_false", 2, SystemExit(False), 0),
      ("multi_system_exit_true", 2, SystemExit(True), 1),
      ("multi_system_exit_nonzero_int", 2, SystemExit(2), 2),
      ("multi_system_exit_str", 2, SystemExit("fatal"), 1),
      ("multi_runtime_error", 2, RuntimeError("worker boom"), 1),
  )
  def test_main_exit_and_exception_handling(
      self,
      num_processes: int,
      exc: BaseException,
      expected_code: int | None,
  ):
    run_side_effect = exc if num_processes == 1 else [exc, None]
    with (
        mock.patch.object(
            faulthandler, "dump_traceback"
        ) as mock_dump_traceback,
        mock.patch.object(logging, "shutdown") as mock_logging_shutdown,
        mock.patch.object(
            logging, "error", wraps=logging.error
        ) as mock_log_error,
        mock.patch.object(os, "_exit") as mock_os_exit,
    ):
      if expected_code is None:
        with self.assertRaises(type(exc)) as cm:
          _run_main_with_mock_executor(
              run_side_effect, num_processes=num_processes
          )
        self.assertIs(cm.exception, exc)
        mock_os_exit.assert_not_called()
        mock_dump_traceback.assert_not_called()
        mock_logging_shutdown.assert_not_called()
        mock_log_error.assert_not_called()
        return

      _run_main_with_mock_executor(run_side_effect, num_processes=num_processes)
      mock_os_exit.assert_called_once_with(expected_code)
      mock_logging_shutdown.assert_called_once_with()
      if expected_code != 0:
        mock_dump_traceback.assert_called_once_with(file=2, all_threads=True)
        mock_log_error.assert_called_once()
        self.assertIs(mock_log_error.call_args.kwargs["exc_info"], exc)
      else:
        mock_dump_traceback.assert_not_called()
        mock_log_error.assert_not_called()

  @parameterized.named_parameters(
      ("closed_stdout", "closed", "spy"),
      ("raising_stdout", "raises", "spy"),
      ("none_stdout", None, "spy"),
      ("none_stderr", "spy", None),
  )
  def test_exit_now_tolerates_closed_or_none_streams(
      self, stdout_kind: str | None, stderr_kind: str | None
  ):
    spies: list[mock.MagicMock] = []

    def _make_stream(kind: str | None) -> Any:
      if kind is None:
        return None
      if kind == "closed":
        buf = io.StringIO()
        buf.close()
        return buf
      if kind == "raises":
        bad = mock.MagicMock()
        bad.flush.side_effect = RuntimeError("flush boom")
        return bad
      spy = mock.MagicMock()
      spies.append(spy)
      return spy

    def _patch_streams_and_fail(main_fn, argv, context_args):
      del main_fn, argv, context_args
      sys.stdout = _make_stream(stdout_kind)
      sys.stderr = _make_stream(stderr_kind)
      raise RuntimeError("boom")

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    try:
      with (
          mock.patch.object(logging, "error"),
          mock.patch.object(logging, "shutdown"),
          mock.patch.object(
              faulthandler, "dump_traceback"
          ) as mock_dump_traceback,
          mock.patch.object(os, "_exit") as mock_os_exit,
      ):
        _run_main_with_mock_executor(_patch_streams_and_fail, num_processes=1)
    finally:
      sys.stdout, sys.stderr = orig_stdout, orig_stderr

    self.assertLen(spies, 1)
    spies[0].flush.assert_called_once_with()
    mock_dump_traceback.assert_called_once_with(file=2, all_threads=True)
    mock_os_exit.assert_called_once_with(1)

  @parameterized.named_parameters(
      (
          "watchdog_start_raises",
          "watchdog",
          RuntimeError("can't start new thread"),
          ["watchdog", "dump", "error", "shutdown", "flush"],
      ),
      (
          "dump_raises",
          "dump",
          OSError("bad fd"),
          ["watchdog", "dump", "error", "shutdown", "flush"],
      ),
      (
          "logging_error_raises",
          "error",
          RuntimeError("handler boom"),
          ["watchdog", "dump", "error", "shutdown", "flush"],
      ),
      (
          "logging_shutdown_raises",
          "shutdown",
          RuntimeError("shutdown boom"),
          ["watchdog", "dump", "error", "shutdown", "flush"],
      ),
      (
          "logging_shutdown_interrupted",
          "shutdown",
          KeyboardInterrupt(),
          ["watchdog", "dump", "error", "shutdown"],
      ),
  )
  def test_exit_now_isolates_diagnostic_and_flush_errors(
      self,
      failing_fn: str,
      step_exc: BaseException,
      expected_events: list[str],
  ):
    events: list[str] = []

    def _step(name: str):
      def _fn(*args, **kwargs):
        del args, kwargs
        events.append(name)
        if name == failing_fn:
          raise step_exc

      return _fn

    flush_spy = mock.MagicMock()
    flush_spy.flush.side_effect = _step("flush")
    with (
        mock.patch.object(
            threading.Timer, "start", side_effect=_step("watchdog")
        ),
        mock.patch.object(
            faulthandler, "dump_traceback", side_effect=_step("dump")
        ) as mock_dump_traceback,
        mock.patch.object(logging, "error", side_effect=_step("error")),
        mock.patch.object(logging, "shutdown", side_effect=_step("shutdown")),
        mock.patch.object(sys, "stdout", flush_spy),
        mock.patch.object(os, "_exit") as mock_os_exit,
    ):
      _run_main_with_mock_executor(RuntimeError("boom"), num_processes=1)
    mock_dump_traceback.assert_called_once_with(file=2, all_threads=True)
    self.assertEqual(events, expected_events)
    mock_os_exit.assert_called_once_with(1)

  def test_exit_now_watchdog_forces_exit_when_flush_blocks(self):
    watchdog_fired = threading.Event()
    watchdog_codes: list[int] = []
    fired_during_shutdown = False

    def _fake_os_exit(code: int) -> None:
      watchdog_codes.append(code)
      watchdog_fired.set()

    def _blocking_shutdown() -> None:
      nonlocal fired_during_shutdown
      fired_during_shutdown = watchdog_fired.wait(timeout=2.0)

    with (
        mock.patch.object(
            distributed_main, "_FORCE_EXIT_FLUSH_TIMEOUT_S", 0.05
        ),
        mock.patch.object(faulthandler, "dump_traceback"),
        mock.patch.object(logging, "error"),
        mock.patch.object(logging, "shutdown", side_effect=_blocking_shutdown),
        mock.patch.object(os, "_exit", side_effect=_fake_os_exit),
    ):
      _run_main_with_mock_executor(SystemExit(2), num_processes=1)
    self.assertTrue(fired_during_shutdown)
    self.assertEqual(watchdog_codes[0], 2)

  def test_single_process_exception_exits_promptly_with_hanging_thread(self):
    proc = self._run_in_subprocess("single_hanging_thread")
    self.assertEqual(
        proc.returncode,
        1,
        msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
    )
    self.assertIn("RuntimeError: simulated orchestrator crash", proc.stderr)
    self.assertIn("Current thread", proc.stderr)
    self.assertIn("buffered-nonroot-log", proc.stderr)
    self.assertIn("unflushed-stdout-marker", proc.stdout)

  def test_multi_process_exception_exits_promptly_with_blocked_peer(self):
    proc = self._run_in_subprocess("multi_blocked_peer")
    self.assertEqual(
        proc.returncode,
        1,
        msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
    )
    self.assertIn("RuntimeError: worker boom", proc.stderr)
    self.assertIn("Current thread", proc.stderr)


if __name__ == "__main__":
  if _scenario := os.environ.pop("_TUNIX_MAIN_TEST_SCENARIO", ""):
    _run_child_scenario(_scenario)
  else:
    absltest.main()
