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

"""Main entry point for distributed process execution.

Note that the "process" abstraction represents a logical distributed process
and does not map directly to an OS process; when multiple processes are
specified within a single invocation, they execute concurrently as OS threads
sharing the same `--process_executor`.

TODO: choose a dedicated name for "process" to avoid confusion. e.g. "LogicalProcess".

Usage Examples:
  1. Single "process" execution:
    ```shell
    python -m tunix.deployment.runtime.main \
        --process_main=basics.flag.main \
        --message="hello flag"
    ```

  2. Multi "process" execution separated by `--process`:
    ```shell
    python -m tunix.deployment.runtime.main \
        --process_executor=tunix.deployment.runtime.executor.LocalExecutor \
        --process \
            --process_main=basics.door.main \
            --discovery_id=door \
            --discovery_port=12345 \
        --process \
            --process_main=basics.knocker.main \
            --discovery_addrs=door:12345 \
            --say="open the door"
    ```
"""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import faulthandler
import importlib
import logging
import os
import sys
import threading
from typing import Any, Callable, Final, NoReturn

from tunix.deployment.runtime import context
from tunix.rl.common import execution_target


@dataclasses.dataclass(frozen=True)
class PreparedProcess:
  """Parsed configuration and entrypoint for a distributed process.

  Attributes:
    main_fn: Resolved callable entrypoint for the process.
    argv: Unrecognized command-line arguments forwarded to `main_fn`.
    context_args: Parsed runtime discovery and execution flags.
  """

  main_fn: Callable[..., Any]
  argv: list[str]
  context_args: argparse.Namespace


def import_symbol(fqn: str) -> Any:
  """Imports a symbol (class or function) from its fully qualified name.

  Args:
    fqn: Fully qualified dot-separated path to the symbol (e.g.
      'package.module.ClassName').

    Returns:
      The resolved symbol object.

    Raises:
      ValueError: If `fqn` does not contain a module path and symbol name.
      ModuleNotFoundError: If the module cannot be imported.
      AttributeError: If the symbol does not exist in the module.
  """
  if "." not in fqn:
    raise ValueError(f"invalid symbol path: {fqn}")
  module_path, *symbol_names = fqn.rsplit(".", maxsplit=1)
  symbol = importlib.import_module(module_path)
  for symbol_name in symbol_names:
    symbol = getattr(symbol, symbol_name)
  return symbol


def split_process_argv(argv: list[str]) -> list[list[str]]:
  """Splits command-line arguments into per-process slices separated by `--process`.

  Args:
    argv: List of command-line arguments after stripping the script path.

  Returns:
    A list of argument lists, where each entry corresponds to one process.
  """
  if "--process" not in argv:
    return [argv]

  slices: list[list[str]] = []
  current_slice: list[str] = []
  for token in argv:
    if token == "--process":
      if current_slice:
        slices.append(current_slice)
        current_slice = []
    else:
      current_slice.append(token)
  if current_slice:
    slices.append(current_slice)

  return slices


def prepare_process(argv: list[str]) -> PreparedProcess:
  """Parses discovery flags and imports the target entrypoint for a single process.

  Args:
    argv: Command-line arguments slice belonging to this process.

  Returns:
    A `PreparedProcess` containing the imported main function, application
    arguments, and parsed discovery context arguments.

  Raises:
    ValueError: If `--process_main` cannot be imported or resolved.
  """
  parser = argparse.ArgumentParser(
      description="process main", allow_abbrev=False, add_help=False
  )

  parser.add_argument(
      "--process_main",
      type=str,
      default="",
      help="Fully qualified name of the target main function to execute.",
  )
  parser.add_argument(
      "--discovery_id",
      type=str,
      default="",
      help="Id to identify the process. Id and port form a discovery address.",
  )
  parser.add_argument(
      "--discovery_port",
      type=int,
      default=0,
      help=(
          "Port of this process, that other processes register themselves to."
          " If non-zero, will run a service."
      ),
  )
  parser.add_argument(
      "--discovery_addrs",
      type=str,
      default="",
      help="Addresses of other processes, that this process registers to.",
  )
  parser.add_argument(
      "--process_framework_spec",
      type=str,
      default="",
      help=(
          "Optional '<framework>:<accelerator>' execution target prepared"
          " before importing --process_main."
      ),
  )

  context_args, process_argv = parser.parse_known_args(argv)
  if context_args.process_framework_spec:
    context.ProcessContext().prepare_env(
        execution_target.ExecutionTarget.parse(
            context_args.process_framework_spec
        )
    )

  try:
    process_main = import_symbol(context_args.process_main)
  except AttributeError as e:
    raise ValueError(
        f"Invalid --process_main={context_args.process_main}: {e}"
    ) from e

  return PreparedProcess(
      main_fn=process_main,
      argv=process_argv,
      context_args=context_args,
  )


_FORCE_EXIT_FLUSH_TIMEOUT_S: Final[float] = 5.0


def _exit_now(code: int, *, exc: BaseException | None = None) -> NoReturn:
  """Dumps thread stacks on failure, logs/flushes output, and calls `os._exit`."""
  # Bound thread-dump and flush calls so a held handler lock or blocked pipe
  # cannot hang exit indefinitely.
  watchdog = threading.Timer(_FORCE_EXIT_FLUSH_TIMEOUT_S, os._exit, (code,))
  watchdog.daemon = True
  try:
    # Still dump threads and flush logs if thread exhaustion prevents starting
    # the watchdog; `watchdog.cancel()` is a safe no-op on an unstarted Timer.
    with contextlib.suppress(RuntimeError):
      watchdog.start()
    if code:
      # Write to fd 2 directly so a None or non-fileno sys.stderr still dumps,
      # and dump before any logging call in case another thread holds a handler
      # lock. Isolate each diagnostic/flush step so one Exception does not skip
      # subsequent log or stream flushes, while BaseException (e.g. a second
      # KeyboardInterrupt) still aborts remaining flushes immediately.
      with contextlib.suppress(Exception):
        faulthandler.dump_traceback(file=2, all_threads=True)
      if exc is not None:
        with contextlib.suppress(Exception):
          logging.error(
              "Distributed process terminated abnormally; forcefully exiting"
              " with code %d.",
              code,
              exc_info=exc,
          )
    with contextlib.suppress(Exception):
      logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
      if stream is not None:
        with contextlib.suppress(Exception):
          stream.flush()
  except BaseException:  # pylint: disable=broad-except
    # Secondary interrupts during exit diagnostics must never bypass `os._exit`.
    pass
  finally:
    watchdog.cancel()
  os._exit(code)


def _run_processes(
    run_fn: Callable[[Callable[..., Any], list[str], argparse.Namespace], None],
    prepared_processes: list[PreparedProcess],
) -> None:
  """Runs prepared processes, forcing bounded exit on failure or peer exit."""
  try:
    if len(prepared_processes) == 1:
      prepared = prepared_processes[0]
      run_fn(prepared.main_fn, prepared.argv, prepared.context_args)
      return

    # Do not use `with ThreadPoolExecutor`: its __exit__ waits for all peer
    # threads, which hangs when one worker fails while peers remain blocked.
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=len(prepared_processes)
    )
    futures = [
        executor.submit(
            run_fn,
            prepared.main_fn,
            prepared.argv,
            prepared.context_args,
        )
        for prepared in prepared_processes
    ]
    for future in concurrent.futures.as_completed(futures):
      future.result()
    executor.shutdown(wait=True)
  except BaseException as e:  # pylint: disable=broad-except
    code = 1
    if isinstance(e, SystemExit):
      if e.code is None:
        code = 0
      elif isinstance(e.code, int):
        code = int(e.code)
    if not code and len(prepared_processes) == 1:
      # Preserve normal interpreter teardown (e.g. atexit handlers) on clean
      # single-process exit. Multi-process still calls os._exit(0) because
      # sibling worker threads may remain active.
      raise
    # Force exit so lingering non-daemon or peer threads cannot hang shutdown.
    _exit_now(code, exc=e)


def main(argv: list[str]) -> None:
  """Main entry point for distributed process runtime execution.

  Parses global executor settings, splits per-process argument slices delimited
  by `--process`, and executes the configured processes using the executor.

  Args:
    argv: System command-line arguments (`sys.argv`).
  """
  parser = argparse.ArgumentParser(
      description="distributed main", allow_abbrev=False, add_help=False
  )

  # The same executor is used for all processes started in one invocation.
  parser.add_argument(
      "--process_executor",
      type=str,
      default="tunix.deployment.runtime.executor.LocalExecutor",
      help="Fully qualified class name of the process executor implementation.",
  )

  main_args, processes_argv = parser.parse_known_args(argv)
  # Strip the first argument (program path), which should be hidden from processes.
  processes_argv = processes_argv[1:]

  process_executor = import_symbol(main_args.process_executor)()

  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s [%(filename)s:%(lineno)d] %(levelname)s %(message)s",
      force=True,
  )

  prepared_processes = [
      prepare_process(slice_argv)
      for slice_argv in split_process_argv(processes_argv)
  ]
  _run_processes(process_executor.run, prepared_processes)


if __name__ == "__main__":
  main(sys.argv)
