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

"""Runs a function as a multi-process JAX job on local CPU processes.

Multi-controller code (one JAX process per host) can be tested on one machine
by running every host as a local process with its own CPU devices, connected
through `jax.distributed` and gloo collectives:

  def _publish(process_id: int, scale: float) -> dict[str, Any]:
    ...  # Runs on every process, after `jax.distributed.initialize`.
    return {"ok": True}

  @absltest.skipIf(
      not multiprocess_test_utils.forkserver_available(),
      "multi-process tests need the forkserver start method",
  )
  class PublishTest(absltest.TestCase):

    def test_publish(self):
      results = multiprocess_test_utils.run_jax_processes(
          _publish, num_processes=2, num_cpu_devices=4, kwargs={"scale": 2.0}
      )
      ...  # One result per process, in process order.

The processes are started by `multiprocessing` through a fork server and get
the target by reference (pickle), so the test file is never run as a script
and no `PYTHONPATH` setup is needed: every process imports the target's module
with the test's own `sys.path`.
"""

from collections.abc import Callable, Mapping, Sequence
import io
import json
from multiprocessing import connection
from multiprocessing import process as mp_process
from multiprocessing import set_start_method
import os
import pickle
import socket
import sys
import tempfile
import time
import traceback
from typing import Any

import multiprocessing

# Proxy settings of the test environment must not apply to the connections of
# the processes to their coordinator on 127.0.0.1.
_PROXY_ENV_VARS = ("grpc_proxy", "http_proxy", "https_proxy", "no_proxy")
# How much of the end of every process's output a failure shows.
_LOG_TAIL_CHARS = 5000
# Attempts of a job whose coordinator port was taken between `_free_port` and
# the coordinator's bind, e.g. by another test under pytest-xdist.
_PORT_ATTEMPTS = 3
_PORT_IN_USE_ERRORS = (
    "Address already in use",
    "Failed to bind",
    "Failed to start RPC server",
    # When XLA's DistributedRuntimeService fails to bind an occupied port
    # (BuildAndStart() == nullptr), its HandleRPCsLoop thread can race and
    # abort here before "Failed to start RPC server" is logged.
    "grpc_server_request_registered_call",
)


class _CoordinatorPortInUse(AssertionError):
  """The coordinator of a job could not bind its port."""


def _forkserver_context():
  """Returns the forkserver multiprocessing context."""
  return multiprocessing.get_context("forkserver")


def forkserver_available() -> bool:
  """Whether `run_jax_processes` can start processes on this platform."""
  try:
    _forkserver_context()
  except ValueError:
    return False
  return True


def run_jax_processes(
    target: Callable[..., Any],
    *,
    num_processes: int = 2,
    num_cpu_devices: int = 1,
    kwargs: Mapping[str, Any] | None = None,
    timeout_s: float = 300.0,
) -> list[Any]:
  """Runs `target` on every process of a local multi-process JAX job.

  Every process is a fresh interpreter forked from a fork server. It inherits
  no JAX state from the test, and its environment variables are the ones the
  test process had when the fork server started. It sets JAX up with
  `num_cpu_devices` CPU devices and gloo collectives, joins the job with
  `jax.distributed.initialize` (coordinator on 127.0.0.1) and calls
  `target(process_id, **kwargs)`.

  The stdout and stderr of a process (native output included) go to a log
  file, and the end of every log is in the error when the job fails. When one
  process fails, the other processes are killed rather than left waiting for
  it in a collective, and so are all processes when the job runs out of time.

  Args:
    target: A module-level function, which every process imports by reference
      (not a lambda or a nested function). It is called as `target(process_id,
      **kwargs)` and returns a JSON-serializable value.
    num_processes: The number of processes.
    num_cpu_devices: The number of CPU devices of every process.
    kwargs: Picklable keyword arguments of `target`, the same on every process.
    timeout_s: The wall-clock budget of the whole job, in seconds.

  Returns:
    The return values of `target`, in process order.

  Raises:
    AssertionError: A process failed or the job timed out.
  """
  # Pickled here, so that a target that cannot be pickled fails in the test
  # rather than in every process.
  payload = pickle.dumps((target, dict(kwargs or {})))
  for _ in range(_PORT_ATTEMPTS - 1):
    try:
      return _run_job(payload, num_processes, num_cpu_devices, timeout_s)
    except _CoordinatorPortInUse:
      pass  # Another process took the port: retry on a new one.
  return _run_job(payload, num_processes, num_cpu_devices, timeout_s)


def _run_job(
    payload: bytes, num_processes: int, num_cpu_devices: int, timeout_s: float
) -> list[Any]:
  """One attempt of `run_jax_processes`, on a new coordinator port."""
  ctx = _forkserver_context()
  port = _free_port()
  with tempfile.TemporaryDirectory() as work_dir:
    processes = []
    timed_out = False
    try:
      for process_id in range(num_processes):
        process = ctx.Process(
            target=_process_main,
            args=(
                payload,
                process_id,
                num_processes,
                num_cpu_devices,
                port,
                work_dir,
            ),
            name=f"jax-process-{process_id}",
        )
        process.start()
        processes.append(process)
      timed_out = not _wait(processes, timeout_s)
    finally:
      for process in processes:
        if process.exitcode is None:
          # Not SIGTERM: JAX takes it as a preemption notice.
          process.kill()
        process.join()
    if timed_out or any(process.exitcode for process in processes):
      reason = f"timed out after {timeout_s:g}s" if timed_out else "failed"
      raw_logs = [_read_log(work_dir, i) for i in range(len(processes))]
      tails = [_format_log_tail(log) for log in raw_logs]
      logs = [
          f"--- process {process_id} (exit code {process.exitcode}) ---\n"
          + tail
          for process_id, (process, tail) in enumerate(zip(processes, tails))
      ]
      error = (
          _CoordinatorPortInUse
          if not timed_out
          and raw_logs
          and any(e in raw_logs[0] for e in _PORT_IN_USE_ERRORS)
          else AssertionError
      )
      raise error(
          f"{num_processes}-process JAX job {reason}:\n" + "\n".join(logs)
      )
    results = []
    for process_id in range(num_processes):
      with open(_result_path(work_dir, process_id), encoding="utf-8") as f:
        results.append(json.load(f))
    return results


def _wait(
    processes: Sequence[mp_process.BaseProcess], timeout_s: float
) -> bool:
  """Waits until every process exited or one failed; False on a timeout."""
  deadline = time.monotonic() + timeout_s
  while True:
    exit_codes = [process.exitcode for process in processes]
    # A failed process's peers may wait for it in a collective forever.
    if None not in exit_codes or any(exit_codes):
      return True
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      return False
    connection.wait(
        [p.sentinel for p in processes if p.exitcode is None], remaining
    )


def _process_main(
    payload: bytes,
    process_id: int,
    num_processes: int,
    num_cpu_devices: int,
    port: int,
    work_dir: str,
) -> None:
  """Runs one process of `run_jax_processes`, then exits it."""
  exit_code = 1
  try:
    _redirect_output(_log_path(work_dir, process_id))
    # As in a fresh interpreter, code that uses the default start method gets
    # the platform default rather than "forkserver".
    set_start_method(None, force=True)
    for name in list(os.environ):
      if name.lower() in _PROXY_ENV_VARS:
        del os.environ[name]
    # pylint: disable=g-import-not-at-top
    import jax
    from jax.experimental import multihost_utils
    # pylint: enable=g-import-not-at-top

    # Set explicitly, before any backend initialization: the environment
    # variables are the fork server's, not the test's.
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", num_cpu_devices)
    jax.config.update("jax_cpu_collectives_implementation", "gloo")
    address = f"127.0.0.1:{port}"
    jax.distributed.initialize(
        address,
        num_processes=num_processes,
        process_id=process_id,
        coordinator_bind_address=address,
    )
    # Unpickled only now: errors importing the module of `target` go to the
    # log, and the module may use JAX when it is imported.
    target, kwargs = pickle.loads(payload)
    result = target(process_id, **kwargs)
    with open(_result_path(work_dir, process_id), "w", encoding="utf-8") as f:
      json.dump(result, f)
    # Process 0 runs the coordinator: no process may exit before every
    # process has saved its result.
    with jax.transfer_guard("allow"):
      multihost_utils.sync_global_devices("run_jax_processes")
    exit_code = 0
  except BaseException:  # pylint: disable=broad-exception-caught
    traceback.print_exc()
  finally:
    for stream in (sys.stdout, sys.stderr):
      if stream is not None:
        stream.flush()
    # Skips the exit handlers: JAX's calls `jax.distributed.shutdown()`, which
    # waits for every process, and a failed one is gone.
    os._exit(exit_code)


def _redirect_output(path: str) -> None:
  """Sends stdout and stderr of this process, native writes too, to `path`."""
  for stream in (sys.stdout, sys.stderr):
    if stream is not None:
      stream.flush()
  fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
  os.dup2(fd, 1)
  os.dup2(fd, 2)
  os.close(fd)
  for stream in (sys.stdout, sys.stderr):
    # So that the output of a killed process is in the log.
    if isinstance(stream, io.TextIOWrapper):
      stream.reconfigure(line_buffering=True)


def _free_port() -> int:
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


def _log_path(work_dir: str, process_id: int) -> str:
  return os.path.join(work_dir, f"process{process_id}.log")


def _result_path(work_dir: str, process_id: int) -> str:
  return os.path.join(work_dir, f"process{process_id}.json")


def _read_log(work_dir: str, process_id: int) -> str:
  try:
    with open(
        _log_path(work_dir, process_id), encoding="utf-8", errors="replace"
    ) as f:
      return f.read()
  except FileNotFoundError:
    return ""


def _format_log_tail(log: str) -> str:
  if len(log) > _LOG_TAIL_CHARS:
    return "..." + log[-_LOG_TAIL_CHARS:]
  return log or "(no output)"
