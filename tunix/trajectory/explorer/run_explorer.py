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

"""Entry point for the Trajectory Explorer CLI.

`launch_cli()` runs the subcommands (`commands/`) with the schema diagnostics
its caller passes; both depend on no particular trajectory schema. Run as a
program (`trajectory-explore`), this module passes `TunixDiagnostics`, the only
Tunix-specific part of the CLI. The statistics come from the schema-agnostic
`diagnostics` library (`stats`, `schema_diagnostics`, `formatting`), which has
no CLI dependencies.
"""

from collections.abc import Sequence
import dataclasses
import functools
import io
import os
import select
import sys
from typing import Any, TextIO
from absl import app
from absl import flags
from etils import epath
import pydantic
import simple_parsing
from tunix.trajectory import client as trajectory_client
from tunix.trajectory.explorer import commands
from tunix.trajectory.explorer.commands import base
from tunix.trajectory.explorer.commands import ping
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

_PROGRAM_NAME = "trajectory-explore"

# How many files the CLI reads at once. It mostly waits for remote files, so
# this is higher than the default of the file store, which training jobs also
# use.
_MAX_READ_WORKERS = 128


@dataclasses.dataclass(frozen=True, kw_only=True)
class FileTrajectoryStoreConfig:
  """Configuration for the file-backed TrajectoryStore."""

  root_dir: str = simple_parsing.field(
      default="",
      help=(
          "Root directory of a 'file' store (supports local paths and gs://"
          " URLs)."
      ),
  )
  run_id: str = simple_parsing.field(
      default="",
      help="Run to read. Required by the 'file' backend.",
  )

  def build_store_config(self) -> dict[str, Any]:
    """Validates the run directory and returns the `from_config` dict.

    Returns:
      A `TrajectoryStore.from_config` dict for the file backend.

    Raises:
      ValueError: If the target run directory does not exist.
    """
    root_dir = _resolve_root_dir(self.root_dir)
    if root_dir and self.run_id:
      run_path = epath.Path(root_dir) / self.run_id
      if not run_path.exists():
        raise ValueError(f"Run directory does not exist: {run_path}")
    return {
        "backend": "file",
        "root_dir": root_dir,
        "run_id": self.run_id,
        "max_read_workers": _MAX_READ_WORKERS,
    }


def _resolve_root_dir(root_dir: str) -> str:
  """Returns `root_dir` as seen from where the user called the CLI.

  `bazel run` starts the program in its runfiles directory, and passes the
  directory it was called from in `BUILD_WORKING_DIRECTORY`: a relative local
  path is relative to that directory. Anything else is returned as it is.

  Args:
    root_dir: The `--root_dir` flag.
  """
  working_directory = os.environ.get("BUILD_WORKING_DIRECTORY")
  if (
      not working_directory
      or not root_dir
      or "://" in root_dir
      or os.path.isabs(root_dir)
  ):
    return root_dir
  return os.path.join(working_directory, root_dir)


@dataclasses.dataclass(frozen=True, kw_only=True)
class InMemoryTrajectoryStoreConfig:
  """Configuration for the in-memory TrajectoryStore."""

  def build_store_config(self) -> dict[str, Any]:
    """Returns the `from_config` dict for the in-memory backend."""
    return {
        "backend": "memory",
    }


StoreConfig = FileTrajectoryStoreConfig | InMemoryTrajectoryStoreConfig


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExplorerConfig:
  """Global flags and subcommand selection."""

  # The in-memory store of a CLI process is always empty, so it is not the
  # default: a call that forgot the run flags would look like an empty run.
  store: StoreConfig = simple_parsing.subgroups(
      {
          "file": FileTrajectoryStoreConfig,
          "memory": InMemoryTrajectoryStoreConfig,
      },
      default="file",
      help="Trajectory Store backend to read from.",
  )
  json: bool = simple_parsing.field(
      default=False,
      action="store_true",
      help="Output machine-readable JSON.",
  )
  cmd: base.BaseCommand = simple_parsing.subparsers(
      commands.COMMAND_REGISTRY,
      default_factory=ping.PingCommand,
  )


def make_parser() -> simple_parsing.ArgumentParser:
  """Creates the configured simple_parsing ArgumentParser.

  Returns:
    The configured ArgumentParser instance.
  """
  parser = simple_parsing.ArgumentParser(
      prog=_PROGRAM_NAME, description="Trajectory Explorer CLI"
  )
  parser.add_arguments(ExplorerConfig, dest="config")
  return parser


def parse_args(argv: Sequence[str] | None = None) -> ExplorerConfig:
  """Parses command-line arguments into an ExplorerConfig instance.

  Args:
    argv: Optional sequence of command-line arguments.

  Returns:
    An instance of ExplorerConfig containing parsed options and subcommand.
  """
  parser = make_parser()
  args = parser.parse_args(argv)
  return args.config


def get_reader(
    config: ExplorerConfig,
) -> trajectory_client.TrajectoryStore[Any]:
  """Opens the store described by the parsed flags.

  Args:
    config: Parsed CLI configuration.

  Returns:
    The constructed TrajectoryStore instance.

  Raises:
    ValueError: If the selected backend is missing a flag it requires or the
      target run directory does not exist.
  """
  backend_config = config.store.build_store_config()
  trajectory_store = trajectory_client.TrajectoryStore.from_config(
      backend_config
  )
  if trajectory_store is None:
    raise ValueError(f"Store config {backend_config} built no store.")
  return trajectory_store


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
) -> int:
  """Parses arguments and executes the selected subcommand.

  Args:
    argv: Optional sequence of command-line arguments.
    diagnostics: Schema diagnostics for the subcommand to compute and render.

  Returns:
    Process exit code: 0 on success, 1 if the store holds a record that cannot
    be read, 2 for a bad combination of flags, and whatever the subcommand
    returns otherwise.
  """
  config = parse_args(argv)
  try:
    reader = get_reader(config)
  except ValueError as error:
    # argparse exits 2 for a flag it can reject on its own; a flag combination
    # only the backend can reject should look no different to the user.
    print(f"{_PROGRAM_NAME}: error: {error}", file=sys.stderr)
    return 2
  try:
    return config.cmd.execute(
        reader, output_json=config.json, diagnostics=diagnostics
    )
  except pydantic.ValidationError as error:
    # A record that no read of the store can recover, such as truncated
    # metadata: the subcommands already read around what the store tolerates.
    first_error = error.errors()[0]
    reason = first_error["msg"]
    if first_error["loc"]:
      # Where in the record, such as `agent.name`.
      reason = f"{'.'.join(map(str, first_error['loc']))}: {reason}"
    print(
        f"{_PROGRAM_NAME}: error: unreadable {error.title} in the store:"
        f" {reason}",
        file=sys.stderr,
    )
    return 1
  finally:
    reader.close()


def _flags_parser(argv: Sequence[str]) -> Sequence[str]:
  """Pre-parses absl flags without failing on simple_parsing CLI arguments."""
  flags.FLAGS(argv[:1])
  return argv


def _fileno(stream: TextIO) -> int | None:
  """Returns `stream`'s OS file descriptor, or None if it has none."""
  try:
    return stream.fileno()
  except (AttributeError, io.UnsupportedOperation, ValueError):
    return None


def _is_broken_pipe_fd(fd: int) -> bool:
  """Returns whether `fd` reports a closed peer (`POLLERR` or `POLLHUP`)."""
  try:
    poller = select.poll()
  except AttributeError:
    return True
  poller.register(fd, select.POLLOUT)
  return any(
      event & (select.POLLERR | select.POLLHUP) for _, event in poller.poll(0)
  )


def _stdout_reader_is_gone() -> bool:
  """Returns whether the reader of stdout has stopped reading."""
  stdout_fd = _fileno(sys.stdout)
  return stdout_fd is not None and _is_broken_pipe_fd(stdout_fd)


def _redirect_broken_pipes_to_devnull() -> None:
  """Redirects stdout and stderr to `os.devnull` if their reader is gone.

  This keeps exit quiet, even when stderr shares the pipe of stdout (`2>&1`).
  Where `select.poll` is missing, as on Windows, both are redirected.
  """
  for stream in (sys.stdout, sys.stderr):
    fd = _fileno(stream)
    if fd is not None and _is_broken_pipe_fd(fd):
      devnull = os.open(os.devnull, os.O_WRONLY)
      try:
        os.dup2(devnull, fd)
      finally:
        os.close(devnull)


def main(
    argv: Sequence[str],
    *,
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics],
) -> None:
  """Main entry point when executed via absl.app.run.

  Exits quietly, with code 0 (or the subcommand's exit code if it already
  returned), if the reader of stdout stops reading, as `head` does once it has
  read enough.

  Args:
    argv: Command-line arguments passed by absl.app.run.
    diagnostics: Schema diagnostics for the subcommand to compute and render.
  """
  exit_code: int | str | None = 0
  try:
    exit_code = run_cli(argv[1:], diagnostics=diagnostics)
  except SystemExit as exc:
    exit_code = exc.code
  except BrokenPipeError:
    if not _stdout_reader_is_gone():
      raise
    _redirect_broken_pipes_to_devnull()
    sys.exit(exit_code)
  try:
    sys.stdout.flush()
  except BrokenPipeError:
    _redirect_broken_pipes_to_devnull()
    sys.exit(exit_code)
  try:
    sys.stderr.flush()
  except BrokenPipeError:
    if not _stdout_reader_is_gone():
      raise
    _redirect_broken_pipes_to_devnull()
  sys.exit(exit_code)


def launch_cli(
    diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
) -> None:
  """Launches the CLI via absl.app.run with custom flags parser.

  Args:
    diagnostics: Schema diagnostics for subcommands to compute and render. An
      entry point passes the diagnostics of the schemas its users store; with
      none, subcommands report only the statistics every schema shares.
  """
  app.run(
      functools.partial(main, diagnostics=diagnostics),
      flags_parser=_flags_parser,
  )


if __name__ == "__main__":
  launch_cli(diagnostics=(tunix_diagnostics.TunixDiagnostics(),))
