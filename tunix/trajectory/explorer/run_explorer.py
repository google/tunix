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
import urllib.parse
from absl import app
from absl import flags
import pydantic
import simple_parsing
import sqlalchemy as sa
from tunix.trajectory import store
from tunix.trajectory.explorer import commands
from tunix.trajectory.explorer.commands import base
from tunix.trajectory.explorer.commands import ping
from tunix.trajectory.explorer.diagnostics import schema_diagnostics
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

_PROGRAM_NAME = "trajectory-explore"

# Strings the SQLite driver reads as true for the `uri` query option.
_TRUE_QUERY_VALUES = frozenset({"true", "yes", "on", "y", "t", "1"})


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
    """Returns the `from_config` dict for the file backend."""
    root_dir = _resolve_local_path(self.root_dir)
    return {
        "backend": "file",
        "root_dir": root_dir,
        "run_id": self.run_id,
    }


def _resolve_local_path(path: str) -> str:
  """Returns `path` as seen from where the user called the CLI.

  `bazel run` starts the program in its runfiles directory, and passes the
  directory it was called from in `BUILD_WORKING_DIRECTORY`: a relative local
  path is relative to that directory. Anything else is returned as it is.

  Args:
    path: A path from a flag, such as `--root_dir` or the SQLite file of
      `--db_url`.
  """
  working_directory = os.environ.get("BUILD_WORKING_DIRECTORY")
  if (
      not working_directory
      or not path
      or "://" in path
      or os.path.isabs(path)
  ):
    return path
  return os.path.join(working_directory, path)


@dataclasses.dataclass(frozen=True, kw_only=True)
class InMemoryTrajectoryStoreConfig:
  """Configuration for the in-memory TrajectoryStore."""

  def build_store_config(self) -> dict[str, Any]:
    """Returns the `from_config` dict for the in-memory backend."""
    return {
        "backend": "memory",
    }


@dataclasses.dataclass(frozen=True, kw_only=True)
class SqlTrajectoryStoreConfig:
  """Configuration for the SQL-backed TrajectoryStore."""

  db_url: str = simple_parsing.field(
      default="",
      help=(
          "Database connection URL (e.g."
          " 'sqlite:///file:/tmp/store.db?mode=ro&uri=true', which opens a"
          " SQLite file read-only, or"
          " 'postgresql+psycopg2://reader@127.0.0.1:5432/trajectories')."
          " Required by the 'sql' backend. Prefer PGPASSWORD or ~/.pgpass"
          " over embedding a password in the URL."
      ),
  )
  run_id: str = simple_parsing.field(
      default="",
      help="Run to read. Required by the 'sql' backend.",
  )

  def build_store_config(self) -> dict[str, Any]:
    """Returns the `from_config` dict for the SQL backend.

    A relative SQLite path is resolved as `--root_dir` is, and schema
    auto-initialization is disabled, so reading the store creates no tables.

    Returns:
      A `TrajectoryStore.from_config` dict for the SQL backend.

    Raises:
      ValueError: If `db_url` names a local SQLite file that does not exist,
        where connecting would create an empty database, or sets a SQLite
        URI option that the driver would ignore or misread: `uri=true` on a
        database that is not a `file:` URI, `mode` without `uri=true`, or a
        repeated `uri` or `mode`.
    """
    db_url = self.db_url
    try:
      url = sa.make_url(db_url)
    except (sa.exc.ArgumentError, ValueError):
      # `from_config` rejects the URL with an error that omits its password.
      url = None
    if url is not None:
      resolved_url, db_path = _resolve_sqlite_file(url)
      if resolved_url != url:
        db_url = resolved_url.render_as_string(hide_password=False)
      # Without a run ID, `from_config` reports the missing `--run_id` instead.
      if db_path is not None and self.run_id and not os.path.exists(db_path):
        raise ValueError(f"SQLite database file does not exist: {db_path}")
    return {
        "backend": "sql",
        "db_url": db_url,
        "run_id": self.run_id,
        "auto_init": False,
    }


def _resolve_sqlite_file(url: sa.URL) -> tuple[sa.URL, str | None]:
  """Resolves a relative SQLite path in `url`, and returns the file it opens.

  Reads the URL as `db_engine` and the SQLite driver do: a `:memory:` database
  opens no file, and with `uri=true`, a `file:` database is a percent-encoded
  URI that a `mode=memory` option keeps in memory. A relative path is resolved
  as `--root_dir` is. Any other URL, such as a non-SQLite one or one with a
  host, which the SQLite driver rejects, is returned unchanged.

  Args:
    url: A parsed database URL.

  Returns:
    `url` with any relative SQLite path resolved, and the local file it opens,
    or None if it opens no local file.

  Raises:
    ValueError: If `uri=true` is set on a database that is not a `file:` URI,
      which SQLite would open as a plain file name with the other query
      options appended to it, if `mode` is set without `uri=true`, which the
      driver ignores, or if `uri` or `mode` is repeated, which SQLAlchemy
      reads as a tuple.
  """
  if (
      url.get_backend_name() != "sqlite"
      or url.username
      or url.password
      or url.host
      or url.port
  ):
    return url, None
  database = url.database or ""
  if database in ("", ":memory:"):
    return url, None
  if any(isinstance(url.query.get(key), tuple) for key in ("uri", "mode")):
    raise ValueError("Pass the SQLite uri and mode options at most once.")
  uri_option = str(url.query.get("uri", "")).strip().lower()
  is_uri = uri_option in _TRUE_QUERY_VALUES
  if is_uri and not database.startswith("file:"):
    raise ValueError(
        "With uri=true, the SQLite database must be a file: URI, such as"
        " 'sqlite:///file:/tmp/store.db?mode=ro&uri=true'."
    )
  if not is_uri and "mode" in url.query:
    # Without `uri=true`, `mode=memory` would still create the file, and
    # `mode=ro` would still open it read-write.
    raise ValueError(
        "The SQLite mode option needs uri=true and a file: URI, such as"
        " 'sqlite:///file:/tmp/store.db?mode=ro&uri=true'."
    )
  if is_uri and url.query.get("mode") == "memory":
    return url, None
  path = _sqlite_uri_path(database) if is_uri else database
  if path is None or path in ("", ":memory:"):
    return url, None
  resolved_path = _resolve_local_path(path)
  if resolved_path != path:
    database = (
        f"file:{urllib.parse.quote(resolved_path)}" if is_uri else resolved_path
    )
    url = url.set(database=database)
  return url, resolved_path


def _sqlite_uri_path(uri: str) -> str | None:
  """Returns the local path a SQLite `file:` URI names, or None if none.

  SQLite accepts an empty or `localhost` authority, as in `file:///tmp/x.db` or
  `file://localhost/tmp/x.db`, rejects any other, and percent-decodes the path.

  Args:
    uri: The database of a SQLite URL with `uri=true`, starting with `file:`.
  """
  parts = urllib.parse.urlsplit(uri)
  if parts.netloc not in ("", "localhost"):
    return None
  return urllib.parse.unquote(parts.path)


StoreConfig = (
    FileTrajectoryStoreConfig
    | InMemoryTrajectoryStoreConfig
    | SqlTrajectoryStoreConfig
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExplorerConfig:
  """Global flags and subcommand selection."""

  # The in-memory store of a CLI process is always empty, so it is not the
  # default: a call that forgot the run flags would look like an empty run.
  store: StoreConfig = simple_parsing.subgroups(
      {
          "file": FileTrajectoryStoreConfig,
          "memory": InMemoryTrajectoryStoreConfig,
          "sql": SqlTrajectoryStoreConfig,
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


def get_reader(config: ExplorerConfig) -> store.TrajectoryStore[Any]:
  """Opens the store described by the parsed flags.

  Args:
    config: Parsed CLI configuration.

  Returns:
    The constructed TrajectoryStore instance.

  Raises:
    ValueError: If the selected backend is missing a flag it requires, the
      SQLite database file does not exist, or the store has no such run.
    sqlalchemy.exc.SQLAlchemyError: If the SQL backend cannot parse `--db_url`,
      load its driver, or query the database.
  """
  backend_config = config.store.build_store_config()
  trajectory_store = store.TrajectoryStore.from_config(backend_config)
  if trajectory_store is None:
    raise ValueError(
        f"Store config for backend {backend_config['backend']!r} built no"
        " store."
    )
  try:
    # Reads of a run that was never written return nothing, so a mistyped run
    # ID would otherwise look like an empty run.
    if not trajectory_store.run_exists():
      raise ValueError(
          f"Run does not exist: {trajectory_store.to_redacted_config()}"
      )
  except BaseException:
    trajectory_store.close()
    raise
  return trajectory_store


def _format_sql_error(error: sa.exc.SQLAlchemyError) -> str:
  """Returns a concise single-line summary of a SQLAlchemy error."""
  if isinstance(error, sa.exc.DBAPIError) and error.orig is not None:
    detail = str(error.orig)
  else:
    detail = str(error)
  lines = detail.splitlines()
  return lines[0] if lines else type(error).__name__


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
    be read or a database query fails mid-command, 2 for a bad flag or
    combination of flags (including a run or SQLite file that does not exist,
    or a database that cannot be opened), and whatever the subcommand returns
    otherwise.
  """
  config = parse_args(argv)
  try:
    reader = get_reader(config)
  except ValueError as error:
    # argparse exits 2 for a flag it can reject on its own; a flag combination
    # only the backend can reject should look no different to the user.
    print(f"{_PROGRAM_NAME}: error: {error}", file=sys.stderr)
    return 2
  except sa.exc.SQLAlchemyError as error:
    # Likewise for a database URL the driver rejects or cannot open.
    print(
        f"{_PROGRAM_NAME}: error: {_format_sql_error(error)}", file=sys.stderr
    )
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
  except sa.exc.SQLAlchemyError as error:
    print(
        f"{_PROGRAM_NAME}: error: database error: {_format_sql_error(error)}",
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
