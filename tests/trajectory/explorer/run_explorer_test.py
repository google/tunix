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

"""Unit tests for the Trajectory Explorer CLI entry point."""

import contextlib
import io
import json
import os
import socket
from unittest import mock
import urllib.parse
import warnings
from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import sqlalchemy as sa
from tunix.trajectory import file_store
from tunix.trajectory import in_memory_store
from tunix.trajectory import sql_store
from tunix.trajectory import store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_testing
from tunix.trajectory.explorer import run_explorer
from tunix.trajectory.explorer.commands import find
from tunix.trajectory.explorer.commands import ping
from tunix.trajectory.explorer.commands import show
from tunix.trajectory.explorer.commands import summary
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics


def _parse_cmd(cmd: str = "") -> run_explorer.ExplorerConfig:
  """Parses a command string into an ExplorerConfig instance.

  Args:
    cmd: Optional CLI arguments string (e.g. '--json ping').

  Returns:
    Parsed ExplorerConfig dataclass instance.
  """
  argv = cmd.split(" ") if cmd else []
  return run_explorer.parse_args(argv)


def _file_store_config(root_dir: str) -> dict[str, str]:
  """Returns the config of the file store run `my_run` under `root_dir`."""
  return {"backend": "file", "root_dir": root_dir, "run_id": "my_run"}


def _sql_store_config(db_url: str) -> dict[str, str]:
  """Returns the config of the SQL store run `my_run` at `db_url`."""
  return {"backend": "sql", "db_url": db_url, "run_id": "my_run"}


def _write_run(
    store_config: dict[str, str],
    *trajectories: trajectory_lib.Trajectory,
    metrics: dict[str, trajectory_lib.TrajectoryMetrics] | None = None,
) -> None:
  """Writes `trajectories` and `metrics` to the store `store_config` selects.

  Args:
    store_config: The `TrajectoryStore.from_config` dict of the store.
    *trajectories: The trajectories to write.
    metrics: The metrics to write, by trajectory ID.
  """
  writer = store.TrajectoryStore.from_config(store_config)
  assert writer is not None
  for trajectory in trajectories:
    for step in trajectory.steps:
      writer.add_step(step, trajectory.get_metadata())
  if metrics is not None:
    for trajectory_id, trajectory_metrics in metrics.items():
      writer.update_metrics(trajectory_id, trajectory_metrics)
  writer.close()


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
  """Runs the CLI on `argv`; returns its exit code, stdout and stderr."""
  stdout = io.StringIO()
  stderr = io.StringIO()
  with (
      warnings.catch_warnings(),
      contextlib.redirect_stdout(stdout),
      contextlib.redirect_stderr(stderr),
  ):
    # Under test, Python prints to stderr the deprecation warnings that the
    # argument parser triggers in the standard library, and the resource
    # warnings of database connections left to the garbage collector, such as
    # one SQLAlchemy does not close when opening a corrupt SQLite file fails.
    warnings.simplefilter("ignore", DeprecationWarning)
    warnings.simplefilter("ignore", ResourceWarning)
    exit_code = run_explorer.run_cli(
        argv, diagnostics=(tunix_diagnostics.TunixDiagnostics(),)
    )
  return exit_code, stdout.getvalue(), stderr.getvalue()


class ParseArgsTest(absltest.TestCase):

  def test_defaults_to_the_file_store(self) -> None:
    config = _parse_cmd()
    self.assertIsInstance(config.store, run_explorer.FileTrajectoryStoreConfig)
    self.assertFalse(config.json)
    self.assertIsInstance(config.cmd, ping.PingCommand)

  def test_help_lists_the_flags_that_select_a_run(self) -> None:
    stdout = io.StringIO()
    with (
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
    ):
      _parse_cmd("--help")
    self.assertEqual(cm.exception.code, 0)
    self.assertIn("--root_dir", stdout.getvalue())
    self.assertIn("--run_id", stdout.getvalue())

  def test_json_flag(self) -> None:
    config = _parse_cmd("--json")
    self.assertTrue(config.json)

  def test_file_store_flags(self) -> None:
    for raw_cmd in (
        "--store file --root_dir /tmp/trajectories --run_id r",
        "--root_dir /tmp/trajectories --run_id r",
    ):
      with self.subTest(raw_cmd=raw_cmd):
        config = _parse_cmd(raw_cmd)
        self.assertIsInstance(
            config.store, run_explorer.FileTrajectoryStoreConfig
        )
        assert isinstance(config.store, run_explorer.FileTrajectoryStoreConfig)
        self.assertEqual(config.store.root_dir, "/tmp/trajectories")
        self.assertEqual(config.store.run_id, "r")

  def test_sql_store_flags(self) -> None:
    config = _parse_cmd(
        "--store sql --db_url sqlite:////tmp/store.db --run_id r"
    )
    self.assertIsInstance(config.store, run_explorer.SqlTrajectoryStoreConfig)
    assert isinstance(config.store, run_explorer.SqlTrajectoryStoreConfig)
    self.assertEqual(config.store.db_url, "sqlite:////tmp/store.db")
    self.assertEqual(config.store.run_id, "r")

  def test_subcommand_ping(self) -> None:
    config = _parse_cmd("ping")
    self.assertIsInstance(config.cmd, ping.PingCommand)

  def test_subcommand_summary(self) -> None:
    config = _parse_cmd("summary")
    self.assertIsInstance(config.cmd, summary.SummaryCommand)

  def test_subcommand_summary_with_limit(self) -> None:
    config = _parse_cmd("summary --limit 5")
    self.assertEqual(config.cmd, summary.SummaryCommand(limit=5))

  def test_subcommand_summary_with_trajectory_table(self) -> None:
    config = _parse_cmd("summary --show_trajectory_table")
    self.assertEqual(
        config.cmd, summary.SummaryCommand(show_trajectory_table=True)
    )

  def test_subcommand_show_with_its_own_flags(self) -> None:
    config = _parse_cmd("show --trajectory_id t1 --max_chars 0")
    self.assertEqual(
        config.cmd, show.ShowCommand(trajectory_id=["t1"], max_chars=0)
    )

  def test_subcommand_show_with_the_group(self) -> None:
    config = _parse_cmd("show --trajectory_id t1 --show_group")
    self.assertEqual(
        config.cmd, show.ShowCommand(trajectory_id=["t1"], show_group=True)
    )

  def test_subcommand_show_with_multiple_trajectory_ids(self) -> None:
    config = _parse_cmd("show --trajectory_id t1 t2 t3")
    self.assertEqual(
        config.cmd, show.ShowCommand(trajectory_id=["t1", "t2", "t3"])
    )

  def test_subcommand_show_with_comma_separated_trajectory_ids(self) -> None:
    for raw_cmd in (
        "show --trajectory_id t1,t2,t3",
        "show --trajectory_id=t1,t2,t3",
        "show --trajectory_id t1, t2, t3",
    ):
      with self.subTest(raw_cmd=raw_cmd):
        config = _parse_cmd(raw_cmd)
        self.assertEqual(
            config.cmd, show.ShowCommand(trajectory_id=["t1", "t2", "t3"])
        )

  def test_subcommand_show_requires_a_trajectory_id(self) -> None:
    with self.assertRaises(SystemExit) as cm:
      with contextlib.redirect_stderr(io.StringIO()):
        _parse_cmd("show")
    self.assertEqual(cm.exception.code, 2)

  def test_subcommand_show_rejects_empty_trajectory_id_flag(self) -> None:
    with self.assertRaises(SystemExit) as cm:
      with contextlib.redirect_stderr(io.StringIO()):
        _parse_cmd("show --trajectory_id")
    self.assertEqual(cm.exception.code, 2)

  def test_subcommand_find_lists_every_trajectory_by_default(self) -> None:
    config = _parse_cmd("find")
    self.assertEqual(config.cmd, find.FindCommand(where=[]))

  def test_subcommand_find_with_repeated_where_flags(self) -> None:
    for raw_cmd in (
        "find --where a=1 b=2",
        "find --where a=1 --where b=2",
        "find --where=a=1 --where b=2",
    ):
      with self.subTest(raw_cmd=raw_cmd):
        config = _parse_cmd(raw_cmd)
        self.assertEqual(config.cmd, find.FindCommand(where=["a=1", "b=2"]))

  def test_subcommand_find_rejects_empty_where_flag(self) -> None:
    with self.assertRaises(SystemExit) as cm:
      with contextlib.redirect_stderr(io.StringIO()):
        _parse_cmd("find --where")
    self.assertEqual(cm.exception.code, 2)

  def test_global_flags_compose_with_a_subcommand(self) -> None:
    config = _parse_cmd("--store file --root_dir /tmp/t --run_id r ping")
    self.assertIsInstance(config.store, run_explorer.FileTrajectoryStoreConfig)
    assert isinstance(config.store, run_explorer.FileTrajectoryStoreConfig)
    self.assertEqual(config.store.run_id, "r")
    self.assertIsInstance(config.cmd, ping.PingCommand)


class GetReaderTest(absltest.TestCase):

  def test_memory_store_starts_empty(self) -> None:
    reader = run_explorer.get_reader(_parse_cmd("--store memory"))

    self.assertIsInstance(reader, in_memory_store.InMemoryTrajectoryStore)
    self.assertEmpty(reader.get_trajectories_metadata())

  def test_file_store_opens_the_named_run(self) -> None:
    root_dir = self.create_tempdir().full_path
    (epath.Path(root_dir) / "my_run").mkdir()

    reader = run_explorer.get_reader(
        _parse_cmd(f"--store file --root_dir {root_dir} --run_id my_run")
    )
    self.addCleanup(reader.close)

    self.assertIsInstance(reader, file_store.FileTrajectoryStore)

  def test_file_store_fails_fast_when_the_run_does_not_exist(self) -> None:
    root_dir = self.create_tempdir().full_path

    with self.assertRaisesRegex(ValueError, "Run does not exist"):
      run_explorer.get_reader(
          _parse_cmd(f"--store file --root_dir {root_dir} --run_id nonexistent")
      )
    self.assertFalse((epath.Path(root_dir) / "nonexistent").exists())

  def test_file_store_requires_a_root_dir(self) -> None:
    with self.assertRaisesRegex(ValueError, "root_dir"):
      run_explorer.get_reader(_parse_cmd("--store file --run_id my_run"))

  def test_file_store_requires_a_run_id(self) -> None:
    with self.assertRaisesRegex(ValueError, "run_id"):
      run_explorer.get_reader(
          _parse_cmd("--store file --root_dir /tmp/trajectories")
      )

  def test_file_store_opens_a_run_relative_to_the_bazel_working_directory(
      self,
  ) -> None:
    # `bazel run` starts the program in its runfiles directory, and passes the
    # directory it was called from in BUILD_WORKING_DIRECTORY.
    workspace = self.create_tempdir().full_path
    (epath.Path(workspace) / "runs" / "my_run").mkdir(parents=True)

    with mock.patch.dict(os.environ, {"BUILD_WORKING_DIRECTORY": workspace}):
      reader = run_explorer.get_reader(
          _parse_cmd("--store file --root_dir runs --run_id my_run")
      )
    self.addCleanup(reader.close)

    self.assertIsInstance(reader, file_store.FileTrajectoryStore)
    assert isinstance(reader, file_store.FileTrajectoryStore)
    self.assertEqual(reader.root_dir, epath.Path(workspace) / "runs" / "my_run")

  def test_file_store_still_requires_a_root_dir_under_bazel_run(self) -> None:
    with mock.patch.dict(os.environ, {"BUILD_WORKING_DIRECTORY": "/workspace"}):
      with self.assertRaisesRegex(ValueError, "root_dir"):
        run_explorer.get_reader(_parse_cmd("--store file --run_id my_run"))

  def test_file_store_keeps_an_absolute_root_dir_or_a_url_under_bazel_run(
      self,
  ) -> None:
    for root_dir in ("/data/runs", "gs://bucket/runs"):
      with self.subTest(root_dir=root_dir):
        config = _parse_cmd(f"--store file --root_dir {root_dir}")
        with mock.patch.dict(
            os.environ, {"BUILD_WORKING_DIRECTORY": "/workspace"}
        ):
          store_config = config.store.build_store_config()
        self.assertEqual(store_config["root_dir"], root_dir)

  def test_file_store_keeps_a_relative_root_dir_outside_bazel_run(self) -> None:
    config = _parse_cmd("--store file --root_dir runs")
    with mock.patch.dict(os.environ):
      os.environ.pop("BUILD_WORKING_DIRECTORY", None)
      store_config = config.store.build_store_config()
    self.assertEqual(store_config["root_dir"], "runs")

  def test_sql_store_opens_the_named_run(self) -> None:
    db_path = epath.Path(self.create_tempdir().full_path) / "store.db"
    db_url = f"sqlite:///{db_path}"
    _write_run(
        _sql_store_config(db_url), *trajectory_testing.make_prompt_group([1.0])
    )

    reader = run_explorer.get_reader(
        _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
    )
    self.addCleanup(reader.close)

    self.assertIsInstance(reader, sql_store.SqlTrajectoryStore)
    assert isinstance(reader, sql_store.SqlTrajectoryStore)
    self.assertEqual(reader.run_id, "my_run")

  def test_sql_store_fails_fast_when_the_run_does_not_exist(self) -> None:
    db_path = epath.Path(self.create_tempdir().full_path) / "store.db"
    db_url = f"sqlite:///{db_path}"
    _write_run(
        _sql_store_config(db_url), *trajectory_testing.make_prompt_group([1.0])
    )

    with self.assertRaisesRegex(ValueError, "Run does not exist"):
      run_explorer.get_reader(
          _parse_cmd(f"--store sql --db_url {db_url} --run_id typo")
      )

  def test_closes_the_store_and_redacts_the_url_when_the_run_is_missing(
      self,
  ) -> None:
    db_url = "postgresql+psycopg2://reader:s3cr3t@127.0.0.1/trajectories"
    fake_store = mock.create_autospec(store.TrajectoryStore, instance=True)
    fake_store.run_exists.return_value = False
    fake_store.to_config.return_value = {"backend": "sql", "db_url": db_url}
    fake_store.to_redacted_config.return_value = {
        "backend": "sql",
        "db_url": "postgresql+psycopg2://reader:***@127.0.0.1/trajectories",
    }

    with (
        mock.patch.object(
            store.TrajectoryStore, "from_config", return_value=fake_store
        ),
        self.assertRaisesRegex(ValueError, "Run does not exist") as raised,
    ):
      run_explorer.get_reader(
          _parse_cmd(f"--store sql --db_url {db_url} --run_id typo")
      )

    self.assertNotIn("s3cr3t", str(raised.exception))
    fake_store.close.assert_called_once()

  def test_closes_the_store_when_checking_the_run_fails(self) -> None:
    fake_store = mock.create_autospec(store.TrajectoryStore, instance=True)
    fake_store.run_exists.side_effect = sa.exc.OperationalError(
        "SELECT runs.run_id FROM runs", {}, Exception("connection refused")
    )

    with (
        mock.patch.object(
            store.TrajectoryStore, "from_config", return_value=fake_store
        ),
        self.assertRaises(sa.exc.OperationalError),
    ):
      run_explorer.get_reader(
          _parse_cmd(
              "--store sql --db_url postgresql+psycopg2://reader@127.0.0.1/db"
              " --run_id my_run"
          )
      )

    fake_store.close.assert_called_once()

  def test_sql_store_creates_no_tables_in_an_in_memory_db(self) -> None:
    # With auto-init, the store would create the tables and then report the
    # run as missing instead.
    with self.assertRaisesRegex(sa.exc.OperationalError, "no such table: runs"):
      run_explorer.get_reader(
          _parse_cmd("--store sql --db_url sqlite:///:memory: --run_id my_run")
      )

  def test_sql_store_fails_fast_when_sqlite_file_does_not_exist(self) -> None:
    db_path = epath.Path(self.create_tempdir().full_path) / "missing.db"
    for db_url in (
        f"sqlite:///{db_path}",
        f"sqlite:///file:{db_path}?mode=ro&uri=true",
    ):
      with self.subTest(db_url=db_url):
        with self.assertRaisesRegex(
            ValueError, "SQLite database file does not exist"
        ):
          run_explorer.get_reader(
              _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
          )
        self.assertFalse(db_path.exists())

  def test_sql_store_checks_a_sqlite_path_that_names_mode_memory(self) -> None:
    # Only the `mode=memory` query option keeps a database in memory. In the
    # path, it names a directory where SQLite would create the file.
    directory = epath.Path(self.create_tempdir().full_path) / "mode=memory"
    directory.mkdir()
    db_path = directory / "store.db"
    db_url = f"sqlite:///{db_path}"

    with self.assertRaisesRegex(
        ValueError, "SQLite database file does not exist"
    ):
      run_explorer.get_reader(
          _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
      )
    self.assertFalse(db_path.exists())

  def test_sql_store_opens_a_sqlite_file_uri(self) -> None:
    directory = epath.Path(self.create_tempdir().full_path) / "my runs"
    directory.mkdir()
    db_path = directory / "store.db"
    _write_run(
        _sql_store_config(f"sqlite:///{db_path}"),
        *trajectory_testing.make_prompt_group([1.0]),
    )
    # In a `file:` URI, SQLite decodes `%20` back to the space in the path,
    # and accepts an empty or `localhost` authority.
    quoted_path = urllib.parse.quote(str(db_path))
    for uri in (
        f"file:{quoted_path}",
        f"file://{quoted_path}",
        f"file://localhost{quoted_path}",
    ):
      with self.subTest(uri=uri):
        db_url = f"sqlite:///{uri}?mode=ro&uri=true"

        reader = run_explorer.get_reader(
            _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
        )
        self.addCleanup(reader.close)

        self.assertIsInstance(reader, sql_store.SqlTrajectoryStore)

  def test_sql_store_rejects_the_uri_option_without_a_file_uri(self) -> None:
    # SQLite would open the plain path with `?mode=...` appended to its name,
    # and create an empty database there.
    db_path = epath.Path(self.create_tempdir().full_path) / "store.db"
    _write_run(
        _sql_store_config(f"sqlite:///{db_path}"),
        *trajectory_testing.make_prompt_group([1.0]),
    )
    for mode in ("ro", "memory"):
      with self.subTest(mode=mode):
        db_url = f"sqlite:///{db_path}?mode={mode}&uri=true"

        with self.assertRaisesRegex(ValueError, "must be a file: URI"):
          run_explorer.get_reader(
              _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
          )
        self.assertFalse(epath.Path(f"{db_path}?mode={mode}").exists())

  def test_sql_store_checks_no_file_for_an_in_memory_sqlite_uri(self) -> None:
    # With `uri=true`, `mode=memory` keeps the database in memory, so the CLI
    # neither requires nor creates the file that the URI names.
    db_path = epath.Path(self.create_tempdir().full_path) / "memdb"
    config = run_explorer.SqlTrajectoryStoreConfig(
        db_url=f"sqlite:///file:{db_path}?mode=memory&uri=true",
        run_id="my_run",
    )

    store_config = config.build_store_config()

    self.assertEqual(store_config["db_url"], config.db_url)
    self.assertFalse(db_path.exists())

  def test_sql_store_rejects_the_mode_option_without_the_uri_option(
      self,
  ) -> None:
    # Without `uri=true`, the SQLite driver ignores `mode`: `mode=memory`
    # would create the file, and `mode=ro` would open it read-write.
    db_path = epath.Path(self.create_tempdir().full_path) / "missing.db"
    for mode in ("memory", "ro"):
      with self.subTest(mode=mode):
        db_url = f"sqlite:///{db_path}?mode={mode}"

        with self.assertRaisesRegex(ValueError, "mode option needs uri=true"):
          run_explorer.get_reader(
              _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
          )
        self.assertFalse(db_path.exists())

  def test_sql_store_rejects_a_repeated_uri_or_mode_option(self) -> None:
    # SQLAlchemy reads a repeated option as a tuple, which the driver misreads.
    db_path = epath.Path(self.create_tempdir().full_path) / "missing.db"
    for query in ("mode=ro&uri=true&uri=true", "mode=ro&mode=ro&uri=true"):
      with self.subTest(query=query):
        db_url = f"sqlite:///file:{db_path}?{query}"

        with self.assertRaisesRegex(ValueError, "at most once"):
          run_explorer.get_reader(
              _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
          )
        self.assertFalse(db_path.exists())

  def test_sql_store_opens_a_relative_sqlite_path_under_bazel_run(self) -> None:
    # As with `--root_dir`, a relative SQLite path is relative to the directory
    # `bazel run` was called from, which it passes in BUILD_WORKING_DIRECTORY.
    workspace = self.create_tempdir().full_path
    db_path = epath.Path(workspace) / "runs" / "store.db"
    db_path.parent.mkdir()
    _write_run(
        _sql_store_config(f"sqlite:///{db_path}"),
        *trajectory_testing.make_prompt_group([1.0]),
    )
    quoted_path = urllib.parse.quote(str(db_path))

    with mock.patch.dict(os.environ, {"BUILD_WORKING_DIRECTORY": workspace}):
      for db_url, expected_db_url in (
          ("sqlite:///runs/store.db", f"sqlite:///{db_path}"),
          (
              "sqlite:///file:runs/store.db?mode=ro&uri=true",
              f"sqlite:///file:{quoted_path}?mode=ro&uri=true",
          ),
      ):
        with self.subTest(db_url=db_url):
          reader = run_explorer.get_reader(
              _parse_cmd(f"--store sql --db_url {db_url} --run_id my_run")
          )
          self.addCleanup(reader.close)

          self.assertEqual(reader.to_config()["db_url"], expected_db_url)

  def test_sql_store_keeps_a_relative_sqlite_path_outside_bazel_run(
      self,
  ) -> None:
    config = _parse_cmd("--store sql --db_url sqlite:///runs/store.db")
    with mock.patch.dict(os.environ):
      os.environ.pop("BUILD_WORKING_DIRECTORY", None)
      store_config = config.store.build_store_config()
    self.assertEqual(store_config["db_url"], "sqlite:///runs/store.db")

  def test_sql_store_requires_a_db_url(self) -> None:
    with self.assertRaisesRegex(ValueError, "db_url"):
      run_explorer.get_reader(_parse_cmd("--store sql --run_id my_run"))

  def test_sql_store_requires_a_run_id(self) -> None:
    with self.assertRaisesRegex(ValueError, "run_id"):
      run_explorer.get_reader(
          _parse_cmd("--store sql --db_url sqlite:////tmp/nonexistent.db")
      )


class RunCliTest(absltest.TestCase):

  def test_ping_succeeds_with_json_output(self) -> None:
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      exit_code = run_explorer.run_cli(["--store", "memory", "--json", "ping"])

    self.assertEqual(exit_code, 0)
    self.assertEqual(
        json.loads(stdout.getvalue()),
        {"status": "ok", "trajectories_count": 0},
    )

  def test_missing_store_flag_exits_as_a_usage_error(self) -> None:
    # The file store is the default backend, and needs a root directory.
    for argv in (["--store", "file", "--json", "ping"], ["summary"], []):
      with self.subTest(argv=argv):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
          exit_code = run_explorer.run_cli(argv)

        self.assertEqual(exit_code, 2)
        self.assertEmpty(stdout.getvalue())
        self.assertRegex(
            stderr.getvalue(), "trajectory-explore: error: .*'root_dir'"
        )

  def test_schema_diagnostics_reach_the_subcommand(self) -> None:
    # A Tunix trajectory read back from a file store must still be a Tunix
    # trajectory, or its diagnostics would not apply.
    root_dir = self.create_tempdir().full_path
    trajectory = trajectory_testing.PAIRED_TUNIX_TRAJECTORY
    _write_run(_file_store_config(root_dir), trajectory)

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      exit_code = run_explorer.run_cli(
          [
              "--store",
              "file",
              "--root_dir",
              root_dir,
              "--run_id",
              "my_run",
              "--json",
              "show",
              "--trajectory_id",
              str(trajectory.trajectory_id),
          ],
          diagnostics=(tunix_diagnostics.TunixDiagnostics(),),
      )

    self.assertEqual(exit_code, 0)
    self.assertEqual(
        json.loads(stdout.getvalue())["stats"]["schema_stats"],
        {"tunix": tunix_diagnostics.TunixDiagnostics().extract(trajectory)},
    )

  def test_find_filters_a_file_store_on_schema_metadata(self) -> None:
    # `find` filters on `prompt_id` before loading steps, which needs the
    # metadata read back from the file store to be Tunix metadata too.
    root_dir = self.create_tempdir().full_path
    _write_run(
        _file_store_config(root_dir), trajectory_testing.PAIRED_TUNIX_TRAJECTORY
    )

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      exit_code = run_explorer.run_cli(
          [
              "--store",
              "file",
              "--root_dir",
              root_dir,
              "--run_id",
              "my_run",
              "--json",
              "find",
              "--where",
              "prompt_id=p_1",
          ],
          diagnostics=(tunix_diagnostics.TunixDiagnostics(),),
      )

    self.assertEqual(exit_code, 0)
    self.assertEqual(json.loads(stdout.getvalue())["num_matched"], 1)

  def test_show_group_reads_the_metrics_of_a_file_store(self) -> None:
    # `traj_p1_g0` has recorded metrics, and `traj_p1_g1` none: the file store
    # raises `TrajectoryMetricsNotFoundError` for it.
    root_dir = self.create_tempdir().full_path
    _write_run(
        _file_store_config(root_dir),
        *trajectory_testing.make_prompt_group([1.0, 0.0, 1.0]),
        metrics={
            "traj_p1_g0": trajectory_lib.TrajectoryMetrics(
                extra={"advantage": 0.5}
            )
        },
    )

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      exit_code = run_explorer.run_cli(
          [
              "--store",
              "file",
              "--root_dir",
              root_dir,
              "--run_id",
              "my_run",
              "--json",
              "show",
              "--trajectory_id",
              "traj_p1_g0,traj_p1_g1",
              "--show_group",
          ],
          diagnostics=(tunix_diagnostics.TunixDiagnostics(),),
      )

    self.assertEqual(exit_code, 0)
    groups = [p["group"]["tunix"] for p in json.loads(stdout.getvalue())]
    self.assertEqual(
        [(g["rollouts"], g["advantage_source"]) for g in groups],
        [(3, "recorded"), (3, "grpo_preview")],
    )
    self.assertEqual(groups[0]["advantage"], 0.5)


class SqlStoreCliTest(parameterized.TestCase):
  """Tests the CLI against a SQLite SqlTrajectoryStore."""

  @parameterized.named_parameters(
      ("ping", ["ping"]),
      ("ping_json", ["--json", "ping"]),
      ("summary", ["summary", "--show_trajectory_table"]),
      ("summary_json", ["--json", "summary"]),
      ("find_status", ["find", "--where", "status=SUCCEEDED"]),
      ("find_prompt_json", ["--json", "find", "--where", "prompt_id=p_1"]),
      (
          "show_group",
          ["show", "--trajectory_id", "traj_p1_g0,traj_p1_g1", "--show_group"],
      ),
      (
          "show_group_json",
          [
              "--json",
              "show",
              "--trajectory_id",
              "traj_p1_g0,traj_p1_g1",
              "--show_group",
          ],
      ),
  )
  def test_sqlite_store_matches_file_store_output(
      self, subcommand_args: list[str]
  ) -> None:
    root_dir = self.create_tempdir().full_path
    db_path = epath.Path(self.create_tempdir().full_path) / "store.db"
    db_url = f"sqlite:///{db_path}"
    trajectories = trajectory_testing.make_prompt_group([1.0, 0.0, 1.0])
    metrics = {
        "traj_p1_g0": trajectory_lib.TrajectoryMetrics(
            extra={"advantage": 0.5}
        ),
    }
    _write_run(_file_store_config(root_dir), *trajectories, metrics=metrics)
    _write_run(_sql_store_config(db_url), *trajectories, metrics=metrics)

    file_code, file_out, file_err = _run_cli([
        "--store",
        "file",
        "--root_dir",
        root_dir,
        "--run_id",
        "my_run",
        *subcommand_args,
    ])
    sql_code, sql_out, sql_err = _run_cli([
        "--store",
        "sql",
        "--db_url",
        db_url,
        "--run_id",
        "my_run",
        *subcommand_args,
    ])

    self.assertEqual(sql_code, 0)
    self.assertEqual(sql_code, file_code)
    self.assertEqual(sql_out, file_out)
    self.assertEqual(sql_err, file_err)

  @parameterized.named_parameters(
      ("wal", "WAL"),
      ("rollback_journal", "DELETE"),
  )
  def test_read_only_sqlite_uri_reads_the_run(self, journal_mode: str) -> None:
    db_path = epath.Path(self.create_tempdir().full_path) / "readonly.db"
    _write_run(
        _sql_store_config(f"sqlite:///{db_path}"),
        *trajectory_testing.make_prompt_group([1.0, 0.0]),
    )
    # The store leaves its database in WAL mode, which other tools may change.
    engine = sa.create_engine(f"sqlite:///{db_path}")
    with engine.connect() as conn:
      conn.exec_driver_sql(f"PRAGMA journal_mode = {journal_mode}")
    engine.dispose()

    exit_code, stdout, stderr = _run_cli([
        "--store",
        "sql",
        "--db_url",
        f"sqlite:///file:{db_path}?mode=ro&uri=true",
        "--run_id",
        "my_run",
        "--json",
        "summary",
    ])

    self.assertEqual(exit_code, 0)
    self.assertEmpty(stderr)
    self.assertEqual(json.loads(stdout)["run"]["num_trajectories"], 2)

  def test_empty_sqlite_db_exits_2_without_creating_tables(self) -> None:
    db_path = epath.Path(self.create_tempdir().full_path) / "empty.db"
    db_path.write_bytes(b"")

    exit_code, stdout, stderr = _run_cli([
        "--store",
        "sql",
        "--db_url",
        f"sqlite:///{db_path}",
        "--run_id",
        "my_run",
        "ping",
    ])

    self.assertEqual(exit_code, 2)
    self.assertEmpty(stdout)
    self.assertEqual(stderr, "trajectory-explore: error: no such table: runs\n")
    engine = sa.create_engine(f"sqlite:///{db_path}")
    self.addCleanup(engine.dispose)
    self.assertEmpty(sa.inspect(engine).get_table_names())

  def test_corrupt_sqlite_file_exits_2(self) -> None:
    db_path = epath.Path(self.create_tempdir().full_path) / "corrupt.db"
    db_path.write_text("not a sqlite database")

    exit_code, stdout, stderr = _run_cli([
        "--store",
        "sql",
        "--db_url",
        f"sqlite:///{db_path}",
        "--run_id",
        "my_run",
        "ping",
    ])

    self.assertEqual(exit_code, 2)
    self.assertEmpty(stdout)
    self.assertEqual(
        stderr, "trajectory-explore: error: file is not a database\n"
    )

  def test_database_error_mid_command_exits_1(self) -> None:
    db_path = epath.Path(self.create_tempdir().full_path) / "store.db"
    db_url = f"sqlite:///{db_path}"
    _write_run(
        _sql_store_config(db_url), *trajectory_testing.make_prompt_group([1.0])
    )
    # The run stays registered, but its trajectories can no longer be read.
    engine = sa.create_engine(db_url)
    with engine.begin() as conn:
      conn.exec_driver_sql("DROP TABLE trajectories")
    engine.dispose()

    exit_code, stdout, stderr = _run_cli([
        "--store",
        "sql",
        "--db_url",
        db_url,
        "--run_id",
        "my_run",
        "ping",
    ])

    self.assertEqual(exit_code, 1)
    self.assertEmpty(stdout)
    self.assertEqual(
        stderr,
        "trajectory-explore: error: database error: no such table:"
        " trajectories\n",
    )

  @parameterized.named_parameters(
      (
          "malformed_port",
          "postgresql+psycopg2://reader:s3cr3tP4ss@127.0.0.1:badport/trajectories",
      ),
      (
          "unsupported_dialect",
          "mysql://reader:s3cr3tP4ss@127.0.0.1/trajectories",
      ),
      (
          "unknown_driver",
          "postgresql+badplugin://reader:s3cr3tP4ss@127.0.0.1/trajectories",
      ),
      (
          "invalid_sqlite_authority",
          "sqlite://reader:s3cr3tP4ss@127.0.0.1/trajectories",
      ),
  )
  def test_invalid_sql_urls_exit_2_without_leaking_password(
      self, bad_url: str
  ) -> None:
    exit_code, stdout, stderr = _run_cli([
        "--store",
        "sql",
        "--db_url",
        bad_url,
        "--run_id",
        "my_run",
        "ping",
    ])

    self.assertEqual(exit_code, 2)
    self.assertEmpty(stdout)
    self.assertIn("trajectory-explore: error:", stderr)
    self.assertLen(stderr.splitlines(), 1)
    self.assertNotIn("s3cr3tP4ss", stderr)


class DamagedRunTest(parameterized.TestCase):
  """Tests the CLI on a file store run whose last rollout is damaged."""

  def setUp(self) -> None:
    super().setUp()
    self.root_dir = self.create_tempdir().full_path
    self.store_flags = [
        "--store",
        "file",
        "--root_dir",
        self.root_dir,
        "--run_id",
        "my_run",
    ]
    _write_run(
        _file_store_config(self.root_dir),
        *trajectory_testing.make_prompt_group([1.0, 0.0, 1.0]),
    )
    run = file_store.FileTrajectoryStore(self.root_dir, run_id="my_run")
    self.addCleanup(run.close)
    self.metadata_path = run.get_trajectory_metadata_path("traj_p1_g2")
    self.step_paths = sorted(
        path
        for path in run.get_trajectory_dir("traj_p1_g2").iterdir()
        if path.name.startswith("step")
    )

  @parameterized.named_parameters(
      ("ping", ["ping"], "(2 trajectories accessible)"),
      ("summary", ["summary"], "Trajectories: 2\n"),
      ("find", ["find"], "Matched: 2 of 2 trajectories\n"),
      (
          "show_group",
          ["show", "--trajectory_id", "traj_p1_g0", "--show_group"],
          ", valid 2/2)\n",
      ),
  )
  def test_a_trajectory_without_metadata_is_not_listed(
      self, args: list[str], expected: str
  ) -> None:
    # The file store writes the steps of a trajectory before its metadata.
    self.metadata_path.unlink()

    exit_code, stdout, stderr = _run_cli([*self.store_flags, *args])

    self.assertEqual(exit_code, 0)
    self.assertIn(expected, stdout)
    self.assertEmpty(stderr)

  @parameterized.named_parameters(
      ("summary", ["summary"], "Trajectories: 3\n"),
      ("find", ["find"], "Matched: 3 of 3 trajectories\n"),
      # The damaged rollout's metadata says SUCCEEDED, but it is read without
      # a status, so it does not match.
      (
          "find_by_status",
          ["find", "--where", "status=SUCCEEDED"],
          "Matched: 2 of 3 trajectories\n",
      ),
      (
          "show",
          ["show", "--trajectory_id", "traj_p1_g2"],
          "Status: -\nReward: -\n",
      ),
      # The damaged rollout is not valid without its status and reward.
      (
          "show_group",
          ["show", "--trajectory_id", "traj_p1_g0", "--show_group"],
          ", valid 2/3)\n",
      ),
  )
  def test_a_truncated_step_file_is_read_around(
      self, args: list[str], expected: str
  ) -> None:
    self.step_paths[-1].write_text('{"step_id":')

    exit_code, stdout, stderr = _run_cli([*self.store_flags, *args])

    self.assertEqual(exit_code, 0)
    self.assertIn(expected, stdout)
    self.assertEqual(
        stderr,
        "trajectory-explore: warning: 1 trajectory incomplete in the store,"
        " read only in part: traj_p1_g2\n",
    )

  @parameterized.named_parameters(
      ("summary", ["summary"]),
      ("find", ["find"]),
      ("show", ["show", "--trajectory_id", "traj_p1_g2"]),
      (
          "show_group",
          ["show", "--trajectory_id", "traj_p1_g0", "--show_group"],
      ),
  )
  def test_truncated_metadata_exits_1_with_a_one_line_error(
      self, args: list[str]
  ) -> None:
    self.metadata_path.write_text('{"trajectory_id":"traj_p1_g2","age')

    exit_code, stdout, stderr = _run_cli([*self.store_flags, *args])

    self.assertEqual(exit_code, 1)
    self.assertEmpty(stdout)
    self.assertRegex(
        stderr,
        r"\Atrajectory-explore: error: unreadable TrajectoryMetadata in the"
        r" store: Invalid JSON: .*\n\Z",
    )

  def test_the_error_names_the_field_that_cannot_be_read(self) -> None:
    metadata = json.loads(self.metadata_path.read_text())
    metadata["agent"]["name"] = 5
    self.metadata_path.write_text(json.dumps(metadata))

    exit_code, stdout, stderr = _run_cli([*self.store_flags, "summary"])

    self.assertEqual(exit_code, 1)
    self.assertEmpty(stdout)
    self.assertEqual(
        stderr,
        "trajectory-explore: error: unreadable TrajectoryMetadata in the store:"
        " agent.name: Input should be a valid string\n",
    )


class MainTest(parameterized.TestCase):

  def test_main_exits_with_the_subcommand_exit_code(self) -> None:
    with (
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(io.StringIO()),
    ):
      run_explorer.main(
          ["trajectory-explore", "--store", "memory", "--json", "ping"],
          diagnostics=(),
      )
    self.assertEqual(cm.exception.code, 0)

  @parameterized.named_parameters(
      ("while_printing", 1),
      ("at_the_final_flush", -1),
  )
  def test_main_exits_quietly_when_the_reader_of_stdout_is_gone(
      self, buffering: int
  ) -> None:
    # As in `trajectory-explore ... | head`, once `head` has read enough.
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stdout = os.fdopen(write_fd, "w", buffering=buffering)
    self.addCleanup(stdout.close)
    stderr = io.StringIO()

    with (
        warnings.catch_warnings(),
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
      warnings.simplefilter("ignore", DeprecationWarning)
      run_explorer.main(
          ["trajectory-explore", "--store", "memory", "--json", "ping"],
          diagnostics=(),
      )

    self.assertEqual(cm.exception.code, 0)
    self.assertEmpty(stderr.getvalue())
    stdout.close()

  def test_main_exits_quietly_when_a_stdout_socket_peer_is_gone(self) -> None:
    # A closed socket peer reports POLLHUP (not POLLERR) on Linux, as a closed
    # pipe does on macOS/BSD.
    reader_sock, writer_sock = socket.socketpair()
    reader_sock.close()
    stdout = os.fdopen(writer_sock.detach(), "w", buffering=1)
    self.addCleanup(stdout.close)
    stderr = io.StringIO()

    with (
        warnings.catch_warnings(),
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
      warnings.simplefilter("ignore", DeprecationWarning)
      run_explorer.main(
          ["trajectory-explore", "--store", "memory", "--json", "ping"],
          diagnostics=(),
      )

    self.assertEqual(cm.exception.code, 0)
    self.assertEmpty(stderr.getvalue())
    stdout.close()

  def test_main_exits_quietly_when_help_stdout_pipe_is_gone(self) -> None:
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stdout = os.fdopen(write_fd, "w", buffering=-1)
    self.addCleanup(stdout.close)
    stderr = io.StringIO()

    with (
        warnings.catch_warnings(),
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
      warnings.simplefilter("ignore", DeprecationWarning)
      run_explorer.main(["trajectory-explore", "--help"], diagnostics=())

    self.assertEqual(cm.exception.code, 0)
    self.assertEmpty(stderr.getvalue())
    stdout.close()

  def test_main_keeps_nonzero_system_exit_code_from_parser(self) -> None:
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stdout = os.fdopen(write_fd, "w", buffering=-1)
    self.addCleanup(stdout.close)
    stderr = io.StringIO()

    with (
        warnings.catch_warnings(),
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
      warnings.simplefilter("ignore", DeprecationWarning)
      run_explorer.main(["trajectory-explore", "--bogus_flag"], diagnostics=())

    self.assertEqual(cm.exception.code, 2)
    self.assertIn("--bogus_flag", stderr.getvalue())
    stdout.close()

  def test_main_keeps_nonzero_exit_code_when_stdout_breaks_at_final_flush(
      self,
  ) -> None:
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stdout = os.fdopen(write_fd, "w", buffering=-1)
    self.addCleanup(stdout.close)
    stderr = io.StringIO()

    def _partial_then_fail(*args: object, **kwargs: object) -> int:
      del args, kwargs
      print("partial output")
      return 1

    with (
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
        mock.patch.object(
            run_explorer,
            "run_cli",
            autospec=True,
            side_effect=_partial_then_fail,
        ),
    ):
      run_explorer.main(
          ["trajectory-explore", "--store", "memory", "ping"],
          diagnostics=(),
      )

    self.assertEqual(cm.exception.code, 1)
    self.assertEmpty(stderr.getvalue())
    stdout.close()

  def test_main_does_not_mask_broken_pipe_from_stderr(self) -> None:
    open_read_fd, open_write_fd = os.pipe()
    self.addCleanup(os.close, open_read_fd)
    open_stdout = os.fdopen(open_write_fd, "w", buffering=1)
    self.addCleanup(open_stdout.close)

    def _close_broken(stream: io.TextIOBase) -> None:
      try:
        stream.close()
      except BrokenPipeError:
        pass

    for stdout_name, stdout in (
        ("open_pipe_stdout", open_stdout),
        ("stringio_stdout", io.StringIO()),
    ):
      for error_name, argv in (
          ("missing_root_dir", ["trajectory-explore", "summary"]),
          ("unknown_flag", ["trajectory-explore", "--bogus_flag"]),
      ):
        with self.subTest(stdout=stdout_name, error=error_name):
          err_read_fd, err_write_fd = os.pipe()
          os.close(err_read_fd)
          broken_stderr = os.fdopen(err_write_fd, "w", buffering=1)
          self.addCleanup(_close_broken, broken_stderr)
          with (
              warnings.catch_warnings(),
              self.assertRaises(BrokenPipeError),
              contextlib.redirect_stdout(stdout),
              contextlib.redirect_stderr(broken_stderr),
          ):
            warnings.simplefilter("ignore", DeprecationWarning)
            run_explorer.main(argv, diagnostics=())

  @parameterized.named_parameters(
      ("missing_root_dir", ["trajectory-explore", "summary"], 0),
      ("unknown_flag", ["trajectory-explore", "--bogus_flag"], 2),
  )
  def test_main_exits_quietly_when_stderr_shares_the_closed_stdout_pipe(
      self, argv: list[str], expected_exit_code: int
  ) -> None:
    # As in `trajectory-explore ... 2>&1 | true`.
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stdout = os.fdopen(write_fd, "w", buffering=1)
    self.addCleanup(stdout.close)
    stderr = os.fdopen(os.dup(write_fd), "w", buffering=1)
    self.addCleanup(stderr.close)

    with (
        warnings.catch_warnings(),
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
      warnings.simplefilter("ignore", DeprecationWarning)
      run_explorer.main(argv, diagnostics=())

    self.assertEqual(cm.exception.code, expected_exit_code)
    stderr.close()
    stdout.close()

  def test_main_keeps_a_healthy_stderr_when_the_reader_of_stdout_is_gone(
      self,
  ) -> None:
    out_read_fd, out_write_fd = os.pipe()
    os.close(out_read_fd)
    stdout = os.fdopen(out_write_fd, "w", buffering=1)
    self.addCleanup(stdout.close)
    err_read_fd, err_write_fd = os.pipe()
    self.addCleanup(os.close, err_read_fd)
    stderr = os.fdopen(err_write_fd, "w", buffering=1)
    self.addCleanup(stderr.close)

    with (
        warnings.catch_warnings(),
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
      warnings.simplefilter("ignore", DeprecationWarning)
      run_explorer.main(
          ["trajectory-explore", "--store", "memory", "--json", "ping"],
          diagnostics=(),
      )

    self.assertEqual(cm.exception.code, 0)
    print("warning", file=stderr)
    stderr.close()
    self.assertEqual(os.read(err_read_fd, 100), b"warning\n")

  def test_main_handles_broken_pipe_on_stdout_without_fileno(self) -> None:
    class _BrokenFlushStringIO(io.StringIO):

      def flush(self) -> None:
        raise BrokenPipeError

    with (
        self.assertRaises(SystemExit) as cm,
        contextlib.redirect_stdout(_BrokenFlushStringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
      run_explorer.main(
          ["trajectory-explore", "--store", "memory", "--json", "ping"],
          diagnostics=(),
      )
    self.assertEqual(cm.exception.code, 0)


if __name__ == "__main__":
  absltest.main()
