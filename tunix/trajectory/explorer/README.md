# Trajectory Explorer CLI (`trajectory-explore`)

`trajectory-explore` is a read-only command-line tool for inspecting the agentic
RL rollouts (trajectories) stored in a `TrajectoryStore`. It summarizes a run,
shows trajectories step by step, and finds the trajectories that meet given
conditions. Every subcommand can also print JSON for scripts.

## Running the CLI

The examples in this README call the CLI through this alias:

```bash
alias trajectory-explore='python3 -m tunix.trajectory.explorer.run_explorer'
```

The CLI needs the `experimental` extra. To get the version that this README
describes, install it from a clone of the repository:
`pip install -e '.[experimental]'`.

To read a run stored in PostgreSQL, also install the psycopg2 driver:
`pip install psycopg2-binary`.

To read a run, pass `--store file`, `--root_dir` and `--run_id`: the run is the
directory `<root_dir>/<run_id>`, on local disk or under a `gs://` URL. These
global flags, and `--json` (see [JSON output](#json-output)), go before the
subcommand; the subcommand's own flags go after it. The examples read two sample
runs under `/tmp/tx_smoke`; use your own directory and run ID:

```bash
trajectory-explore --store file --root_dir /tmp/tx_smoke --run_id run_95d297b1 summary
```

To read a SQL-backed run instead, pass `--store sql`, `--db_url`, and
`--run_id`. A `file:` URI with `mode=ro` opens a SQLite file read-only, as in
the first example below. A plain URL such as `sqlite:////tmp/store.db` (four
slashes for an absolute path) also works, but switches a database that is not in
WAL mode to WAL. Supply PostgreSQL passwords via `PGPASSWORD` or `~/.pgpass`:

```bash
trajectory-explore --store sql --db_url 'sqlite:///file:/tmp/store.db?mode=ro&uri=true' --run_id run_1 summary
PGPASSWORD=... trajectory-explore --store sql \
  --db_url postgresql+psycopg2://reader@127.0.0.1:5432/trajectories --run_id run_1 find --where status=FAILED
```

`trajectory-explore <subcommand> --help` lists the flags of a subcommand.

## Subcommands

Command   | What it prints
--------- | --------------
`ping`    | Whether the store opens, and how many trajectories it holds.
`summary` | Run totals: steps, tokens, statuses, rewards and tool calls.
`show`    | Every step of one or more trajectories.
`find`    | The trajectories that meet every `--where` condition.

### `summary`

```bash
trajectory-explore --store file --root_dir /tmp/tx_smoke --run_id run_95d297b1 \
  summary --show_trajectory_table
```

```text
trajectory    status steps agent env       tokens tool calls reward
    t_atif SUCCEEDED     3     1   2 150 (100+50)          1    3.5
  t_atif_2 SUCCEEDED     2     1   1 150 (100+50)          1    3.5

Trajectories: 2
Steps: 5 (agent 2, user 3, system 0, other 0)
Tokens: 300 (200+100) reported by 2/2
Statuses: SUCCEEDED x2 reported by 2/2
Rewards by status:
  SUCCEEDED: 2 r>0, 0 r<=0, 0 unscored
Mean reward: 3.5 reported by 2/2
Tool calls: search x2
```

How to read it:

-   **The table**, added by `--show_trajectory_table`, has one row per
    trajectory. `steps` counts all steps, `agent` the steps the model produced,
    and `env` the user and system steps. `tokens` shows
    `total (prompt+completion)`.
-   **`-`** means that the value is not reported.
-   **`reported by k/N`** tells how many of the N trajectories report the value.
-   **`Rewards by status`** counts, for each status, the trajectories whose
    reward is positive (`r>0`), zero or negative (`r<=0`), or missing
    (`unscored`).
-   **Tunix rollouts** add the `valid`, `logp_mean` and `logp_min` columns (see
    [`find`](#find)), and statistics on prompt groups, logprobs and sample
    groups after `Mean reward:`; the docstrings in
    `diagnostics/tunix_diagnostics.py` define them.

`--limit=<N>` summarizes only the first trajectories of the run, at most N,
without splitting the rollouts of a prompt.

### `show`

```bash
trajectory-explore --store file --root_dir /tmp/tx_smoke --run_id run_95d297b1 \
  show --trajectory_id t_atif t_atif_2
```

For each trajectory, `show` prints a header (agent, status, reward, steps and
tokens, plus `prompt_id`, `group_index`, `valid`, `logp_mean`, `logp_min` and
`logp_finite` for Tunix rollouts), then every step with its message, reasoning,
tool calls and observations, and finally the sequence of tool calls.

-   `--trajectory_id` takes one or more IDs, separated by spaces or commas.
-   `--max_chars` (default 200) cuts long texts to that many characters, on one
    line; `0` shows them in full, with the line breaks of messages, reasoning
    and observations.
-   `--show_group` ends each header with the statistics of the trajectory's
    group (for a Tunix rollout, its recorded trainer advantage or a `grpo`
    preview over the prompt group's stored rewards, plus the prompt group's
    reward statistics). It reads the run's metadata, the rest of each shown
    group, and the trajectory's metrics; omit it to read only the requested
    trajectories.

### `find`

`find` lists the trajectories that meet every condition, as rows of the
`summary` table. On a run of Tunix rollouts:

```bash
trajectory-explore --store file --root_dir /tmp/tx_smoke --run_id grpo_run_1 \
  find --where prompt_id=p_1
```

```text
trajectory    status steps agent env       tokens tool calls reward valid logp_mean logp_min
        t1 SUCCEEDED     3     1   2 150 (100+50)          1      1  True     -0.35     -0.5
        t2 SUCCEEDED     3     1   2 150 (100+50)          1      0  True     -0.35     -0.5
Matched: 2 of 4 trajectories
```

The last three columns are specific to Tunix rollouts. `valid` tells whether the
rollout on its own is fit for training (its status, masking, trainable tokens
and reward). `logp_mean` and `logp_min` are the mean and the lowest
log-probability of the tokens that the policy sampled.

A condition has the form `COLUMN OP VALUE`:

-   **`COLUMN`** is a field of the records that `--json summary` prints, such
    as `status`, `total_reward`, `steps_agent`, `num_tool_calls` or
    `num_repeat_tool_calls` (calls identical to the one just before them).
    Fields with a prefix, such as `tunix__prompt_id`, also work without it:
    `prompt_id`.
-   **`OP`** is `=`, `!=`, `<`, `<=`, `>` or `>=`.
-   **`VALUE`** is a number, `true` or `false`, or text, depending on the column.

Give each condition as its own argument, and quote each one that contains `<` or
`>`. To give several conditions, list them after `--where` or repeat `--where`;
a trajectory must meet them all. For example, this lists the successful rollouts
that scored 0 or less:

```bash
trajectory-explore --store file --root_dir /tmp/tx_smoke --run_id grpo_run_1 \
  find --where status=SUCCEEDED 'total_reward<=0'
```

Without `--where`, `find` lists every trajectory.

## JSON output

With `--json` before the subcommand, every subcommand prints one JSON document
to stdout, ready for tools like `jq`:

```bash
trajectory-explore --store file --root_dir /tmp/tx_smoke --run_id run_95d297b1 \
  --json show --trajectory_id t_atif | jq .stats.tool_call_names
```

```text
[
  "search"
]
```

Command   | JSON output
--------- | -----------
`ping`    | `status` and `trajectories_count`.
`summary` | `run` (the totals) and `trajectories` (one record per trajectory).
`show`    | `trajectory`, `stats` (and `group` with `--show_group`), or a list for several.
`find`    | `num_matched`, `num_total_trajectories`, and the matching `trajectories` records.

Missing values are `null` in `stats`, `run` and the records. `trajectory` leaves
out the fields that the store does not hold, and has `null` for a number that is
not finite, such as a `NaN` reward. The fields specific to Tunix rollouts start
with `tunix__` in the records, and are under `schema_stats.tunix` in `stats` and
`run`.

## Exit codes

Code | Meaning
---- | -------
`0`  | Success.
`1`  | A trajectory passed to `show` does not exist, the store holds data that cannot be read, or a database query fails while the command runs.
`2`  | Invalid flags or conditions, such as a run or SQLite file that does not exist or a database that cannot be opened.

Errors and warnings go to stderr.

## Using the statistics in Python

The numbers come from `diagnostics/stats.py`, which notebooks and scripts can
use directly:

```python
from tunix.trajectory import store
from tunix.trajectory.explorer.diagnostics import stats
from tunix.trajectory.explorer.diagnostics import tunix_diagnostics

reader = store.TrajectoryStore.from_config(
    {"backend": "file", "root_dir": "/tmp/tx_smoke", "run_id": "run_95d297b1"}
)
ids = list(reader.get_trajectories_metadata())
run = stats.RunStats.from_trajectories(
    reader.get_trajectories(ids).values(),
    diagnostics=(tunix_diagnostics.TunixDiagnostics(),),  # As the CLI does.
)
run.df  # One row per trajectory: the records of `--json summary`.
```

## How the code is organized

Path                                | Contents
----------------------------------- | --------
`run_explorer.py`                   | Entry point: parses flags, opens the store, runs the subcommand.
`commands/`                         | One module per subcommand, their registry, shared loader, and test helpers.
`diagnostics/stats.py`              | `TrajectoryStats` and `RunStats`: every number the CLI prints.
`diagnostics/schema_diagnostics.py` | `SchemaDiagnostics`, the base class for schema-specific statistics.
`diagnostics/tunix_diagnostics.py`  | `TunixDiagnostics`, the statistics of Tunix RL rollouts.
`diagnostics/conditions.py`         | Parses and evaluates `find` conditions.
`diagnostics/table.py`              | The per-trajectory table of `summary` and `find`.
`diagnostics/formatting.py`         | Shared text formatting.

Only `tunix_diagnostics.py` and the entry point that passes it are specific to
Tunix. The rest works with any trajectory schema and is planned to move into a
standalone trajectory library.

## Extending the explorer

### Adding statistics for your schema

`stats.py` computes what every trajectory in the Agent Trajectory Interchange
Format (ATIF) reports. To add statistics for the fields of your own schema,
subclass `SchemaDiagnostics` with the schema's `TrajectoryMetadata` subclass
(or its `Trajectory` subclass, to read the steps), and declare each column with
a nullable pandas dtype (`string`, `Int64`, `Float64` or `boolean`):

```python
class AcmeEvalDiagnostics(
    schema_diagnostics.SchemaDiagnostics[EvalTrajectoryMetadata]
):
  COLUMN_DTYPES = {"verdict": "string", "latency_ms": "Float64"}
```

Each column takes the value of the record's attribute of the same name. The
columns appear in the `summary` table, the `show` header, `find` conditions and
the JSON output. In the records, their names start with the namespace of the
schema's `EXTENSIONS_KEY`: `_acme_eval_extensions` gives `acme_eval__verdict`.

Pass instances to `run_explorer.launch_cli(diagnostics=...)` from your own entry
point, or to `RunStats.from_trajectories(..., diagnostics=...)`.
`TunixDiagnostics` is a complete example. The `SchemaDiagnostics` docstring
describes what else you can override, such as `HIDDEN_COLUMNS`,
`METADATA_COLUMNS` and `compute_group_summary`.

### Adding a subcommand

1.  In `commands/<name>.py`, define a frozen dataclass that inherits from
    `base.BaseCommand`. Its fields become the subcommand's flags, and
    `execute()` prints the output and returns the exit code:

    ```python
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class MyCommand(base.BaseCommand):
      """One-line description shown in --help."""

      some_flag: str = simple_parsing.field(help="Becomes --some_flag.")

      def execute(
          self,
          reader: store.TrajectoryReader,
          output_json: bool = False,
          *,
          diagnostics: Sequence[schema_diagnostics.SchemaDiagnostics] = (),
      ) -> int:
        ...  # Query `reader`, print JSON or human-readable output.
        return 0
    ```

    Compute numbers with `stats.py`, and print them with `diagnostics/table.py`
    and `diagnostics/formatting.py`, so that all subcommands agree.
    `commands/show.py` is a complete example, including `--json` output and
    errors.

2.  Add the class to `COMMAND_REGISTRY` in `commands/__init__.py`.

3.  In `commands/<name>_test.py`, test both output modes against an in-memory
    store filled with sample trajectories, using the helpers in
    `commands/testing.py`, for example:

    ```python
    def test_json_output(self) -> None:
      mem_store = testing.create_store(prefill=True)
      cmd = show.ShowCommand(trajectory_id=["traj_1001"])
      exit_code, out = testing.execute_command(cmd, mem_store, output_json=True)
      self.assertEqual(exit_code, 0)
      self.assertIn("traj_1001", out)
    ```

## Running the tests

Tests live under `tests/`, which mirrors `tunix/`: the test of a new subcommand
goes in `tests/trajectory/explorer/commands/<name>_test.py`.

```bash
pytest tests/trajectory/explorer/
```
