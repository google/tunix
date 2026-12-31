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

"""Unit tests for the helpers shared by the distributed RL node mains."""

import argparse
import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import contextlib
import dataclasses
import itertools
import json
import os
import pathlib
import pickle
import signal
import sys
import tempfile
import threading
import time
from typing import Literal
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import portpicker
import transformers
from tunix.deployment.launch import resolve_config
from tunix.deployment.nodes import node_utils
from tunix.deployment.runtime.contexts import local_context
from tunix.rl.common import datatypes
from tunix.rl.common import otel_setup
from tunix.rl.infra.worker import abstract_worker
from tunix.rl.infra.worker import remote_execution
from tunix.rl.infra.worker import traffic_controller

# A run whose processes another launcher starts; it needs an absolute artifact
# root.
_EXTERNAL = (
    "cluster_config.target=external",
    "cluster_config.artifact_root=/artifacts/run",
)


class RequireDiscoveryContextTest(absltest.TestCase):

  def test_returns_context_with_discovery(self):
    context = mock.MagicMock()
    self.assertIs(node_utils.require_discovery_context(context), context)

  def test_raises_without_context_or_discovery(self):
    for context in (None, mock.MagicMock(ipc=None)):
      with self.subTest(context=context):
        with self.assertRaisesRegex(RuntimeError, "Require discovery API"):
          node_utils.require_discovery_context(context)


class EnsureRepoRootOnPathTest(absltest.TestCase):

  def test_inserts_repo_root_once(self):
    repo_root = str(resolve_config.REPO_ROOT)
    saved_path = list(sys.path)
    try:
      sys.path[:] = [p for p in sys.path if p != repo_root]
      node_utils.ensure_repo_root_on_path()
      self.assertEqual(sys.path[0], repo_root)
      node_utils.ensure_repo_root_on_path()
      self.assertEqual(sys.path.count(repo_root), 1)
    finally:
      sys.path[:] = saved_path


class LogResolvedConfigTest(absltest.TestCase):

  def test_logs_one_json_record_and_returns_fingerprint(self):
    hp = resolve_config.initialize(["cluster_config.run_id=run_1"])
    env = {
        "TPU_VISIBLE_CHIPS": "0,1",
        "VLLM_TPU_RPA_VERSION": "2",
        "DISABLE_MOSAIC_ATTN": "1",
        "TUNIX_BULK_TCP_LZ4": "0",
        node_utils.ROLLOUT_REPLICA_ENV: "1",
        node_utils.WORKER_PORT_ENV: "41234",
        "HF_TOKEN": "secret",
        "VLLM_API_KEY": "secret",
        "VLLM_api_key": "secret",
        "VERIFY_WEIGHTS_EXTRA": "1",
    }
    with mock.patch.dict(os.environ, env):
      with self.assertLogs(level="INFO") as logs:
        fingerprint = node_utils.log_resolved_config(hp, "trainer")

    self.assertEqual(fingerprint, resolve_config.config_fingerprint(hp))
    marker = node_utils.RESOLVED_CONFIG_LOG_MARKER + " "
    (line,) = [m for m in logs.output if marker in m]
    record = json.loads(line.split(marker, 1)[1])
    self.assertEqual(record["role"], "trainer")
    self.assertEqual(record["config_sha256"], fingerprint)
    self.assertEqual(
        record["config"],
        json.loads(json.dumps(resolve_config.plain_config(hp))),
    )
    # Variables under a logged prefix, and the exact toggles, are recorded.
    self.assertEqual(record["env"]["TPU_VISIBLE_CHIPS"], "0,1")
    self.assertEqual(record["env"]["VLLM_TPU_RPA_VERSION"], "2")
    self.assertEqual(record["env"]["DISABLE_MOSAIC_ATTN"], "1")
    self.assertEqual(record["env"]["TUNIX_BULK_TCP_LZ4"], "0")
    self.assertEqual(record["env"][node_utils.ROLLOUT_REPLICA_ENV], "1")
    self.assertEqual(record["env"][node_utils.WORKER_PORT_ENV], "41234")
    # Credentials are never recorded, even under a logged prefix and in
    # mixed case.
    self.assertNotIn("HF_TOKEN", record["env"])
    self.assertNotIn("VLLM_API_KEY", record["env"])
    self.assertNotIn("VLLM_api_key", record["env"])
    # Exact toggle names are not prefixes.
    self.assertNotIn("VERIFY_WEIGHTS_EXTRA", record["env"])


# The variables `apply_library_env` sets.
_LIBRARY_ENV_VARS = (
    "VERIFY_WEIGHTS",
    "TPU_RAIDEN_DATA_NICS",
    "SKIP_JAX_PRECOMPILE",
    "JAX_PLATFORMS",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "PJRT_DEVICE",
)


def _apply_library_env(
    argv: Sequence[str],
    role: node_utils.NodeRole,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
  """Runs `apply_library_env` and returns the library variables it leaves.

  Args:
    argv: Config overrides.
    role: Node role.
    env: Library variables already in the environment; the others are unset.

  Returns:
    The `_LIBRARY_ENV_VARS` entries present in `os.environ` after the call.
  """
  start = {k: v for k, v in os.environ.items() if k not in _LIBRARY_ENV_VARS}
  start.update(env or {})
  with mock.patch.dict(os.environ, start, clear=True):
    node_utils.apply_library_env(resolve_config.initialize(list(argv)), role)
    return {
        name: os.environ[name]
        for name in _LIBRARY_ENV_VARS
        if name in os.environ
    }


class ApplyLibraryEnvTest(absltest.TestCase):

  def test_defaults(self):
    self.assertEqual(
        _apply_library_env([], "trainer"),
        {"VERIFY_WEIGHTS": "false", "TPU_RAIDEN_DATA_NICS": "eth0"},
    )
    self.assertEqual(
        _apply_library_env([], "rollout"),
        {
            "VERIFY_WEIGHTS": "false",
            "TPU_RAIDEN_DATA_NICS": "eth0",
            "SKIP_JAX_PRECOMPILE": "1",
        },
    )
    # Empty lets Raiden pick its own NICs: `TPU_RAIDEN_DATA_NICS` stays unset.
    self.assertEqual(
        _apply_library_env(
            ["weight_sync_config.raiden.data_nics=''"], "trainer"
        ),
        {"VERIFY_WEIGHTS": "false"},
    )

  def test_sets_the_configured_values(self):
    argv = [
        "weight_sync_config.verify_weights=true",
        "weight_sync_config.raiden.data_nics=eth0,eth1",
        "vllm_config.skip_jax_precompile=false",
    ]
    self.assertEqual(
        _apply_library_env(argv, "trainer"),
        {
            "VERIFY_WEIGHTS": "true",
            "TPU_RAIDEN_DATA_NICS": "eth0,eth1",
        },
    )
    self.assertEqual(
        _apply_library_env(argv, "rollout"),
        {
            "VERIFY_WEIGHTS": "true",
            "TPU_RAIDEN_DATA_NICS": "eth0,eth1",
            "SKIP_JAX_PRECOMPILE": "0",
        },
    )

  def test_accepts_the_same_value_in_the_environment(self):
    env = {
        "VERIFY_WEIGHTS": "false",
        "TPU_RAIDEN_DATA_NICS": "eth0",
        "SKIP_JAX_PRECOMPILE": "1",
    }
    self.assertEqual(_apply_library_env([], "rollout", env), env)

  def test_rejects_another_value_in_the_environment(self):
    with self.assertRaisesRegex(
        ValueError,
        "SKIP_JAX_PRECOMPILE='true' is set in the environment, but"
        " vllm_config.skip_jax_precompile sets it to '1'",
    ):
      _apply_library_env([], "rollout", {"SKIP_JAX_PRECOMPILE": "true"})
    with self.assertRaisesRegex(
        ValueError,
        "VERIFY_WEIGHTS='true' .* weight_sync_config.verify_weights sets it to"
        " 'false'.*set weight_sync_config.verify_weights instead",
    ):
      _apply_library_env([], "trainer", {"VERIFY_WEIGHTS": "true"})

  def test_rejects_a_variable_the_config_leaves_unset(self):
    with self.assertRaisesRegex(
        ValueError,
        "weight_sync_config.raiden.data_nics leaves it unset.*set"
        " weight_sync_config.raiden.data_nics instead",
    ):
      _apply_library_env(
          ["weight_sync_config.raiden.data_nics=''"],
          "trainer",
          {"TPU_RAIDEN_DATA_NICS": "eth0"},
      )

  def test_sets_nothing_when_a_variable_conflicts(self):
    env = {k: v for k, v in os.environ.items() if k not in _LIBRARY_ENV_VARS}
    env["SKIP_JAX_PRECOMPILE"] = "0"
    hp = resolve_config.initialize([])
    with mock.patch.dict(os.environ, env, clear=True):
      with self.assertRaisesRegex(ValueError, "SKIP_JAX_PRECOMPILE"):
        node_utils.apply_library_env(hp, "rollout")
      self.assertNotIn("VERIFY_WEIGHTS", os.environ)

  def test_prepares_runtime_env_for_gpu_and_torch_tpu_targets(self):
    self.assertEqual(
        _apply_library_env(
            [*_EXTERNAL, "execution_targets.inference=jax:gpu"], "inference"
        ),
        {
            "JAX_PLATFORMS": "cuda,cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.85",
        },
    )
    self.assertEqual(
        _apply_library_env(
            [*_EXTERNAL, "execution_targets.trainer=torch:tpu"], "trainer"
        ),
        {
            "VERIFY_WEIGHTS": "false",
            "TPU_RAIDEN_DATA_NICS": "eth0",
            "PJRT_DEVICE": "TPU",
        },
    )


class PadAndEosIdsTest(absltest.TestCase):

  def test_returns_pad_and_eos_with_fallbacks(self):
    tok = mock.Mock(pad_token_id=2, eos_token_id=9)
    self.assertEqual(node_utils.pad_and_eos_ids(tok), (2, 9))

    tok_no_eos = mock.Mock(pad_token_id=5, eos_token_id=None)
    self.assertEqual(node_utils.pad_and_eos_ids(tok_no_eos), (5, 5))

    tok_none = mock.Mock(pad_token_id=None, eos_token_id=None)
    self.assertEqual(node_utils.pad_and_eos_ids(tok_none), (0, 0))


class TrajectoryStoreConfigTest(absltest.TestCase):

  def test_disabled_returns_none(self):
    hp = resolve_config.initialize([])
    self.assertIsNone(node_utils.trajectory_store_config(hp))

  def test_enabled_builds_config(self):
    hp = resolve_config.initialize([
        "trajectory_store_config.enable=true",
        "trajectory_store_config.dir=/tmp/store",
        "cluster_config.run_id=run_1",
    ])
    self.assertEqual(
        node_utils.trajectory_store_config(hp),
        {"backend": "file", "root_dir": "/tmp/store", "run_id": "run_1"},
    )

  def test_enabled_file_store_without_dir_uses_artifact_root(self):
    hp = resolve_config.initialize([
        *_EXTERNAL,
        "trajectory_store_config.enable=true",
        "trajectory_store_config.dir=",
        "cluster_config.run_id=run_1",
    ])
    self.assertEqual(
        node_utils.trajectory_store_config(hp),
        {
            "backend": "file",
            "root_dir": "/artifacts/run/trajectory_store",
            "run_id": "run_1",
        },
    )


class WorkerIdAndPortTest(absltest.TestCase):

  def test_local_target_uses_fixed_local_worker_id(self):
    # The k8s ids are always resolved, but only used on target=k8s.
    hp = resolve_config.initialize(["cluster_config.k8s.trainer_id=ignored"])
    self.assertEqual(
        node_utils.worker_id(hp, "trainer", "trainer-0"), "trainer-0"
    )

  def test_k8s_target_uses_role_id(self):
    hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        "agentic_grpo_config.beta=0.0",
        "cluster_config.k8s.trainer_id=trainer-1",
        "cluster_config.k8s.rollout_id=roll-1",
        "cluster_config.k8s.inference_id=inf-1",
    ])
    self.assertEqual(
        node_utils.worker_id(hp, "trainer", "trainer-0"), "trainer-1"
    )
    self.assertEqual(node_utils.worker_id(hp, "rollout", "r-0"), "roll-1")
    self.assertEqual(node_utils.worker_id(hp, "inference", "i-0"), "inf-1")

  def test_k8s_rollout_replica_appends_index_from_env(self):
    hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.k8s.trainer_id=trainer-1",
        "cluster_config.k8s.rollout_id=roll-1",
        "cluster_config.rollout_replicas=2",
        # `k8s.sh` deploys no reference worker.
        "agentic_grpo_config.beta=0.0",
    ])
    replica_env = node_utils.ROLLOUT_REPLICA_ENV
    with mock.patch.dict(os.environ, {replica_env: "1"}):
      self.assertEqual(node_utils.worker_id(hp, "rollout", "r-0"), "roll-1-1")
      # Only rollout replicas carry an index.
      self.assertEqual(
          node_utils.worker_id(hp, "trainer", "trainer-0"), "trainer-1"
      )
    with mock.patch.dict(os.environ, {replica_env: "2"}):
      with self.assertRaisesRegex(ValueError, "out of range"):
        node_utils.worker_id(hp, "rollout", "r-0")
    env = {k: v for k, v in os.environ.items() if k != replica_env}
    with mock.patch.dict(os.environ, env, clear=True):
      with self.assertRaisesRegex(ValueError, "must be set"):
        node_utils.worker_id(hp, "rollout", "r-0")

  def test_external_target_uses_fixed_local_worker_ids(self):
    hp = resolve_config.initialize(list(_EXTERNAL))
    replica_env = node_utils.ROLLOUT_REPLICA_ENV
    env = {k: v for k, v in os.environ.items() if k != replica_env}
    with mock.patch.dict(os.environ, env, clear=True):
      for role, local_worker_id in (
          ("trainer", "trainer-0"),
          ("rollout", "rollout-0"),
          ("inference", "reference-inference-0"),
      ):
        self.assertEqual(
            node_utils.worker_id(hp, role, local_worker_id), local_worker_id
        )
    # Trainer and inference ignore `TUNIX_ROLLOUT_REPLICA`; a single rollout
    # accepts index "0" (still returning `local_worker_id`) and rejects an
    # out-of-range or malformed index.
    with mock.patch.dict(os.environ, {replica_env: "5"}):
      self.assertEqual(
          node_utils.worker_id(hp, "trainer", "trainer-0"), "trainer-0"
      )
      self.assertEqual(
          node_utils.worker_id(hp, "inference", "reference-inference-0"),
          "reference-inference-0",
      )
      with self.assertRaisesRegex(
          ValueError, "out of range for cluster_config.rollout_replicas=1"
      ):
        node_utils.worker_id(hp, "rollout", "rollout-0")
    with mock.patch.dict(os.environ, {replica_env: "0"}):
      self.assertEqual(
          node_utils.worker_id(hp, "rollout", "rollout-0"), "rollout-0"
      )

  def test_external_rollout_replica_takes_index_from_env(self):
    hp = resolve_config.initialize(
        [*_EXTERNAL, "cluster_config.rollout_replicas=3"]
    )
    replica_env = node_utils.ROLLOUT_REPLICA_ENV
    with mock.patch.dict(os.environ, {replica_env: "2"}):
      self.assertEqual(
          node_utils.worker_id(hp, "rollout", "rollout-0"), "rollout-2"
      )
      # Only rollout replicas carry an index.
      self.assertEqual(
          node_utils.worker_id(hp, "trainer", "trainer-0"), "trainer-0"
      )
    with mock.patch.dict(os.environ, {replica_env: "3"}):
      with self.assertRaisesRegex(
          ValueError, "out of range for cluster_config.rollout_replicas=3"
      ):
        node_utils.worker_id(hp, "rollout", "rollout-0")
    for bad_replica in ("", "x", "+1", "-1", " 0"):
      with self.subTest(bad_replica=bad_replica):
        with mock.patch.dict(os.environ, {replica_env: bad_replica}):
          with self.assertRaisesRegex(
              ValueError, f"{replica_env} must be a non-negative integer"
          ):
            node_utils.worker_id(hp, "rollout", "rollout-0")
    env = {k: v for k, v in os.environ.items() if k != replica_env}
    with mock.patch.dict(os.environ, env, clear=True):
      with self.assertRaisesRegex(ValueError, f"{replica_env} must be set"):
        node_utils.worker_id(hp, "rollout", "rollout-0")

  def test_rollout_replica_index_reads_and_validates_env(self):
    single_hp = resolve_config.initialize([
        "cluster_config.target=k8s",
        "cluster_config.k8s.rollout_id=exp-v2-9",
        "agentic_grpo_config.beta=0.0",
    ])
    replica_env = node_utils.ROLLOUT_REPLICA_ENV
    env = {k: v for k, v in os.environ.items() if k != replica_env}
    with mock.patch.dict(os.environ, env, clear=True):
      # Numeric suffix in a single-replica k8s rollout_id does not shift index.
      self.assertEqual(node_utils.rollout_replica_index(single_hp), 0)

    multi_hp = resolve_config.initialize(
        [*_EXTERNAL, "cluster_config.rollout_replicas=4"]
    )
    with mock.patch.dict(os.environ, {replica_env: "3"}):
      self.assertEqual(node_utils.rollout_replica_index(multi_hp), 3)

  def test_service_port_reads_role_port(self):
    port_env = node_utils.WORKER_PORT_ENV
    env = {k: v for k, v in os.environ.items() if k != port_env}
    for target in ("local", "k8s"):
      hp = resolve_config.initialize([
          f"cluster_config.target={target}",
          "cluster_config.roles.rollout.port=20051",
          "agentic_grpo_config.beta=0.0",
      ])
      with self.subTest(target=target):
        with mock.patch.dict(os.environ, env, clear=True):
          self.assertEqual(node_utils.service_port(hp, "trainer"), 20000)
          self.assertEqual(node_utils.service_port(hp, "rollout"), 20051)
          self.assertEqual(node_utils.service_port(hp, "inference"), 20002)
        # The port variable is only for the external target.
        with mock.patch.dict(os.environ, {port_env: "41234"}):
          with self.assertRaisesRegex(
              ValueError,
              f"{port_env} is only for cluster_config.target=external",
          ):
            node_utils.service_port(hp, "trainer")

  def test_external_service_port_reads_worker_port_env(self):
    hp = resolve_config.initialize(list(_EXTERNAL))
    port_env = node_utils.WORKER_PORT_ENV
    with mock.patch.dict(os.environ, {port_env: "41234"}):
      for role in ("trainer", "rollout", "inference"):
        self.assertEqual(node_utils.service_port(hp, role), 41234)
    env = {k: v for k, v in os.environ.items() if k != port_env}
    with mock.patch.dict(os.environ, env, clear=True):
      with self.assertRaisesRegex(ValueError, f"{port_env} must be set"):
        node_utils.service_port(hp, "trainer")
    for port in ("", "port", "-1", "0", "65536", " 41234"):
      with self.subTest(port=port):
        with mock.patch.dict(os.environ, {port_env: port}):
          with self.assertRaisesRegex(
              ValueError, f"{port_env} must be a port number"
          ):
            node_utils.service_port(hp, "rollout")


class SetupOtelMetricsTest(absltest.TestCase):

  def test_names_the_service_and_tags_role_run_and_worker(self):
    hp = resolve_config.initialize([
        "cluster_config.run_id=run_1",
        "otel_config.enable=true",
        "otel_config.endpoint=127.0.0.1:4317",
        "otel_config.export_interval_ms=5000",
        "otel_config.export_timeout_s=2.5",
    ])
    with mock.patch.object(
        otel_setup, "setup_metrics", return_value=True
    ) as setup_metrics:
      self.assertTrue(
          node_utils.setup_otel_metrics(hp, "rollout", "rollout-0")
      )
      node_utils.setup_otel_metrics(hp, "orchestrator", worker_id_str=None)
    self.assertEqual(
        setup_metrics.call_args_list,
        [
            mock.call(
                service_name="tunix-rollout",
                endpoint="http://127.0.0.1:4317",
                export_interval_ms=5000,
                export_timeout_s=2.5,
                resource_attributes={
                    "tunix.role": "rollout",
                    "tunix.run_id": "run_1",
                    "tunix.worker_id": "rollout-0",
                },
                export_dir="",
                jsonl_flush_interval_ms=otel_setup.DEFAULT_JSONL_FLUSH_INTERVAL_MS,
            ),
            # The orchestrator registers no worker id.
            mock.call(
                service_name="tunix-orchestrator",
                endpoint="http://127.0.0.1:4317",
                export_interval_ms=5000,
                export_timeout_s=2.5,
                resource_attributes={
                    "tunix.role": "orchestrator",
                    "tunix.run_id": "run_1",
                },
                export_dir="",
                jsonl_flush_interval_ms=otel_setup.DEFAULT_JSONL_FLUSH_INTERVAL_MS,
            ),
        ],
    )

  def test_orchestrator_logs_filtered_dashboard_url_when_configured(self):
    hp = resolve_config.initialize([
        "cluster_config.run_id=run_a,b+c",
        "otel_config.enable=true",
        "otel_config.dashboard_id=dash-99",
        "otel_config.dashboard_project=proj-1",
    ])
    with mock.patch.object(otel_setup, "setup_metrics", return_value=True):
      with self.assertLogs(level="INFO") as logs:
        self.assertTrue(
            node_utils.setup_otel_metrics(
                hp, "orchestrator", worker_id_str=None
            )
        )
    self.assertTrue(
        any(
            "builder/dash-99;filters=type:mlabel,key:tunix_run_id,"
            "val:run_a%5C%2Cb%5C%2Bc,var:tunix_run_id?project=proj-1"
            in msg
            for msg in logs.output
        ),
        msg=logs.output,
    )

  def test_does_not_log_dashboard_url_when_not_applicable(self):
    configured = resolve_config.initialize([
        "cluster_config.run_id=run_42",
        "otel_config.enable=true",
        "otel_config.dashboard_id=dash-99",
        "otel_config.dashboard_project=proj-1",
    ])
    unconfigured = resolve_config.initialize([
        "cluster_config.run_id=run_42",
        "otel_config.enable=true",
    ])
    for label, hp, role, installed in (
        ("worker_role", configured, "rollout", True),
        ("setup_disabled", configured, "orchestrator", False),
        ("no_dashboard", unconfigured, "orchestrator", True),
    ):
      with self.subTest(case=label):
        with mock.patch.object(
            otel_setup, "setup_metrics", return_value=installed
        ):
          with self.assertNoLogs(level="INFO"):
            self.assertEqual(
                node_utils.setup_otel_metrics(hp, role, worker_id_str=None),
                installed,
            )

  def test_passes_colocated_trajectory_store_export_dir(self):
    hp = resolve_config.initialize([
        "cluster_config.run_id=run_coloc",
        "trajectory_store_config.enable=true",
        "trajectory_store_config.backend=file",
        "trajectory_store_config.dir=gs://test-bucket/trajs",
        "otel_config.enable=true",
        "otel_config.jsonl_flush_interval_ms=15000",
    ])
    with mock.patch.object(
        otel_setup, "setup_metrics", return_value=True
    ) as sm:
      self.assertTrue(node_utils.setup_otel_metrics(hp, "orchestrator", None))
    self.assertEqual(
        sm.call_args.kwargs["export_dir"],
        "gs://test-bucket/trajs/run_coloc/otel",
    )
    self.assertEqual(sm.call_args.kwargs["jsonl_flush_interval_ms"], 15000)


class FlushOtelOnExitTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("normal_installed", True, True, None, 1),
      ("disabled", False, True, None, 0),
      ("pre_setup_error", True, False, RuntimeError("bad config"), 0),
      ("post_setup_error", True, True, RuntimeError("boom"), 1),
      ("post_setup_sigterm", True, True, SystemExit(143), 1),
  )
  def test_flushes_only_when_setup_succeeded(
      self,
      installed: bool,
      call_setup: bool,
      exc: BaseException | None,
      expected_shutdown_calls: int,
  ):
    hp = resolve_config.initialize(["cluster_config.run_id=run_1"])
    events: list[str] = []

    @node_utils.flush_otel_on_exit
    def _run() -> str:
      if call_setup:
        node_utils.setup_otel_metrics(hp, "orchestrator", worker_id_str=None)
      events.append("body")
      if exc is not None:
        raise exc
      return "ok"

    with (
        mock.patch.object(otel_setup, "setup_metrics", return_value=installed),
        mock.patch.object(
            otel_setup,
            "shutdown_metrics",
            side_effect=lambda: events.append("shutdown"),
        ) as shutdown_metrics,
    ):
      if exc is not None:
        with self.assertRaises(type(exc)):
          _run()
      else:
        self.assertEqual(_run(), "ok")
    self.assertEqual(shutdown_metrics.call_count, expected_shutdown_calls)
    expected_events = (
        ["body", "shutdown"] if expected_shutdown_calls else ["body"]
    )
    self.assertEqual(events, expected_events)

  def test_isolates_sibling_threads(self):
    hp = resolve_config.initialize(["cluster_config.run_id=run_1"])
    ready, release = threading.Event(), threading.Event()

    @node_utils.flush_otel_on_exit
    def _installed_thread() -> None:
      node_utils.setup_otel_metrics(hp, "orchestrator", worker_id_str=None)
      ready.set()
      release.wait(timeout=5.0)

    @node_utils.flush_otel_on_exit
    def _failing_pre_setup() -> None:
      raise RuntimeError("pre-setup")

    with (
        mock.patch.object(otel_setup, "setup_metrics", return_value=True),
        mock.patch.object(otel_setup, "shutdown_metrics") as shutdown_metrics,
    ):
      worker_thread = threading.Thread(target=_installed_thread)
      worker_thread.start()
      self.assertTrue(ready.wait(timeout=5.0))
      with self.assertRaises(RuntimeError):
        _failing_pre_setup()
      shutdown_metrics.assert_not_called()
      release.set()
      worker_thread.join(timeout=5.0)
    shutdown_metrics.assert_called_once_with()


class OptionalBoolTest(absltest.TestCase):

  def test_absent_or_null_key_is_none(self):
    self.assertIsNone(node_utils.optional_bool({}, "flag"))
    self.assertIsNone(node_utils.optional_bool({"flag": None}, "flag"))

  def test_set_key_is_bool(self):
    self.assertIs(node_utils.optional_bool({"flag": True}, "flag"), True)
    self.assertIs(node_utils.optional_bool({"flag": False}, "flag"), False)
    self.assertIs(node_utils.optional_bool({"flag": 1}, "flag"), True)


class _StubWorker(abstract_worker.Worker):
  """Minimal concrete `Worker` for exercising `serve_worker` lifecycle hooks."""

  def __init__(self, *, stop_error: Exception | None = None) -> None:
    self._stop_error = stop_error
    self.on_stop_callbacks: list[Callable[[bool], None] | None] = []

  def set_on_stop(self, callback: Callable[[bool], None] | None) -> None:
    self.on_stop_callbacks.append(callback)
    super().set_on_stop(callback)

  def initialize(self) -> datatypes.Response:
    self.state = datatypes.WorkerState.INITIALIZING
    self.state = datatypes.WorkerState.READY
    return datatypes.Response()

  def compile(self, dummy_data: object) -> datatypes.Response:
    del dummy_data
    return datatypes.Response()

  def start(self) -> datatypes.Response:
    return datatypes.Response()

  def stop(self, *, abort: bool = False) -> datatypes.Response:
    try:
      self.state = datatypes.WorkerState.STOPPED
      if self._stop_error is not None:
        abort = True
        raise self._stop_error
      return datatypes.Response(
          metadata={"stopped": True, "abort": bool(abort)}
      )
    finally:
      self._notify_stopped(abort)

  def info(self) -> datatypes.WorkerInfo:
    return datatypes.WorkerInfo(
        worker_id="rollout-0", roles=frozenset({"rollout"})
    )

  def heartbeat(self) -> datatypes.HealthReport:
    return datatypes.HealthReport(state=self.state)


class ServeWorkerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.context = mock.MagicMock()
    self.context.allocated_chips.return_value = None
    self.context.ipc.discovery.check_session_changed.return_value = False
    self.worker = _StubWorker()
    self.server = mock.MagicMock(
        spec=remote_execution.GrpcRemoteExecutionServer
    )
    self.server.start_serving_async = mock.AsyncMock()
    self.server.stop_serving = mock.AsyncMock()
    self.server.wait_for_pending_responses = mock.AsyncMock(return_value=True)
    self._server_patcher = mock.patch.object(
        remote_execution,
        "GrpcRemoteExecutionServer",
        return_value=self.server,
    )
    self.mock_server_cls = self._server_patcher.start()
    self.addCleanup(self._server_patcher.stop)
    # Guard the test runner against accidental real `os._exit(1)` calls.
    self.mock_hard_exit = self.enter_context(
        mock.patch.object(node_utils, "_hard_exit")
    )

  def test_registers_allocated_chips_when_present(self):
    self.context.allocated_chips.return_value = 4
    self._serve()
    raw = self.context.ipc.discovery.register.call_args.kwargs["metadata"]
    metadata = pickle.loads(raw)  # pylint: disable=g-unsafe-pickle-load
    self.assertEqual(metadata[datatypes.ALLOCATED_CHIPS_METADATA_KEY], 4)

  def test_omits_allocated_chips_when_none(self):
    self._serve()
    raw = self.context.ipc.discovery.register.call_args.kwargs["metadata"]
    metadata = pickle.loads(raw)  # pylint: disable=g-unsafe-pickle-load
    self.assertNotIn(datatypes.ALLOCATED_CHIPS_METADATA_KEY, metadata)

  def _serve(
      self,
      *,
      worker: _StubWorker | None = None,
      graceful_drain_fn: Callable[[float], Awaitable[None]] | None = None,
      graceful_drain_timeout_s: float = 0.0,
      drain_fn: Callable[[], Awaitable[None] | None] | None = None,
      close_fn: Callable[[], None] | None = None,
      signal_to_send: signal.Signals | None = signal.SIGTERM,
  ) -> None:
    """Runs `serve_worker`, firing `signal_to_send`'s handler once attached.

    With `signal_to_send=None`, `add_signal_handler` raises
    `NotImplementedError` (as on platforms without signal support) and the
    serving task is cancelled instead.

    Args:
      worker: Worker service passed to `serve_worker`; defaults to
        `self.worker`.
      graceful_drain_fn: Passed through to `serve_worker`.
      graceful_drain_timeout_s: Passed through to `serve_worker`.
      drain_fn: Passed through to `serve_worker`.
      close_fn: Passed through to `serve_worker`.
      signal_to_send: Signal whose registered handler is invoked, or None.
    """
    target_worker = self.worker if worker is None else worker

    async def _run() -> None:
      loop = asyncio.get_running_loop()

      def _add_signal_handler(
          sig: signal.Signals, callback: Callable[[], None]
      ):
        if signal_to_send is None:
          raise NotImplementedError
        if sig == signal_to_send:
          loop.call_soon(callback)

      with mock.patch.object(
          loop, "add_signal_handler", side_effect=_add_signal_handler
      ):
        task = asyncio.ensure_future(
            node_utils.serve_worker(
                target_worker,
                process_context=self.context,
                role="rollout",
                worker_id_str="rollout-0",
                port=20001,
                config_sha256="config-sha",
                extra_metadata={"trajectory_store_config": {"backend": "file"}},
                graceful_drain_fn=graceful_drain_fn,
                graceful_drain_timeout_s=graceful_drain_timeout_s,
                drain_fn=drain_fn,
                close_fn=close_fn,
            )
        )
        if signal_to_send is None:
          await asyncio.sleep(0)
          task.cancel()
        await task

    asyncio.run(_run())

  def _serve_until_remote_stop(
      self,
      *,
      abort: bool,
      calls: list[str],
      graceful_drain_fn: Callable[[float], Awaitable[None]] | None = None,
      graceful_drain_timeout_s: float = 0.0,
      drain_fn: Callable[[], Awaitable[None] | None] | None = None,
      abort_hard_exit_s: float = node_utils._ABORT_HARD_EXIT_S,  # pylint: disable=protected-access
  ) -> None:
    """Runs `serve_worker` and invokes `worker.stop(abort=...)` off-thread."""
    registered = asyncio.Event()
    self.context.ipc.discovery.register.side_effect = (
        lambda **_: registered.set()
    )

    def _check_on_stop_registered(_: int) -> None:
      self.assertLen(self.worker.on_stop_callbacks, 1)
      self.assertIsNotNone(self.worker.on_stop_callbacks[0])

    self.server.start_serving_async.side_effect = _check_on_stop_registered
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )
    resolved_drain = (
        (lambda: calls.append("drain")) if drain_fn is None else drain_fn
    )

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with mock.patch.object(loop, "add_signal_handler"):
        task = asyncio.create_task(
            node_utils.serve_worker(
                self.worker,
                process_context=self.context,
                role="rollout",
                worker_id_str="rollout-0",
                port=20001,
                config_sha256="config-sha",
                graceful_drain_fn=graceful_drain_fn,
                graceful_drain_timeout_s=graceful_drain_timeout_s,
                drain_fn=resolved_drain,
                close_fn=lambda: calls.append("close"),
                abort_hard_exit_s=abort_hard_exit_s,
            )
        )
        await registered.wait()
        stop_thread = threading.Thread(
            target=lambda: self.worker.stop(abort=abort)
        )
        stop_thread.start()
        try:
          await task
        finally:
          stop_thread.join(timeout=5.0)

    asyncio.run(_run())

  def test_registers_drains_and_stops_on_sigterm(self):
    drained: list[str] = []

    async def _drain() -> None:
      drained.append("drained")

    self._serve(drain_fn=_drain)

    self.mock_server_cls.assert_called_once_with(self.worker)
    self.server.start_serving_async.assert_called_once_with(20001)
    self.context.ipc.discovery.register.assert_called_once()
    registered = pickle.loads(
        self.context.ipc.discovery.register.call_args.kwargs["metadata"]
    )
    self.assertEqual(
        registered,
        {
            "service_type": "rollout",
            "service_port": 20001,
            "worker_id": "rollout-0",
            "instance_id": self.worker.instance_id,
            node_utils.CONFIG_SHA256_METADATA_KEY: "config-sha",
            "trajectory_store_config": {"backend": "file"},
        },
    )
    self.assertLen(self.worker.instance_id, 32)
    self.assertEqual(drained, ["drained"])
    self.server.stop_serving.assert_called_once()
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_sigint_and_sync_drain_fn(self):
    drain = mock.Mock(return_value=None)
    self._serve(drain_fn=drain, signal_to_send=signal.SIGINT)
    drain.assert_called_once_with()
    self.server.stop_serving.assert_called_once()

  def test_stops_without_drain_fn_when_cancelled_without_signal_support(self):
    self._serve(signal_to_send=None)
    self.server.stop_serving.assert_called_once()

  def test_close_runs_after_sync_drain_failure(self):
    calls: list[str] = []
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )

    def _failing_drain() -> None:
      calls.append("drain")
      raise RuntimeError("drain failed")

    self._serve(
        drain_fn=_failing_drain,
        close_fn=lambda: calls.append("close"),
    )
    self.assertEqual(calls, ["stop_serving", "drain", "close"])
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_stops_server_and_raises_when_registration_fails(self):
    self.context.ipc.discovery.register.side_effect = RuntimeError(
        "discovery down"
    )
    drain = mock.Mock(return_value=None)
    close = mock.Mock(return_value=None)
    with self.assertRaisesRegex(RuntimeError, "discovery down"):
      self._serve(drain_fn=drain, close_fn=close)
    drain.assert_called_once_with()
    self.server.stop_serving.assert_called_once()
    close.assert_called_once_with()
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_stops_serving_then_drains_then_closes(self):
    calls: list[str] = []

    def _drain() -> None:
      calls.append("drain")

    def _stop_serving(grace: float) -> None:
      del grace  # Unused.
      calls.append("stop_serving")

    def _close() -> None:
      calls.append("close")

    self.server.stop_serving.side_effect = _stop_serving
    self._serve(drain_fn=_drain, close_fn=_close)
    self.assertEqual(calls, ["stop_serving", "drain", "close"])

  def test_sigterm_stops_serving_before_async_drain_cancels_worker(self):
    calls: list[str] = []

    async def _stop_serving(grace: float) -> None:
      del grace  # Unused.
      # Worker must not have been stopped/cancelled yet while gRPC is open.
      self.assertNotEqual(self.worker.state, datatypes.WorkerState.STOPPED)
      calls.append("stop_serving")

    async def _drain() -> None:
      calls.append("worker_stop")
      self.worker.stop()
      calls.append("sampler_stop")

    self.server.stop_serving.side_effect = _stop_serving
    self._serve(drain_fn=_drain, signal_to_send=signal.SIGTERM)
    self.assertEqual(calls, ["stop_serving", "worker_stop", "sampler_stop"])
    self.assertEqual(self.worker.state, datatypes.WorkerState.STOPPED)
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_sigint_and_cancel_stop_serving_before_drain(self):
    for sig in (signal.SIGINT, None):
      with self.subTest(sig=sig):
        calls: list[str] = []
        worker = _StubWorker()
        self.server.stop_serving.side_effect = (
            lambda calls=calls, **_: calls.append("stop_serving")
        )
        self._serve(
            worker=worker,
            drain_fn=lambda calls=calls: calls.append("drain"),
            close_fn=lambda calls=calls: calls.append("close"),
            signal_to_send=sig,
        )
        self.assertEqual(calls, ["stop_serving", "drain", "close"])

  def test_drains_and_closes_and_raises_when_stop_serving_fails(self):
    calls: list[str] = []

    async def _failing_stop_serving(grace: float) -> None:
      del grace  # Unused.
      calls.append("stop_serving")
      raise RuntimeError("stop failed")

    self.server.stop_serving.side_effect = _failing_stop_serving

    async def _drain() -> None:
      calls.append("drain")

    def _close() -> None:
      calls.append("close")

    with self.assertRaisesRegex(RuntimeError, "stop failed"):
      self._serve(drain_fn=_drain, close_fn=_close)
    self.assertEqual(calls, ["stop_serving", "drain", "close"])
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_close_runs_after_async_drain_failure(self):
    calls: list[str] = []
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )

    async def _failing_drain() -> None:
      calls.append("drain")
      raise RuntimeError("async drain failed")

    self._serve(
        drain_fn=_failing_drain,
        close_fn=lambda: calls.append("close"),
    )
    self.assertEqual(calls, ["stop_serving", "drain", "close"])
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_closes_and_raises_when_stop_serving_fails(self):
    self.server.stop_serving.side_effect = RuntimeError("stop failed")
    close = mock.Mock(return_value=None)
    with self.assertRaisesRegex(RuntimeError, "stop failed"):
      self._serve(close_fn=close)
    close.assert_called_once_with()
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_close_failure_raises_after_stop_serving(self):
    close = mock.Mock(side_effect=RuntimeError("close failed"))
    with self.assertRaisesRegex(RuntimeError, "close failed"):
      self._serve(close_fn=close, signal_to_send=signal.SIGINT)
    self.server.stop_serving.assert_called_once()
    close.assert_called_once_with()
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_clean_remote_stop_wakes_drains_closes_and_returns_cleanly(self):
    calls: list[str] = []
    self._serve_until_remote_stop(abort=False, calls=calls)
    self.assertEqual(calls, ["stop_serving", "drain", "close"])
    self.assertEqual(self.worker.state, datatypes.WorkerState.STOPPED)
    self.assertLen(self.worker.on_stop_callbacks, 2)
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_abort_remote_stop_drains_closes_and_exits_nonzero(self):
    calls: list[str] = []
    with self.assertRaises(SystemExit) as cm:
      self._serve_until_remote_stop(abort=True, calls=calls)
    self.assertEqual(cm.exception.code, 1)
    self.assertEqual(calls, ["stop_serving", "drain", "close"])
    self.assertEqual(self.worker.state, datatypes.WorkerState.STOPPED)
    self.assertLen(self.worker.on_stop_callbacks, 2)
    self.assertIsNone(self.worker.on_stop_callbacks[-1])

  def test_sigterm_drain_stop_failure_escalates_to_nonzero_exit(self):
    failing_worker = _StubWorker(stop_error=RuntimeError("cleanup failed"))
    calls: list[str] = []
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )

    def _drain() -> None:
      calls.append("drain")
      failing_worker.stop()

    with self.assertRaises(SystemExit) as cm:
      self._serve(
          worker=failing_worker,
          drain_fn=_drain,
          close_fn=lambda: calls.append("close"),
      )
    self.assertEqual(cm.exception.code, 1)
    self.assertEqual(calls, ["stop_serving", "drain", "close"])
    self.assertIsNone(failing_worker.on_stop_callbacks[-1])

  def test_stops_serving_with_a_grace_period_for_the_stop_rpc(self):
    self._serve()
    self.server.stop_serving.assert_awaited_once_with(
        grace=node_utils._STOP_SERVING_GRACE_S  # pylint: disable=protected-access
    )

  def test_removes_its_signal_handlers_before_stopping_and_draining(self):
    calls: list[str] = []
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with (
          mock.patch.object(
              loop,
              "add_signal_handler",
              side_effect=lambda sig, callback: (
                  loop.call_soon(callback) if sig == signal.SIGTERM else None
              ),
          ),
          mock.patch.object(
              loop,
              "remove_signal_handler",
              side_effect=lambda sig: calls.append(f"remove:{sig.name}"),
          ),
      ):
        await node_utils.serve_worker(
            self.worker,
            process_context=self.context,
            role="trainer",
            worker_id_str="trainer-0",
            port=20000,
            config_sha256="config-sha",
            drain_fn=lambda: calls.append("drain"),
        )

    asyncio.run(_run())
    self.assertEqual(
        calls, ["remove:SIGINT", "remove:SIGTERM", "stop_serving", "drain"]
    )

  def test_close_failure_after_a_failed_stop_exits_nonzero(self):
    # The trainer node stops its worker in `close_fn`. A failed stop escalates
    # to an abort and re-raises; the process still exits 1.
    failing_worker = _StubWorker(stop_error=RuntimeError("cleanup failed"))

    def _close() -> None:
      failing_worker.stop()

    with self.assertRaises(SystemExit) as cm:
      self._serve(worker=failing_worker, close_fn=_close)
    self.assertEqual(cm.exception.code, 1)
    self.assertIsNone(failing_worker.on_stop_callbacks[-1])

  def test_unregisters_on_stop_when_start_serving_fails(self):
    def _fail_after_check(_: int) -> None:
      self.assertLen(self.worker.on_stop_callbacks, 1)
      self.assertIsNotNone(self.worker.on_stop_callbacks[0])
      raise OSError("port in use")

    self.server.start_serving_async.side_effect = _fail_after_check
    drain = mock.Mock()
    close = mock.Mock()
    with self.assertRaisesRegex(OSError, "port in use"):
      self._serve(drain_fn=drain, close_fn=close)
    self.assertLen(self.worker.on_stop_callbacks, 2)
    self.assertIsNone(self.worker.on_stop_callbacks[-1])
    self.context.ipc.discovery.register.assert_not_called()
    drain.assert_not_called()
    self.server.stop_serving.assert_not_called()
    close.assert_not_called()

  def test_abort_hard_exit_fires_when_teardown_hangs(self):
    hard_exit_fired = threading.Event()
    calls: list[str] = []

    def _wedged_drain() -> None:
      hard_exit_fired.wait(timeout=5.0)

    with mock.patch.object(
        node_utils,
        "_hard_exit",
        side_effect=lambda _code: hard_exit_fired.set(),
    ) as mock_hard_exit:
      with self.assertRaises(SystemExit) as cm:
        self._serve_until_remote_stop(
            abort=True,
            calls=calls,
            drain_fn=_wedged_drain,
            abort_hard_exit_s=0.05,
        )
    self.assertEqual(cm.exception.code, 1)
    self.assertTrue(hard_exit_fired.is_set())
    mock_hard_exit.assert_called_once_with(1)

  def test_abort_hard_exit_not_armed_on_clean_stop(self):
    calls: list[str] = []
    with mock.patch.object(node_utils, "_hard_exit") as mock_hard_exit:
      # Normal stop (abort=False) does not arm the timer even when drain exceeds
      # `abort_hard_exit_s`.
      self._serve_until_remote_stop(
          abort=False,
          calls=calls,
          drain_fn=lambda: time.sleep(0.05),
          abort_hard_exit_s=0.01,
      )
      mock_hard_exit.assert_not_called()

  def test_abort_hard_exit_cancelled_on_fast_abort(self):
    calls: list[str] = []
    with mock.patch.object(
        node_utils._AbortHardExitTimer,  # pylint: disable=protected-access
        "cancel",
        autospec=True,
        side_effect=node_utils._AbortHardExitTimer.cancel,  # pylint: disable=protected-access
    ) as spy_cancel:
      with self.assertRaises(SystemExit) as cm:
        self._serve_until_remote_stop(
            abort=True,
            calls=calls,
            abort_hard_exit_s=60.0,
        )
    self.assertEqual(cm.exception.code, 1)
    spy_cancel.assert_called_once()
    self.mock_hard_exit.assert_not_called()

  def test_abort_hard_exit_timer_edge_cases(self):
    # Disabled when delay_s <= 0.
    disabled = node_utils._AbortHardExitTimer("trainer-0", delay_s=0.0)  # pylint: disable=protected-access
    disabled.arm()
    self.assertIsNone(disabled._timer)  # pylint: disable=protected-access
    disabled.cancel()
    self.mock_hard_exit.assert_not_called()

    # Double-arm is idempotent (second arm does not leak an uncancelled timer).
    timer = node_utils._AbortHardExitTimer("trainer-0", delay_s=60.0)  # pylint: disable=protected-access
    timer.arm()
    first_timer = timer._timer  # pylint: disable=protected-access
    timer.arm()
    self.assertIs(timer._timer, first_timer)  # pylint: disable=protected-access
    timer.cancel()
    # Late arm after cancel is a no-op.
    timer.arm()
    self.assertIsNone(timer._timer)  # pylint: disable=protected-access
    self.mock_hard_exit.assert_not_called()

    # `arm_on_request` arms only for `stop(abort=True)`, never for clean stops
    # or unrelated methods carrying an `abort=True` kwarg.
    req_timer = node_utils._AbortHardExitTimer("trainer-0", delay_s=60.0)  # pylint: disable=protected-access
    for req in (
        remote_execution.ExecutionRequest(method_name="stop"),
        remote_execution.ExecutionRequest(
            method_name="stop", kwargs={"abort": False}
        ),
        remote_execution.ExecutionRequest(
            method_name="initialize", kwargs={"abort": True}
        ),
    ):
      req_timer.arm_on_request(req)
      self.assertIsNone(req_timer._timer)  # pylint: disable=protected-access
    req_timer.arm_on_request(
        remote_execution.ExecutionRequest(
            method_name="stop", kwargs={"abort": True}
        )
    )
    self.assertIsNotNone(req_timer._timer)  # pylint: disable=protected-access
    req_timer.cancel()

  def test_abort_hard_exit_fires_on_real_grpc_stop_while_initialize_wedged(
      self,
  ):
    self._server_patcher.stop()
    port = portpicker.pick_unused_port()
    init_started = threading.Event()
    release_init = threading.Event()
    stop_entered = threading.Event()
    hard_exit_fired = threading.Event()

    class _WedgedInitWorker(_StubWorker):

      @abstract_worker.offload_to_thread
      def initialize(self) -> datatypes.Response:
        init_started.set()
        release_init.wait(timeout=30.0)
        return datatypes.Response()

      @abstract_worker.offload_to_thread
      def stop(self, *, abort: bool = False) -> datatypes.Response:
        stop_entered.set()
        return super().stop(abort=abort)

    worker = _WedgedInitWorker()
    registered = asyncio.Event()
    self.context.ipc.discovery.register.side_effect = (
        lambda **_: registered.set()
    )

    with mock.patch.object(
        node_utils,
        "_hard_exit",
        side_effect=lambda _code: hard_exit_fired.set(),
    ) as mock_hard_exit:

      async def _run() -> None:
        loop = asyncio.get_running_loop()
        with mock.patch.object(loop, "add_signal_handler"):
          serve_task = asyncio.create_task(
              node_utils.serve_worker(
                  worker,
                  process_context=self.context,
                  role="trainer",
                  worker_id_str="trainer-0",
                  port=port,
                  config_sha256="config-sha",
                  abort_hard_exit_s=0.05,
              )
          )
          handle: remote_execution.GrpcRemoteActorHandle | None = None
          rpc_tasks: list[asyncio.Task[object]] = []
          try:
            await asyncio.wait_for(registered.wait(), timeout=5.0)
            handle = remote_execution.GrpcRemoteActorHandle(
                f"grpc://localhost:{port}", enable_bulk_transport=False
            )
            rpc_tasks.append(asyncio.create_task(handle.asubmit("initialize")))
            self.assertTrue(await asyncio.to_thread(init_started.wait, 5.0))
            # `stop(abort=True)` queues behind the wedged `initialize()` on
            # `_sync_executor`, yet the pre-dispatch hook still arms hard-exit.
            rpc_tasks.append(
                asyncio.create_task(handle.asubmit("stop", abort=True))
            )
            self.assertTrue(await asyncio.to_thread(hard_exit_fired.wait, 5.0))
            # Hard-exit must fire while `initialize()` is still wedged, before
            # `stop()` has even entered `_sync_executor`.
            self.assertFalse(stop_entered.is_set())
            release_init.set()
            await asyncio.wait_for(serve_task, timeout=5.0)
          finally:
            release_init.set()
            for task in rpc_tasks:
              if not task.done():
                task.cancel()
            if rpc_tasks:
              await asyncio.gather(*rpc_tasks, return_exceptions=True)
            if handle is not None:
              await handle.close()
            if not serve_task.done():
              serve_task.cancel()
              with contextlib.suppress(asyncio.CancelledError, SystemExit):
                await serve_task

      with self.assertRaises(SystemExit) as cm:
        asyncio.run(_run())
    self.assertEqual(cm.exception.code, 1)
    mock_hard_exit.assert_called_once_with(1)

  def test_watchdog_aborts_on_discovery_session_change(self):
    calls: list[str] = []
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )
    self.context.ipc.discovery.check_session_changed.side_effect = [
        False,
        True,
    ]
    worker = _StubWorker()
    worker.initialize()

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with mock.patch.object(loop, "add_signal_handler"):
        await node_utils.serve_worker(
            worker,
            process_context=self.context,
            role="trainer",
            worker_id_str="trainer-0",
            port=20000,
            config_sha256="config-sha",
            drain_fn=lambda: calls.append("drain"),
            close_fn=lambda: calls.append("close"),
            session_poll_interval_s=0.01,
        )

    with self.assertRaises(SystemExit) as cm:
      asyncio.run(_run())
    self.assertEqual(cm.exception.code, 1)
    self.assertEqual(calls, ["stop_serving", "drain", "close"])

  @parameterized.named_parameters(
      ("rpc_stop", "rpc"),
      ("sigterm_without_graceful_drain", "sigterm"),
  )
  def test_watchdog_clean_stop_wins_over_in_flight_probe(self, trigger: str):
    probe_started = threading.Event()
    release_probe = threading.Event()
    self.addCleanup(release_probe.set)
    watchdog_threads: list[threading.Thread] = []
    sigterm_cb: list[Callable[[], None]] = []

    def _slow_probe() -> bool:
      watchdog_threads.append(threading.current_thread())
      probe_started.set()
      release_probe.wait(timeout=5.0)
      return True

    self.context.ipc.discovery.check_session_changed.side_effect = _slow_probe

    async def _run() -> None:
      loop = asyncio.get_running_loop()

      def _add_sig(sig: signal.Signals, cb: Callable[[], None]) -> None:
        if sig == signal.SIGTERM:
          sigterm_cb.append(cb)

      with mock.patch.object(loop, "add_signal_handler", side_effect=_add_sig):
        serve_task = asyncio.create_task(
            node_utils.serve_worker(
                self.worker,
                process_context=self.context,
                role="trainer",
                worker_id_str="trainer-0",
                port=20000,
                config_sha256="config-sha",
                session_poll_interval_s=0.01,
            )
        )
        self.assertTrue(await asyncio.to_thread(probe_started.wait, 5.0))
        if trigger == "rpc":
          self.worker.stop(abort=False)
        else:
          self.assertLen(sigterm_cb, 1)
          sigterm_cb[0]()
        release_probe.set()
        # Join synchronously before `serve_task` resumes so any unguarded
        # watchdog abort would deterministically mutate `aborted` before exit.
        watchdog_threads[0].join(timeout=5.0)
        self.assertFalse(watchdog_threads[0].is_alive())
        await asyncio.wait_for(serve_task, timeout=5.0)

    # Must exit cleanly without raising SystemExit(1).
    with mock.patch.object(node_utils, "_hard_exit") as mock_hard_exit:
      asyncio.run(_run())
    mock_hard_exit.assert_not_called()

  def test_watchdog_stopped_when_serve_worker_cancelled(self):
    probe_started = threading.Event()
    release_probe = threading.Event()
    self.addCleanup(release_probe.set)
    watchdog_threads: list[threading.Thread] = []
    watchdog_stopped_before_drain: list[bool] = []

    def _slow_probe() -> bool:
      watchdog_threads.append(threading.current_thread())
      probe_started.set()
      release_probe.wait(timeout=5.0)
      return True

    def _drain() -> None:
      release_probe.set()
      watchdog_threads[0].join(timeout=5.0)
      watchdog_stopped_before_drain.append(not watchdog_threads[0].is_alive())

    self.context.ipc.discovery.check_session_changed.side_effect = _slow_probe

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with mock.patch.object(loop, "add_signal_handler"):
        serve_task = asyncio.create_task(
            node_utils.serve_worker(
                self.worker,
                process_context=self.context,
                role="trainer",
                worker_id_str="trainer-0",
                port=20000,
                config_sha256="config-sha",
                drain_fn=_drain,
                session_poll_interval_s=0.01,
            )
        )
        self.assertTrue(await asyncio.to_thread(probe_started.wait, 5.0))
        serve_task.cancel()
        await asyncio.wait_for(serve_task, timeout=5.0)

    # Cancelling `serve_worker` bypasses `_on_stop`, so the inner `finally`
    # must set `watchdog_stop` before teardown; otherwise the in-flight probe
    # would abort and turn cancellation into `SystemExit(1)`.
    with mock.patch.object(node_utils, "_hard_exit") as mock_hard_exit:
      asyncio.run(_run())
    self.assertEqual(watchdog_stopped_before_drain, [True])
    mock_hard_exit.assert_not_called()

  def test_watchdog_disabled_when_poll_interval_non_positive(self):
    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with mock.patch.object(loop, "add_signal_handler"):
        serve_task = asyncio.create_task(
            node_utils.serve_worker(
                self.worker,
                process_context=self.context,
                role="trainer",
                worker_id_str="trainer-0",
                port=20000,
                config_sha256="config-sha",
                session_poll_interval_s=0.0,
            )
        )
        await asyncio.sleep(0.05)
        self.worker.stop(abort=False)
        await asyncio.wait_for(serve_task, timeout=5.0)

    asyncio.run(_run())
    self.context.ipc.discovery.check_session_changed.assert_not_called()

  def test_watchdog_runs_while_event_loop_is_blocked(self):
    hard_exit_fired = threading.Event()
    self.context.ipc.discovery.check_session_changed.return_value = True

    with mock.patch.object(
        node_utils,
        "_hard_exit",
        side_effect=lambda _code: hard_exit_fired.set(),
    ) as mock_hard_exit:

      async def _run() -> None:
        loop = asyncio.get_running_loop()

        def _block_after_register(**_) -> None:
          # Simulate a synchronous RPC handler (such as
          # `RolloutWorker.initialize`) blocking the event loop after
          # registration until the daemon watchdog + hard-exit timer fire.
          loop.call_soon(lambda: hard_exit_fired.wait(timeout=5.0))

        self.context.ipc.discovery.register.side_effect = _block_after_register
        with mock.patch.object(loop, "add_signal_handler"):
          await node_utils.serve_worker(
              self.worker,
              process_context=self.context,
              role="rollout",
              worker_id_str="rollout-0",
              port=20001,
              config_sha256="config-sha",
              session_poll_interval_s=0.01,
              abort_hard_exit_s=0.05,
          )

      with self.assertRaises(SystemExit) as cm:
        asyncio.run(_run())
    self.assertEqual(cm.exception.code, 1)
    self.assertTrue(hard_exit_fired.is_set())
    mock_hard_exit.assert_called_once_with(1)

  def test_e2e_hard_killed_orchestrator_restart_recovers_worker(self):
    self._server_patcher.stop()
    orch_port = portpicker.pick_unused_port()
    worker_port = portpicker.pick_unused_port()
    orch_args = argparse.Namespace(discovery_port=orch_port, discovery_addrs="")
    worker_args = argparse.Namespace(
        discovery_port=worker_port, discovery_addrs=f"orch:{orch_port}"
    )
    registered_a = threading.Event()
    worker = _StubWorker()
    worker.initialize()

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with (
          local_context.LocalProcessContext(worker_args) as worker_ctx,
          mock.patch.object(loop, "add_signal_handler"),
      ):
        serve_task = asyncio.create_task(
            node_utils.serve_worker(
                worker,
                process_context=worker_ctx,
                role="rollout",
                worker_id_str="rollout-0",
                port=worker_port,
                config_sha256="config-sha",
                session_poll_interval_s=0.02,
            )
        )
        with local_context.LocalDiscoveryContext(orch_args) as orch_a:
          orch_a.on_register(lambda h, p, m: registered_a.set())
          self.assertTrue(
              await asyncio.to_thread(registered_a.wait, 5.0),
              "Worker failed to register with orchestrator A.",
          )
        # Orchestrator A died without calling `stop()` on the worker.
        with local_context.LocalDiscoveryContext(orch_args) as orch_b:
          orch_b.on_register(lambda h, p, m: None)
          await asyncio.wait_for(serve_task, timeout=5.0)

    with self.assertRaises(SystemExit) as cm:
      asyncio.run(_run())
    self.assertEqual(cm.exception.code, 1)

  @parameterized.named_parameters(
      ("negative", -1.0),
      ("nan", float("nan")),
      ("inf", float("inf")),
      ("bool", True),
  )
  def test_serve_worker_rejects_invalid_graceful_drain_timeout(
      self, bad_timeout: float
  ):
    with self.assertRaisesRegex(ValueError, "graceful_drain_timeout_s"):
      self._serve(graceful_drain_timeout_s=bad_timeout)
    self.server.start_serving_async.assert_not_awaited()

  @parameterized.named_parameters(
      ("sigterm_async", signal.SIGTERM, False, 12.5, 0.05),
      ("sigint_async", signal.SIGINT, False, 12.5, 0.05),
      ("sigterm_async_error", signal.SIGTERM, True, 12.5, 0.05),
      ("sigterm_budget_exhausted", signal.SIGTERM, False, 0.01, 0.05),
  )
  def test_signal_runs_graceful_drain_before_stop_serving_and_continues_on_err(
      self,
      sig: signal.Signals,
      raise_err: bool,
      budget_s: float,
      drain_sleep_s: float,
  ):
    calls: list[str] = []
    seen_drain_timeouts: list[float] = []
    seen_wait_timeouts: list[float] = []
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )

    async def _wait_pending(timeout_s: float) -> bool:
      calls.append("wait_pending_responses")
      seen_wait_timeouts.append(timeout_s)
      return True

    self.server.wait_for_pending_responses.side_effect = _wait_pending

    async def _async_gd(timeout_s: float) -> None:
      calls.append("graceful_drain")
      seen_drain_timeouts.append(timeout_s)
      await asyncio.sleep(drain_sleep_s)
      if raise_err:
        raise RuntimeError("drain boom")

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with (
          mock.patch.object(
              loop,
              "add_signal_handler",
              side_effect=lambda s, cb: (
                  loop.call_soon(cb) if s == sig else None
              ),
          ),
          mock.patch.object(
              loop,
              "remove_signal_handler",
              side_effect=lambda s: calls.append(f"remove:{s.name}"),
          ),
      ):
        await node_utils.serve_worker(
            _StubWorker(),
            process_context=self.context,
            role="rollout",
            worker_id_str="rollout-0",
            port=20001,
            config_sha256="config-sha",
            graceful_drain_fn=_async_gd,
            graceful_drain_timeout_s=budget_s,
            drain_fn=lambda: calls.append("drain"),
            close_fn=lambda: calls.append("close"),
        )

    t0 = time.monotonic()
    asyncio.run(_run())
    elapsed_s = time.monotonic() - t0
    self.assertEqual(seen_drain_timeouts, [budget_s])
    self.assertLen(seen_wait_timeouts, 1)
    if drain_sleep_s > budget_s:
      self.assertEqual(seen_wait_timeouts[0], 0.0)
    else:
      self.assertGreaterEqual(
          seen_wait_timeouts[0], budget_s - elapsed_s - 0.01
      )
      self.assertLessEqual(
          seen_wait_timeouts[0], budget_s - drain_sleep_s + 0.01
      )
    self.assertEqual(
        calls,
        [
            "remove:SIGINT",
            "remove:SIGTERM",
            "graceful_drain",
            "wait_pending_responses",
            "stop_serving",
            "drain",
            "close",
        ],
    )

  @parameterized.named_parameters(
      ("remote_clean_stop", "remote_clean"),
      ("remote_abort_stop", "remote_abort"),
      ("watchdog_abort", "watchdog"),
      ("external_cancel", "cancel"),
  )
  def test_graceful_drain_skipped_on_non_signal_wakeups(self, source: str):
    calls: list[str] = []
    gd = mock.AsyncMock(side_effect=lambda _t: calls.append("graceful_drain"))
    if source == "remote_clean":
      self._serve_until_remote_stop(
          abort=False, calls=calls, graceful_drain_fn=gd
      )
    elif source == "remote_abort":
      with self.assertRaises(SystemExit) as cm:
        self._serve_until_remote_stop(
            abort=True, calls=calls, graceful_drain_fn=gd
        )
      self.assertEqual(cm.exception.code, 1)
    elif source == "watchdog":
      self.server.stop_serving.side_effect = lambda **_: calls.append(
          "stop_serving"
      )
      self.context.ipc.discovery.check_session_changed.side_effect = [True]

      async def _run_watchdog() -> None:
        loop = asyncio.get_running_loop()
        with mock.patch.object(loop, "add_signal_handler"):
          await node_utils.serve_worker(
              _StubWorker(),
              process_context=self.context,
              role="rollout",
              worker_id_str="rollout-0",
              port=20001,
              config_sha256="config-sha",
              graceful_drain_fn=gd,
              graceful_drain_timeout_s=10.0,
              drain_fn=lambda: calls.append("drain"),
              close_fn=lambda: calls.append("close"),
              session_poll_interval_s=0.01,
          )

      with self.assertRaises(SystemExit) as cm:
        asyncio.run(_run_watchdog())
      self.assertEqual(cm.exception.code, 1)
    else:
      self.server.stop_serving.side_effect = lambda **_: calls.append(
          "stop_serving"
      )
      self._serve(
          worker=_StubWorker(),
          graceful_drain_fn=gd,
          graceful_drain_timeout_s=10.0,
          drain_fn=lambda: calls.append("drain"),
          close_fn=lambda: calls.append("close"),
          signal_to_send=None,
      )
    gd.assert_not_called()
    self.server.wait_for_pending_responses.assert_not_awaited()
    self.assertEqual(calls, ["stop_serving", "drain", "close"])

  def test_graceful_drain_skipped_when_stop_arrives_before_drain_starts(self):
    calls: list[str] = []
    gd = mock.AsyncMock(side_effect=lambda _t: calls.append("graceful_drain"))
    worker = _StubWorker()
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )
    sigterm_cb: list[Callable[[], None]] = []
    registered = asyncio.Event()
    self.context.ipc.discovery.register.side_effect = (
        lambda **_: registered.set()
    )

    async def _run() -> None:
      loop = asyncio.get_running_loop()

      def _add_sig(sig: signal.Signals, cb: Callable[[], None]) -> None:
        if sig == signal.SIGTERM:
          sigterm_cb.append(cb)

      with mock.patch.object(loop, "add_signal_handler", side_effect=_add_sig):
        serve_task = asyncio.create_task(
            node_utils.serve_worker(
                worker,
                process_context=self.context,
                role="rollout",
                worker_id_str="rollout-0",
                port=20001,
                config_sha256="config-sha",
                graceful_drain_fn=gd,
                graceful_drain_timeout_s=10.0,
                drain_fn=lambda: calls.append("drain"),
                close_fn=lambda: calls.append("close"),
                session_poll_interval_s=0.0,
            )
        )
        await asyncio.wait_for(registered.wait(), timeout=5.0)
        await asyncio.sleep(0)
        self.assertLen(sigterm_cb, 1)
        # Call `worker.stop()` FIRST so its queued `_cancel_graceful_drain`
        # callback runs BEFORE `serve_task` resumes (when `sigterm_cb[0]()`
        # wakes `_stop_event` synchronously). Thus `run_graceful_drain` skips
        # `gd` solely because `watchdog_stop.is_set()` is True.
        worker.stop(abort=False)
        sigterm_cb[0]()
        await asyncio.wait_for(serve_task, timeout=5.0)

    asyncio.run(_run())
    gd.assert_not_called()
    self.server.wait_for_pending_responses.assert_not_awaited()
    self.assertEqual(calls, ["stop_serving", "drain", "close"])

  def test_graceful_drain_enforces_positive_deadline_and_runs_zero_budget(self):
    # 1. Positive budget bounds a hung callback via `asyncio.wait_for` so
    # teardown still runs within the pod grace headroom.
    calls: list[str] = []
    seen_wait_timeouts: list[float] = []
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )

    async def _wait_pending(timeout_s: float) -> bool:
      calls.append("wait_pending_responses")
      seen_wait_timeouts.append(timeout_s)
      return True

    self.server.wait_for_pending_responses.side_effect = _wait_pending

    async def _hung_drain(timeout_s: float) -> None:
      del timeout_s
      calls.append("graceful_drain_start")
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        calls.append("graceful_drain_cancelled")
        raise

    async def _run(
        gd: Callable[[float], Awaitable[None]], timeout_s: float
    ) -> None:
      loop = asyncio.get_running_loop()
      with mock.patch.object(
          loop,
          "add_signal_handler",
          side_effect=lambda s, cb: (
              loop.call_soon(cb) if s == signal.SIGTERM else None
          ),
      ):
        await asyncio.wait_for(
            node_utils.serve_worker(
                _StubWorker(),
                process_context=self.context,
                role="rollout",
                worker_id_str="rollout-0",
                port=20001,
                config_sha256="config-sha",
                graceful_drain_fn=gd,
                graceful_drain_timeout_s=timeout_s,
                drain_fn=lambda: calls.append("drain"),
                close_fn=lambda: calls.append("close"),
                session_poll_interval_s=0.0,
            ),
            timeout=2.0,
        )

    asyncio.run(_run(_hung_drain, 0.02))
    self.assertEqual(seen_wait_timeouts, [0.0])
    self.assertEqual(
        calls,
        [
            "graceful_drain_start",
            "graceful_drain_cancelled",
            "wait_pending_responses",
            "stop_serving",
            "drain",
            "close",
        ],
    )

    # 2. Zero budget still runs `graceful_drain_fn(0.0)` to completion so the
    # worker can transition to `DRAINING` before `stop_serving()`.
    calls.clear()
    seen_wait_timeouts.clear()

    async def _zero_budget_drain(timeout_s: float) -> None:
      self.assertEqual(timeout_s, 0.0)
      calls.append("graceful_drain_start")
      await asyncio.sleep(0)
      calls.append("graceful_drain_done")

    asyncio.run(_run(_zero_budget_drain, 0.0))
    self.assertEqual(seen_wait_timeouts, [0.0])
    self.assertEqual(
        calls,
        [
            "graceful_drain_start",
            "graceful_drain_done",
            "wait_pending_responses",
            "stop_serving",
            "drain",
            "close",
        ],
    )

    # 3. Zero budget still caps a hung callback (e.g. slow flush) via
    # `_ZERO_BUDGET_GRACEFUL_DRAIN_CAP_S` so teardown runs within headroom.
    calls.clear()
    seen_wait_timeouts.clear()
    with mock.patch.object(
        node_utils, "_ZERO_BUDGET_GRACEFUL_DRAIN_CAP_S", 0.02
    ):
      asyncio.run(_run(_hung_drain, 0.0))
    self.assertEqual(seen_wait_timeouts, [0.0])
    self.assertEqual(
        calls,
        [
            "graceful_drain_start",
            "graceful_drain_cancelled",
            "wait_pending_responses",
            "stop_serving",
            "drain",
            "close",
        ],
    )

  @parameterized.named_parameters(
      ("watchdog_abort", "watchdog_abort"),
      ("remote_clean_stop", "remote_clean_stop"),
      ("watchdog_abort_during_response_wait", "watchdog_response_wait"),
  )
  def test_mid_drain_watchdog_abort_or_stop_cancels_graceful_drain(
      self, trigger: str
  ):
    calls: list[str] = []
    drain_started = threading.Event()
    worker = _StubWorker()
    self.server.stop_serving.side_effect = lambda **_: calls.append(
        "stop_serving"
    )
    is_watchdog = trigger in ("watchdog_abort", "watchdog_response_wait")
    if is_watchdog:
      self.context.ipc.discovery.check_session_changed.side_effect = (
          drain_started.is_set
      )

    async def _blocking_drain(timeout_s: float) -> None:
      del timeout_s
      calls.append("graceful_drain_start")
      if trigger == "watchdog_response_wait":
        return
      drain_started.set()
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        calls.append("graceful_drain_cancelled")
        raise

    if trigger == "watchdog_response_wait":

      async def _blocking_wait(timeout_s: float) -> bool:
        del timeout_s
        calls.append("wait_pending_start")
        drain_started.set()
        try:
          await asyncio.Event().wait()
        except asyncio.CancelledError:
          calls.append("wait_pending_cancelled")
          raise
        return True

      self.server.wait_for_pending_responses.side_effect = _blocking_wait

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      with mock.patch.object(
          loop,
          "add_signal_handler",
          side_effect=lambda sig, cb: (
              loop.call_soon(cb) if sig == signal.SIGTERM else None
          ),
      ):
        serve_task = asyncio.create_task(
            node_utils.serve_worker(
                worker,
                process_context=self.context,
                role="rollout",
                worker_id_str="rollout-0",
                port=20001,
                config_sha256="config-sha",
                graceful_drain_fn=_blocking_drain,
                graceful_drain_timeout_s=10.0,
                drain_fn=lambda: calls.append("drain"),
                close_fn=lambda: calls.append("close"),
                session_poll_interval_s=0.01,
            )
        )
        if trigger == "remote_clean_stop":
          self.assertTrue(await asyncio.to_thread(drain_started.wait, 5.0))
          worker.stop(abort=False)
        await asyncio.wait_for(serve_task, timeout=5.0)

    if is_watchdog:
      with self.assertRaises(SystemExit) as cm:
        asyncio.run(_run())
      self.assertEqual(cm.exception.code, 1)
    else:
      asyncio.run(_run())
    if trigger == "watchdog_response_wait":
      expected = [
          "graceful_drain_start",
          "wait_pending_start",
          "wait_pending_cancelled",
          "stop_serving",
          "drain",
          "close",
      ]
    else:
      expected = [
          "graceful_drain_start",
          "graceful_drain_cancelled",
          "stop_serving",
          "drain",
          "close",
      ]
    self.assertEqual(calls, expected)

  def test_real_grpc_sigterm_drains_inflight_and_rejects_new_as_draining(self):
    self._server_patcher.stop()
    port = portpicker.pick_unused_port()
    all_inflight_started = asyncio.Event()
    inflight_release = asyncio.Event()
    drain_entered = asyncio.Event()
    drain_finished = asyncio.Event()
    calls: list[str] = []

    class _DrainingStubWorker(_StubWorker):

      def __init__(self, expected_inflight: int) -> None:
        super().__init__()
        self._traffic = traffic_controller.TrafficController(
            initial_state=datatypes.WorkerState.READY
        )
        self._expected_inflight = expected_inflight
        self._started_count = 0
        self._active_count = 0
        self._inflight_done = asyncio.Event()
        self._inflight_done.set()

      async def generate(self, *, prompt: str) -> str:
        self._traffic.check_admission_open()
        self._active_count += 1
        self._inflight_done.clear()
        try:
          self._started_count += 1
          if self._started_count >= self._expected_inflight:
            all_inflight_started.set()
          await inflight_release.wait()
          return f"ok:{prompt}"
        finally:
          self._active_count -= 1
          if self._active_count == 0:
            self._inflight_done.set()

      async def pre_weight_sync(self) -> bool:
        self._traffic.transition_to_syncing()
        return True

      async def drain(self, timeout_s: float) -> None:
        calls.append("graceful_drain_start")
        self._traffic.request_drain()
        drain_entered.set()
        await asyncio.wait_for(self._inflight_done.wait(), timeout=timeout_s)
        calls.append("graceful_drain_done")
        drain_finished.set()

    worker = _DrainingStubWorker(expected_inflight=3)
    registered = asyncio.Event()
    self.context.ipc.discovery.register.side_effect = (
        lambda **_: registered.set()
    )
    sigterm_cb: list[Callable[[], None]] = []

    async def _run() -> None:
      loop = asyncio.get_running_loop()

      def _add_sig(sig: signal.Signals, cb: Callable[[], None]) -> None:
        if sig == signal.SIGTERM:
          sigterm_cb.append(cb)

      with mock.patch.object(loop, "add_signal_handler", side_effect=_add_sig):
        serve_task = asyncio.create_task(
            node_utils.serve_worker(
                worker,
                process_context=self.context,
                role="rollout",
                worker_id_str="rollout-0",
                port=port,
                config_sha256="config-sha",
                graceful_drain_fn=worker.drain,
                graceful_drain_timeout_s=5.0,
                drain_fn=lambda: calls.append("drain"),
                close_fn=lambda: calls.append("close"),
                session_poll_interval_s=0.0,
            )
        )
        handle: remote_execution.GrpcRemoteActorHandle | None = None
        try:
          await asyncio.wait_for(registered.wait(), timeout=5.0)
          handle = remote_execution.GrpcRemoteActorHandle(
              f"grpc://localhost:{port}", enable_bulk_transport=False
          )
          # Exercise the production `dispatch_task` + `poll_responses` path with
          # 3 concurrent in-flight episodes queued on the worker.
          for i in range(3):
            ack = await handle.dispatch_task(
                f"req_{i}", "generate", prompt=f"p{i}"
            )
            self.assertEqual(ack, f"req_{i}")
          await asyncio.wait_for(all_inflight_started.wait(), timeout=5.0)

          # Fire SIGTERM while all 3 dispatched tasks are in flight.
          self.assertLen(sigterm_cb, 1)
          sigterm_cb[0]()
          await asyncio.wait_for(drain_entered.wait(), timeout=5.0)
          self.assertFalse(serve_task.done())

          # While draining, gRPC stays open and rejects new `pre_weight_sync`
          # and dispatched `generate` calls with typed `WorkerDrainingError`.
          with self.assertRaises(remote_execution.RemoteCallError) as cm:
            await asyncio.wait_for(
                handle.asubmit("pre_weight_sync"), timeout=5.0
            )
          self.assertTrue(remote_execution.is_worker_draining(cm.exception))
          self.assertEqual(
              await handle.dispatch_task("req_new", "generate", prompt="p_new"),
              "req_new",
          )

          # Release all 3 in-flight tasks; `worker.drain()` finishes BEFORE the
          # client polls, and `serve_worker` keeps gRPC serving until every
          # queued response streams out.
          inflight_release.set()
          await asyncio.wait_for(drain_finished.wait(), timeout=5.0)
          await asyncio.sleep(0)
          self.assertFalse(serve_task.done())

          completed: dict[str, str] = {}
          draining_errors: list[str] = []
          for _ in range(4):
            polled = await asyncio.wait_for(
                handle.poll_responses(timeout_s=5.0), timeout=5.0
            )
            self.assertIsNotNone(polled)
            assert polled is not None
            assert polled.request_id is not None
            if polled.request_id == "req_new":
              with self.assertRaises(remote_execution.RemoteCallError) as cm:
                polled.unwrap()
              self.assertTrue(remote_execution.is_worker_draining(cm.exception))
              draining_errors.append(polled.request_id)
            else:
              completed[polled.request_id] = polled.unwrap()
          self.assertEqual(
              completed, {"req_0": "ok:p0", "req_1": "ok:p1", "req_2": "ok:p2"}
          )
          self.assertEqual(draining_errors, ["req_new"])
          await asyncio.wait_for(serve_task, timeout=5.0)
        finally:
          inflight_release.set()
          if handle is not None:
            await handle.close()
          if not serve_task.done():
            serve_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
              await serve_task

    asyncio.run(_run())
    self.assertEqual(
        calls, ["graceful_drain_start", "graceful_drain_done", "drain", "close"]
    )


class LoadHfTokenizerTest(absltest.TestCase):

  def test_loads_from_tokenizer_path_and_defaults_pad_to_eos(self):
    hp = resolve_config.initialize(
        ["tokenizer_config.tokenizer_path=/tmp/models/qwen"]
    )
    tokenizer = mock.Mock(pad_token_id=None, eos_token="<eos>", pad_token=None)
    with mock.patch.object(
        transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer
    ) as from_pretrained:
      self.assertIs(node_utils.load_hf_tokenizer(hp), tokenizer)
    from_pretrained.assert_called_once_with(
        "/tmp/models/qwen", trust_remote_code=True
    )
    self.assertEqual(tokenizer.pad_token, "<eos>")

  def test_keeps_existing_pad_token(self):
    hp = resolve_config.initialize(
        ["tokenizer_config.tokenizer_path=/tmp/models/qwen"]
    )
    tokenizer = mock.Mock(pad_token_id=7, eos_token="<eos>", pad_token="<pad>")
    with mock.patch.object(
        transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer
    ):
      node_utils.load_hf_tokenizer(hp)
    self.assertEqual(tokenizer.pad_token, "<pad>")

  def test_raises_when_nothing_loaded(self):
    hp = resolve_config.initialize(
        ["tokenizer_config.tokenizer_path=/tmp/models/qwen"]
    )
    with mock.patch.object(
        transformers.AutoTokenizer, "from_pretrained", return_value=None
    ):
      with self.assertRaisesRegex(ValueError, "No tokenizer could be loaded"):
        node_utils.load_hf_tokenizer(hp)

  def test_load_from_path_does_not_trust_remote_code_by_default(self):
    tokenizer = mock.Mock(pad_token_id=7, eos_token="<eos>", pad_token="<pad>")
    with mock.patch.object(
        transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer
    ) as from_pretrained:
      self.assertIs(
          node_utils.load_hf_tokenizer_from_path("/tmp/models/teacher"),
          tokenizer,
      )
    from_pretrained.assert_called_once_with(
        "/tmp/models/teacher", trust_remote_code=False
    )


class CreateMeshTest(absltest.TestCase):

  def test_validates_device_count(self):
    hp = resolve_config.initialize(["actor_model_config.mesh.shape=(2,2)"])
    with mock.patch.object(jax, "device_count", return_value=2):
      with self.assertRaisesRegex(
          ValueError, "Trainer mesh dimensions must multiply"
      ):
        node_utils.create_mesh(hp, "actor_model_config", "Trainer")

  def test_rejects_non_2d_dp_or_expert_axes(self):
    hp = resolve_config.initialize([
        "actor_model_config.mesh.shape=(2,1,2)",
        "actor_model_config.mesh.axis_names=('dp','fsdp','tp')",
    ])
    with self.assertRaisesRegex(
        ValueError, "only supports 2D \\('fsdp', 'tp'\\) sharding"
    ):
      node_utils.create_mesh(hp, "actor_model_config", "Trainer")

  def test_builds_fsdp_tp_mesh(self):
    # Uses the real device count, which differs across CPU test environments.
    num_devices = jax.device_count()
    hp = resolve_config.initialize(
        [f"actor_model_config.mesh.shape=({num_devices},1)"]
    )
    mesh = node_utils.create_mesh(hp, "actor_model_config", "Trainer")
    self.assertEqual(mesh.axis_names, ("fsdp", "tp"))
    self.assertEqual(mesh.devices.shape, (num_devices, 1))

  def test_splits_physical_axes_when_the_shape_needs_it(self):
    # An (8, 8) mesh on a 4x4x4 v5p slice, where no product of whole physical
    # axes (4, 4, 4) equals 8.
    devices = [
        _FakeTpuDevice(id=i, coords=coords)
        for i, coords in enumerate(
            itertools.product(range(4), range(4), range(4))
        )
    ]
    hp = resolve_config.initialize(["actor_model_config.mesh.shape=(8,8)"])
    with (
        mock.patch.object(jax, "devices", return_value=devices),
        mock.patch.object(jax, "device_count", return_value=len(devices)),
        mock.patch.object(node_utils, "Mesh", autospec=True) as mesh_cls,
    ):
      node_utils.create_mesh(hp, "actor_model_config", "Trainer")
    device_mesh = mesh_cls.call_args.args[0]
    self.assertEqual(device_mesh.shape, (8, 8))
    self.assertCountEqual([d.id for d in device_mesh.flat], range(64))


@dataclasses.dataclass(frozen=True)
class _FakeTpuDevice:
  """The device attributes `mesh_utils.create_device_mesh` reads on TPU."""

  id: int
  coords: tuple[int, int, int]
  platform: str = "tpu"
  device_kind: str = "TPU v5p"
  core_on_chip: int = 0
  process_index: int = 0


class EnsureLocalSafetensorsTest(absltest.TestCase):

  def test_has_direct_safetensors(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      p = pathlib.Path(tmp_dir)
      self.assertFalse(node_utils.has_direct_safetensors(p))
      (p / "model.safetensors").touch()
      self.assertTrue(node_utils.has_direct_safetensors(p))

  def test_returns_existing_dir_without_download(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      (pathlib.Path(tmp_dir) / "model.safetensors").touch()
      with mock.patch.object(node_utils, "_download_hf_model") as download:
        self.assertEqual(
            node_utils.ensure_local_safetensors(
                tmp_dir, "Qwen/Qwen3-1.7B", model_key="actor_model_config"
            ),
            tmp_dir,
        )
      download.assert_not_called()

  def test_downloads_when_missing(self):
    def _fake_download(model_id: str, model_dir: str) -> None:
      del model_id
      (pathlib.Path(model_dir) / "model.safetensors").touch()

    with tempfile.TemporaryDirectory() as tmp_dir:
      model_dir = str(pathlib.Path(tmp_dir) / "models" / "qwen")
      with mock.patch.object(
          node_utils, "_download_hf_model", side_effect=_fake_download
      ) as download:
        self.assertEqual(
            node_utils.ensure_local_safetensors(
                model_dir, "Qwen/Qwen3-1.7B", model_key="actor_model_config"
            ),
            model_dir,
        )
      download.assert_called_once_with("Qwen/Qwen3-1.7B", model_dir)

  def test_raises_when_download_has_no_direct_shards(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      with mock.patch.object(node_utils, "_download_hf_model"):
        with self.assertRaisesRegex(ValueError, "no '\\*.safetensors'"):
          node_utils.ensure_local_safetensors(
              tmp_dir, "Qwen/Qwen3-1.7B", model_key="actor_model_config"
          )

  def test_raises_for_empty_or_file(self):
    with self.assertRaisesRegex(
        ValueError, "actor_model_config.model_download_path is required"
    ):
      node_utils.ensure_local_safetensors(
          "", "Qwen/Qwen3-1.7B", model_key="actor_model_config"
      )

    with tempfile.NamedTemporaryFile() as tmp_file:
      with self.assertRaisesRegex(
          ValueError, "must point to a local directory"
      ):
        node_utils.ensure_local_safetensors(
            tmp_file.name, "Qwen/Qwen3-1.7B", model_key="actor_model_config"
        )


if __name__ == "__main__":
  absltest.main()
