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

"""Distributed RL configuration resolver built on `tunix.cli.config.HyperParameters`.

Provides:
1. `DistHyperParameters` / `initialize(overrides)`: Validated configuration
   loaded from `base_dist_config.yaml`, task/recipe override files, and
   `section.key=value` overrides (no program name; see `_dist_argv`). Used
   directly by the bash launchers, worker nodes, and orchestrator
   (lightweight; no training imports).
2. `render_bash_exports(hp)`: Emits shell environment variables for `local.sh`
   and `k8s.sh` (ports, device IDs, K8s JobSet parameters, and artifact/model
   paths).
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, MutableSet, Sequence
import copy
import dataclasses
import datetime
import getpass
import hashlib
import itertools
import json
import math
import os
import pathlib
import re
import shlex
import sys
import tempfile
import types
from typing import Any, Final, Literal, cast, get_args

import omegaconf
from tunix.cli import config as cli_config
from tunix.common import configs as common_configs
from tunix.common import datatypes as common_datatypes
from tunix.deployment import yaml_generator
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_parser_lib
from tunix.rl.common import datatypes as rl_datatypes
from tunix.rl.common import env_utils
from tunix.rl.common import execution_target
from tunix.rl.common import gcs_cache
from tunix.rl.common import otel_setup
from tunix.rl.distillation import on_policy
from tunix.rl.distillation import teacher
from tunix.rl.distillation import teacher_engines

LAUNCH_DIR = pathlib.Path(__file__).parent
REPO_ROOT = LAUNCH_DIR.parents[2]
DEFAULT_BASE_CONFIG_PATH = LAUNCH_DIR / "base_dist_config.yaml"


# Program name (`argv[0]`) that `DistHyperParameters` passes to
# `HyperParameters`; dist callers pass overrides only.
_DIST_PROG: Final[str] = "tunix_rl"

_MODEL_SECTIONS: Final[tuple[str, ...]] = (
    "model_config",
    "actor_model_config",
    "reference_model_config",
    "rollout_model_config",
)
ProcessRole = Literal["orchestrator", "trainer", "rollout", "inference"]
PROCESS_ROLES: Final[tuple[ProcessRole, ...]] = (
    "orchestrator",
    "trainer",
    "rollout",
    "inference",
)
_NOT_READ: Final[str] = "the distributed RL nodes never read it, so remove it"
# Keys that earlier versions of `base_dist_config.yaml` had, mapped to what to
# do instead ("moved to <key>" for a key that only changed its path). An
# override that sets one fails with that hint instead of the unknown-key error.
# A whole section is listed by its name.
_RETIRED_KEYS: Final[Mapping[str, str]] = types.MappingProxyType({
    **dict.fromkeys(
        (
            "agentic_ppo_config",
            "critic_model_config",
            "data_directory",
            "data_source",
            "dataset_name",
            "grpo_config",
            "max_target_length",
            "num_batches",
            "offload_to_cpu",
            "ppo_config",
            "prompt_key",
            "rl_training_config.critic_optimizer_config",
            "rl_training_config.data_sharding_axis",
            "rl_training_config.gradient_accumulation_steps",
            "rl_training_config.max_inflight_computations",
            "rl_training_config.perf_metrics_options",
            "rl_training_config.rollout_micro_batch_size",
            "tfds_download",
            "tokenizer_config.add_bos",
            "tokenizer_config.add_eos",
            "training_mode",
            "vllm_config.model_version",
        ),
        _NOT_READ,
    ),
    **{
        f"{section}.{key}": _NOT_READ
        for section, key in itertools.product(
            _MODEL_SECTIONS,
            ("model_display", "mesh.allocation_policy"),
        )
    },
    "training_config": (
        "the distributed RL nodes never read it; set rl_training_config instead"
    ),
    "optimizer_config": (
        "the distributed RL nodes never read it; set"
        " rl_training_config.actor_optimizer_config instead"
    ),
    "apply_chat_template_to_dataset": (
        "the rollout workers apply the chat template (chat_parser_config), so"
        " remove it"
    ),
    "rollout_config.return_logprobs": (
        "derived from agentic_grpo_config.use_rollout_logps, so remove it"
    ),
    "vllm_config.server_mode": (
        "the vLLM rollout engines always run in server mode, so remove it"
    ),
    "vllm_config.tensor_parallel_size": (
        "it is the 'tp' axis of rollout_model_config.mesh, so remove it"
    ),
    "vllm_config.data_parallel_size": (
        "it is the 'fsdp' axis of rollout_model_config.mesh, so remove it"
    ),
    "opd_config.teacher_url": (
        "replaced by opd_config.teacher_urls; set"
        " opd_config.teacher_urls.default for a single teacher"
    ),
    "cluster_config.registry_module": "moved to registry_module",
    **{
        f"cluster_config.{role}_main": (
            f"moved to cluster_config.roles.{role}.main"
        )
        for role in PROCESS_ROLES
    },
    **{
        f"cluster_config.ports.{role}": (
            f"moved to cluster_config.roles.{role}.port"
        )
        for role in PROCESS_ROLES
    },
    "cluster_config.role_env": "moved to cluster_config.roles.<role>.env",
    "cluster_config.k8s.user_container_memory": (
        "moved to cluster_config.roles.trainer.memory.request and"
        " cluster_config.roles.rollout.memory.request"
    ),
    "cluster_config.k8s.cpu_memory": (
        "moved to cluster_config.roles.orchestrator.memory.request"
    ),
    "cluster_config.k8s.user_container_memory_limit": (
        "moved to cluster_config.roles.trainer.memory.limit and"
        " cluster_config.roles.rollout.memory.limit"
    ),
    **{
        f"cluster_config.{key}": f"moved to cluster_config.local.{key}"
        for key in (
            "wait_timeout_secs",
            "wait_poll_secs",
            "wait_debug_every_polls",
            "wait_log_tail_lines",
        )
    },
    "cluster_config.rollout_fault_tolerance": (
        "moved to cluster_config.fault_tolerance.enabled"
    ),
    **{
        f"cluster_config.k8s.pathways_{old}": (
            f"moved to cluster_config.pathways.{new}"
        )
        for old, new in (
            ("server_image", "server_image"),
            ("proxy_image", "proxy_image"),
            ("proxy_memory", "proxy_memory.request"),
            ("proxy_memory_limit", "proxy_memory.limit"),
            ("rm_memory", "rm_memory.request"),
            ("worker_memory", "server_memory.request"),
        )
    },
    "cluster_config.k8s.gcs_scratch_location": (
        "moved to cluster_config.pathways.gcs_scratch_location"
    ),
    "cluster_config.k8s.enable_pathways_persistence": (
        "moved to cluster_config.pathways.trainer.checkpoint_backend"
    ),
    "cluster_config.pathways.trainer.persistence": (
        "moved to cluster_config.pathways.trainer.checkpoint_backend"
        ' ("pathways_persistence" for true)'
    ),
    "weight_sync_config.raiden_use_ffi": (
        "moved to weight_sync_config.raiden.use_ffi"
    ),
    "weight_sync_config.raiden_data_nics": (
        "moved to weight_sync_config.raiden.data_nics"
    ),
    "cluster_config.min_active_rollout_ratio": (
        "removed; use cluster_config.fault_tolerance.min_active_rollout_workers"
    ),
    "cluster_config.fault_tolerance.min_active_rollout_ratio": (
        "removed; use cluster_config.fault_tolerance.min_active_rollout_workers"
    ),
    "cluster_config.min_rollout_replicas": (
        "renamed to cluster_config.startup_min_rollout_replicas"
    ),
    **{
        f"cluster_config.{key}": (
            f"moved to cluster_config.fault_tolerance.{key}"
        )
        for key in (
            "max_task_retries",
            "poll_retry_budget_s",
            "min_active_rollout_grace_s",
        )
    },
})
_NO_EVALUATION: Final[str] = "the distributed RL path runs no evaluation yet"
# Keys the distributed RL path does not implement yet, with the only value it
# accepts and why. The keys stay in `base_dist_config.yaml` (each with a TODO)
# so that setting one fails loudly instead of being ignored.
_UNIMPLEMENTED_KEYS: Final[Mapping[str, tuple[int | None, str]]] = (
    types.MappingProxyType({
        **{
            f"{section}.rng_seed": (
                None,
                (
                    "LoRA always initializes with seed 0; use"
                    " rollout_config.seed for rollout sampling"
                ),
            )
            for section in _MODEL_SECTIONS
        },
        "num_train_epochs": (
            None,
            (
                "the dataset repeats and rl_training_config.max_steps sets the"
                " training length"
            ),
        ),
        "train_fraction": (None, _NO_EVALUATION),
        "num_test_batches": (None, _NO_EVALUATION),
        "rl_training_config.eval_every_n_steps": (None, _NO_EVALUATION),
        "agentic_grpo_config.num_iterations": (
            1,
            "each rollout batch gets one optimizer pass",
        ),
    })
)


def _dist_argv(overrides: Sequence[str]) -> list[str]:
  """Returns the `HyperParameters` argv for the dist `overrides`.

  The agentic CLI passes `[prog, base_yaml, *overrides]` from its command line.
  Dist callers pass overrides only, so the program name (`_DIST_PROG`) and the
  base YAML (`DEFAULT_BASE_CONFIG_PATH`) are prepended here.

  Args:
    overrides: `section.key=value` and `override_config_file=path` arguments,
      without a program name or base YAML.

  Returns:
    `[_DIST_PROG, DEFAULT_BASE_CONFIG_PATH, *overrides]`.

  Raises:
    ValueError: If an argument has no `=` (a program name or base YAML).
  """
  bare = [arg for arg in overrides if "=" not in arg]
  if bare:
    raise ValueError(
        "Expected only 'section.key=value' or 'override_config_file=path'"
        f" arguments (no program name or base YAML), got {bare}."
    )
  return [_DIST_PROG, str(DEFAULT_BASE_CONFIG_PATH), *overrides]


def finalize_dist_config(
    hp: cli_config.HyperParameters,
) -> execution_target.ClusterTargets:
  """Applies the distributed RL derived defaults, then validates invariants.

  Called at the end of `DistHyperParameters.__init__`, after
  `HyperParameters.__init__`.

  Args:
    hp: Loaded configuration; updated in place.

  Returns:
    Resolved `ClusterTargets` for the cluster run.
  """
  _finalize_dist_defaults(hp)
  _validate_local_settings(hp)
  _check_choice(
      "weight_sync_config.mode",
      hp.config_mapping("weight_sync_config")["mode"],
      tuple(mode.value for mode in common_datatypes.WeightSyncMode),
  )
  cluster_targets = resolve_cluster_targets(hp)
  _validate_dist_invariants(hp, cluster_targets)
  _finalize_eval_config(hp)
  if hp.config["run_mode"] == "eval":
    # The checks above passed (with `_validate_rollout_weights` allowing
    # eval-only checkpoint exemptions); the evaluation run turned weight sync
    # off, which the targets carry.
    cluster_targets = resolve_cluster_targets(hp)
  cluster = _mutable_section(hp, "cluster_config")
  local = cluster["local"]
  if (
      cluster["target"] == "local"
      and cluster_targets.placement == execution_target.Placement.COLOCATED
      and not (isinstance(hp, DistHyperParameters) and hp.is_pool_view)
  ):
    local["rollout_devices"] = local["trainer_devices"]
    local["inference_devices"] = local["trainer_devices"]
  _validate_rollout_pools(hp)
  return cluster_targets


class DistHyperParameters(cli_config.HyperParameters):
  """`tunix.cli.config.HyperParameters` extended for distributed RL.

  Takes overrides only (see `_dist_argv`). Override files and `key=value`
  arguments deep-merge (`merge_replace_keys`), and every override key must be
  in the base schema (`validate_nested`). A key in `_RETIRED_KEYS` fails with
  what to do instead.
  """

  cluster_targets: execution_target.ClusterTargets
  is_pool_view: bool

  def __init__(
      self, overrides: Sequence[str], *, _is_pool_view: bool = False
  ) -> None:
    self.is_pool_view = _is_pool_view
    try:
      super().__init__(
          _dist_argv(overrides), merge_replace_keys=True, validate_nested=True
      )
    except cli_config.UnknownConfigKeyError as e:
      if e.key not in _RETIRED_KEYS:
        raise
      raise ValueError(
          f"{e.key} is no longer a config key: {_RETIRED_KEYS[e.key]}."
      ) from e
    self.cluster_targets = finalize_dist_config(self)


def resolve_cluster_targets(
    hp: cli_config.HyperParameters,
) -> execution_target.ClusterTargets:
  """Resolves `execution_targets` and returns validated `ClusterTargets`."""
  exec_section = _mutable_section(hp, "execution_targets")
  for key in ("target", "trainer", "rollout", "inference", "placement"):
    if not isinstance(exec_section[key], str):
      raise TypeError(
          f"execution_targets.{key} must be a str, got {exec_section[key]!r}."
      )
  default_target = execution_target.ExecutionTarget.parse(
      exec_section["target"] or str(execution_target.JAX_TPU)
  )
  exec_section["target"] = str(default_target)
  for role in ("trainer", "rollout", "inference"):
    raw = exec_section[role].strip()
    exec_section[role] = str(
        execution_target.ExecutionTarget.parse(raw) if raw else default_target
    )
  placement_raw = (
      exec_section["placement"].strip().lower()
      or execution_target.Placement.DISAGGREGATED.value
  )
  _check_choice(
      "execution_targets.placement",
      placement_raw,
      tuple(p.value for p in execution_target.Placement),
  )
  exec_section["placement"] = placement_raw
  return execution_target.ClusterTargets(
      trainer=execution_target.ExecutionTarget.parse(exec_section["trainer"]),
      rollout=execution_target.ExecutionTarget.parse(exec_section["rollout"]),
      inference=execution_target.ExecutionTarget.parse(
          exec_section["inference"]
      ),
      placement=execution_target.Placement(placement_raw),
      weight_sync_mode=common_datatypes.WeightSyncMode(
          str(hp.config_mapping("weight_sync_config")["mode"])
      ),
  )


def _sync_packed_token_budget(section: MutableMapping[str, Any]) -> None:
  """Validates and syncs `max_seq_tokens_per_device` and `max_seq_token_per_tpu`."""
  resolved = common_configs.resolve_seq_tokens_budget(
      section["max_seq_tokens_per_device"],
      section["max_seq_token_per_tpu"],
  )
  section["max_seq_tokens_per_device"] = resolved
  section["max_seq_token_per_tpu"] = resolved


def _mutable_section(
    hp: cli_config.HyperParameters, key: str
) -> MutableMapping[str, Any]:
  """Returns config section `key` for in-place updates."""
  section = hp.config[key]
  if not isinstance(section, MutableMapping):
    raise TypeError(
        f"Expected config section {key!r} to be a mutable mapping, got"
        f" {type(section).__name__}."
    )
  return section


def _resolve_sandbox_namespace(
    hp: cli_config.HyperParameters, target: str
) -> None:
  """Resolves `kubernetes_config.namespace: null` to the GKE namespace.

  On `cluster_config.target=k8s`, a null sandbox namespace means the namespace
  the run's JobSets use (`cluster_config.k8s.namespace`), so the agent
  sandboxes run next to the RL pods.

  Args:
    hp: Loaded configuration; updated in place.
    target: The validated `cluster_config.target`.

  Raises:
    ValueError: If the namespace is null on any other target, which has no GKE
      namespace to follow.
  """
  sandbox_k8s = hp.config["kubernetes_config"]
  if not isinstance(sandbox_k8s, MutableMapping):
    return
  if "namespace" not in sandbox_k8s or sandbox_k8s["namespace"] is not None:
    return
  if target != "k8s":
    raise ValueError(
        "kubernetes_config.namespace=null follows cluster_config.k8s.namespace"
        f" and needs cluster_config.target=k8s, got {target!r}; set the"
        " sandbox namespace explicitly."
    )
  sandbox_k8s["namespace"] = str(
      hp.config_mapping("cluster_config")["k8s"]["namespace"]
  )


def _finalize_dist_defaults(hp: cli_config.HyperParameters) -> None:
  """Resolves derived cluster, model, tokenizer, and optimizer defaults.

  The output directories (checkpoints, metrics) default to subdirectories of
  `cluster_config.artifact_root`.

  Args:
    hp: Loaded configuration updated in place.
  """
  cluster = _mutable_section(hp, "cluster_config")
  target = str(cluster["target"])
  _check_choice("cluster_config.target", target, _CLUSTER_TARGETS)

  if not cluster["artifact_root"]:
    raise ValueError("cluster_config.artifact_root must not be empty.")
  # `pathlib` turns `gs://bucket/run` into the relative path `gs:/bucket/run`,
  # so the derived output paths would silently land on local disk.
  if "://" in str(cluster["artifact_root"]):
    raise ValueError(
        "cluster_config.artifact_root must be a filesystem path, got"
        f" {str(cluster['artifact_root'])!r}. To write the outputs to a URI,"
        " set rl_training_config.checkpoint_root_directory,"
        " rl_training_config.metrics_logging_options.log_dir,"
        " trajectory_store_config.dir and (for a MaxText trainer)"
        " actor_model_config.kwargs.maxtext_output_dir instead."
    )
  artifact_root = pathlib.Path(str(cluster["artifact_root"]))
  if target == "external" and not artifact_root.is_absolute():
    raise ValueError(
        "cluster_config.target=external requires an absolute"
        f" cluster_config.artifact_root, got {str(artifact_root)!r}: each"
        " process would resolve a relative path against its own working"
        " directory."
    )
  if target == "local" and not artifact_root.is_absolute():
    artifact_root = REPO_ROOT / artifact_root
  cluster["artifact_root"] = str(artifact_root)

  _resolve_sandbox_namespace(hp, target)

  if not cluster["run_id"]:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    cluster["run_id"] = f"run_{ts}_{os.getpid()}"

  for role_key in (
      "model_config",
      "actor_model_config",
      "reference_model_config",
      "rollout_model_config",
  ):
    role_cfg = _mutable_section(hp, role_key)
    if not role_cfg["model_download_path"]:
      role_cfg["model_download_path"] = str(
          artifact_root / "models" / str(role_cfg["model_name"])
      )

  rl_train = _mutable_section(hp, "rl_training_config")
  _sync_packed_token_budget(rl_train)
  if rl_train["mini_batch_size"] is None:
    rl_train["mini_batch_size"] = int(hp.config["batch_size"])
  if not rl_train["checkpoint_root_directory"]:
    rl_train["checkpoint_root_directory"] = str(artifact_root / "checkpoints")
  metrics = rl_train["metrics_logging_options"]
  # Null logs no metrics (see `orchestrator.build_metrics_logging_options`).
  if metrics is not None:
    if not isinstance(metrics, MutableMapping):
      raise TypeError(
          "rl_training_config.metrics_logging_options must be a mapping or"
          f" null, got {type(metrics).__name__}."
      )
    if not metrics["log_dir"]:
      # The orchestrator also logs trajectories under `<log_dir>/trajectories`
      # unless `dist_training_config.trajectory_log_dir` is set or
      # `dist_training_config.trajectory_logging` is false.
      metrics["log_dir"] = str(artifact_root / "metrics")

  traj_store = _mutable_section(hp, "trajectory_store_config")
  if traj_store["backend"] == "file" and not traj_store["dir"]:
    traj_store["dir"] = str(artifact_root / "trajectory_store")

  opt = rl_train["actor_optimizer_config"]
  if isinstance(opt, MutableMapping):
    if opt["peak_value"] is None:
      opt["peak_value"] = float(opt["learning_rate"])
    if opt["warmup_steps"] is None and opt["decay_steps"] is not None:
      warmup_ratio = float(opt["warmup_ratio"])
      if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError(
            "rl_training_config.actor_optimizer_config.warmup_ratio must be in"
            f" [0, 1], got {warmup_ratio}."
        )
      # Round before ceil so float noise (e.g. 50.000000001) doesn't add a step.
      opt["warmup_steps"] = math.ceil(
          round(int(opt["decay_steps"]) * warmup_ratio, 9)
      )

  grpo = _mutable_section(hp, "agentic_grpo_config")
  if cluster["run_inference_node"] is None:
    cluster["run_inference_node"] = float(grpo["beta"]) > 0.0
  # String keys resolve YAML null to "" (`tunix.cli.config`), while
  # `GRPOConfig` spells "no sampler importance correction" as None.
  if grpo["sampler_is"] == "":
    grpo["sampler_is"] = None
  _apply_score_centering_rollout_defaults(
      _mutable_section(hp, "rollout_config"), grpo
  )

  k8s = cluster["k8s"]
  if isinstance(k8s, MutableMapping):
    user = (
        os.environ["USER"]
        if "USER" in os.environ and os.environ["USER"]
        else getpass.getuser()
    )
    if not k8s["orchestrator_id"]:
      k8s["orchestrator_id"] = f"{user}-orch"
    if not k8s["trainer_id"]:
      k8s["trainer_id"] = f"{user}-train"
    if not k8s["rollout_id"]:
      k8s["rollout_id"] = f"{user}-roll"
    if not k8s["inference_id"]:
      k8s["inference_id"] = f"{user}-inf"
    if isinstance(k8s["otel_id"], str) and not k8s["otel_id"]:
      k8s["otel_id"] = f"{user}-otel"

  _finalize_otel_config(hp, target)


def _validate_otel_cluster_settings(
    hp: cli_config.HyperParameters, target: str
) -> tuple[int, str]:
  """Validates `cluster_config.ports.otel` and `cluster_config.k8s.otel_id`."""
  cluster = hp.config_mapping("cluster_config")
  otel_port = cluster["ports"]["otel"]
  if isinstance(otel_port, bool) or not isinstance(otel_port, int):
    raise TypeError(
        f"cluster_config.ports.otel must be an int, got {otel_port!r}."
    )
  if not 1 <= otel_port <= 65535:
    raise ValueError(
        f"cluster_config.ports.otel must be in 1..65535, got {otel_port}."
    )
  otel_id = cluster["k8s"]["otel_id"]
  if target == "k8s":
    if not isinstance(otel_id, str):
      raise TypeError(
          f"cluster_config.k8s.otel_id must be a str, got {otel_id!r}."
      )
    if not otel_id or any(ch.isspace() for ch in otel_id):
      raise ValueError(
          "cluster_config.k8s.otel_id must be non-empty without whitespace,"
          f" got {otel_id!r}."
      )
  return otel_port, str(otel_id)


def _validate_otel_scalars(
    otel: Mapping[str, Any],
) -> tuple[bool, bool, int, int, float]:
  """Checks types and numeric ranges of `otel_config` scalar fields."""
  for key in ("enable", "googlecloud", "export_jsonl"):
    if not isinstance(otel[key], bool):
      raise TypeError(f"otel_config.{key} must be a bool, got {otel[key]!r}.")
  for key in ("endpoint", "export_dir", "dashboard_id", "dashboard_project"):
    if not isinstance(otel[key], str):
      raise TypeError(
          f"otel_config.{key} must be a str, got {otel[key]!r} (quote numeric"
          " IDs on the command line)."
      )
  for key in ("export_interval_ms", "jsonl_flush_interval_ms"):
    val = otel[key]
    if isinstance(val, bool) or not isinstance(val, int):
      raise TypeError(f"otel_config.{key} must be an int, got {val!r}.")
    if val <= 0:
      raise ValueError(f"otel_config.{key} must be > 0, got {val}.")
  timeout_s = otel["export_timeout_s"]
  if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
    raise TypeError(
        f"otel_config.export_timeout_s must be a number, got {timeout_s!r}."
    )
  if not (0.0 < float(timeout_s) < math.inf):
    raise ValueError(
        "otel_config.export_timeout_s must be finite and > 0, got"
        f" {timeout_s!r}."
    )
  return (
      otel["enable"],
      otel["export_jsonl"],
      otel["export_interval_ms"],
      otel["jsonl_flush_interval_ms"],
      float(timeout_s),
  )


_OTEL_RUN_ID_RE: Final[re.Pattern[str]] = re.compile(r"[a-zA-Z0-9_-]+")


def _default_otel_export_dir(
    hp: cli_config.HyperParameters, target: str
) -> str:
  """Returns `<trajectory_store.dir>/<run_id>/otel` when file store is on."""
  traj_store = hp.config_mapping("trajectory_store_config")
  if not (traj_store["enable"] and traj_store["backend"] == "file"):
    return ""
  raw_dir = str(traj_store["dir"]).strip()
  traj_dir = raw_dir.rstrip("/")
  if not traj_dir or ("://" in raw_dir and "://" not in traj_dir):
    return ""
  if (
      target != "local"
      and "://" not in traj_dir
      and not pathlib.Path(traj_dir).is_absolute()
  ):
    return ""
  run_id = str(hp.config_mapping("cluster_config")["run_id"])
  # Matches `FileTrajectoryStore._TRAJECTORY_ID_REGEX` (`file_store.py`).
  if not _OTEL_RUN_ID_RE.fullmatch(run_id):
    raise ValueError(
        "cluster_config.run_id must match ^[a-zA-Z0-9_-]+$ when deriving"
        " otel_config.export_dir from trajectory_store_config.dir, got"
        f" {run_id!r}."
    )
  return f"{traj_dir}/{run_id}/otel"


def _finalize_otel_config(hp: cli_config.HyperParameters, target: str) -> None:
  """Validates `otel_config` and derives collector endpoint and export_dir."""
  otel_port, otel_id = _validate_otel_cluster_settings(hp, target)
  otel = _mutable_section(hp, "otel_config")
  enable, export_jsonl, interval_ms, jsonl_flush_ms, timeout_s = (
      _validate_otel_scalars(otel)
  )
  endpoint = otel["endpoint"].strip()
  export_dir = otel["export_dir"].strip()
  dash_id = otel["dashboard_id"].strip()
  dash_proj = otel["dashboard_project"].strip()
  otel["export_timeout_s"] = timeout_s
  if not enable:
    ignored = [
        name
        for name, is_set in (
            ("endpoint", bool(endpoint)),
            ("export_dir", bool(export_dir)),
            ("dashboard_id", bool(dash_id)),
            ("dashboard_project", bool(dash_proj)),
            (
                "export_interval_ms",
                interval_ms != otel_setup.DEFAULT_EXPORT_INTERVAL_MS,
            ),
            (
                "jsonl_flush_interval_ms",
                jsonl_flush_ms != otel_setup.DEFAULT_JSONL_FLUSH_INTERVAL_MS,
            ),
            (
                "export_timeout_s",
                timeout_s != otel_setup.DEFAULT_EXPORT_TIMEOUT_S,
            ),
        )
        if is_set
    ]
    if ignored:
      raise ValueError(
          f"otel_config sets {ignored}, which only take effect with"
          " otel_config.enable=true. Set otel_config.enable=true or clear them."
      )
    otel["endpoint"] = ""
    otel["export_dir"] = ""
    otel["dashboard_id"] = ""
    otel["dashboard_project"] = ""
    return

  if bool(dash_id) != bool(dash_proj):
    raise ValueError(
        "otel_config.dashboard_id and otel_config.dashboard_project must both"
        " be set or both be empty."
    )
  otel["dashboard_id"] = dash_id
  otel["dashboard_project"] = dash_proj
  if not export_jsonl:
    if (
        export_dir
        or jsonl_flush_ms != otel_setup.DEFAULT_JSONL_FLUSH_INTERVAL_MS
    ):
      raise ValueError(
          "otel_config.export_dir and otel_config.jsonl_flush_interval_ms"
          " require otel_config.export_jsonl=true."
      )
    export_dir = ""
  else:
    if (
        export_dir
        and target != "local"
        and "://" not in export_dir
        and not pathlib.Path(export_dir).is_absolute()
    ):
      raise ValueError(
          "otel_config.export_dir must be a URI or absolute path on"
          f" cluster_config.target={target!r}, got {export_dir!r}."
      )
    export_dir = export_dir or _default_otel_export_dir(hp, target)
  otel["export_dir"] = export_dir
  if (
      not export_dir
      and jsonl_flush_ms != otel_setup.DEFAULT_JSONL_FLUSH_INTERVAL_MS
  ):
    raise ValueError(
        "otel_config.jsonl_flush_interval_ms only takes effect when"
        " otel_config.export_dir is set (or file trajectory store is enabled)."
    )
  if not endpoint:
    if target == "k8s":
      endpoint = f"http://{otel_id}:{otel_port}"
    elif target == "local":
      endpoint = f"http://localhost:{otel_port}"
    elif not export_dir:
      raise ValueError(
          "otel_config.enable=true on cluster_config.target='external' requires"
          " an explicit otel_config.endpoint or otel_config.export_dir."
      )
  otel["endpoint"] = otel_setup.normalize_endpoint(endpoint) if endpoint else ""


def _apply_score_centering_rollout_defaults(
    rollout: MutableMapping[str, object], grpo: Mapping[str, object]
) -> None:
  """Auto-derives `rollout_config.num_logprobs` when left at default `1`."""
  top_k = grpo["score_centering_top_k"]
  if (
      isinstance(grpo["score_centering"], bool)
      and grpo["score_centering"]
      and not isinstance(rollout["num_logprobs"], bool)
      and rollout["num_logprobs"] == 1
      and not isinstance(top_k, bool)
      and isinstance(top_k, int)
      and top_k >= 1
  ):
    rollout["num_logprobs"] = max(2, top_k)


def _validate_rollout_cache_settings(hp: cli_config.HyperParameters) -> None:
  """Checks the settings that `rollout_cache_params` and the cache URI read.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If `cluster_config.k8s.jax_cache.disable` or `save` is not a
      bool, which `k8s.sh` and `render_bash_exports` could read differently
      (e.g. `save: null` would still save on the pods).
    ValueError: If `cluster_config.k8s.jax_cache.local_dir` is not a non-empty
      absolute path, or if `rollout_model_config.lora_config` is set without
      `rank`.
  """
  jax_cache = hp.config_mapping("cluster_config")["k8s"]["jax_cache"]
  for key in ("disable", "save"):
    if not isinstance(jax_cache[key], bool):
      raise TypeError(
          f"cluster_config.k8s.jax_cache.{key} must be a bool, got"
          f" {jax_cache[key]!r}."
      )
  local_dir = jax_cache["local_dir"]
  if not isinstance(local_dir, str) or not os.path.isabs(local_dir):
    raise ValueError(
        "cluster_config.k8s.jax_cache.local_dir must be a non-empty absolute"
        f" path, got {local_dir!r}."
    )
  lora_config = hp.config_mapping("rollout_model_config")["lora_config"]
  if lora_config and "rank" not in lora_config:
    raise ValueError("rollout_model_config.lora_config is missing 'rank'.")


_GCS_URI_RE: Final[re.Pattern[str]] = re.compile(
    r"^gs://[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?(?:/\S*)?\Z"
)


def _validate_k8s_jax_cache_gcs(hp: cli_config.HyperParameters) -> None:
  """Checks the GCS location settings in `cluster_config.k8s.jax_cache`.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If `rollout_gcs_dir`, `gcs_dir`, or `bucket` is not a `str`.
    ValueError: If a non-empty `rollout_gcs_dir` or `gcs_dir` is not a
      `gs://<bucket>[/...]` URI without whitespace, or a non-empty `bucket` is
      not a GCS bucket name or `gs://<bucket>[/...]` URI without whitespace.
  """
  jax_cache = hp.config_mapping("cluster_config")["k8s"]["jax_cache"]
  for key in ("rollout_gcs_dir", "gcs_dir", "bucket"):
    if not isinstance(jax_cache[key], str):
      raise TypeError(
          f"cluster_config.k8s.jax_cache.{key} must be a str, got"
          f" {jax_cache[key]!r}."
      )
  for key in ("rollout_gcs_dir", "gcs_dir"):
    value = jax_cache[key]
    if value and not _GCS_URI_RE.match(value):
      raise ValueError(
          f"cluster_config.k8s.jax_cache.{key} must start with"
          f" 'gs://<bucket>', got {value!r}."
      )
  bucket = jax_cache["bucket"]
  bucket_uri = bucket if bucket.startswith("gs://") else f"gs://{bucket}"
  if bucket and not _GCS_URI_RE.match(bucket_uri):
    raise ValueError(
        "cluster_config.k8s.jax_cache.bucket must be a GCS bucket name or"
        f" 'gs://<bucket>' URI, got {bucket!r}."
    )


_K8S_BOOL_KEYS: Final[tuple[str, ...]] = (
    "preemptible",
    "fail_fast",
    "teardown_gang_on_exit",
    "use_dynamic_slicing",
)
_K8S_STR_KEYS: Final[tuple[str, ...]] = (
    "kueue_queue_name",
    "priority_class",
    "service_account",
    "otel_service_account",
    "otel_kueue_queue_name",
    "cpu_nodepool",
    "head_nodepool",
)
_K8S_SCALAR_TYPES: Final[tuple[tuple[str, type[bool | str]], ...]] = (
    *((key, bool) for key in _K8S_BOOL_KEYS),
    *((key, str) for key in _K8S_STR_KEYS),
)
_K8S_JOBSET_ONLY_KEYS: Final[tuple[str, ...]] = (
    "fail_fast",
    "teardown_gang_on_exit",
    "use_dynamic_slicing",
)
_ORCHESTRATOR_JOBSET_YAMLS: Final[tuple[str, ...]] = (
    "jobset.cpu.yaml",
    "jobset.tpu.orchestrator.yaml",
)


def _validate_k8s_scalars(hp: cli_config.HyperParameters) -> None:
  """Validates scalar types and ranges of `cluster_config.k8s` settings."""
  cluster = hp.config_mapping("cluster_config")
  if cluster["target"] != "k8s":
    return
  k8s = cluster["k8s"]
  for key, expected_type in _K8S_SCALAR_TYPES:
    if not isinstance(k8s[key], expected_type):
      raise TypeError(
          f"cluster_config.k8s.{key} must be a {expected_type.__name__}, got"
          f" {k8s[key]!r}."
      )
  yaml_generator.validate_k8s_dns_subdomain(
      k8s["otel_service_account"],
      field_name="cluster_config.k8s.otel_service_account",
  )
  yaml_generator.validate_k8s_label_value(
      k8s["kueue_queue_name"],
      field_name="cluster_config.k8s.kueue_queue_name",
  )
  yaml_generator.validate_k8s_label_value(
      k8s["otel_kueue_queue_name"],
      field_name="cluster_config.k8s.otel_kueue_queue_name",
  )
  retries = k8s["startup_retries"]
  if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
    raise ValueError(
        "cluster_config.k8s.startup_retries must be an int >= 0, got"
        f" {retries!r}."
    )
  grace = k8s["termination_grace_seconds"]
  if grace is not None and (
      isinstance(grace, bool) or not isinstance(grace, int) or grace < 0
  ):
    raise ValueError(
        "cluster_config.k8s.termination_grace_seconds must be an int >= 0 or"
        f" null, got {grace!r}."
    )


def _head_excluded_nodepools(k8s: Mapping[str, object]) -> str:
  """Returns `cluster_config.k8s.head_excluded_nodepools` as a flag value.

  Args:
    k8s: The `cluster_config.k8s` mapping.

  Returns:
    The node pools joined with commas, as `--head_excluded_nodepools` of the
    YAML generator takes them.

  Raises:
    TypeError: If the setting is not a list of str.
  """
  pools = k8s["head_excluded_nodepools"]
  if (
      isinstance(pools, str)
      or not isinstance(pools, Sequence)
      or not all(isinstance(pool, str) for pool in pools)
  ):
    raise TypeError(
        "cluster_config.k8s.head_excluded_nodepools must be a list of str, got"
        f" {pools!r}."
    )
  return ",".join(pools)


def _validate_k8s_orchestrator(k8s: Mapping[str, Any]) -> None:
  """Validates `cluster_config.k8s.orchestrator` placement settings."""
  orch = k8s["orchestrator"]
  if not isinstance(orch, Mapping) or set(orch) != {"jobset_yaml", "tpu_slice"}:
    raise TypeError(
        "cluster_config.k8s.orchestrator must be a mapping of `jobset_yaml`"
        f" and `tpu_slice`, got {orch!r}."
    )
  for field in ("jobset_yaml", "tpu_slice"):
    if not isinstance(orch[field], str):
      raise TypeError(
          f"cluster_config.k8s.orchestrator.{field} must be a str, got"
          f" {orch[field]!r}."
      )
  jobset_yaml = orch["jobset_yaml"]
  tpu_slice = orch["tpu_slice"]
  _check_choice(
      "cluster_config.k8s.orchestrator.jobset_yaml",
      jobset_yaml,
      _ORCHESTRATOR_JOBSET_YAMLS,
  )
  if jobset_yaml == "jobset.cpu.yaml":
    if tpu_slice:
      raise ValueError(
          "cluster_config.k8s.orchestrator.tpu_slice requires"
          " cluster_config.k8s.orchestrator.jobset_yaml="
          "'jobset.tpu.orchestrator.yaml', got"
          f" jobset_yaml={jobset_yaml!r} with tpu_slice={tpu_slice!r}."
      )
    return
  try:
    yaml_generator.validate_tpu_orchestrator_slice(tpu_slice)
  except ValueError as exc:
    raise ValueError(
        f"cluster_config.k8s.orchestrator.tpu_slice={tpu_slice!r} is invalid:"
        f" {exc}"
    ) from exc
  if k8s["cpu_nodepool"]:
    raise ValueError(
        "cluster_config.k8s.cpu_nodepool only applies when"
        " cluster_config.k8s.orchestrator.jobset_yaml='jobset.cpu.yaml'; clear"
        " cpu_nodepool when placing the orchestrator on a TPU slice."
    )


def _validate_k8s_worker_jobsets(
    hp: cli_config.HyperParameters,
    cluster_targets: execution_target.ClusterTargets,
) -> None:
  """Rejects `cluster_config.k8s` settings the worker templates cannot render.

  `k8s.sh` applies the orchestrator JobSet before it renders the trainer and
  rollout ones, so a setting the YAML generator rejects or drops for a worker
  template would leave a partial deploy.

  Args:
    hp: Loaded configuration.
    cluster_targets: Resolved per-role execution targets.

  Raises:
    TypeError: If `head_excluded_nodepools` is not a list of str.
    ValueError: If `target` is "k8s" and `run_id` is not a valid K8s label
      value when `teardown_gang_on_exit` is enabled, `head_nodepool` is set
      without `use_dynamic_slicing`, `head_excluded_nodepools` is set with
      `use_dynamic_slicing` or names an invalid node pool, a JobSet-only
      setting is enabled with a `leaderworkerset.*.yaml` worker template, or
      `torch:tpu` rollout uses a template other than `jobset.mcjax.ray.yaml`.
  """
  cluster = hp.config_mapping("cluster_config")
  if cluster["target"] != "k8s":
    return
  k8s = cluster["k8s"]
  _validate_k8s_orchestrator(k8s)
  if (
      cluster_targets.rollout == execution_target.TORCH_TPU
      and k8s["rollout"]["jobset_yaml"] != "jobset.mcjax.ray.yaml"
  ):
    raise ValueError(
        "execution_targets.rollout='torch:tpu' on cluster_config.target='k8s'"
        " requires cluster_config.k8s.rollout.jobset_yaml="
        "'jobset.mcjax.ray.yaml', got"
        f" {k8s['rollout']['jobset_yaml']!r}."
    )
  if k8s["teardown_gang_on_exit"]:
    try:
      yaml_generator.validate_gang_id(str(cluster["run_id"]))
    except ValueError as e:
      raise ValueError(
          "cluster_config.run_id must be a valid Kubernetes label value when"
          f" cluster_config.k8s.teardown_gang_on_exit=true: {e}"
      ) from e
  if k8s["head_nodepool"] and not k8s["use_dynamic_slicing"]:
    raise ValueError(
        "cluster_config.k8s.head_nodepool requires"
        " cluster_config.k8s.use_dynamic_slicing=true."
    )
  excluded = _head_excluded_nodepools(k8s)
  if excluded and k8s["use_dynamic_slicing"]:
    raise ValueError(
        "cluster_config.k8s.head_excluded_nodepools requires"
        " cluster_config.k8s.use_dynamic_slicing=false; with it, set"
        " cluster_config.k8s.head_nodepool."
    )
  try:
    yaml_generator.parse_head_excluded_nodepools(excluded)
  except ValueError as e:
    raise ValueError(f"cluster_config.k8s.head_excluded_nodepools: {e}") from e
  enabled_jobset_keys = [
      f"cluster_config.k8s.{k}" for k in _K8S_JOBSET_ONLY_KEYS if k8s[k]
  ]
  lws_templates = [
      f"cluster_config.k8s.{role}.jobset_yaml={k8s[role]['jobset_yaml']}"
      for role in ("trainer", "rollout")
      if str(k8s[role]["jobset_yaml"]).startswith("leaderworkerset.")
  ]
  if enabled_jobset_keys and lws_templates:
    raise ValueError(
        f"{', '.join(enabled_jobset_keys)} need JobSet worker templates"
        f" (jobset.*.yaml), got {', '.join(lws_templates)}."
    )


def startup_rollout_replicas(cluster: Mapping[str, Any]) -> int:
  """Returns `startup_min_rollout_replicas` if set, else `rollout_replicas`."""
  startup_min = cluster["startup_min_rollout_replicas"]
  return cluster["rollout_replicas"] if startup_min is None else startup_min


def _validate_rollout_replicas(hp: cli_config.HyperParameters) -> None:
  """Checks `cluster_config.{rollout_replicas,startup_min_rollout_replicas}`.

  Args:
    hp: Loaded configuration.

  Raises:
    ValueError: If `rollout_replicas` is not an int >= 1 (or != 1 on
      `cluster_config.target: local`), or `startup_min_rollout_replicas` is
      neither null nor an int in `1..rollout_replicas`.
  """
  cluster = hp.config_mapping("cluster_config")
  replicas = cluster["rollout_replicas"]
  if (
      isinstance(replicas, bool)
      or not isinstance(replicas, int)
      or replicas < 1
  ):
    raise ValueError(
        "cluster_config.rollout_replicas must be an int >= 1, got"
        f" {replicas!r}."
    )
  if cluster["target"] == "local" and replicas != 1:
    raise ValueError(
        "cluster_config.target=local runs one rollout (local.sh starts one), so"
        f" cluster_config.rollout_replicas must be 1, got {replicas}."
    )
  min_replicas = cluster["startup_min_rollout_replicas"]
  if min_replicas is None:
    return
  if (
      isinstance(min_replicas, bool)
      or not isinstance(min_replicas, int)
      or min_replicas < 1
  ):
    raise ValueError(
        "cluster_config.startup_min_rollout_replicas must be null or an int"
        f" >= 1, got {min_replicas!r}."
    )
  if min_replicas > replicas:
    raise ValueError(
        f"cluster_config.startup_min_rollout_replicas ({min_replicas}) must be"
        f" <= cluster_config.rollout_replicas ({replicas})."
    )


def resolve_pack_padding(
    hp: cli_config.HyperParameters,
) -> tuple[common_configs.PadPosition, int | None]:
  """Resolves and validates `dist_training_config.pack_pad_position`.

  When `pack_pad_position == "start"` and sequence packing is enabled, derives
  `pack_pad_align` from `dist_training_config.maxtext_extra_config.sa_block_kv`
  (defaulting to `DEFAULT_PAD_ALIGN` = 4096 when unset) and
  `dist_training_config.segment_alignment_boundary` via
  `common_configs.resolve_pack_pad_align`.

  Args:
    hp: Loaded configuration.

  Returns:
    `(pack_pad_position, pack_pad_align)` where `pack_pad_align` is `None` for
    `"end"` and the derived positive alignment multiple for `"start"`.
  """
  dist_train = hp.config_mapping("dist_training_config")
  rl_train = hp.config_mapping("rl_training_config")
  raw_budget = rl_train["max_seq_tokens_per_device"]
  max_packed_len = int(raw_budget) if raw_budget else None
  pad_position = dist_train["pack_pad_position"]
  sam = dist_train["segment_alignment_boundary"]
  if pad_position == "start" and max_packed_len is not None:
    maxtext_extra = dist_train["maxtext_extra_config"]
    sa_block_kv = (
        maxtext_extra["sa_block_kv"] if "sa_block_kv" in maxtext_extra else None
    )
    pad_align = common_configs.resolve_pack_pad_align(sa_block_kv, sam)
  else:
    pad_align = None
  return common_configs.validate_pack_padding_config(
      pad_position,
      pad_align,
      segment_alignment_boundary=sam,
      max_packed_len=max_packed_len,
      packing_enabled=max_packed_len is not None,
  )


def _validate_trajectory_logging(hp: cli_config.HyperParameters) -> None:
  """Checks `dist_training_config.trajectory_logging`.

  `trajectory_log_dir` names where the trajectories go, so it must be empty
  when `trajectory_logging` is false.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If `trajectory_logging` is not a bool.
    ValueError: If `trajectory_logging` is false and `trajectory_log_dir` is
      not empty.
  """
  dist_train = hp.config_mapping("dist_training_config")
  enabled = dist_train["trajectory_logging"]
  if not isinstance(enabled, bool):
    raise TypeError(
        "dist_training_config.trajectory_logging must be a bool, got"
        f" {enabled!r}."
    )
  log_dir = dist_train["trajectory_log_dir"]
  if not enabled and log_dir:
    raise ValueError(
        "dist_training_config.trajectory_logging=false logs no trajectories,"
        " but dist_training_config.trajectory_log_dir is set"
        f" ({log_dir!r}). Clear trajectory_log_dir or set"
        " trajectory_logging=true."
    )


# `agentic_grpo_config` keys that only take effect with `use_rollout_logps:
# true`. `sampler_is` is left out: it defaults to "token", which runs with
# `use_rollout_logps: false` keep.
_ROLLOUT_LOGPS_KEYS: Final[tuple[str, ...]] = (
    "sampler_rs",
    "seq_logprob_error_threshold",
)


def _validate_rollout_logps_settings(hp: cli_config.HyperParameters) -> None:
  """Checks the settings that need `agentic_grpo_config.use_rollout_logps`.

  With `use_rollout_logps: false`, the trainer doesn't compare its
  log-probabilities with the rollout's, so it would skip rejection sampling
  and the sequence log-prob error check without a word.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If `use_rollout_logps` is not a bool.
    ValueError: If `use_rollout_logps` is false and a `_ROLLOUT_LOGPS_KEYS`
      key is set.
  """
  grpo = hp.config_mapping("agentic_grpo_config")
  use_rollout_logps = grpo["use_rollout_logps"]
  if not isinstance(use_rollout_logps, bool):
    raise TypeError(
        "agentic_grpo_config.use_rollout_logps must be a bool, got"
        f" {use_rollout_logps!r}."
    )
  if use_rollout_logps:
    return
  ignored = [key for key in _ROLLOUT_LOGPS_KEYS if grpo[key] is not None]
  if ignored:
    raise ValueError(
        f"agentic_grpo_config sets {ignored}, which only take effect with"
        " agentic_grpo_config.use_rollout_logps=true: with false, the trainer"
        " doesn't compare its log-probabilities with the rollout's. Set"
        " use_rollout_logps=true or clear them."
    )


def _validate_fault_tolerance(hp: cli_config.HyperParameters) -> None:
  """Checks and resolves the `cluster_config.fault_tolerance` settings.

  When `min_active_rollout_workers` is null, auto-derives it to
  `min(math.ceil(0.5 * rollout_replicas), startup_limit)` where `startup_limit`
  is `startup_min_rollout_replicas` if set, else `rollout_replicas`. Setting
  `0` disables the capacity-floor abort (`FaultToleranceConfig` receives
  `None`).

  Args:
    hp: Loaded configuration; `min_active_rollout_workers` is resolved in place
      when null.

  Raises:
    TypeError: If `enabled` is not a bool, `max_task_retries` is not an int,
      `min_active_rollout_workers` is not an int or null, or
      `poll_retry_budget_s` / `min_active_rollout_grace_s` is not a number
      (`poll_retry_budget_s` may be null).
    ValueError: If a setting is non-finite or out of range, or
      `min_active_rollout_workers` exceeds `rollout_replicas`.
  """
  cluster = _mutable_section(hp, "cluster_config")
  ft = cluster["fault_tolerance"]
  enabled = ft["enabled"]
  if not isinstance(enabled, bool):
    raise TypeError(
        "cluster_config.fault_tolerance.enabled must be a bool, got"
        f" {enabled!r}."
    )
  nullable_number = (int, float, type(None))
  for key, allowed, type_desc in (
      ("max_task_retries", int, "an int"),
      ("poll_retry_budget_s", nullable_number, "a number or null"),
      ("min_active_rollout_workers", (int, type(None)), "an int or null"),
      ("min_active_rollout_grace_s", (int, float), "a number"),
  ):
    value = ft[key]
    if isinstance(value, bool) or not isinstance(value, allowed):
      raise TypeError(
          f"cluster_config.fault_tolerance.{key} must be {type_desc}, got"
          f" {value!r}."
      )
  retries = ft["max_task_retries"]
  if retries < 0:
    raise ValueError(
        "cluster_config.fault_tolerance.max_task_retries must be >= 0, got"
        f" {retries}."
    )
  budget = ft["poll_retry_budget_s"]
  if budget is not None and not (0.0 <= budget < math.inf):
    raise ValueError(
        "cluster_config.fault_tolerance.poll_retry_budget_s must be finite and"
        f" >= 0, got {budget}."
    )
  replicas = cluster["rollout_replicas"]
  startup_limit = startup_rollout_replicas(cluster)
  min_workers = ft["min_active_rollout_workers"]
  # Null preserves the retired 50% static default (for integer active counts,
  # active < ceil(N / 2) iff active / N < 0.5) and caps the auto-derived default
  # at startup_limit so low startup_min_rollout_replicas runs do not abort if
  # late replicas take longer than min_active_rollout_grace_s. Explicit values
  # are allowed up to rollout_replicas so callers can opt into a higher fleet
  # floor (e.g. startup_min_rollout_replicas=1, min_active_rollout_workers=16).
  if min_workers is None:
    ft["min_active_rollout_workers"] = min(
        math.ceil(0.5 * replicas), startup_limit
    )
  elif min_workers < 0:
    raise ValueError(
        "cluster_config.fault_tolerance.min_active_rollout_workers must be"
        f" >= 0 (0 disables), got {min_workers}."
    )
  elif min_workers > replicas:
    raise ValueError(
        "cluster_config.fault_tolerance.min_active_rollout_workers"
        f" ({min_workers}) must be <= cluster_config.rollout_replicas"
        f" ({replicas})."
    )
  grace = ft["min_active_rollout_grace_s"]
  if not (0.0 <= grace < math.inf):
    raise ValueError(
        "cluster_config.fault_tolerance.min_active_rollout_grace_s must be"
        f" finite and >= 0, got {grace}."
    )


# Environment variables `node_utils.apply_library_env` sets from the config,
# and the config key each comes from. Launchers reject them in user-supplied
# environments so a value can only come from the config.
LIBRARY_ENV_CONFIG_KEYS: Final[Mapping[str, str]] = types.MappingProxyType({
    "SKIP_JAX_PRECOMPILE": "vllm_config.skip_jax_precompile",
    "TPU_RAIDEN_DATA_NICS": "weight_sync_config.raiden.data_nics",
    "VERIFY_WEIGHTS": "weight_sync_config.verify_weights",
})
# Legacy OpenTelemetry env vars removed in favor of `otel_config`, mapped to
# user-facing replacement hints. Shared by `resolve_config` and `xm_launch`.
OTEL_ENV_CONFIG_HINTS: Final[Mapping[str, str]] = types.MappingProxyType({
    "OTEL_EXPORTER_OTLP_ENDPOINT": (
        "set otel_config.enable=true (and otel_config.endpoint if needed)"
        " instead"
    ),
    "OTEL_METRIC_EXPORT_INTERVAL": (
        "set otel_config.enable=true and otel_config.export_interval_ms instead"
    ),
    "OTEL_EXPORTER_OTLP_TIMEOUT": (
        "set otel_config.enable=true and otel_config.export_timeout_s instead"
    ),
})
# JAX compilation cache variables that `k8s.sh` rejects in the caller's
# environment (`launch_test` checks both lists stay in sync).
JAX_CACHE_ENV_VARS: Final[frozenset[str]] = frozenset({
    "DISABLE_JAX_CACHE",
    "JAX_CACHE_BUCKET",
    "JAX_CACHE_DIR",
    "JAX_CACHE_GCS_DIR",
    "JAX_CACHE_SYNC_TIMEOUT_S",
    "LOCAL_JAX_CACHE_DIR",
    "ROLLOUT_JAX_CACHE_GCS_DIR",
    "SAVE_JAX_CACHE",
    "VLLM_DISABLE_COMPILE_CACHE",
    "VLLM_JAX_CACHE_GCS_DIR",
    "VLLM_LOCAL_JAX_CACHE_DIR",
    "VLLM_SAVE_JAX_CACHE",
})
# Cache path variables that `k8s.sh` exports in Ray pre-init on rollout pods
# before appending `ROLE_ENV_ROLLOUT`. Rejected on `rollout` only so `trainer`
# can still point JAX at a custom compilation cache directory.
_ROLLOUT_JAX_CACHE_ENV_VARS: Final[frozenset[str]] = frozenset({
    "JAX_COMPILATION_CACHE_DIR",
    "VLLM_XLA_CACHE_PATH",
})
# Accelerator/Pathways variables managed by `local.sh`'s
# `configure_local_worker_env` (`launch_test` checks this stays in sync with
# `local.sh`, minus `LIBTPU_INIT_ARGS` which stays settable).
LOCAL_WORKER_ENV_VARS: Final[frozenset[str]] = frozenset({
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
    "CUDA_VISIBLE_DEVICES",
    "JAX_BACKEND_TARGET",
    "JAX_PLATFORMS",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICES",
    "TRAINER_PATHWAYS_LOCAL_INIT",
})
_K8S_JAX_CACHE_REASON: Final[str] = (
    "on k8s, set cluster_config.k8s.jax_cache instead (local.sh ignores"
    " cluster_config.k8s.jax_cache)"
)
_FORBIDDEN_ROLE_ENVS: Final[Mapping[str, str]] = types.MappingProxyType({
    **{k: f"set {v} instead" for k, v in LIBRARY_ENV_CONFIG_KEYS.items()},
    **OTEL_ENV_CONFIG_HINTS,
    **{
        k: _K8S_JAX_CACHE_REASON
        for k in JAX_CACHE_ENV_VARS
        if k != "JAX_CACHE_SYNC_TIMEOUT_S"
    },
    "JAX_CACHE_SYNC_TIMEOUT_S": (
        "JAX cache sync timeout is not configurable on k8s (uses gcs_cache's"
        " default timeout)"
    ),
    **{
        k: "launcher-managed accelerator/Pathways environment"
        for k in LOCAL_WORKER_ENV_VARS
    },
    "ENABLE_PATHWAYS_PERSISTENCE": (
        "set cluster_config.pathways.trainer.checkpoint_backend="
        '"pathways_persistence" or cluster_config.pathways.rollout.persistence'
        " instead"
    ),
    "IFRT_PROXY_GRPC_LARGE_TRANSFER_OPTIMIZATION_THRESHOLD_BYTES": (
        "set cluster_config.pathways.trainer."
        "ifrt_proxy_large_transfer_threshold_bytes instead"
    ),
    "RAIDEN_USE_FFI": "set weight_sync_config.raiden.use_ffi instead",
    "USE_RAIDEN_FFI": "set weight_sync_config.raiden.use_ffi instead",
    "RAIDEN_BROADCAST_K": "set weight_sync_config.raiden.broadcast_k instead",
    "ENABLE_MULTI_NUMA": "set weight_sync_config.raiden.multi_numa instead",
    "WEIGHT_SYNC_PARALLEL_H2H": (
        "set weight_sync_config.raiden.auto_h2d instead"
    ),
    "TUNIX_WORKER_PORT": "launcher-managed worker identity",
    "TUNIX_ROLLOUT_REPLICA": "launcher-managed worker identity",
    "TUNIX_POOL_NAME": "launcher-managed worker identity",
})
_SANDBOX_ROLE_ENVS: Final[Mapping[str, str]] = types.MappingProxyType({
    "ORCHESTRATOR_ID": (
        "launcher-managed sandbox run identity; set"
        " cluster_config.k8s.orchestrator_id or cluster_config.run_id instead"
    ),
    "NAMESPACE": "set kubernetes_config.namespace instead",
    "NODE_SELECTOR_KEY": "set kubernetes_config.node_selector_key instead",
    "NODE_SELECTOR_VAL": "set kubernetes_config.node_selector_val instead",
})
_ROLE_ENV_PREFIX_REASONS: Final[tuple[tuple[str, str], ...]] = (
    ("T_", "Tunix config override"),
    ("M_", "MaxText config override"),
)
_CREDENTIAL_ENV_REASON: Final[str] = (
    "credential variable; every node logs the resolved config—pass credentials"
    " through the launcher environment or a Kubernetes Secret instead"
)
# The manifest generator's rule, so a name the config accepts also renders.
_ENV_VAR_NAME_RE: Final[re.Pattern[str]] = yaml_generator.ENV_VAR_NAME_RE


def _role_env_rejection_reason(role: ProcessRole, name: str) -> str:
  """Returns why `cluster_config.roles.<role>.env` rejects `name`, or `""`."""
  if not _ENV_VAR_NAME_RE.match(name):
    return "invalid variable name"
  for prefix, reason in _ROLE_ENV_PREFIX_REASONS:
    if name.startswith(prefix):
      return reason
  if env_utils.is_credential_env_var(name):
    return _CREDENTIAL_ENV_REASON
  if name in _FORBIDDEN_ROLE_ENVS:
    return _FORBIDDEN_ROLE_ENVS[name]
  if role == "rollout" and name in _ROLLOUT_JAX_CACHE_ENV_VARS:
    return _K8S_JAX_CACHE_REASON
  if role in ("orchestrator", "rollout") and name in _SANDBOX_ROLE_ENVS:
    return _SANDBOX_ROLE_ENVS[name]
  return ""


def role_env(
    hp: cli_config.HyperParameters,
) -> dict[ProcessRole, dict[str, str]]:
  """Validates and returns `cluster_config.roles.<role>.env` per process."""
  roles = hp.config_mapping("cluster_config")["roles"]
  if not isinstance(roles, Mapping) or set(roles) != set(PROCESS_ROLES):
    raise ValueError(
        f"cluster_config.roles must map {PROCESS_ROLES}, got {roles!r}."
    )
  result: dict[ProcessRole, dict[str, str]] = {}
  for role in PROCESS_ROLES:
    env = roles[role]["env"]
    if not isinstance(env, Mapping):
      raise TypeError(
          f"cluster_config.roles.{role}.env must be a mapping, got {env!r}."
      )
    if not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
      raise TypeError(
          f"cluster_config.roles.{role}.env keys and values must be strings,"
          f" got {dict(env)!r}."
      )
    result[role] = dict(env)
  return result


def _validate_role_env(hp: cli_config.HyperParameters) -> None:
  """Checks `cluster_config.roles.<role>.env` names and active roles."""
  parsed = role_env(hp)
  cluster = hp.config_mapping("cluster_config")
  if cluster["target"] == "external" and any(parsed.values()):
    raise ValueError(
        "cluster_config.roles.<role>.env is set, but"
        " cluster_config.target=external"
        " runs the processes outside local.sh and k8s.sh, which apply it."
    )
  if (
      parsed["inference"]
      and not hp.config_mapping("cluster_config")["run_inference_node"]
  ):
    raise ValueError(
        "cluster_config.roles.inference.env is set, but"
        " cluster_config.run_inference_node resolved to false."
    )
  for role, env in parsed.items():
    for name in env:
      reason = _role_env_rejection_reason(role, name)
      if reason:
        raise ValueError(
            f"cluster_config.roles.{role}.env rejects {name!r} ({reason})."
        )


def _reject_unimplemented_settings(hp: cli_config.HyperParameters) -> None:
  """Fails on a `_UNIMPLEMENTED_KEYS` key set to a value other than its own.

  Args:
    hp: Loaded configuration.

  Raises:
    NotImplementedError: If such a key has another value.
  """
  for key, (accepted, reason) in _UNIMPLEMENTED_KEYS.items():
    section, _, name = key.rpartition(".")
    value = hp.config_mapping(section)[name] if section else hp.config[name]
    # `True == 1 == 1.0`, so require the exact type too.
    if type(value) is type(accepted) and value == accepted:
      continue
    raise NotImplementedError(
        f"{key}={value!r} is not supported yet ({reason}); leave it at"
        f" {accepted!r}."
    )


def validate_memory(key: str, memory: object) -> None:
  """Checks a `{request, limit}` memory setting.

  Args:
    key: Dotted config key of the setting, for the error message.
    memory: The setting's value.

  Raises:
    TypeError: If `memory` is not a mapping of `request` and `limit` to str.
  """
  if not isinstance(memory, Mapping) or set(memory) != {"request", "limit"}:
    raise TypeError(
        f"{key} must be a mapping of `request` and `limit` (Kubernetes"
        f" quantities such as '48G', or empty for none), got {memory!r}."
    )
  for field in ("request", "limit"):
    if not isinstance(memory[field], str):
      raise TypeError(
          f"{key}.{field} must be a str (a Kubernetes quantity such as"
          f" '48G', or empty for none), got {memory[field]!r}."
      )


def _validate_role_memory(hp: cli_config.HyperParameters) -> None:
  """Checks each `cluster_config.roles.<role>.memory`."""
  roles = hp.config_mapping("cluster_config")["roles"]
  for role in ("orchestrator", "trainer", "rollout"):
    validate_memory(
        f"cluster_config.roles.{role}.memory", roles[role]["memory"]
    )


# The largest value the IFRT proxy client parses (a positive int64).
_MAX_IFRT_THRESHOLD_BYTES: Final[int] = 2**63 - 1


def _is_int(value: object) -> bool:
  """Returns whether `value` is an int and not a bool."""
  return isinstance(value, int) and not isinstance(value, bool)


def pathways_worker_env_json(hp: cli_config.HyperParameters) -> str:
  """Validates `cluster_config.pathways.worker_env`; returns it as JSON.

  `k8s.sh` passes the JSON to the manifest generator's
  `--pathways_worker_env_json`.

  Args:
    hp: Loaded configuration.

  Returns:
    The variables as a JSON object of strings.

  Raises:
    TypeError: If the section is not a mapping of strings to strings.
    ValueError: If a name is not a variable name, looks like a credential
      variable, or is one the Pathways template sets itself.
  """
  env = hp.config_mapping("cluster_config")["pathways"]["worker_env"]
  if not isinstance(env, Mapping):
    raise TypeError(
        f"cluster_config.pathways.worker_env must be a mapping, got {env!r}."
    )
  for name, value in env.items():
    if not isinstance(name, str) or not _ENV_VAR_NAME_RE.match(name):
      raise ValueError(
          f"cluster_config.pathways.worker_env has the invalid variable name"
          f" {name!r}."
      )
    if not isinstance(value, str):
      raise TypeError(
          f"cluster_config.pathways.worker_env.{name} must be a string, got"
          f" {value!r}."
      )
    if env_utils.is_credential_env_var(name):
      raise ValueError(
          f"cluster_config.pathways.worker_env rejects {name!r}"
          f" ({_CREDENTIAL_ENV_REASON})."
      )
  env_json = json.dumps(dict(env))
  try:
    yaml_generator.parse_pathways_worker_env_json(env_json)
  except ValueError as e:
    raise ValueError(f"cluster_config.pathways.worker_env: {e}") from e
  return env_json


def _validate_launcher_settings(hp: cli_config.HyperParameters) -> None:
  """Checks the types of the Pathways, Raiden and reservation settings.

  These used to be environment variables of the launcher, so a malformed value
  would otherwise fail only when `k8s.sh` renders the manifests.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If a setting has the wrong type.
    ValueError: If a number is out of range, or a
      `cluster_config.pathways.worker_env` name is not a variable name.
  """
  cluster = hp.config_mapping("cluster_config")
  pathways = cluster["pathways"]
  raiden = hp.config_mapping("weight_sync_config")["raiden"]
  sidecar = pathways["sidecar"]
  pathways_trainer = pathways["trainer"]
  ckpt_gcsfuse = pathways_trainer["checkpoint_gcsfuse"]
  ckpt_gcsfuse_key = "cluster_config.pathways.trainer.checkpoint_gcsfuse"
  for key, value, expected in (
      *(
          (f"{ckpt_gcsfuse_key}.{name}", ckpt_gcsfuse[name], str)
          for name in ("bucket", "mount_path", "mount_options")
      ),
      (
          "cluster_config.pathways.rollout.persistence",
          pathways["rollout"]["persistence"],
          bool,
      ),
      (
          "cluster_config.pathways.proxy_extra_args",
          pathways["proxy_extra_args"],
          str,
      ),
      ("cluster_config.pathways.sidecar.image", sidecar["image"], str),
      ("cluster_config.pathways.sidecar.shm", sidecar["shm"], bool),
      (
          "cluster_config.k8s.tpu_reservation",
          cluster["k8s"]["tpu_reservation"],
          str,
      ),
      ("weight_sync_config.raiden.multi_numa", raiden["multi_numa"], bool),
      (
          "weight_sync_config.raiden.auto_h2d",
          raiden["auto_h2d"],
          bool,
      ),
  ):
    if not isinstance(value, expected):
      raise TypeError(
          f"{key} must be a {expected.__name__}, got {value!r}."
      )
  _check_choice(
      "cluster_config.pathways.trainer.checkpoint_backend",
      pathways_trainer["checkpoint_backend"],
      ("none", "pathways_persistence", "colocated_python"),
  )
  for key, memory in (
      ("proxy_memory", pathways["proxy_memory"]),
      ("rm_memory", pathways["rm_memory"]),
      ("server_memory", pathways["server_memory"]),
      ("sidecar.memory", sidecar["memory"]),
  ):
    validate_memory(f"cluster_config.pathways.{key}", memory)
  try:
    yaml_generator.parse_ckpt_gcsfuse_bucket(ckpt_gcsfuse["bucket"])
    yaml_generator.validate_ckpt_gcsfuse_mount_path(ckpt_gcsfuse["mount_path"])
  except ValueError as e:
    raise ValueError(f"{ckpt_gcsfuse_key}: {e}") from e
  pathways_worker_env_json(hp)
  use_ffi = raiden["use_ffi"]
  if use_ffi is not None and not isinstance(use_ffi, bool):
    raise TypeError(
        "weight_sync_config.raiden.use_ffi must be a bool or null, got"
        f" {use_ffi!r}."
    )
  broadcast_k = raiden["broadcast_k"]
  if not _is_int(broadcast_k) or broadcast_k <= 0:
    raise ValueError(
        "weight_sync_config.raiden.broadcast_k must be a positive int, got"
        f" {broadcast_k!r}."
    )
  threshold = pathways_trainer["ifrt_proxy_large_transfer_threshold_bytes"]
  if threshold is not None and not (
      _is_int(threshold) and 0 < threshold <= _MAX_IFRT_THRESHOLD_BYTES
  ):
    raise ValueError(
        "cluster_config.pathways.trainer.ifrt_proxy_large_transfer_threshold"
        "_bytes must be null or an int in [1, 2**63 - 1], got"
        f" {threshold!r}."
    )


def _validate_local_settings(hp: cli_config.HyperParameters) -> None:
  """Validates and normalizes `cluster_config.local` settings."""
  local = _mutable_section(hp, "cluster_config")["local"]
  if not isinstance(local, MutableMapping):
    raise TypeError(
        f"cluster_config.local must be a mapping, got {type(local).__name__}."
    )
  for bool_key in (
      "auto_detect_devices",
      "download_model_weights",
      "trainer_pathways",
  ):
    if not isinstance(local[bool_key], bool):
      raise TypeError(
          f"cluster_config.local.{bool_key} must be a bool, got"
          f" {local[bool_key]!r}."
      )
  for device_key in ("trainer_devices", "rollout_devices", "inference_devices"):
    val = local[device_key]
    if val is None:
      local[device_key] = ""
    elif not isinstance(val, bool) and isinstance(val, int):
      if val < 0:
        raise ValueError(
            f"cluster_config.local.{device_key} must be non-negative, got"
            f" {val}."
        )
      local[device_key] = str(val)
    elif isinstance(val, str):
      local[device_key] = val.strip()
    else:
      raise TypeError(
          f"cluster_config.local.{device_key} must be a str or non-negative"
          f" int, got {val!r}."
      )


def _validate_drop_zero_variance_settings(grpo: Mapping[str, Any]) -> None:
  """Validates `agentic_grpo_config` zero-variance group filtering settings."""
  drop_zero_variance = grpo["drop_zero_variance_groups"]
  if not isinstance(drop_zero_variance, bool):
    raise TypeError(
        "agentic_grpo_config.drop_zero_variance_groups must be a bool, got"
        f" {drop_zero_variance!r}."
    )
  limit = grpo["max_consecutive_filtered_groups"]
  if limit is not None:
    if isinstance(limit, bool) or not isinstance(limit, int):
      raise TypeError(
          "agentic_grpo_config.max_consecutive_filtered_groups must be an int"
          f" or null, got {limit!r}."
      )
    if limit <= 0:
      raise ValueError(
          "agentic_grpo_config.max_consecutive_filtered_groups must be"
          f" positive, got {limit}."
      )
  if drop_zero_variance:
    if grpo["advantage_estimator"] == "gae":
      raise ValueError(
          "agentic_grpo_config.drop_zero_variance_groups requires a"
          " group-relative advantage_estimator, not 'gae'."
      )
    if int(grpo["num_generations"]) < 2:
      raise ValueError(
          "agentic_grpo_config.drop_zero_variance_groups requires"
          f" num_generations >= 2, got {grpo['num_generations']}."
      )
    if (
        grpo["trajectory_group_order"]
        == rl_datatypes.GroupOrder.PROMPT_ARRIVAL.value
    ):
      raise ValueError(
          "agentic_grpo_config.drop_zero_variance_groups is only supported"
          " with trajectory_group_order='trajectory_completion'."
      )


def _validate_score_centering_settings(hp: cli_config.HyperParameters) -> None:
  """Validates `num_logprobs` and `score_centering*` invariants."""
  rollout = hp.config_mapping("rollout_config")
  grpo = hp.config_mapping("agentic_grpo_config")
  rl_train = hp.config_mapping("rl_training_config")
  enabled = grpo["score_centering"]
  if not isinstance(enabled, bool):
    raise TypeError(
        f"agentic_grpo_config.score_centering must be a bool, got {enabled!r}."
    )
  num_logprobs = rollout["num_logprobs"]
  top_k = grpo["score_centering_top_k"]
  eps = grpo["score_centering_eps"]
  for key, value, allowed, type_desc in (
      ("num_logprobs", num_logprobs, int, "an int"),
      ("score_centering_top_k", top_k, int, "an int"),
      ("score_centering_eps", eps, (int, float), "a number"),
  ):
    if isinstance(value, bool) or not isinstance(value, allowed):
      raise TypeError(f"{key} must be {type_desc}, got {value!r}.")
  if num_logprobs < 1 or top_k < 1 or not (0.0 < eps < math.inf):
    raise ValueError(
        "num_logprobs and score_centering_top_k must be >= 1, and"
        " score_centering_eps must be finite and > 0."
    )
  if (num_logprobs > 1 or enabled) and hp.config["rollout_engine"] == "vanilla":
    raise ValueError(
        "Score Centering and num_logprobs > 1 require a vLLM rollout_engine."
    )
  if not enabled:
    return
  if any((
      num_logprobs < max(2, top_k),
      int(rl_train["mini_batch_size"]) != int(hp.config["batch_size"]),
      grpo["sampler_rs"] is not None,
      grpo["sampler_is"] == "token" and grpo["sampler_is_threshold"] is None,
  )):
    raise ValueError(
        "score_centering=true requires num_logprobs >= max(2, top_k),"
        " mini_batch_size == batch_size, no sampler_rs, and clipped or"
        " disabled sampler_is."
    )


def _validate_dist_invariants(
    hp: cli_config.HyperParameters,
    cluster_targets: execution_target.ClusterTargets,
) -> None:
  """Validates cross-field invariants across trainer and rollout configs."""
  # TODO(noghabi): Check which of these checks can be consolidated with the
  # `tunix.cli` validations or left to the constructors that consume them.
  _validate_rollout_cache_settings(hp)
  _validate_k8s_jax_cache_gcs(hp)
  _validate_k8s_scalars(hp)
  _validate_k8s_worker_jobsets(hp, cluster_targets)
  _validate_rollout_replicas(hp)
  _validate_role_env(hp)
  _reject_unimplemented_settings(hp)
  _validate_role_memory(hp)
  _validate_launcher_settings(hp)
  _validate_trajectory_logging(hp)
  _validate_rollout_logps_settings(hp)
  _validate_fault_tolerance(hp)
  batch_size = int(hp.config["batch_size"])
  rl_train = hp.config_mapping("rl_training_config")
  mini_batch_size = int(rl_train["mini_batch_size"])
  if batch_size <= 0 or mini_batch_size <= 0:
    raise ValueError(
        "batch_size and rl_training_config.mini_batch_size must be > 0."
    )
  if batch_size % mini_batch_size != 0:
    raise ValueError(
        f"batch_size ({batch_size}) must be divisible by"
        f" rl_training_config.mini_batch_size ({mini_batch_size})."
    )

  actor_cfg = hp.config_mapping("actor_model_config")
  actor_axes = hp.mesh_axes("actor_model_config")
  # Parses the rollout mesh, so a malformed one fails here.
  hp.mesh_axes("rollout_model_config")
  if actor_cfg["model_source"] == "maxtext":
    if not actor_cfg["model_path"]:
      raise ValueError(
          "actor_model_config.model_source='maxtext' requires"
          " actor_model_config.model_path (or model_config.model_path)."
      )
    if not rl_train["max_seq_tokens_per_device"]:
      micro_batch = int(rl_train["train_micro_batch_size"])
      if micro_batch % actor_axes["fsdp"] != 0:
        raise ValueError(
            f"rl_training_config.train_micro_batch_size ({micro_batch}) must"
            " be divisible by actor_model_config.mesh fsdp"
            f" ({actor_axes['fsdp']}) when model_source='maxtext'."
        )

  _validate_rollout_seed(hp)
  _validate_typed_vllm_settings(hp)

  for role_key in (
      "actor_model_config",
      "reference_model_config",
      "rollout_model_config",
  ):
    role_cfg = hp.config_mapping(role_key)
    for dtype_key in ("dtype", "load_dtype"):
      _check_choice(
          f"{role_key}.{dtype_key}", role_cfg[dtype_key], _MODEL_DTYPES
      )
  _check_choice(
      "actor_model_config.remat_config",
      str(actor_cfg["remat_config"]).lower(),
      _REMAT_CONFIGS,
  )
  _check_choice("rollout_engine", hp.config["rollout_engine"], _ROLLOUT_ENGINES)
  chat_cfg = hp.config_mapping("chat_parser_config")
  _check_choice("chat_parser_config.type", chat_cfg["type"], _CHAT_PARSER_TYPES)
  validate_chat_parser_reasoning_effort(
      rollout_model_family_name(hp),
      str(chat_cfg["type"]),
      chat_cfg["reasoning_effort"],
      enable_thinking=chat_cfg["enable_thinking"],
  )
  grpo = hp.config_mapping("agentic_grpo_config")
  _check_choice(
      "agentic_grpo_config.trajectory_group_order",
      grpo["trajectory_group_order"],
      tuple(order.value for order in rl_datatypes.GroupOrder),
  )
  max_version_span = grpo["max_version_span"]
  if max_version_span is not None:
    if int(max_version_span) < 0:
      raise ValueError(
          "agentic_grpo_config.max_version_span must be non-negative, got"
          f" {max_version_span}."
      )
    if (
        grpo["trajectory_group_order"]
        == rl_datatypes.GroupOrder.PROMPT_ARRIVAL.value
    ):
      raise ValueError(
          "agentic_grpo_config.max_version_span is only supported with"
          " trajectory_group_order='trajectory_completion'."
      )
  _validate_drop_zero_variance_settings(grpo)
  ws = hp.config_mapping("weight_sync_config")
  if (
      not ws["raiden"]["auto_h2d"]
      and ws["mode"] != common_datatypes.WeightSyncMode.RAIDEN.value
  ):
    raise ValueError(
        "weight_sync_config.raiden.auto_h2d=false requires"
        " weight_sync_config.mode="
        f"{common_datatypes.WeightSyncMode.RAIDEN.value!r}, got"
        f" {ws['mode']!r}."
    )
  _validate_raiden_align_settings(hp)
  _validate_raiden_delta_settings(hp)
  if ws["mode"] == common_datatypes.WeightSyncMode.BASIC.value:
    rollout_engine = hp.config["rollout_engine"]
    if rollout_engine != "inprocess_vllm":
      raise ValueError(
          "weight_sync_config.mode='basic' requires"
          f" rollout_engine='inprocess_vllm', got {rollout_engine!r}."
      )
  _validate_maxtext_pairing(hp, cluster_targets)
  _validate_maxtext_model_names(hp)
  _validate_maxtext_extra_config(hp)
  resolve_pack_padding(hp)
  _validate_trainer_checkpoint_backend(hp)
  _validate_maxtext_skip_step_kwargs(hp)
  _validate_tunix_skip_step_on_nan(hp)
  _validate_freeze_router(hp)
  _validate_fs_weight_sync(hp)
  _validate_hf_mapping_weight_sync(hp, cluster_targets)
  _validate_rollout_weights(hp)
  _validate_library_settings(hp)
  _validate_score_centering_settings(hp)
  _validate_opd_config(hp)
  if grpo["reward_mode"] == "reward_fn" and not hp.config["reward_functions"]:
    raise ValueError(
        "agentic_grpo_config.reward_mode='reward_fn' needs at least one entry"
        " in reward_functions; use reward_mode='env' to score with the"
        " environment rewards."
    )
  # TODO(noghabi): Check `cluster_config.rpc_timeout_s` against the weight-sync
  # phase timeouts here (now done by the orchestrator at startup) once
  # `PhaseTimeouts` moves out of `weight_sync_coordinator`, which imports gRPC
  # and Raiden, into `rl/common/timeouts.py`.
  num_generations = int(grpo["num_generations"])
  if num_generations <= 1:
    raise ValueError(
        "agentic_grpo_config.num_generations must be > 1 for GRPO, got"
        f" {num_generations}."
    )
  micro_batch = int(rl_train["train_micro_batch_size"])
  if micro_batch <= 0:
    raise ValueError(
        "rl_training_config.train_micro_batch_size must be > 0, got"
        f" {micro_batch}."
    )
  # `train_micro_batch_size` counts trajectories in the distributed trainer:
  # gradient accumulation = mini_batch_size * num_generations /
  # train_micro_batch_size (not applicable with sequence packing).
  if not rl_train["max_seq_tokens_per_device"]:
    trajectories = mini_batch_size * num_generations
    if trajectories % micro_batch != 0:
      raise ValueError(
          "rl_training_config.mini_batch_size *"
          " agentic_grpo_config.num_generations"
          f" ({trajectories}) must be divisible by"
          f" rl_training_config.train_micro_batch_size ({micro_batch})."
      )


_TEACHER_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]+")


def _validate_teacher_urls(opd: Mapping[str, object]) -> dict[str, str]:
  """Validates `opd_config.teacher_urls` (even when OPD is off)."""
  raw_urls = opd["teacher_urls"]
  if not isinstance(raw_urls, Mapping):
    raise TypeError(
        "opd_config.teacher_urls must be a mapping, got"
        f" {type(raw_urls).__name__}."
    )
  urls: dict[str, str] = {}
  for name, url in raw_urls.items():
    if not isinstance(name, str) or not _TEACHER_NAME_RE.fullmatch(name):
      # Do not echo keys: a URL in key position could carry credentials.
      raise ValueError(
          "opd_config.teacher_urls has an invalid teacher name; names must use"
          " letters, digits, '_' and '-' (no dots)."
      )
    key = f"opd_config.teacher_urls.{name}"
    if not isinstance(url, str):
      hint = " (no dots in names)" if isinstance(url, Mapping) else ""
      raise TypeError(
          f"{key} must be a URL string, got {type(url).__name__}{hint}."
      )
    try:
      teacher.validate_teacher_url(url)
    except ValueError as exc:
      raise ValueError(f"Invalid {key}: {exc}") from exc
    urls[name] = url
  return urls


def _validate_opd_config(hp: cli_config.HyperParameters) -> None:
  """Checks the cross-section and range settings that OPD requires."""
  opd = hp.config_mapping("opd_config")
  teacher_urls = _validate_teacher_urls(opd)
  teacher_tokenizer_path = opd["teacher_tokenizer_path"]
  if not isinstance(teacher_tokenizer_path, str):
    raise TypeError(
        "opd_config.teacher_tokenizer_path must be a string, got"
        f" {type(teacher_tokenizer_path).__name__}."
    )
  enabled = opd["enabled"]
  if not isinstance(enabled, bool):
    raise TypeError(f"opd_config.enabled must be a bool, got {enabled!r}.")
  if not enabled:
    return
  _check_choice(
      "opd_config.teacher_engine",
      opd["teacher_engine"],
      teacher_engines.SUPPORTED_TEACHER_ENGINES,
  )
  for key in ("coefficient", "task_reward_coefficient"):
    value = opd[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
      raise TypeError(f"opd_config.{key} must be a number, got {value!r}.")
  opd_cfg = on_policy.OnPolicyDistillationConfig(
      coefficient=float(opd["coefficient"]),
      task_reward_coefficient=float(opd["task_reward_coefficient"]),
  )
  timeout = opd["timeout_seconds"]
  if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
    raise TypeError(
        f"opd_config.timeout_seconds must be a number, got {timeout!r}."
    )
  if not math.isfinite(timeout) or timeout <= 0:
    raise ValueError(
        "opd_config.timeout_seconds must be finite and positive, got"
        f" {timeout!r}."
    )
  max_concurrency = opd["max_concurrency"]
  if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
    raise TypeError(
        f"opd_config.max_concurrency must be an int, got {max_concurrency!r}."
    )
  if max_concurrency <= 0:
    raise ValueError(
        f"opd_config.max_concurrency must be positive, got {max_concurrency!r}."
    )
  rollout = hp.config_mapping("rollout_config")
  grpo = hp.config_mapping("agentic_grpo_config")
  weight_sync = hp.config_mapping("weight_sync_config")
  rl_train = hp.config_mapping("rl_training_config")
  vllm_engine_kwargs = hp.config_mapping("vllm_config")["engine_kwargs"]
  conflicting_gen_cfg = isinstance(vllm_engine_kwargs, Mapping) and (
      (
          "generation_config" in vllm_engine_kwargs
          and vllm_engine_kwargs["generation_config"] != "vllm"
      )
      or bool(vllm_engine_kwargs.get("override_generation_config"))
  )
  top_p = rollout["top_p"]
  top_k = rollout["top_k"]
  unfiltered_truncation = (
      not isinstance(top_p, bool)
      and not isinstance(top_k, bool)
      and isinstance(top_p, (int, float))
      and isinstance(top_k, int)
      and float(top_p) == 1.0
      and int(top_k) in (-1, 0)
  )
  off_policy_steps = grpo["off_policy_steps"]
  if not _is_int(off_policy_steps):
    raise TypeError(
        "agentic_grpo_config.off_policy_steps must be an int, got"
        f" {off_policy_steps!r}."
    )
  unmet = on_policy.unmet_opd_requirements(
      opd_cfg,
      loss_algo=str(grpo["loss_algo"]),
      score_centering=bool(grpo["score_centering"]),
      rollout_temperature=rollout["temperature"],
      use_rollout_logps=bool(grpo["use_rollout_logps"]),
      max_staleness=int(off_policy_steps),
      num_iterations=int(grpo["num_iterations"]),
      batch_size=int(hp.config["batch_size"]),
      mini_batch_size=int(rl_train["mini_batch_size"]),
      drop_zero_variance_groups=bool(grpo["drop_zero_variance_groups"]),
  )
  launcher_requirements = {
      # The sampled-token estimator needs the student's full distribution.
      "rollout_config.top_p=1.0 and top_k=-1": unfiltered_truncation,
      "rollout_engine='inprocess_vllm'": (
          hp.config["rollout_engine"] == "inprocess_vllm"
      ),
      "weight_sync_config.in_flight_weight_updates=false": not weight_sync[
          "in_flight_weight_updates"
      ],
      "no vllm_config.engine_kwargs generation_config override": (
          not conflicting_gen_cfg
      ),
  }
  if opd_cfg.coefficient > 0:
    launcher_requirements |= {
        # An evaluation run turns OPD off (`_resolve_eval_run`) and contacts no
        # teacher, so it does not need the URL that a recipe leaves to the
        # command line.
        "a non-empty opd_config.teacher_urls": (
            bool(teacher_urls) or hp.config["run_mode"] == "eval"
        ),
        "a non-empty opd_config.teacher_tokenizer_path": bool(
            teacher_tokenizer_path.strip()
        ),
        # OPD is currently validated with Raiden weight sync only.
        "weight_sync_config.mode='raiden'": (
            weight_sync["mode"] == common_datatypes.WeightSyncMode.RAIDEN.value
        ),
    }
  unmet.extend(name for name, met in launcher_requirements.items() if not met)
  if unmet:
    raise ValueError(f"opd_config.enabled requires {'; '.join(unmet)}.")


def _validate_maxtext_pairing(
    hp: cli_config.HyperParameters,
    cluster_targets: execution_target.ClusterTargets,
) -> None:
  """Validates actor/rollout `model_source` pairing for the rollout target.

  For a JAX rollout (`tpu-inference`), `model_source: maxtext` selects
  MaxText's model implementation and parameter names, so active weight sync
  requires both actor and rollout to use `"maxtext"` or neither.

  For a `torch:tpu` rollout (`vllm-torchtpu`), `MaxTextForCausalLM` is not
  available, so `rollout_model_config.model_source` must not be `"maxtext"`,
  and active weight sync from a MaxText actor requires
  `weight_sync_config.use_weight_converter: true` to translate MaxText tensors
  into `vllm-torchtpu` parameter names and quantization formats.

  Args:
    hp: Loaded configuration.
    cluster_targets: Resolved per-role execution targets.

  Raises:
    TypeError: If `weight_sync_config.use_weight_converter` is not a bool when
      validating active MaxText-to-`torch:tpu` weight sync.
    ValueError: If `torch:tpu` rollout specifies `model_source='maxtext'`,
      weight sync from a MaxText trainer to a `torch:tpu` rollout disables the
      weight converter, or a non-`torch:tpu` rollout with active weight sync
      mismatches `"maxtext"` between actor and rollout.
  """
  mode = hp.config_mapping("weight_sync_config")["mode"]
  active_sync = mode not in (
      common_datatypes.WeightSyncMode.NONE.value,
      common_datatypes.WeightSyncMode.NOOP.value,
  )
  actor_source = hp.config_mapping("actor_model_config")["model_source"]
  rollout_source = hp.config_mapping("rollout_model_config")["model_source"]
  if cluster_targets.rollout == execution_target.TORCH_TPU:
    if rollout_source == "maxtext":
      raise ValueError(
          "execution_targets.rollout='torch:tpu' cannot use"
          " rollout_model_config.model_source='maxtext' (MaxTextForCausalLM"
          " requires a JAX rollout); set rollout_model_config.model_source to"
          " 'huggingface' or 'gcs'."
      )
    if active_sync and actor_source == "maxtext":
      use_converter = hp.config_mapping("weight_sync_config")[
          "use_weight_converter"
      ]
      if not isinstance(use_converter, bool):
        raise TypeError(
            "weight_sync_config.use_weight_converter must be a bool, got"
            f" {use_converter!r}."
        )
      if not use_converter:
        raise ValueError(
            f"weight_sync_config.mode={mode!r} from a MaxText trainer"
            " (actor_model_config.model_source='maxtext') to a 'torch:tpu'"
            " rollout requires weight_sync_config.use_weight_converter=true."
        )
    return
  if not active_sync:
    return
  if (actor_source == "maxtext") != (rollout_source == "maxtext"):
    raise ValueError(
        f"weight_sync_config.mode={mode!r} pairs trainer and rollout tensors by"
        " name, so actor_model_config.model_source and"
        " rollout_model_config.model_source must both be 'maxtext' or both"
        f" not; got {actor_source!r} and {rollout_source!r}. Set"
        " model_config.model_source to set both."
    )


def rollout_init_with_random_weights(hp: cli_config.HyperParameters) -> bool:
  """Returns the effective `vllm_config.init_with_random_weights`.

  True makes the `inprocess_vllm` rollout start from random weights (vLLM's
  `load_format="dummy"`) instead of loading the checkpoint. Raiden and FS
  weight sync replace them via bootstrap sync before step 0, whereas `none`
  skips the sync.

  Args:
    hp: Loaded configuration.

  Returns:
    `vllm_config.init_with_random_weights`, or, when it is null, whether
    `weight_sync_config.mode` is `"raiden"`, `"fs"`, or `"basic"`.

  Raises:
    TypeError: If `vllm_config.init_with_random_weights` is not a bool or null.
  """
  value = hp.config_mapping("vllm_config")["init_with_random_weights"]
  if value is None:
    mode = hp.config_mapping("weight_sync_config")["mode"]
    return mode in (
        common_datatypes.WeightSyncMode.RAIDEN.value,
        common_datatypes.WeightSyncMode.FS.value,
        common_datatypes.WeightSyncMode.BASIC.value,
    )
  if not isinstance(value, bool):
    raise TypeError(
        "vllm_config.init_with_random_weights must be a bool or null, got"
        f" {value!r}."
    )
  return value


def _reject_ray_multihost_rollout(
    hp: cli_config.HyperParameters, setting: str, *, reason: str
) -> None:
  """Rejects a Ray multi-host rollout for `setting`.

  Args:
    hp: Loaded configuration.
    setting: The setting that cannot run on a Ray multi-host rollout.
    reason: Why `setting` is rejected, appended to the `TPU_MULTIHOST_BACKEND`
      error.

  Raises:
    ValueError: If the rollout runs on a Ray multi-host backend.
  """
  multihost_env = (
      role_env(hp)["rollout"].get("TPU_MULTIHOST_BACKEND", "").strip()
  )
  if multihost_env:
    raise ValueError(
        f"{setting} does not support"
        " cluster_config.roles.rollout.env.TPU_MULTIHOST_BACKEND="
        f"{multihost_env!r}: {reason}"
    )
  cluster = hp.config_mapping("cluster_config")
  rollout_yaml = str(cluster["k8s"]["rollout"]["jobset_yaml"])
  if cluster["target"] == "k8s" and rollout_yaml.endswith(".ray.yaml"):
    raise ValueError(
        f"{setting} does not support Ray rollout"
        f" template cluster_config.k8s.rollout.jobset_yaml={rollout_yaml!r}"
        " (which sets TPU_MULTIHOST_BACKEND=ray); use a non-Ray template such"
        " as 'jobset.tpu.yaml', 'jobset.mcjax.yaml', or"
        " 'jobset.pathways.yaml'."
    )


def _validate_fs_rollout_deployment(
    hp: cli_config.HyperParameters, mode: str
) -> None:
  """Rejects Ray multi-host rollout settings and mismatched model names for FS."""
  actor_name = str(hp.config_mapping("actor_model_config")["model_name"])
  rollout_name = str(hp.config_mapping("rollout_model_config")["model_name"])
  if actor_name != rollout_name:
    raise ValueError(
        f"weight_sync_config.mode={mode!r} requires matching"
        " actor_model_config.model_name and rollout_model_config.model_name;"
        f" got {actor_name!r} and {rollout_name!r}."
    )
  _reject_ray_multihost_rollout(
      hp,
      f"weight_sync_config.mode={mode!r}",
      reason=(
          "inprocess_vllm cannot bind live local model weights through an"
          " external executor."
      ),
  )


_FS_VALID_VLLM_DTYPES: Final[frozenset[str]] = frozenset({
    "bfloat16",
    "float16",
    "half",
    "float32",
    "float",
})


# TODO(b/583676207): Extend FS weight sync to `vanilla`/`vanilla_v2`,
# multi-host Ray `VllmSampler`, and `vllm-torchtpu` (b/581880626).
def _validate_fs_weight_sync(hp: cli_config.HyperParameters) -> None:
  """Validates `weight_sync_config.staging_dir` and preconditions for FS."""
  ws = hp.config_mapping("weight_sync_config")
  mode = ws["mode"]
  is_fs = mode == common_datatypes.WeightSyncMode.FS.value
  staging_dir = ws["staging_dir"]
  if not isinstance(staging_dir, str):
    raise TypeError(
        "weight_sync_config.staging_dir must be a string, got"
        f" {staging_dir!r}."
    )
  if is_fs != bool(staging_dir.strip()):
    raise ValueError(
        "weight_sync_config.staging_dir must be set exactly when"
        f" weight_sync_config.mode is 'fs'; got mode={mode!r},"
        f" staging_dir={staging_dir!r}."
    )
  if not is_fs:
    return
  rollout_engine = hp.config["rollout_engine"]
  if rollout_engine != "inprocess_vllm":
    raise ValueError(
        f"weight_sync_config.mode={mode!r} requires"
        f" rollout_engine='inprocess_vllm', got {rollout_engine!r}."
    )
  for role_key in ("actor_model_config", "rollout_model_config"):
    role_cfg = hp.config_mapping(role_key)
    if role_cfg["model_source"] == "maxtext":
      raise ValueError(
          f"weight_sync_config.mode={mode!r} is not supported with"
          f" {role_key}.model_source='maxtext'; use"
          " weight_sync_config.mode='raiden' instead."
      )
    if role_cfg["lora_config"]:
      raise ValueError(
          f"weight_sync_config.mode={mode!r} does not support LoRA"
          f" ({role_key}.lora_config is non-empty); disable LoRA or use"
          " weight_sync_config.mode='raiden'."
      )
  vllm_cfg = hp.config_mapping("vllm_config")
  tpu_backend_type = str(vllm_cfg["tpu_backend_type"])
  if tpu_backend_type != "jax":
    raise ValueError(
        f"weight_sync_config.mode={mode!r} requires"
        f" vllm_config.tpu_backend_type='jax', got {tpu_backend_type!r}."
    )
  raw_vllm_dtype = vllm_cfg["dtype"]
  if (
      not isinstance(raw_vllm_dtype, str)
      or raw_vllm_dtype not in _FS_VALID_VLLM_DTYPES
  ):
    raise ValueError(
        f"weight_sync_config.mode={mode!r} requires an explicit floating"
        f" vllm_config.dtype (e.g. 'bfloat16'), got {raw_vllm_dtype!r}."
    )
  _validate_fs_rollout_deployment(hp, str(mode))


def _validate_hf_mapping_weight_sync(
    hp: cli_config.HyperParameters,
    cluster_targets: execution_target.ClusterTargets,
) -> None:
  """Validates `weight_sync_config.use_hf_mapping` and its preconditions."""
  ws = hp.config_mapping("weight_sync_config")
  use_hf_mapping = ws["use_hf_mapping"]
  if not isinstance(use_hf_mapping, bool):
    raise TypeError(
        "weight_sync_config.use_hf_mapping must be a bool, got"
        f" {use_hf_mapping!r}."
    )
  if not use_hf_mapping:
    return
  mode = ws["mode"]
  if mode not in (
      common_datatypes.WeightSyncMode.RAIDEN.value,
      common_datatypes.WeightSyncMode.NOOP.value,
  ):
    raise ValueError(
        "weight_sync_config.use_hf_mapping=true requires"
        " weight_sync_config.mode in ('raiden', 'noop'), got"
        f" {mode!r}."
    )
  rollout_engine = hp.config["rollout_engine"]
  for role_key in ("actor_model_config", "rollout_model_config"):
    role_cfg = hp.config_mapping(role_key)
    if role_cfg["lora_config"]:
      raise ValueError(
          "weight_sync_config.use_hf_mapping=true does not support LoRA"
          f" ({role_key}.lora_config is non-empty); disable LoRA or set"
          " weight_sync_config.use_hf_mapping=false."
      )
  if rollout_engine == "vllm":
    if mode != common_datatypes.WeightSyncMode.RAIDEN.value:
      raise ValueError(
          "weight_sync_config.use_hf_mapping=true with"
          " rollout_engine='vllm' requires"
          f" weight_sync_config.mode='raiden', got {mode!r}."
      )
    if cluster_targets.rollout == execution_target.TORCH_TPU:
      raise ValueError(
          "weight_sync_config.use_hf_mapping=true with"
          " rollout_engine='vllm' is not supported on torch:tpu"
          " (vllm-torchtpu); use a JAX TPU rollout target."
      )
    vllm_cfg = hp.config_mapping("vllm_config")
    tpu_backend_type = str(vllm_cfg["tpu_backend_type"])
    if tpu_backend_type != "jax":
      raise ValueError(
          "weight_sync_config.use_hf_mapping=true with"
          " rollout_engine='vllm' requires"
          f" vllm_config.tpu_backend_type='jax', got {tpu_backend_type!r}."
      )
  if rollout_engine == "inprocess_vllm":
    vllm_cfg = hp.config_mapping("vllm_config")
    tpu_backend_type = str(vllm_cfg["tpu_backend_type"])
    if tpu_backend_type != "jax":
      raise ValueError(
          "weight_sync_config.use_hf_mapping=true with"
          " rollout_engine='inprocess_vllm' requires"
          f" vllm_config.tpu_backend_type='jax', got {tpu_backend_type!r}."
      )
    _reject_ray_multihost_rollout(
        hp,
        "weight_sync_config.use_hf_mapping=true",
        reason=(
            "inprocess_vllm cannot expose live local model weights through an"
            " external executor."
        ),
    )


def _rollout_maxtext_load_parameters_path(
    hp: cli_config.HyperParameters,
) -> str:
  """Returns the unscanned checkpoint a MaxText vLLM rollout loads, or "".

  That is `vllm_config.engine_kwargs.additional_config.maxtext_config.
  load_parameters_path`; `engine_kwargs` is free-form, so any level may be
  missing. Rejects explicit `null`, non-string values, and leading or trailing
  whitespace.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If `load_parameters_path` is not a str.
    ValueError: If `load_parameters_path` is null or starts/ends with
      whitespace.
  """
  node = hp.config_mapping("vllm_config")["engine_kwargs"]
  for key in ("additional_config", "maxtext_config", "load_parameters_path"):
    if not isinstance(node, Mapping) or key not in node:
      return ""
    node = node[key]
  field = (
      "vllm_config.engine_kwargs.additional_config.maxtext_config"
      ".load_parameters_path"
  )
  if node is None:
    raise ValueError(
        f"{field} cannot be null (MaxText expects a string); remove the key"
        " instead."
    )
  if not isinstance(node, str):
    raise TypeError(f"{field} must be a str, got {node!r}.")
  if node != node.strip():
    raise ValueError(
        f"{field} must not start or end with whitespace, got {node!r}."
    )
  return node


def _validate_rollout_weights(hp: cli_config.HyperParameters) -> None:
  """Rejects a vLLM rollout that would never get real weights.

  Without Raiden, FS, or basic weight sync, the rollout keeps the weights it
  starts from for the whole run. vLLM's `MaxTextForCausalLM` starts from random
  weights unless `maxtext_config.load_parameters_path` names an unscanned
  checkpoint (with `weight_sync_config.mode: none`, or `run_mode: eval`) or
  `run_mode: eval` loads a scanned checkpoint (`eval_config.checkpoint_dir` and
  `eval_config.checkpoint_step`).

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If `vllm_config.init_with_random_weights` is not a bool or null,
      or `maxtext_config.load_parameters_path` is not a str.
    ValueError: If `maxtext_config.load_parameters_path` is null or padded with
      whitespace, `maxtext_config.load_parameters_path` is paired with Raiden
      in training, a vLLM `rollout_engine` serves
      `rollout_model_config.model_source: maxtext` without `raiden`,
      `mode: none` + `load_parameters_path`, or `run_mode: eval` + `mode: none`
      + `eval_config.checkpoint_step`, or `rollout_engine` is `"inprocess_vllm"`
      with `vllm_config.init_with_random_weights` true in a non-eval run and
      `weight_sync_config.mode` is not one of `"raiden"`, `"fs"`, or `"basic"`
      (`_resolve_eval_run` validates `run_mode: eval`).
  """
  load_parameters_path = _rollout_maxtext_load_parameters_path(hp)
  random_init = rollout_init_with_random_weights(hp)
  mode = hp.config_mapping("weight_sync_config")["mode"]
  rollout_engine = hp.config["rollout_engine"]
  rollout_source = hp.config_mapping("rollout_model_config")["model_source"]
  is_eval = hp.config["run_mode"] == "eval"
  has_eval_checkpoint = (
      is_eval
      and hp.config_mapping("eval_config")["checkpoint_step"] is not None
  )
  if mode == common_datatypes.WeightSyncMode.RAIDEN.value:
    if load_parameters_path and rollout_engine != "vanilla" and not is_eval:
      raise ValueError(
          "vllm_config.engine_kwargs.additional_config.maxtext_config."
          "load_parameters_path has no effect with"
          " weight_sync_config.mode=raiden (dummy initialization skips it and"
          " Raiden replaces the rollout's weights from the trainer); use"
          " weight_sync_config.mode=none or remove load_parameters_path."
      )
    return
  if (
      rollout_source == "maxtext"
      and rollout_engine != "vanilla"
      and not (
          mode == common_datatypes.WeightSyncMode.NONE.value
          and (load_parameters_path or has_eval_checkpoint)
      )
  ):
    raise ValueError(
        f"A MaxText {rollout_engine} rollout"
        " (rollout_model_config.model_source='maxtext') needs"
        f" weight_sync_config.mode=raiden, got {mode!r}, or"
        " weight_sync_config.mode=none with a checkpoint to load. vLLM's"
        " MaxTextForCausalLM starts from random weights, so the rollout would"
        " sample from them for the whole run. Use"
        " weight_sync_config.mode=raiden with a MaxText trainer"
        " (model_config.model_source=maxtext sets both roles), or set"
        " weight_sync_config.mode=none (with"
        " rollout_model_config.model_source=maxtext) and either"
        " vllm_config.engine_kwargs.additional_config.maxtext_config."
        "load_parameters_path or (with run_mode=eval)"
        " eval_config.checkpoint_dir and eval_config.checkpoint_step."
    )
  if mode in (
      common_datatypes.WeightSyncMode.FS.value,
      common_datatypes.WeightSyncMode.BASIC.value,
  ):
    return
  if not is_eval and random_init and rollout_engine == "inprocess_vllm":
    raise ValueError(
        "vllm_config.init_with_random_weights=true starts the inprocess_vllm"
        f" rollout from random weights, and weight_sync_config.mode={mode!r}"
        " never loads the trainer's weights into it, so the rollout would"
        " sample from random weights for the whole run. Set"
        " vllm_config.init_with_random_weights to false or null to load the"
        " checkpoint, or use weight_sync_config.mode='raiden', 'fs', or"
        " 'basic'."
    )


def _validate_rollout_seed(hp: cli_config.HyperParameters) -> None:
  """Validates `rollout_config.seed` (non-negative `int`)."""
  seed = hp.config_mapping("rollout_config")["seed"]
  if isinstance(seed, bool) or not isinstance(seed, int):
    raise TypeError(
        f"rollout_config.seed must be a non-negative int, got {seed!r}."
    )
  if seed < 0:
    raise ValueError(
        f"rollout_config.seed must be non-negative, got {seed}."
    )


def _validate_typed_vllm_settings(hp: cli_config.HyperParameters) -> None:
  """Validates the typed `vllm_config` rollout settings."""
  vllm = hp.config_mapping("vllm_config")
  for key in ("return_routed_experts", "detokenize"):
    if not isinstance(vllm[key], bool):
      raise TypeError(f"vllm_config.{key} must be a bool, got {vllm[key]!r}.")
  common_configs.validate_routed_experts_encode_config(
      vllm["routed_experts_encode_mode"], vllm["routed_experts_num_experts"]
  )
  if vllm["return_routed_experts"] and hp.config["rollout_engine"] == "vanilla":
    raise ValueError(
        "vllm_config.return_routed_experts needs a vLLM rollout_engine; the"
        " vanilla sampler does not capture routed experts."
    )


def _validate_maxtext_model_names(hp: cli_config.HyperParameters) -> None:
  """Requires one `kwargs.maxtext_model_name` for the MaxText trainer and rollout.

  The trainer, the rollout (vLLM's `MaxTextForCausalLM`), and the Hugging Face
  to Orbax conversion in `local.sh` all take the MaxText model name from
  `kwargs.maxtext_model_name`; nothing falls back to `model_name`.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If a MaxText role's `kwargs` is not a mapping.
    ValueError: If the actor or rollout has `model_source: maxtext` but its
      `kwargs.maxtext_model_name` is missing, not a string, empty, or has
      surrounding spaces, or if weight sync is on and the two name different
      MaxText models.
  """
  names: dict[str, str] = {}
  for role_key in ("actor_model_config", "rollout_model_config"):
    role_cfg = hp.config_mapping(role_key)
    if role_cfg["model_source"] != "maxtext":
      continue
    kwargs = role_cfg["kwargs"]
    if not isinstance(kwargs, Mapping):
      raise TypeError(
          f"{role_key}.kwargs must be a mapping when {role_key}.model_source"
          f" is 'maxtext' (it holds maxtext_model_name), got {kwargs!r}."
      )
    if "maxtext_model_name" not in kwargs:
      raise ValueError(
          f"{role_key}.model_source='maxtext' requires"
          f" {role_key}.kwargs.maxtext_model_name (or"
          " model_config.kwargs.maxtext_model_name), e.g. 'qwen3-0.6b'."
      )
    name = kwargs["maxtext_model_name"]
    if not isinstance(name, str) or not name or name != name.strip():
      raise ValueError(
          f"{role_key}.kwargs.maxtext_model_name must be a non-empty string"
          f" without surrounding spaces, e.g. 'qwen3-0.6b'; got {name!r}."
      )
    names[role_key] = name
  mode = hp.config_mapping("weight_sync_config")["mode"]
  if (
      mode
      not in (
          common_datatypes.WeightSyncMode.NONE.value,
          common_datatypes.WeightSyncMode.NOOP.value,
      )
      and len(names) == 2
      and names["actor_model_config"] != names["rollout_model_config"]
  ):
    raise ValueError(
        f"weight_sync_config.mode={mode!r} syncs the trainer's weights into the"
        " rollout, so actor_model_config.kwargs.maxtext_model_name"
        f" ({names['actor_model_config']!r}) and"
        " rollout_model_config.kwargs.maxtext_model_name"
        f" ({names['rollout_model_config']!r}) must match."
    )


# MaxText config keys that the trainer builds from this config, mapped to a
# hint naming the config keys they come from. Only the error message below uses
# the hints; the values themselves are computed in
# `trainer._create_maxtext_trainer_factory` and
# `maxtext_utils.build_maxtext_config`. `maxtext_extra_config` is appended last,
# so an entry for one of these keys would silently override the config value.
# The fixed settings the builder adds (e.g. `scan_layers`, `grad_dtype`,
# `use_tokamax_gmm`) have no config key and may still be overridden.
# `trainer_test.MaxTextExtraConfigTest` checks this key set against the builder.
_MAXTEXT_KEYS_FROM_CONFIG: Final[Mapping[str, str]] = {
    "model_name": "actor_model_config.kwargs.maxtext_model_name",
    "load_parameters_path": "actor_model_config.model_path",
    "base_output_directory": (
        "actor_model_config.kwargs.maxtext_output_dir (default:"
        " <cluster_config.artifact_root>/maxtext)"
    ),
    "weight_dtype": "actor_model_config.load_dtype",
    "attention": "actor_model_config.kwargs.attention",
    "padded_base_moe_mlp_dim": (
        "actor_model_config.kwargs.padded_moe_mlp_dim (when 0, derived from"
        " the 'tp' axis of rollout_model_config.mesh)"
    ),
    "base_num_kv_heads": (
        "actor_model_config.kwargs.base_num_kv_heads (replicated up to the"
        " 'tp' axis of rollout_model_config.mesh)"
    ),
    "prefuse_moe_weights": "actor_model_config.kwargs.prefuse_moe_weights",
    "ici_fsdp_parallelism": "the 'fsdp' axis of actor_model_config.mesh",
    "ici_tensor_parallelism": "the 'tp' axis of actor_model_config.mesh",
    "ici_expert_parallelism": "the 'expert' axis of actor_model_config.mesh",
    "ici_context_parallelism": "actor_model_config.kwargs.mesh_context",
    "rollout_tensor_parallelism": "the 'tp' axis of rollout_model_config.mesh",
    "per_device_batch_size": (
        "rl_training_config.train_micro_batch_size, or with sequence packing"
        " the 'fsdp' and 'expert' axes of actor_model_config.mesh, per device"
    ),
    "gradient_accumulation_steps": (
        "rl_training_config.mini_batch_size,"
        " agentic_grpo_config.num_generations and"
        " rl_training_config.train_micro_batch_size (1 with sequence packing)"
    ),
    "max_target_length": (
        "rollout_config.max_prompt_length and total_generation_steps, or"
        " rl_training_config.max_seq_tokens_per_device"
    ),
    "learning_rate": "rl_training_config.actor_optimizer_config.learning_rate",
    "warmup_steps_fraction": "actor_model_config.kwargs.warmup_steps_fraction",
    "adam_b1": "rl_training_config.actor_optimizer_config.b1",
    "adam_b2": "rl_training_config.actor_optimizer_config.b2",
    "adam_eps": "rl_training_config.actor_optimizer_config.eps",
    "adam_weight_decay": (
        "rl_training_config.actor_optimizer_config.weight_decay"
    ),
    "gradient_clipping_threshold": (
        "rl_training_config.actor_optimizer_config.chain_kwargs.max_norm"
    ),
    "enable_checkpointing": (
        "rl_training_config.checkpointing_options.save_interval_steps"
    ),
    "checkpoint_period": (
        "rl_training_config.checkpointing_options.save_interval_steps"
    ),
    "max_num_checkpoints_to_keep": (
        "rl_training_config.checkpointing_options.max_to_keep"
    ),
    "checkpoint_storage_device_host_concurrent_gb": (
        "dist_training_config.ckpt_d2h_concurrent_gb"
    ),
    "colocated_python_checkpointing": (
        "cluster_config.pathways.trainer.checkpoint_backend"
    ),
    "use_weight_converter": "weight_sync_config.use_weight_converter",
    "profiler": "rl_training_config.profiler_options",
    "profiler_steps": "rl_training_config.profiler_options",
    "skip_first_n_steps_for_profiler": "rl_training_config.profiler_options",
    "profile_periodically_period": "dist_training_config.profiler_period",
    "upload_all_profiler_results": (
        "actor_model_config.kwargs.upload_all_profiler_results"
    ),
    "enable_tpu_profiling_options": (
        "actor_model_config.kwargs.enable_tpu_profiling_options"
    ),
    "tpu_num_chips_to_profile_per_task": (
        "actor_model_config.kwargs.tpu_num_chips_to_profile_per_task"
    ),
    "tpu_num_sparse_cores_to_trace": (
        "actor_model_config.kwargs.tpu_num_sparse_cores_to_trace"
    ),
    "tpu_num_sparse_core_tiles_to_trace": (
        "actor_model_config.kwargs.tpu_num_sparse_core_tiles_to_trace"
    ),
    "skip_step_on_spikes": "actor_model_config.kwargs.skip_step_on_spikes",
    "skip_step_on_nan": "actor_model_config.kwargs.skip_step_on_nan",
    "skip_step_interval": "actor_model_config.kwargs.skip_step_interval",
    "skip_step_scaling_factor": (
        "actor_model_config.kwargs.skip_step_scaling_factor"
    ),
}


# MaxText config names are Python identifiers (fields of its config class).
_MAXTEXT_CONFIG_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"
)


def _validate_maxtext_skip_step_kwargs(hp: cli_config.HyperParameters) -> None:
  """Validates `actor_model_config.kwargs.skip_step_*` types and backend."""
  actor = hp.config_mapping("actor_model_config")
  kwargs = actor["kwargs"]
  if not isinstance(kwargs, Mapping):
    return
  keys = (
      "skip_step_on_spikes",
      "skip_step_on_nan",
      "skip_step_interval",
      "skip_step_scaling_factor",
  )
  present = [k for k in keys if k in kwargs and kwargs[k] is not None]
  if not present:
    return
  if actor["model_source"] != "maxtext":
    raise ValueError(
        "actor_model_config.kwargs."
        + ", actor_model_config.kwargs.".join(present)
        + " require actor_model_config.model_source='maxtext', got"
        f" {actor['model_source']!r}."
    )
  for bool_key in ("skip_step_on_spikes", "skip_step_on_nan"):
    if bool_key in kwargs and kwargs[bool_key] is not None:
      if not isinstance(kwargs[bool_key], bool):
        raise ValueError(
            f"actor_model_config.kwargs.{bool_key} must be a bool, got"
            f" {kwargs[bool_key]!r}."
        )
  if "skip_step_interval" in kwargs and kwargs["skip_step_interval"] is not None:
    interval = kwargs["skip_step_interval"]
    if (
        isinstance(interval, bool)
        or not isinstance(interval, int)
        or interval <= 0
    ):
      raise ValueError(
          "actor_model_config.kwargs.skip_step_interval must be a positive int,"
          f" got {interval!r}."
      )
  if (
      "skip_step_scaling_factor" in kwargs
      and kwargs["skip_step_scaling_factor"] is not None
  ):
    factor = kwargs["skip_step_scaling_factor"]
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or not (0 < factor < float("inf"))
    ):
      raise ValueError(
          "actor_model_config.kwargs.skip_step_scaling_factor must be a"
          f" positive finite number, got {factor!r}."
      )


def _validate_maxtext_extra_config(hp: cli_config.HyperParameters) -> None:
  """Checks `dist_training_config.maxtext_extra_config` before any job starts.

  The entries are extra MaxText config keys, which only a MaxText trainer
  reads (`maxtext_utils.build_maxtext_config`); a Tunix trainer would silently
  ignore them. The trainer passes each one to MaxText as `key=value`, so a
  value must be a scalar; anything else would otherwise fail only inside the
  trainer, after the launcher has submitted the jobs. An entry for a key the
  trainer builds from this config would silently override that config value.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If the section is not a mapping, or a value is not a str, int,
      float or bool.
    ValueError: If entries are set and `actor_model_config.model_source` is not
      "maxtext", a key is not a MaxText config name, or an entry sets a key in
      `_MAXTEXT_KEYS_FROM_CONFIG`.
  """
  extra = hp.config_mapping("dist_training_config")["maxtext_extra_config"]
  if not isinstance(extra, Mapping):
    raise TypeError(
        "dist_training_config.maxtext_extra_config must be a mapping of"
        f" MaxText config keys to values, got {extra!r}."
    )
  if not extra:
    return
  actor_source = hp.config_mapping("actor_model_config")["model_source"]
  if actor_source != "maxtext":
    raise ValueError(
        "dist_training_config.maxtext_extra_config configures a MaxText"
        f" trainer, but actor_model_config.model_source is {actor_source!r}."
        " Set model_config.model_source=maxtext or drop the entries."
    )
  # A key such as "learning_rate=1e-6" would become the MaxText argument
  # `learning_rate=1e-6=1` and slip past `_MAXTEXT_KEYS_FROM_CONFIG`.
  bad_keys = [
      key
      for key in extra
      if not isinstance(key, str) or not _MAXTEXT_CONFIG_NAME_RE.fullmatch(key)
  ]
  if bad_keys:
    raise ValueError(
        "dist_training_config.maxtext_extra_config keys must be MaxText config"
        f" names (letters, digits and underscores), got {bad_keys!r}."
    )
  not_scalar = {
      key: value
      for key, value in extra.items()
      if not isinstance(value, (str, int, float, bool))
  }
  if not_scalar:
    raise TypeError(
        "dist_training_config.maxtext_extra_config values must be a str, int,"
        f" float or bool, got {not_scalar!r}."
    )
  from_config = [
      f"{key} (set {_MAXTEXT_KEYS_FROM_CONFIG[key]} instead)"
      for key in extra
      if key in _MAXTEXT_KEYS_FROM_CONFIG
  ]
  if from_config:
    raise ValueError(
        "dist_training_config.maxtext_extra_config must not set MaxText keys"
        " that the trainer builds from the config: "
        + ", ".join(from_config)
        + "."
    )


def effective_trainer_checkpoint_backend(
    hp: cli_config.HyperParameters,
) -> Literal["colocated_python", "pathways_persistence"] | None:
  """Returns the checkpoint backend of the trainer's Pathways job, if any.

  `cluster_config.pathways.trainer.checkpoint_backend` only takes effect for a
  training run whose trainer is a k8s `jobset.pathways.yaml` job.

  Args:
    hp: Loaded configuration.

  Returns:
    The backend, or None when the setting is "none" or does not apply.

  Raises:
    ValueError: If "colocated_python" is set for a Tunix trainer.
  """
  cluster = hp.config_mapping("cluster_config")
  backend = cluster["pathways"]["trainer"]["checkpoint_backend"]
  if (
      backend == "none"
      or hp.config["run_mode"] == "eval"
      or cluster["target"] != "k8s"
      or cluster["k8s"]["trainer"]["jobset_yaml"] != "jobset.pathways.yaml"
  ):
    return None
  actor_source = hp.config_mapping("actor_model_config")["model_source"]
  if backend == "colocated_python" and actor_source != "maxtext":
    raise ValueError(
        "cluster_config.pathways.trainer.checkpoint_backend='colocated_python'"
        " needs the MaxText trainer (actor_model_config.model_source="
        f"'maxtext'), got {actor_source!r}."
    )
  return backend


# The sidecar that `colocated_python_sidecar.Dockerfile` adds to the Tunix image.
_TUNIX_IMAGE_SIDECAR_COMMAND = "/usr/local/bin/pathways-colocated-sidecar"
# Seconds the trainer's Pathways worker pods get to stop when they run a
# sidecar.
_TRAINER_SIDECAR_GRACE_SECONDS = 120


def _trainer_sidecar_exports(
    hp: cli_config.HyperParameters,
) -> dict[str, str | int]:
  """Returns the sidecar settings of the trainer's Pathways worker pods.

  `cluster_config.pathways.sidecar.image` runs with its own entrypoint. Without
  one, "colocated_python" runs the Tunix image's sidecar. Pathways worker pods
  with either sidecar get a longer default to stop.

  Args:
    hp: Loaded configuration.

  Returns:
    The `K8S_TRAINER_*` exports: the sidecar image and command (empty for
    none), and the termination grace seconds (empty for the template default).
  """
  cluster = hp.config_mapping("cluster_config")
  k8s = cluster["k8s"]
  image = str(cluster["pathways"]["sidecar"]["image"])
  grace = k8s["termination_grace_seconds"]
  command = ""
  if (
      not image.strip()
      and effective_trainer_checkpoint_backend(hp) == "colocated_python"
  ):
    image = str(k8s["tunix_image"])
    command = _TUNIX_IMAGE_SIDECAR_COMMAND
  if (
      grace is None
      and image.strip()
      and k8s["trainer"]["jobset_yaml"] == "jobset.pathways.yaml"
  ):
    grace = _TRAINER_SIDECAR_GRACE_SECONDS
  return {
      "K8S_TRAINER_SIDECAR_IMAGE": image,
      "K8S_TRAINER_SIDECAR_COMMAND": command,
      "K8S_TRAINER_TERMINATION_GRACE_SECONDS": "" if grace is None else grace,
  }


def _image_tag(image: str) -> str:
  """Returns the tag of a container image reference, or "" without one."""
  name = image.strip().split("@", 1)[0].rsplit("/", 1)[-1]
  return name.split(":", 1)[1] if ":" in name else ""


def _validate_trainer_checkpoint_backend(
    hp: cli_config.HyperParameters,
) -> None:
  """Rejects settings the trainer's checkpoint backend cannot run.

  Args:
    hp: Loaded configuration.

  Raises:
    ValueError: If the backend is invalid for the trainer, colocated Python
      runs with `enable_single_controller` off or Pathways server and proxy
      images that are not pinned to one tag, or Pathways persistence runs with
      OCDBT or Zarr3 on.
  """
  backend = effective_trainer_checkpoint_backend(hp)
  extra = hp.config_mapping("dist_training_config")["maxtext_extra_config"]
  prefix = "dist_training_config.maxtext_extra_config."
  if backend == "colocated_python":
    pathways = hp.config_mapping("cluster_config")["pathways"]
    server_image = str(pathways["server_image"])
    proxy_image = str(pathways["proxy_image"])
    for name, image in (
        ("server_image", server_image),
        ("proxy_image", proxy_image),
    ):
      yaml_generator.validate_image_ref(
          image, field_name=f"cluster_config.pathways.{name}"
      )
    tags = {_image_tag(server_image), _image_tag(proxy_image)}
    # The sidecar is built from one Pathways release and needs its jaxlib; the
    # launcher cannot read the release of the image's sidecar, so it checks
    # that the server and the proxy are pinned to a single one.
    if len(tags) != 1 or tags & {"", "latest"}:
      raise ValueError(
          "cluster_config.pathways.trainer.checkpoint_backend="
          "'colocated_python' needs cluster_config.pathways.server_image and"
          " proxy_image pinned to the same tag, the one the sidecar was built"
          f" with, not 'latest': got {server_image!r} and {proxy_image!r}."
      )
  if (
      backend == "colocated_python"
      and "enable_single_controller" in extra
      and extra["enable_single_controller"] is not True
  ):
    raise ValueError(
        f"{prefix}enable_single_controller must stay true with"
        " cluster_config.pathways.trainer.checkpoint_backend="
        "'colocated_python'."
    )
  unsupported = [
      key
      for key in ("checkpoint_storage_use_ocdbt", "checkpoint_storage_use_zarr3")
      if backend == "pathways_persistence"
      and key in extra
      and extra[key] is not False
  ]
  if unsupported:
    raise ValueError(
        "cluster_config.pathways.trainer.checkpoint_backend="
        "'pathways_persistence' writes plain Zarr2 only; drop or set false "
        + ", ".join(prefix + key for key in unsupported)
        + ", or set checkpoint_backend='colocated_python'."
    )


def _validate_tunix_skip_step_on_nan(hp: cli_config.HyperParameters) -> None:
  """Validates `rl_training_config.skip_step_on_nan` type and backend."""
  skip_step_on_nan = hp.config_mapping("rl_training_config")[
      "skip_step_on_nan"
  ]
  if not isinstance(skip_step_on_nan, bool):
    raise ValueError(
        "rl_training_config.skip_step_on_nan must be a bool, got"
        f" {skip_step_on_nan!r}."
    )
  actor = hp.config_mapping("actor_model_config")
  if skip_step_on_nan and actor["model_source"] == "maxtext":
    raise ValueError(
        "rl_training_config.skip_step_on_nan=True is not supported when"
        " actor_model_config.model_source='maxtext'; use"
        " actor_model_config.kwargs.skip_step_on_nan instead."
    )


def _validate_freeze_router(hp: cli_config.HyperParameters) -> None:
  """Checks `actor_model_config.freeze_router` type and trainer backend."""
  actor = hp.config_mapping("actor_model_config")
  freeze_router = actor["freeze_router"]
  if not isinstance(freeze_router, bool):
    raise TypeError(
        "actor_model_config.freeze_router must be a bool, got"
        f" {freeze_router!r}."
    )
  if freeze_router and actor["model_source"] == "maxtext":
    raise ValueError(
        "actor_model_config.freeze_router is not supported by the MaxText"
        " trainer (actor_model_config.model_source='maxtext')."
    )


# `launch.sh` starts the `local` processes (through `local.sh`) and the `k8s`
# ones (through `k8s.sh`); another launcher starts the `external` ones, e.g. a
# job scheduler that starts each process separately.
_CLUSTER_TARGETS = ("local", "k8s", "external")

_MODEL_DTYPES = ("bfloat16", "float32")
_REMAT_CONFIGS = ("none", "block", "decoder")
_ROLLOUT_ENGINES = ("inprocess_vllm", "vllm", "vanilla")
_CHAT_PARSER_TYPES = ("auto", "raw")
_CHAT_PARSER_REASONING_EFFORTS: Final[tuple[str, ...]] = get_args(
    chat_parser_lib.Qwen38ReasoningEffort
)


_RUN_MODES: Final[tuple[str, ...]] = ("train", "eval")


def eval_checkpoint_path(hp: cli_config.HyperParameters) -> str | None:
  """Returns the checkpoint an evaluation's rollout workers load at startup.

  Args:
    hp: Resolved configuration.

  Returns:
    `<eval_config.checkpoint_dir>/<eval_config.checkpoint_step>`, or None when
    the run is a training run or evaluates the weights the rollout workers
    start with.
  """
  eval_config = hp.config_mapping("eval_config")
  if hp.config["run_mode"] != "eval" or eval_config["checkpoint_step"] is None:
    return None
  return os.path.join(
      str(eval_config["checkpoint_dir"]), str(eval_config["checkpoint_step"])
  )


# vLLM and tpu_inference `load_format` values that initialize random weights.
_DUMMY_VLLM_LOAD_FORMATS: Final[frozenset[str]] = frozenset({
    "dummy",
    "jax_dummy",
    "pathways_dummy",
})


def _resolve_eval_run(hp: cli_config.HyperParameters) -> None:
  """Turns a training config into the config of its evaluation run.

  An evaluation runs the orchestrator and the rollout workers only, so the
  settings that need a trainer or a reference worker are resolved away: weight
  sync is off (including `in_flight_weight_updates`), no reference inference
  worker runs, and the training-only settings (router replay, the overlong
  filter, on-policy distillation) are off. The rollout workers sample at
  `eval_config.temperature`, and serve the checkpoint they load at startup
  (`eval_config.checkpoint_dir`/`checkpoint_step` or unscanned
  `maxtext_config.load_parameters_path`) or the weights they start with.

  Args:
    hp: Configuration that passed the training checks; updated in place.

  Raises:
    NotImplementedError: If the run evaluates a checkpoint that its rollout
      workers cannot load.
    ValueError: If both `eval_config.checkpoint_step` and
      `maxtext_config.load_parameters_path` are set, or if the rollout workers
      would evaluate random weights (including
      `vllm_config.init_with_random_weights=true` or, for vLLM rollouts, a
      dummy `vllm_config.engine_kwargs.load_format` such as `"dummy"`,
      `"jax_dummy"`, or `"pathways_dummy"`).
  """
  eval_config = hp.config_mapping("eval_config")
  rollout_model = hp.config_mapping("rollout_model_config")
  rollout_engine = hp.config["rollout_engine"]
  maxtext_rollout = rollout_model["model_source"] == "maxtext"
  load_parameters_path = _rollout_maxtext_load_parameters_path(hp)
  vllm = _mutable_section(hp, "vllm_config")
  if eval_config["checkpoint_step"] is not None:
    if load_parameters_path:
      raise ValueError(
          "run_mode=eval cannot set both eval_config.checkpoint_dir /"
          " eval_config.checkpoint_step and"
          " vllm_config.engine_kwargs.additional_config.maxtext_config."
          "load_parameters_path; set only one checkpoint source."
      )
    # TODO(noghabi): Load checkpoints into the other rollouts:
    # - Checkpoints of the Tunix trainer. A vLLM rollout cannot read its Orbax
    #   parameter tree; evaluate the Hugging Face safetensors that
    #   `CheckpointManager.export_safetensors` writes.
    # - LoRA checkpoints.
    if (
        not maxtext_rollout
        or rollout_engine not in ("inprocess_vllm", "vllm")
        or rollout_model["lora_config"]
    ):
      raise NotImplementedError(
          "run_mode=eval can only load a MaxText training checkpoint into a"
          " MaxText inprocess_vllm or vllm rollout without LoRA"
          " (rollout_model_config.model_source='maxtext',"
          " rollout_engine in ('inprocess_vllm', 'vllm')); got model_source="
          f"{rollout_model['model_source']!r}, rollout_engine="
          f"{rollout_engine!r}, lora_config={rollout_model['lora_config']!r}."
          " Leave eval_config.checkpoint_dir and eval_config.checkpoint_step"
          " unset to evaluate the weights the rollout workers start with."
      )
  elif (
      maxtext_rollout
      and rollout_engine != "vanilla"
      and not load_parameters_path
  ):
    raise ValueError(
        "run_mode=eval without a checkpoint would evaluate random weights: a"
        " MaxText vLLM rollout loads none by itself. Set"
        " eval_config.checkpoint_dir and eval_config.checkpoint_step, or"
        " vllm_config.engine_kwargs.additional_config.maxtext_config."
        "load_parameters_path."
    )
  if vllm["init_with_random_weights"]:
    raise ValueError(
        "run_mode=eval with vllm_config.init_with_random_weights=true would"
        " evaluate random weights (on inprocess_vllm it sets"
        " load_format='dummy' and skips loading weights): no trainer runs to"
        " sync any. Set it to false or null."
    )
  engine_kwargs = vllm["engine_kwargs"]
  if rollout_engine != "vanilla" and isinstance(engine_kwargs, Mapping):
    load_format = engine_kwargs.get("load_format")
    if (
        isinstance(load_format, str)
        and load_format.lower() in _DUMMY_VLLM_LOAD_FORMATS
    ):
      raise ValueError(
          "run_mode=eval with"
          f" vllm_config.engine_kwargs.load_format={load_format!r} would"
          " evaluate random weights: no trainer runs to sync any. Remove"
          " load_format or use a non-dummy load format."
      )
  if eval_config["checkpoint_step"] is not None:
    # Materialize an implicit null as explicit False in the resolved config; on
    # `inprocess_vllm`, True sets `load_format="dummy"` and skips
    # `MaxTextForCausalLM.load_weights`.
    vllm["init_with_random_weights"] = False
  _mutable_section(hp, "rollout_config")["temperature"] = float(
      eval_config["temperature"]
  )
  # Training-only rollout settings: router replay, and the overlong filter,
  # which would zero the masks of truncated attempts so they score 0.
  vllm["return_routed_experts"] = False
  _mutable_section(hp, "agentic_grpo_config")["overlong_filter"] = False
  # An evaluation contacts no OPD teacher and samples like any other run.
  _mutable_section(hp, "opd_config")["enabled"] = False
  weight_sync = _mutable_section(hp, "weight_sync_config")
  weight_sync["mode"] = common_datatypes.WeightSyncMode.NONE.value
  weight_sync["use_hf_mapping"] = False
  # No weight updates run in eval; keep `partial_rollout` off so eval checkpoint
  # loads reallocate the KV cache.
  weight_sync["in_flight_weight_updates"] = False
  # `auto_h2d=false`, `align_trainer_sharding_to_rollout=true`, and delta sync
  # are Raiden-only settings; reset them when eval turns weight sync off so
  # rollout/orchestrator nodes stay inert and the resolved config stays valid.
  raiden = weight_sync["raiden"]
  raiden["auto_h2d"] = True
  raiden["align_trainer_sharding_to_rollout"] = False
  raiden["delta"]["full_round_interval"] = None
  raiden["delta"]["bf16_capacity_fraction"] = 0.0
  _mutable_section(hp, "cluster_config")["run_inference_node"] = False


_K8S_RFC1123_LABEL_RE: Final[re.Pattern[str]] = re.compile(
    r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?\Z"
)
_K8S_TEMPLATE_FILENAME_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*\.yaml\Z"
)


def _raw_rollout_pools(hp: cli_config.HyperParameters) -> Mapping[str, Any]:
  raw = hp.config["rollout_pools"]
  if raw is None:
    return {}
  if not isinstance(raw, Mapping):
    raise TypeError(
        f"rollout_pools must be a mapping, got {type(raw).__name__}."
    )
  return raw


def rollout_pool_names(hp: cli_config.HyperParameters) -> tuple[str, ...]:
  """Validates and returns configured auxiliary rollout pool names."""
  names: list[str] = []
  for name in _raw_rollout_pools(hp):
    if not isinstance(name, str) or not rl_datatypes.ROLLOUT_POOL_NAME_RE.match(
        name
    ):
      raise ValueError(
          f"Invalid rollout_pools name {name!r}: must match"
          f" {rl_datatypes.ROLLOUT_POOL_NAME_RE.pattern!r}."
      )
    if name == rl_datatypes.Role.ROLLOUT.value:
      raise ValueError(
          "rollout_pools cannot reserve 'rollout'; configure the primary"
          " rollout pool via top-level rollout_* settings."
      )
    names.append(name)
  return tuple(names)


def _pool_overrides(
    hp: cli_config.HyperParameters, pool_name: str
) -> list[str]:
  raw = _raw_rollout_pools(hp)[pool_name]
  if raw is None:
    return []
  if (
      isinstance(raw, (str, bytes))
      or not isinstance(raw, Sequence)
      or not all(isinstance(item, str) for item in raw)
  ):
    raise TypeError(
        f"rollout_pools.{pool_name} must be a list of override strings, got"
        f" {raw!r}."
    )
  return list(raw)


def _k8s_pool_resource_ids(base_id: str, replicas: int) -> set[str]:
  return {
      base_id,
      *({f"{base_id}-{i}" for i in range(replicas)} if replicas > 1 else ()),
  }


_MISSING: Final[object] = object()
_POOL_OPEN_MAPPING_RESETS: Final[
    tuple[
        tuple[
            tuple[str, ...],
            tuple[tuple[tuple[str, ...], tuple[str, ...]], ...],
        ],
        ...,
    ]
] = (
    (("env_kwargs",), ((("env_class_path",), ("env_class_path",)),)),
    (("agent_kwargs",), ((("agent_class_path",), ("agent_class_path",)),)),
    (
        ("vllm_config", "engine_kwargs"),
        (
            (("rollout_engine",), ("rollout_engine",)),
            (
                ("rollout_model_config", "model_source"),
                ("rollout_model_config", "model_source"),
            ),
            (
                ("model_config", "model_source"),
                ("rollout_model_config", "model_source"),
            ),
        ),
    ),
)


def _nested_value(
    mapping: Mapping[str, object], path: tuple[str, ...]
) -> object:
  cur: object = mapping
  for key in path:
    if not isinstance(cur, Mapping) or key not in cur:
      return _MISSING
    cur = cur[key]
  return cur


_MESH_PAIR_KEYS: Final[tuple[str, str]] = ("shape", "axis_names")


def _to_plain_unresolved(value: object) -> object:
  """Recursively converts `Mapping` keys to `str` without resolving interpolations."""
  if isinstance(value, Mapping):
    return {str(k): _to_plain_unresolved(v) for k, v in value.items()}
  if isinstance(value, list):
    return [_to_plain_unresolved(item) for item in value]
  return value


def _collect_mapping_override_paths(
    tree: Mapping[str, object],
    *,
    prefix: str,
    assigned: set[str],
) -> None:
  """Records leaf and empty-mapping dotted paths from an override mapping."""
  for key, value in tree.items():
    path = f"{prefix}.{key}" if prefix else str(key)
    if isinstance(value, Mapping) and value:
      _collect_mapping_override_paths(
          cast(Mapping[str, object], value), prefix=path, assigned=assigned
      )
    else:
      assigned.add(path)


def _collect_mapping_subtree_paths(
    tree: Mapping[str, object],
    *,
    prefix: tuple[str, ...],
    paths: MutableSet[tuple[str, ...]],
) -> None:
  """Records `prefix` and every nested `Mapping` path under `tree`."""
  paths.add(prefix)
  for key, value in tree.items():
    if isinstance(value, Mapping):
      _collect_mapping_subtree_paths(
          cast(Mapping[str, object], value),
          prefix=(*prefix, str(key)),
          paths=paths,
      )


def _parse_pool_overrides(
    overrides: Sequence[str],
) -> tuple[
    list[Mapping[str, object]],
    frozenset[tuple[str, ...]],
    dict[str, object],
    frozenset[str],
    frozenset[str],
]:
  """Loads and merges pool overrides once with `resolve=False`."""
  override_files: list[Mapping[str, object]] = []
  cli_entries: list[str] = []
  for entry in overrides:
    if entry.startswith("override_config_file="):
      override_path = entry.split("=", 1)[1]
      if override_path and os.path.isfile(override_path):
        loaded = omegaconf.OmegaConf.to_container(
            omegaconf.OmegaConf.load(override_path), resolve=False
        )
        if isinstance(loaded, Mapping):
          override_files.append(
              cast(Mapping[str, object], _to_plain_unresolved(loaded))
          )
    elif "=" in entry:
      cli_entries.append(entry)
  if not override_files and not cli_entries:
    return [], frozenset(), {}, frozenset(), frozenset()
  cli_cfg = omegaconf.OmegaConf.from_cli(cli_entries)
  merged = omegaconf.OmegaConf.merge(
      *(omegaconf.OmegaConf.create(dict(cfg)) for cfg in override_files),
      cli_cfg,
  )
  merged_container = omegaconf.OmegaConf.to_container(merged, resolve=False)
  merged_dict = (
      cast(dict[str, object], _to_plain_unresolved(merged_container))
      if isinstance(merged_container, Mapping)
      else {}
  )
  cli_mapping_paths: set[tuple[str, ...]] = set()
  cli_lhs: set[str] = set()
  for entry in cli_entries:
    lhs = entry.split("=", 1)[0].strip()
    cli_lhs.add(lhs)
    entry_cfg = omegaconf.OmegaConf.to_container(
        omegaconf.OmegaConf.from_cli([entry]), resolve=False
    )
    if isinstance(entry_cfg, Mapping):
      entry_plain = cast(Mapping[str, object], _to_plain_unresolved(entry_cfg))
      lhs_parts = tuple(part for part in lhs.split(".") if part)
      override_value = _nested_value(entry_plain, lhs_parts)
      if lhs_parts and isinstance(override_value, Mapping):
        _collect_mapping_subtree_paths(
            cast(Mapping[str, object], override_value),
            prefix=lhs_parts,
            paths=cli_mapping_paths,
        )
  assigned_set: set[str] = set(cli_lhs)
  for cfg in override_files:
    _collect_mapping_override_paths(cfg, prefix="", assigned=assigned_set)
  cli_tree = omegaconf.OmegaConf.to_container(cli_cfg, resolve=False)
  if isinstance(cli_tree, Mapping):
    _collect_mapping_override_paths(
        cast(Mapping[str, object], _to_plain_unresolved(cli_tree)),
        prefix="",
        assigned=assigned_set,
    )
  touched_set: set[str] = set()
  for path in assigned_set:
    parts = path.split(".")
    touched_set.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
  return (
      override_files,
      frozenset(cli_mapping_paths),
      merged_dict,
      frozenset(assigned_set),
      frozenset(touched_set),
  )


def _clear_replaced_pool_mappings(
    base_cfg: dict[str, Any],
    override_files: Sequence[Mapping[str, object]],
    cli_mapping_paths: frozenset[tuple[str, ...]],
    merged_overrides: Mapping[str, object],
) -> None:
  """Clears inherited open mappings when replaced whole or paired class changes."""
  for mapping_path, paired_paths in _POOL_OPEN_MAPPING_RESETS:
    should_clear = mapping_path in cli_mapping_paths or any(
        _nested_value(file_cfg, mapping_path) is not _MISSING
        for file_cfg in override_files
    )
    if not should_clear:
      for override_path, base_path in paired_paths:
        val = _nested_value(merged_overrides, override_path)
        if val is not _MISSING and val != _nested_value(base_cfg, base_path):
          should_clear = True
          break
    if should_clear:
      parent: Any = base_cfg
      for key in mapping_path[:-1]:
        parent = parent[key]
      parent[mapping_path[-1]] = {}


def _propagate_model_config_mapping(
    target: MutableMapping[str, Any],
    override_mc: Mapping[str, object],
    *,
    base_mc: Mapping[str, object] | None,
    role_prefix: str,
    assigned: frozenset[str],
    touched: frozenset[str],
) -> None:
  """Recursively merges `override_mc` onto `target` unless overridden."""
  is_mesh = role_prefix == "rollout_model_config.mesh"
  rollout_touched_mesh_pair = is_mesh and any(
      f"{role_prefix}.{k}" in touched for k in _MESH_PAIR_KEYS
  )
  mc_overrode_mesh_pair = is_mesh and any(
      k in override_mc for k in _MESH_PAIR_KEYS
  )
  if is_mesh and mc_overrode_mesh_pair and not rollout_touched_mesh_pair:
    for pair_key in _MESH_PAIR_KEYS:
      if pair_key in override_mc:
        target[pair_key] = copy.deepcopy(override_mc[pair_key])
      elif base_mc is not None and pair_key in base_mc:
        target[pair_key] = copy.deepcopy(base_mc[pair_key])
  for key, value in override_mc.items():
    if is_mesh and key in _MESH_PAIR_KEYS:
      continue
    role_path = f"{role_prefix}.{key}"
    if role_path in assigned:
      continue
    base_sub = base_mc.get(key) if base_mc is not None else None
    if isinstance(value, Mapping) and isinstance(
        target.get(key), MutableMapping
    ):
      if value:
        _propagate_model_config_mapping(
            target[key],
            cast(Mapping[str, object], value),
            base_mc=(
                cast(Mapping[str, object], base_sub)
                if isinstance(base_sub, Mapping)
                else None
            ),
            role_prefix=role_path,
            assigned=assigned,
            touched=touched,
        )
    elif role_path not in touched:
      target[key] = copy.deepcopy(value)


def _propagate_pool_model_config_overrides(
    base_cfg: dict[str, Any],
    merged_overrides: Mapping[str, object],
    assigned: frozenset[str],
    touched: frozenset[str],
) -> None:
  """Propagates pool `model_config` overrides onto `rollout_model_config`.

  Because `pool_view` supplies `base_cfg` ahead of `*overrides` via
  `override_config_file`, `HyperParameters._merge_model_config_into_roles` sees
  `rollout_model_config` as explicitly assigned by that base snapshot and would
  otherwise ignore pool-level `model_config.*` overrides.

  Args:
    base_cfg: Mutable root config snapshot updated before `DistHyperParameters`.
    merged_overrides: Unresolved merged mapping of the pool's overrides.
    assigned: Dotted paths explicitly assigned in the pool's overrides.
    touched: `assigned` plus all dotted prefixes of those paths.
  """
  if merged_overrides.get("rollout_model_config", _MISSING) is None:
    return
  pool_mc = merged_overrides.get("model_config")
  if not isinstance(pool_mc, Mapping):
    return
  target_rollout = base_cfg.get("rollout_model_config")
  base_mc = base_cfg.get("model_config")
  if isinstance(target_rollout, MutableMapping):
    _propagate_model_config_mapping(
        target_rollout,
        cast(Mapping[str, object], pool_mc),
        base_mc=(
            cast(Mapping[str, object], base_mc)
            if isinstance(base_mc, Mapping)
            else None
        ),
        role_prefix="rollout_model_config",
        assigned=assigned,
        touched=touched,
    )


def pool_view(
    hp: cli_config.HyperParameters, pool_name: str
) -> DistHyperParameters:
  """Resolves `DistHyperParameters` for auxiliary `pool_name` via override stacking."""
  names = rollout_pool_names(hp)
  if pool_name not in names:
    raise ValueError(
        f"Unknown rollout pool {pool_name!r}; configured rollout_pools are"
        f" {sorted(names)}."
    )
  pool_idx = names.index(pool_name)
  base_cfg: dict[str, Any] = plain_config(hp)
  base_cfg["rollout_pools"] = {}
  base_cluster = base_cfg["cluster_config"]
  base_cluster["rollout_replicas"] = 1
  base_cluster["startup_min_rollout_replicas"] = None
  base_cluster["fault_tolerance"]["min_active_rollout_workers"] = None
  base_cluster["roles"]["rollout"]["env"] = {}
  base_cluster["roles"]["inference"]["env"] = {}
  base_cluster["roles"]["rollout"]["port"] = (
      int(base_cluster["roles"]["rollout"]["port"]) + 10 + pool_idx
  )
  base_cluster["k8s"][
      "rollout_id"
  ] = f"{base_cluster['k8s']['rollout_id']}-{pool_name.replace('_', '-')}"
  base_cluster["local"]["rollout_devices"] = ""
  base_ws = base_cfg["weight_sync_config"]
  base_ws["mode"] = common_datatypes.WeightSyncMode.NONE.value
  base_ws["use_hf_mapping"] = False
  base_ws["in_flight_weight_updates"] = False
  base_ws["staging_dir"] = ""
  base_raiden = base_ws["raiden"]
  base_raiden["auto_h2d"] = True
  base_raiden["align_trainer_sharding_to_rollout"] = False
  base_raiden["delta"]["full_round_interval"] = None
  base_raiden["delta"]["bf16_capacity_fraction"] = 0.0
  base_eval = base_cfg["eval_config"]
  base_eval["checkpoint_dir"] = ""
  base_eval["checkpoint_step"] = None
  base_cfg["opd_config"]["enabled"] = False
  base_cfg["vllm_config"]["init_with_random_weights"] = False
  base_cfg["vllm_config"]["return_routed_experts"] = False
  base_grpo = base_cfg["agentic_grpo_config"]
  if base_grpo["score_centering"] is True:
    top_k = base_grpo["score_centering_top_k"]
    if _is_int(top_k) and base_cfg["rollout_config"]["num_logprobs"] == max(
        2, int(top_k)
    ):
      base_cfg["rollout_config"]["num_logprobs"] = 1
  base_grpo["score_centering"] = False
  base_grpo["overlong_filter"] = False
  overrides = _pool_overrides(hp, pool_name)
  try:
    override_files, cli_mapping_paths, merged_overrides, assigned, touched = (
        _parse_pool_overrides(overrides)
    )
    _clear_replaced_pool_mappings(
        base_cfg, override_files, cli_mapping_paths, merged_overrides
    )
    _propagate_pool_model_config_overrides(
        base_cfg, merged_overrides, assigned, touched
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as tmp:
      json.dump(base_cfg, tmp)
      tmp.flush()
      view = DistHyperParameters(
          (f"override_config_file={tmp.name}", *overrides),
          _is_pool_view=True,
      )
  except (TypeError, ValueError) as exc:
    err_cls = TypeError if isinstance(exc, TypeError) else ValueError
    raise err_cls(f"rollout_pools.{pool_name}: {exc}") from exc

  ws = view.config_mapping("weight_sync_config")
  if (
      ws["mode"] != common_datatypes.WeightSyncMode.NONE.value
      or ws["use_hf_mapping"]
      or ws["in_flight_weight_updates"]
  ):
    raise ValueError(
        f"rollout_pools.{pool_name} must remain frozen"
        " (weight_sync_config.mode='none', use_hf_mapping=false,"
        " in_flight_weight_updates=false)."
    )
  if view.config_mapping("vllm_config")["init_with_random_weights"]:
    raise ValueError(
        f"rollout_pools.{pool_name}.vllm_config.init_with_random_weights=true"
        " is invalid for frozen auxiliary rollout pools."
    )
  if view.config_mapping("opd_config")["enabled"]:
    raise ValueError(
        f"rollout_pools.{pool_name}.opd_config.enabled=true"
        " is invalid for frozen auxiliary rollout pools."
    )
  eval_cfg = view.config_mapping("eval_config")
  if eval_cfg["checkpoint_dir"] or eval_cfg["checkpoint_step"] is not None:
    raise ValueError(
        f"rollout_pools.{pool_name} must not set"
        " eval_config.checkpoint_dir or eval_config.checkpoint_step;"
        " frozen auxiliary rollout pools do not load eval checkpoints."
    )

  vc = _mutable_section(view, "cluster_config")
  root_model = hp.config_mapping("rollout_model_config")
  vm = _mutable_section(view, "rollout_model_config")
  if vm["model_download_path"] == root_model["model_download_path"] and (
      vm["model_name"] != root_model["model_name"]
      or vm["model_id"] != root_model["model_id"]
  ):
    subdir = (
        str(vm["model_name"])
        if vm["model_name"] and vm["model_name"] != root_model["model_name"]
        else f"pool_{pool_name}"
    )
    vm["model_download_path"] = str(
        pathlib.Path(str(vc["artifact_root"])) / "models" / subdir
    )
  if (
      vm["model_id"]
      and vm["model_id"] != root_model["model_id"]
      and view.config_mapping("tokenizer_config")["tokenizer_path"]
      == hp.config_mapping("tokenizer_config")["tokenizer_path"]
  ):
    _mutable_section(view, "tokenizer_config")["tokenizer_path"] = str(
        vm["model_id"]
    )
  if (
      vc["target"] == "local"
      and view.cluster_targets.placement == execution_target.Placement.COLOCATED
      and not vc["local"]["rollout_devices"]
      and not vc["local"]["auto_detect_devices"]
  ):
    vc["local"]["rollout_devices"] = str(vc["local"]["trainer_devices"])
  return view


def _validate_rollout_pools(
    hp: cli_config.HyperParameters,
) -> None:
  """Validates auxiliary rollout pools via `pool_view` plus cross-pool checks."""
  if isinstance(hp, DistHyperParameters) and hp.is_pool_view:
    if _raw_rollout_pools(hp):
      raise ValueError("Nested rollout_pools entries are not supported.")
    return
  names = rollout_pool_names(hp)
  if not names:
    return
  cluster = hp.config_mapping("cluster_config")
  root_traj_store = hp.config["trajectory_store_config"]
  k8s = cluster["k8s"]
  used_ports = {int(cluster["roles"][r]["port"]) for r in PROCESS_ROLES}
  used_k8s_ids = {
      str(k8s[k])
      for k in ("orchestrator_id", "trainer_id", "inference_id", "otel_id")
      if k8s[k]
  }
  if k8s["rollout_id"]:
    used_k8s_ids.update(
        _k8s_pool_resource_ids(
            str(k8s["rollout_id"]), int(cluster["rollout_replicas"])
        )
    )
  for name in names:
    view = pool_view(hp, name)
    vc = view.config_mapping("cluster_config")
    if view.config["trajectory_store_config"] != root_traj_store:
      raise ValueError(
          f"rollout_pools.{name} must not override trajectory_store_config;"
          " all rollout pools share the orchestrator's trajectory store."
      )
    for shared_key in ("target", "run_id", "dry_run"):
      if vc[shared_key] != cluster[shared_key]:
        raise ValueError(
            f"rollout_pools.{name} must not override"
            f" cluster_config.{shared_key}; all rollout pools share the root"
            f" value {cluster[shared_key]!r}."
        )
    if (
        vc["roles"]["orchestrator"]["port"]
        != cluster["roles"]["orchestrator"]["port"]
    ):
      raise ValueError(
          f"rollout_pools.{name} must not override"
          " cluster_config.roles.orchestrator.port; all rollout pools share"
          f" the root value {cluster['roles']['orchestrator']['port']!r}."
      )
    for k8s_key in ("orchestrator_id", "namespace"):
      if vc["k8s"][k8s_key] != k8s[k8s_key]:
        raise ValueError(
            f"rollout_pools.{name} must not override"
            f" cluster_config.k8s.{k8s_key}; all rollout pools share the root"
            f" value {k8s[k8s_key]!r}."
        )
    port = vc["roles"]["rollout"]["port"]
    if not _is_int(port) or not 1 <= int(port) <= 65535:
      raise ValueError(
          f"rollout_pools.{name} port must be an int in 1..65535, got {port!r}."
      )
    if cluster["target"] == "local":
      if int(port) in used_ports:
        raise ValueError(
            f"rollout_pools.{name} port {port} collides with another local node"
            " port."
        )
      if (
          view.cluster_targets.placement != execution_target.Placement.COLOCATED
          and not vc["local"]["rollout_devices"]
      ):
        raise ValueError(
            f"rollout_pools.{name} must set"
            " cluster_config.local.rollout_devices when"
            " cluster_config.target=local with disaggregated placement."
        )
    used_ports.add(int(port))
    jobset_yaml = str(vc["k8s"]["rollout"]["jobset_yaml"])
    if ".." in jobset_yaml or not _K8S_TEMPLATE_FILENAME_RE.match(jobset_yaml):
      raise ValueError(
          f"rollout_pools.{name} cluster_config.k8s.rollout.jobset_yaml must be"
          f" a plain .yaml filename, got {jobset_yaml!r}."
      )
    pool_k8s_id = str(vc["k8s"]["rollout_id"])
    default_k8s_id = f"{k8s['rollout_id']}-{name.replace('_', '-')}"
    claimed = _k8s_pool_resource_ids(pool_k8s_id, int(vc["rollout_replicas"]))
    if cluster["target"] == "k8s" or pool_k8s_id != default_k8s_id:
      for candidate_id in sorted(claimed):
        if not _K8S_RFC1123_LABEL_RE.match(candidate_id):
          raise ValueError(
              f"rollout_pools.{name} produces invalid RFC-1123 k8s id"
              f" {candidate_id!r}."
          )
    if collisions := sorted(claimed & used_k8s_ids):
      raise ValueError(
          f"rollout_pools.{name} k8s id {pool_k8s_id!r} collides with existing"
          f" k8s resource id(s): {collisions}."
      )
    used_k8s_ids.update(claimed)


def _finalize_eval_config(hp: cli_config.HyperParameters) -> None:
  """Checks `run_mode` and `eval_config`, and resolves an evaluation run.

  Runs after the training checks: an evaluation run takes the training run's
  config plus `run_mode=eval`, so that config must be valid for training too,
  except where `_validate_rollout_weights` accepts eval-only checkpoint configs
  (`mode: none` with `eval_config.checkpoint_step`, or `mode: raiden` with
  `maxtext_config.load_parameters_path`) and defers random-weight checks to
  `_resolve_eval_run`, and where `_validate_opd_config` does not ask for
  `opd_config.teacher_urls`.

  Args:
    hp: Loaded configuration; updated in place.

  Raises:
    TypeError: If an `eval_config` setting has the wrong type.
    ValueError: If `run_mode` or an `eval_config` setting is invalid.
    NotImplementedError: See `_resolve_eval_run`.
  """
  run_mode = hp.config["run_mode"]
  _check_choice("run_mode", run_mode, _RUN_MODES)
  eval_config = hp.config_mapping("eval_config")
  attempts = eval_config["attempts_per_prompt"]
  if not _is_int(attempts) or attempts < 1:
    raise ValueError(
        "eval_config.attempts_per_prompt must be an int >= 1, got"
        f" {attempts!r}."
    )
  temperature = eval_config["temperature"]
  if (
      isinstance(temperature, bool)
      or not isinstance(temperature, (int, float))
      or not math.isfinite(temperature)
      or temperature < 0
  ):
    raise ValueError(
        "eval_config.temperature must be a finite number >= 0, got"
        f" {temperature!r}."
    )
  if attempts > 1 and temperature == 0:
    raise ValueError(
        f"eval_config.attempts_per_prompt={attempts} needs"
        " eval_config.temperature > 0: greedy attempts of one prompt are all"
        " the same."
    )
  if not isinstance(eval_config["data_config"], Mapping):
    raise TypeError(
        "eval_config.data_config must be a mapping, got"
        f" {eval_config['data_config']!r}."
    )
  if not isinstance(eval_config["fail_on_failed_attempts"], bool):
    raise TypeError(
        "eval_config.fail_on_failed_attempts must be a bool, got"
        f" {eval_config['fail_on_failed_attempts']!r}."
    )
  checkpoint_dir = eval_config["checkpoint_dir"]
  checkpoint_step = eval_config["checkpoint_step"]
  if not isinstance(checkpoint_dir, str):
    raise TypeError(
        f"eval_config.checkpoint_dir must be a str, got {checkpoint_dir!r}."
    )
  if checkpoint_step is not None and (
      not _is_int(checkpoint_step) or checkpoint_step < 0
  ):
    raise ValueError(
        "eval_config.checkpoint_step must be null or an int >= 0, got"
        f" {checkpoint_step!r}."
    )
  if checkpoint_dir != checkpoint_dir.strip():
    raise ValueError(
        "eval_config.checkpoint_dir must not start or end with whitespace,"
        f" got {checkpoint_dir!r}."
    )
  if bool(checkpoint_dir) != (checkpoint_step is not None):
    raise ValueError(
        "eval_config.checkpoint_dir and eval_config.checkpoint_step must be"
        f" set together or not at all; got checkpoint_dir={checkpoint_dir!r},"
        f" checkpoint_step={checkpoint_step!r}."
    )
  if run_mode == "eval" and not (
      isinstance(hp, DistHyperParameters) and hp.is_pool_view
  ):
    _resolve_eval_run(hp)


def _check_choice(key: str, value: object, choices: Sequence[str]) -> None:
  if value not in choices:
    raise ValueError(f"{key} must be one of {choices}, got {value!r}.")


def rollout_model_family_name(hp: cli_config.HyperParameters) -> str:
  """Returns the rollout model identifier used to detect its model family."""
  rollout_model = hp.config_mapping("rollout_model_config")
  return str(rollout_model["model_id"] or rollout_model["model_name"])


def _validate_enable_thinking(enable_thinking: object) -> bool:
  if not isinstance(enable_thinking, bool):
    raise TypeError(
        "chat_parser_config.enable_thinking must be a bool, got"
        f" {enable_thinking!r}."
    )
  return enable_thinking


def validate_chat_parser_reasoning_effort(
    model_id: str,
    parser_type: str,
    reasoning_effort: object,
    *,
    enable_thinking: object,
    parsers: (
        Mapping[str, type[chat_parser_lib.BaseChatTemplateParser]] | None
    ) = None,
) -> chat_parser_lib.Qwen38ReasoningEffort | None:
  """Validates optional `chat_parser_config.reasoning_effort`."""
  enabled = _validate_enable_thinking(enable_thinking)
  if reasoning_effort is None:
    return None
  if not isinstance(reasoning_effort, str):
    raise TypeError(
        "chat_parser_config.reasoning_effort must be a string or null, got"
        f" {type(reasoning_effort).__name__}."
    )
  _check_choice(
      "chat_parser_config.reasoning_effort",
      reasoning_effort,
      _CHAT_PARSER_REASONING_EFFORTS,
  )
  if parser_type != "auto":
    raise ValueError(
        "chat_parser_config.reasoning_effort requires"
        f" chat_parser_config.type='auto', got {parser_type!r}."
    )
  if not enabled:
    raise ValueError(
        "chat_parser_config.reasoning_effort requires"
        " chat_parser_config.enable_thinking=true."
    )
  parser_cls = chat_parser_lib.resolve_chat_parser_cls(
      model_id, parsers=parsers
  )
  if not issubclass(parser_cls, chat_parser_lib.Qwen38ChatTemplateParser):
    raise ValueError(
        f"chat_parser_config.reasoning_effort={reasoning_effort!r} is not"
        f" supported by {parser_cls.__name__}; only Qwen38ChatTemplateParser"
        " supports it."
    )
  return cast(chat_parser_lib.Qwen38ReasoningEffort, reasoning_effort)


def build_chat_parser_for(
    model_id: str,
    tokenizer: Any,
    mode: str,
    *,
    enable_thinking: object,
    reasoning_effort: object = None,
    parsers: (
        Mapping[str, type[chat_parser_lib.BaseChatTemplateParser]] | None
    ) = None,
) -> chat_parser_lib.BaseChatTemplateParser | chat_parser_lib.RawTextParser:
  """Selects and constructs the validated chat parser for a rollout model."""
  enabled = _validate_enable_thinking(enable_thinking)
  validated_effort = validate_chat_parser_reasoning_effort(
      model_id,
      mode,
      reasoning_effort,
      enable_thinking=enabled,
      parsers=parsers,
  )
  if mode == "raw":
    return chat_parser_lib.RawTextParser(tokenizer)
  parser_cls = chat_parser_lib.resolve_chat_parser_cls(
      model_id, parsers=parsers
  )
  if validated_effort is not None and issubclass(
      parser_cls, chat_parser_lib.Qwen38ChatTemplateParser
  ):
    return parser_cls(
        tokenizer,
        enable_thinking=enabled,
        reasoning_effort=validated_effort,
    )
  return parser_cls(tokenizer, enable_thinking=enabled)


def build_chat_parser(
    hp: cli_config.HyperParameters,
    tokenizer: Any,
    *,
    parsers: (
        Mapping[str, type[chat_parser_lib.BaseChatTemplateParser]] | None
    ) = None,
) -> chat_parser_lib.BaseChatTemplateParser | chat_parser_lib.RawTextParser:
  """Constructs the validated chat parser from distributed RL config."""
  chat_cfg = hp.config_mapping("chat_parser_config")
  return build_chat_parser_for(
      rollout_model_family_name(hp),
      tokenizer,
      str(chat_cfg["type"]),
      enable_thinking=chat_cfg["enable_thinking"],
      reasoning_effort=chat_cfg["reasoning_effort"],
      parsers=parsers,
  )


# Settings the worker nodes hand to the libraries as environment variables
# (`node_utils.apply_library_env`), as (section, key).
_LIBRARY_BOOL_SETTINGS = (
    ("weight_sync_config", "verify_weights"),
    ("vllm_config", "skip_jax_precompile"),
)


def _validate_library_settings(hp: cli_config.HyperParameters) -> None:
  """Checks the types of the settings the nodes hand to the libraries.

  The resolver checks that a key exists, not its type: a `section.key=value`
  override takes whatever type its value parses to. Without this check a
  malformed value would be misread or fail only inside a node, after its TPUs
  are allocated: e.g. `weight_sync_config.verify_weights='false'` is a
  non-empty string, so `node_utils.apply_library_env` would export
  `VERIFY_WEIGHTS=true`, and `dist_training_config.ckpt_d2h_concurrent_gb=8.5`
  would fail inside MaxText or Orbax on the trainer.

  Args:
    hp: Loaded configuration.

  Raises:
    TypeError: If a `_LIBRARY_BOOL_SETTINGS` value is not a bool,
      `weight_sync_config.raiden.data_nics` is not a string, or
      `dist_training_config.ckpt_d2h_concurrent_gb` is neither an int nor
      null.
    ValueError: If `dist_training_config.ckpt_d2h_concurrent_gb` is not
      positive, or is set for the Tunix trainer.
  """
  for section, key in _LIBRARY_BOOL_SETTINGS:
    value = hp.config_mapping(section)[key]
    if not isinstance(value, bool):
      raise TypeError(f"{section}.{key} must be a bool, got {value!r}.")
  nics = hp.config_mapping("weight_sync_config")["raiden"]["data_nics"]
  if not isinstance(nics, str):
    raise TypeError(
        "weight_sync_config.raiden.data_nics must be a string of"
        f" comma-separated NIC names, or empty, got {nics!r}."
    )
  gb = hp.config_mapping("dist_training_config")["ckpt_d2h_concurrent_gb"]
  if gb is None:
    return
  if isinstance(gb, bool) or not isinstance(gb, int):
    raise TypeError(
        "dist_training_config.ckpt_d2h_concurrent_gb must be an int or null,"
        f" got {gb!r}."
    )
  if gb <= 0:
    raise ValueError(
        "dist_training_config.ckpt_d2h_concurrent_gb must be positive, got"
        f" {gb}."
    )
  # TODO(noghabi): Cap the Tunix trainer's checkpoint D2H copies too
  # (`TunixCheckpointingOptions.device_host_concurrent_gb` takes the value)
  # once step-time data on a checkpointing step shows async saves still
  # overlap training: Orbax may block on earlier writes past the cap.
  if hp.config_mapping("actor_model_config")["model_source"] != "maxtext":
    raise ValueError(
        "dist_training_config.ckpt_d2h_concurrent_gb only applies to the"
        " MaxText trainer (actor_model_config.model_source='maxtext'); the"
        f" Tunix trainer has no D2H cap yet, so leave it null (got {gb})."
    )


def _validate_unit_fraction(
    key: str, value: object, *, allow_zero: bool
) -> float:
  """Checks `value` is a finite non-bool number in `(0, 1]` or `[0, 1]`."""
  bound = "[0, 1]" if allow_zero else "(0, 1]"
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise TypeError(f"{key} must be a float in {bound}, got {value!r}.")
  fraction = float(value)
  lower_ok = fraction >= 0.0 if allow_zero else fraction > 0.0
  if not (math.isfinite(fraction) and lower_ok and fraction <= 1.0):
    raise ValueError(f"{key} must be in {bound}, got {value!r}.")
  return fraction


def _validate_raiden_maxtext_vllm_setting(
    hp: cli_config.HyperParameters, key: str
) -> None:
  """Checks that a Raiden MaxText+vLLM setting has compatible mode/roles."""
  ws = hp.config_mapping("weight_sync_config")
  raiden_mode = common_datatypes.WeightSyncMode.RAIDEN.value
  if ws["mode"] != raiden_mode:
    raise ValueError(
        f"{key} requires weight_sync_config.mode={raiden_mode!r}, got"
        f" {ws['mode']!r}."
    )
  actor_source = hp.config_mapping("actor_model_config")["model_source"]
  if actor_source != "maxtext":
    raise ValueError(
        f"{key} requires actor_model_config.model_source='maxtext', got"
        f" {actor_source!r}."
    )
  rollout_engine = hp.config["rollout_engine"]
  if hp.config["run_mode"] != "eval" and rollout_engine != "vllm":
    raise ValueError(
        f"{key} requires rollout_engine='vllm', got {rollout_engine!r}."
    )


def _validate_raiden_align_settings(hp: cli_config.HyperParameters) -> None:
  """Validates `weight_sync_config.raiden` trainer ICI alignment settings."""
  raiden = hp.config_mapping("weight_sync_config")["raiden"]
  align = raiden["align_trainer_sharding_to_rollout"]
  if not isinstance(align, bool):
    raise TypeError(
        "weight_sync_config.raiden.align_trainer_sharding_to_rollout must be a"
        f" bool, got {align!r}."
    )
  if align:
    _validate_raiden_maxtext_vllm_setting(
        hp, "weight_sync_config.raiden.align_trainer_sharding_to_rollout"
    )


# `tpu_raiden`'s delta D2H FFI does not support direct device buffers;
# matches `tpu_raiden`'s `_use_direct_device_buffer()` truthy parsing.
RAIDEN_DIRECT_DEVICE_BUFFER_ENV: Final[str] = (
    "RAIDEN_FFI_USE_DIRECT_DEVICE_BUFFER"
)
RAIDEN_DIRECT_DEVICE_BUFFER_TRUTHY_VALUES: Final[frozenset[str]] = frozenset(
    {"1", "true", "yes", "on"}
)


def _validate_raiden_delta_launcher_env(
    hp: cli_config.HyperParameters, *, use_ffi: bool | None
) -> None:
  """Checks non-eval launcher and trainer env requirements for Raiden delta."""
  cluster = hp.config_mapping("cluster_config")
  target = cluster["target"]
  if (
      target == "k8s"
      and cluster["k8s"]["trainer"]["jobset_yaml"] != "jobset.pathways.yaml"
      and use_ffi is None
  ):
    raise ValueError(
        "weight_sync_config.raiden.delta.full_round_interval requires"
        " Raiden FFI on cluster_config.target='k8s': use"
        " cluster_config.k8s.trainer.jobset_yaml='jobset.pathways.yaml'"
        " (or set weight_sync_config.raiden.use_ffi=true), got"
        f" jobset_yaml={cluster['k8s']['trainer']['jobset_yaml']!r} with"
        " use_ffi=null."
    )
  if target == "local" and not cluster["local"]["trainer_pathways"]:
    raise ValueError(
        "weight_sync_config.raiden.delta.full_round_interval requires"
        " Raiden FFI; on cluster_config.target='local', set"
        " cluster_config.local.trainer_pathways=true."
    )
  trainer_env = role_env(hp)["trainer"]
  if RAIDEN_DIRECT_DEVICE_BUFFER_ENV in trainer_env:
    direct_buf = trainer_env[RAIDEN_DIRECT_DEVICE_BUFFER_ENV]
    if (
        direct_buf.strip().lower()
        in RAIDEN_DIRECT_DEVICE_BUFFER_TRUTHY_VALUES
    ):
      raise ValueError(
          f"cluster_config.roles.trainer.env.{RAIDEN_DIRECT_DEVICE_BUFFER_ENV}"
          f"={direct_buf!r} cannot be enabled with"
          " weight_sync_config.raiden.delta.full_round_interval set; Raiden"
          " delta D2H FFI does not support direct device buffers."
      )


def _validate_raiden_delta_settings(hp: cli_config.HyperParameters) -> None:
  """Validates `weight_sync_config.raiden.delta` settings."""
  raiden = hp.config_mapping("weight_sync_config")["raiden"]
  delta = raiden["delta"]
  if not isinstance(delta, Mapping):
    raise TypeError(
        "weight_sync_config.raiden.delta must be a mapping, got"
        f" {type(delta).__name__}."
    )
  _validate_unit_fraction(
      "weight_sync_config.raiden.delta.capacity_fraction",
      delta["capacity_fraction"],
      allow_zero=False,
  )
  bf16_fraction = _validate_unit_fraction(
      "weight_sync_config.raiden.delta.bf16_capacity_fraction",
      delta["bf16_capacity_fraction"],
      allow_zero=True,
  )
  interval = delta["full_round_interval"]
  if interval is None:
    if bf16_fraction > 0.0:
      raise ValueError(
          "weight_sync_config.raiden.delta.bf16_capacity_fraction > 0 requires"
          " weight_sync_config.raiden.delta.full_round_interval to be set."
      )
    return
  if not _is_int(interval):
    raise TypeError(
        "weight_sync_config.raiden.delta.full_round_interval must be an int"
        f" or null, got {interval!r}."
    )
  if interval < 1:
    raise ValueError(
        "weight_sync_config.raiden.delta.full_round_interval must be >= 1,"
        f" got {interval}."
    )
  _validate_raiden_maxtext_vllm_setting(
      hp, "weight_sync_config.raiden.delta.full_round_interval"
  )
  use_ffi = raiden["use_ffi"]
  if use_ffi is not None and not use_ffi:
    raise ValueError(
        "weight_sync_config.raiden.delta.full_round_interval requires"
        " Raiden FFI and cannot be used with"
        " weight_sync_config.raiden.use_ffi=false."
    )
  if hp.config["run_mode"] != "eval":
    _validate_raiden_delta_launcher_env(hp, use_ffi=use_ffi)


def initialize(overrides: Sequence[str]) -> DistHyperParameters:
  """Initializes `DistHyperParameters` from overrides only (no program name)."""
  return DistHyperParameters(overrides)


# Top-level keys that name the task a run trains on. `base_dist_config.yaml`
# leaves them empty; each task YAML sets them.
_TASK_KEYS: Final[tuple[str, ...]] = (
    "data_module",
    "env_class_path",
    "agent_class_path",
    "registry_module",
)


def task_config_error(hp: cli_config.HyperParameters) -> str:
  """Returns why the config cannot start a run, or "" when it names a task.

  A run needs the task's dataset (`data_module`), the registered names of its
  environment and agent (`env_class_path`, `agent_class_path`), and the module
  that registers them (`registry_module`). `initialize` does not
  check this: some callers resolve a config without starting a run, e.g.
  `launch.sh stop`.

  Args:
    hp: Resolved configuration.
  """
  missing = [key for key in _TASK_KEYS if not hp.config[key]]
  if not missing:
    return ""
  return (
      f"The config names no task: {', '.join(missing)} must be set. Pass the"
      " task's YAML as override_config_file=<path> (e.g."
      " tunix/examples/rl/math_gsm8k/gsm8k.yaml)."
  )


def validate_task(hp: cli_config.HyperParameters) -> None:
  """Checks that the config names a task (see `task_config_error`).

  Args:
    hp: Resolved configuration.

  Raises:
    ValueError: If a task key is empty.
  """
  error = task_config_error(hp)
  if error:
    raise ValueError(error)


def plain_config(hp: cli_config.HyperParameters) -> dict[str, object]:
  """Returns the resolved config as plain, JSON-serializable containers.

  Args:
    hp: Resolved configuration.

  Returns:
    A deep copy of `hp.config` in which OmegaConf containers (e.g. the
    top-level `reward_functions` list), at any depth, are plain dicts and
    lists, and every mapping key is a string.

  Raises:
    omegaconf.errors.MissingMandatoryValue: If a value is still OmegaConf's
      mandatory `???`.
  """
  return {str(key): _plain(value) for key, value in hp.config.items()}


def _plain(value: object) -> object:
  """Returns a deep copy of `value` with OmegaConf containers made plain."""
  if isinstance(value, (omegaconf.DictConfig, omegaconf.ListConfig)):
    value = omegaconf.OmegaConf.to_container(
        value, resolve=True, throw_on_missing=True
    )
  if isinstance(value, Mapping):
    return {str(key): _plain(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [_plain(item) for item in value]
  return value


def config_fingerprint(hp: cli_config.HyperParameters) -> str:
  """Returns the sha256 hex digest of the resolved config's canonical JSON.

  Two processes have the same fingerprint exactly when they resolved the same
  config, so comparing the nodes' fingerprints shows whether they got the same
  overrides.

  Args:
    hp: Resolved configuration.

  Raises:
    TypeError: If the config holds a value that is not JSON-serializable.
  """
  canonical = json.dumps(
      plain_config(hp), sort_keys=True, separators=(",", ":")
  )
  return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def rollout_cache_params(
    hp: cli_config.HyperParameters,
) -> gcs_cache.RolloutCacheKeyParams:
  """Returns the rollout's compilation-cache key, from the config alone.

  On k8s, the launcher derives the rollout pods' cache URI from it
  (`render_bash_exports`). The rollout node keys its cache with it when it gets
  no URI (e.g. local runs, where `cluster_config.k8s.rollout.tpu_slice` still
  names the slice). Key fields that no config key sets keep their defaults;
  JAX's own cache key still tells apart the programs they change (e.g. through
  `LIBTPU_INIT_ARGS`).

  Args:
    hp: Resolved configuration.
  """
  # TODO(noghabi): Add `float32_logits` and the vLLM quantization to the key
  # once they are schema keys.
  rollout_model = hp.config_mapping("rollout_model_config")
  rollout = hp.config_mapping("rollout_config")
  vllm = hp.config_mapping("vllm_config")
  axes = hp.mesh_axes("rollout_model_config")
  lora_config = rollout_model["lora_config"]
  max_model_len = vllm["max_model_len"]
  return gcs_cache.RolloutCacheKeyParams(
      # TODO(noghabi): Name the local rollout's slice from the local devices or
      # config instead of `cluster_config.k8s.rollout.tpu_slice`.
      tpu_slice=str(
          hp.config_mapping("cluster_config")["k8s"]["rollout"]["tpu_slice"]
      ),
      model_name=str(
          rollout_model["kwargs"]["maxtext_model_name"]
          if rollout_model["model_source"] == "maxtext"
          else (rollout_model["model_name"] or rollout_model["model_id"])
      ),
      sampler=str(hp.config["rollout_engine"]),
      max_prompt_length=int(rollout["max_prompt_length"]),
      max_response_length=int(rollout["total_generation_steps"]),
      vllm_max_model_len=None if max_model_len is None else int(max_model_len),
      mesh_tp=axes["tp"],
      mesh_fsdp=axes["fsdp"],
      mesh_expert=axes["expert"],
      use_lora=bool(lora_config),
      # `cache_fingerprint` hashes the rank only with LoRA.
      lora_rank=int(lora_config["rank"]) if lora_config else 0,
      # In-flight weight updates force prefix caching on, as in
      # `rollout._common_vllm_engine_kwargs`.
      enable_prefix_caching=bool(
          vllm["enable_prefix_caching"]
          or hp.config_mapping("weight_sync_config")["in_flight_weight_updates"]
      ),
      vllm_async_scheduling=bool(vllm["async_scheduling"]),
  )


@dataclasses.dataclass(frozen=True)
class RaidenDeltaConfig:
  """Resolved `weight_sync_config.raiden.delta` settings when delta is on."""

  full_round_interval: int
  capacity_fraction: float
  bf16_capacity_fraction: float


def raiden_delta_config(
    hp: cli_config.HyperParameters,
) -> RaidenDeltaConfig | None:
  """Returns the resolved Raiden delta config, or None when delta is off."""
  delta = hp.config_mapping("weight_sync_config")["raiden"]["delta"]
  interval = delta["full_round_interval"]
  if interval is None:
    return None
  return RaidenDeltaConfig(
      full_round_interval=int(interval),
      capacity_fraction=float(delta["capacity_fraction"]),
      bf16_capacity_fraction=float(delta["bf16_capacity_fraction"]),
  )


def _bash_quote(val: object) -> str:
  if isinstance(val, bool):
    return "true" if val else "false"
  if val is None:
    return "''"
  return shlex.quote(str(val))


def _shell_env_words(env: Mapping[str, str]) -> str:
  """Renders `env` as space-separated `KEY=VALUE` words, each value quoted."""
  return " ".join(f"{name}={shlex.quote(value)}" for name, value in env.items())


# TODO(noghabi): Consider auto-flattening `cluster_config.{local,k8s}` into
# `UPPER_SNAKE_CASE` exports (and mapping only the non-cluster keys by hand),
# which would shrink this list and the drift check in `launch_test.py`.
def render_bash_exports(hp: DistHyperParameters) -> str:
  """Renders cluster/deployment shell exports for `local.sh` and `k8s.sh`."""
  cluster = hp.config_mapping("cluster_config")
  roles = {
      role: cli_config.to_str_dict(cluster["roles"][role])
      for role in PROCESS_ROLES
  }
  memory = {
      role: cli_config.to_str_dict(roles[role]["memory"])
      for role in ("orchestrator", "trainer", "rollout")
  }
  local = cli_config.to_str_dict(cluster["local"])
  k8s = cli_config.to_str_dict(cluster["k8s"])
  jax_cache = cli_config.to_str_dict(k8s["jax_cache"])
  k8s_orchestrator = cli_config.to_str_dict(k8s["orchestrator"])
  k8s_trainer = cli_config.to_str_dict(k8s["trainer"])
  k8s_rollout = cli_config.to_str_dict(k8s["rollout"])
  pathways = cli_config.to_str_dict(cluster["pathways"])
  sidecar = cli_config.to_str_dict(pathways["sidecar"])
  pathways_trainer = cli_config.to_str_dict(pathways["trainer"])
  pathways_rollout = cli_config.to_str_dict(pathways["rollout"])
  proxy_memory = cli_config.to_str_dict(pathways["proxy_memory"])
  rm_memory = cli_config.to_str_dict(pathways["rm_memory"])
  server_memory = cli_config.to_str_dict(pathways["server_memory"])
  sidecar_memory = cli_config.to_str_dict(sidecar["memory"])
  ckpt_gcsfuse = cli_config.to_str_dict(pathways_trainer["checkpoint_gcsfuse"])
  ifrt_threshold = pathways_trainer["ifrt_proxy_large_transfer_threshold_bytes"]
  actor = hp.config_mapping("actor_model_config")
  rollout_model = hp.config_mapping("rollout_model_config")
  ws = hp.config_mapping("weight_sync_config")
  raiden = cli_config.to_str_dict(ws["raiden"])
  otel = hp.config_mapping("otel_config")
  sandbox_k8s = (
      hp.config["kubernetes_config"]
      if isinstance(hp.config["kubernetes_config"], Mapping)
      else {}
  )
  trainer_backend = "maxtext" if actor["model_source"] == "maxtext" else "tunix"
  checkpoint_backend = effective_trainer_checkpoint_backend(hp)
  cluster_targets = hp.cluster_targets
  # The rollout pods' GCS compilation-cache URI, from the config alone and never
  # the launcher's environment: `gcs_cache` reads the settings from this
  # mapping, in its usual order (`rollout_gcs_dir`, then `gcs_dir`, `bucket`).
  rollout_cache_uri: str | None = None
  if not jax_cache["disable"]:
    rollout_cache_uri = gcs_cache.derive_rollout_cache_uri(
        params=rollout_cache_params(hp),
        env={
            "ROLLOUT_JAX_CACHE_GCS_DIR": str(jax_cache["rollout_gcs_dir"]),
            "JAX_CACHE_GCS_DIR": str(jax_cache["gcs_dir"]),
            "JAX_CACHE_BUCKET": str(jax_cache["bucket"]),
        },
    )

  exports: dict[str, object] = {
      "CLUSTER_TARGET": cluster["target"],
      "RUN_MODE": hp.config["run_mode"],
      # Empty when the config names a task (`task_config_error`).
      "TASK_CONFIG_ERROR": task_config_error(hp),
      "EXECUTION_PLACEMENT": cluster_targets.placement.value,
      "TRAINER_FRAMEWORK": cluster_targets.trainer.framework.value,
      "TRAINER_ACCELERATOR": cluster_targets.trainer.accelerator.value,
      "ROLLOUT_FRAMEWORK": cluster_targets.rollout.framework.value,
      "ROLLOUT_ACCELERATOR": cluster_targets.rollout.accelerator.value,
      "INFERENCE_FRAMEWORK": cluster_targets.inference.framework.value,
      "INFERENCE_ACCELERATOR": cluster_targets.inference.accelerator.value,
      "ORCHESTRATOR_MAIN": roles["orchestrator"]["main"],
      "TRAINER_MAIN": roles["trainer"]["main"],
      "ROLLOUT_MAIN": roles["rollout"]["main"],
      "INFERENCE_MAIN": roles["inference"]["main"],
      "ARTIFACT_ROOT": cluster["artifact_root"],
      "RUN_ID": cluster["run_id"],
      "DRY_RUN": cluster["dry_run"],
      "WAIT_TIMEOUT_SECS": local["wait_timeout_secs"],
      "WAIT_POLL_SECS": local["wait_poll_secs"],
      "WAIT_DEBUG_EVERY_POLLS": local["wait_debug_every_polls"],
      "WAIT_LOG_TAIL_LINES": local["wait_log_tail_lines"],
      "RUN_INFERENCE_NODE": cluster["run_inference_node"],
      "ROLLOUT_REPLICAS": cluster["rollout_replicas"],
      "ORCHESTRATOR_PORT": roles["orchestrator"]["port"],
      "TRAINER_PORT": roles["trainer"]["port"],
      "ROLLOUT_PORT": roles["rollout"]["port"],
      "INFERENCE_PORT": roles["inference"]["port"],
      "OTEL_PORT": cluster["ports"]["otel"],
      "OTEL_ENABLE": otel["enable"],
      "OTEL_GOOGLECLOUD": otel["googlecloud"],
      "OTEL_DASHBOARD_ID": otel["dashboard_id"],
      "OTEL_DASHBOARD_PROJECT": otel["dashboard_project"],
      "ACTOR_MAXTEXT_MODEL_NAME": (
          actor["kwargs"]["maxtext_model_name"]
          if actor["model_source"] == "maxtext"
          else ""
      ),
      "ACTOR_MODEL_ID": actor["model_id"],
      "ACTOR_MODEL_DIR": actor["model_download_path"],
      "ACTOR_TRAINER_BACKEND": trainer_backend,
      "ACTOR_MAXTEXT_CKPT_PATH": actor["model_path"],
      "ROLLOUT_MODEL_ID": rollout_model["model_id"],
      "ROLLOUT_MODEL_DIR": rollout_model["model_download_path"],
      "WEIGHT_SYNC_MODE": ws["mode"],
      # Empty when null.
      "WEIGHT_SYNC_RAIDEN_USE_FFI": (
          "" if raiden["use_ffi"] is None else raiden["use_ffi"]
      ),
      "WEIGHT_SYNC_RAIDEN_DATA_NICS": raiden["data_nics"],
      "WEIGHT_SYNC_RAIDEN_BROADCAST_K": raiden["broadcast_k"],
      "WEIGHT_SYNC_RAIDEN_MULTI_NUMA": raiden["multi_numa"],
      "LOCAL_AUTO_DETECT_DEVICES": local["auto_detect_devices"],
      "LOCAL_DOWNLOAD_MODEL_WEIGHTS": local["download_model_weights"],
      "LOCAL_TRAINER_DEVICES": local["trainer_devices"],
      "LOCAL_ROLLOUT_DEVICES": local["rollout_devices"],
      "LOCAL_INFERENCE_DEVICES": local["inference_devices"],
      "LOCAL_TPU_CHIPS_PER_HOST_BOUNDS": local["tpu_chips_per_host_bounds"],
      "LOCAL_TPU_HOST_BOUNDS": local["tpu_host_bounds"],
      "LOCAL_ALLOW_MULTIPLE_LIBTPU_LOAD": local["allow_multiple_libtpu_load"],
      "LOCAL_TRAINER_PATHWAYS": local["trainer_pathways"],
      "LOCAL_JAX_BACKEND_TARGET": local["jax_backend_target"],
      "LOCAL_WORKER_SHUTDOWN_GRACE_SECS": local["worker_shutdown_grace_secs"],
      "LOCAL_TRAINER_SHUTDOWN_GRACE_SECS": local["trainer_shutdown_grace_secs"],
      "LOCAL_FORCE_ARM_SECS": local["force_arm_secs"],
      "K8S_NAMESPACE": k8s["namespace"],
      "K8S_KUEUE_QUEUE_NAME": k8s["kueue_queue_name"],
      "K8S_PREEMPTIBLE": k8s["preemptible"],
      "K8S_PRIORITY_CLASS": k8s["priority_class"],
      "K8S_SERVICE_ACCOUNT": k8s["service_account"],
      "K8S_TERMINATION_GRACE_SECONDS": k8s["termination_grace_seconds"],
      **_trainer_sidecar_exports(hp),
      "K8S_ORCHESTRATOR_ID": k8s["orchestrator_id"],
      "K8S_TRAINER_ID": k8s["trainer_id"],
      "K8S_ROLLOUT_ID": k8s["rollout_id"],
      "K8S_INFERENCE_ID": k8s["inference_id"],
      "K8S_OTEL_ID": k8s["otel_id"],
      "K8S_OTEL_SERVICE_ACCOUNT": k8s["otel_service_account"],
      "K8S_OTEL_KUEUE_QUEUE_NAME": k8s["otel_kueue_queue_name"],
      "K8S_CPU_MACHINE": k8s["cpu_machine"],
      "K8S_CPU_NODEPOOL": k8s["cpu_nodepool"],
      "K8S_CPU_MEMORY": memory["orchestrator"]["request"],
      "K8S_CPU_MEMORY_LIMIT": memory["orchestrator"]["limit"],
      "K8S_GCS_SCRATCH_LOCATION": pathways["gcs_scratch_location"],
      "K8S_ENABLE_PATHWAYS_PERSISTENCE": (
          checkpoint_backend == "pathways_persistence"
      ),
      "K8S_ROLLOUT_ENABLE_PATHWAYS_PERSISTENCE": pathways_rollout[
          "persistence"
      ],
      "K8S_TUNIX_IMAGE": k8s["tunix_image"],
      "K8S_TPU_RESERVATION": k8s["tpu_reservation"],
      "K8S_PATHWAYS_SERVER_IMAGE": pathways["server_image"],
      "K8S_PATHWAYS_PROXY_IMAGE": pathways["proxy_image"],
      "K8S_PATHWAYS_PROXY_MEMORY": proxy_memory["request"],
      "K8S_PATHWAYS_PROXY_MEMORY_LIMIT": proxy_memory["limit"],
      "K8S_PATHWAYS_RM_MEMORY": rm_memory["request"],
      "K8S_PATHWAYS_RM_MEMORY_LIMIT": rm_memory["limit"],
      "K8S_PATHWAYS_SERVER_MEMORY": server_memory["request"],
      "K8S_PATHWAYS_SERVER_MEMORY_LIMIT": server_memory["limit"],
      # Empty when null.
      "K8S_PATHWAYS_IFRT_THRESHOLD_BYTES": (
          "" if ifrt_threshold is None else ifrt_threshold
      ),
      "K8S_PATHWAYS_WORKER_ENV_JSON": pathways_worker_env_json(hp),
      "K8S_PATHWAYS_PROXY_EXTRA_ARGS": pathways["proxy_extra_args"],
      "K8S_PATHWAYS_SIDECAR_IMAGE": sidecar["image"],
      "K8S_PATHWAYS_SIDECAR_MEMORY": sidecar_memory["request"],
      "K8S_PATHWAYS_SIDECAR_MEMORY_LIMIT": sidecar_memory["limit"],
      "K8S_PATHWAYS_SIDECAR_SHM": sidecar["shm"],
      "K8S_PATHWAYS_CKPT_GCSFUSE_BUCKET": ckpt_gcsfuse["bucket"],
      "K8S_PATHWAYS_CKPT_GCSFUSE_MOUNT_PATH": ckpt_gcsfuse["mount_path"],
      "K8S_PATHWAYS_CKPT_GCSFUSE_MOUNT_OPTIONS": ckpt_gcsfuse["mount_options"],
      "K8S_TRAINER_MEMORY": memory["trainer"]["request"],
      "K8S_TRAINER_MEMORY_LIMIT": memory["trainer"]["limit"],
      "K8S_ROLLOUT_MEMORY": memory["rollout"]["request"],
      "K8S_ROLLOUT_MEMORY_LIMIT": memory["rollout"]["limit"],
      "K8S_FAIL_FAST": k8s["fail_fast"],
      "K8S_STARTUP_RETRIES": k8s["startup_retries"],
      "K8S_TEARDOWN_GANG_ON_EXIT": k8s["teardown_gang_on_exit"],
      "K8S_USE_DYNAMIC_SLICING": k8s["use_dynamic_slicing"],
      "K8S_HEAD_NODEPOOL": k8s["head_nodepool"],
      "K8S_HEAD_EXCLUDED_NODEPOOLS": _head_excluded_nodepools(k8s),
      "K8S_ORCHESTRATOR_JOBSET_YAML": k8s_orchestrator["jobset_yaml"],
      "K8S_ORCHESTRATOR_TPU_SLICE": k8s_orchestrator["tpu_slice"],
      "K8S_TRAINER_JOBSET_YAML": k8s_trainer["jobset_yaml"],
      "K8S_TRAINER_TPU_SLICE": k8s_trainer["tpu_slice"],
      "K8S_ROLLOUT_JOBSET_YAML": k8s_rollout["jobset_yaml"],
      "K8S_ROLLOUT_TPU_SLICE": k8s_rollout["tpu_slice"],
      "K8S_JAX_CACHE_DISABLE": jax_cache["disable"],
      "K8S_JAX_CACHE_LOCAL_DIR": jax_cache["local_dir"],
      # Empty without a GCS cache.
      "K8S_JAX_CACHE_ROLLOUT_GCS_DIR": rollout_cache_uri or "",
      "K8S_JAX_CACHE_SAVE": jax_cache["save"],
      **{
          f"ROLE_ENV_{role.upper()}": _shell_env_words(env)
          for role, env in role_env(hp).items()
      },
      "SANDBOX_NAMESPACE": (
          sandbox_k8s["namespace"] if "namespace" in sandbox_k8s else ""
      ),
      "SANDBOX_NODE_SELECTOR_KEY": (
          sandbox_k8s["node_selector_key"]
          if "node_selector_key" in sandbox_k8s
          else ""
      ),
      "SANDBOX_NODE_SELECTOR_VAL": (
          sandbox_k8s["node_selector_val"]
          if "node_selector_val" in sandbox_k8s
          else ""
      ),
      "AUX_ROLLOUT_POOLS": " ".join(rollout_pool_names(hp)),
  }

  lines = [f"export {k}={_bash_quote(v)}" for k, v in exports.items()]
  return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
  """Prints the bash exports for the config given on the command line.

  Args:
    argv: Full command line (`sys.argv` when None): the program name, then the
      overrides.

  Returns:
    The process exit status.

  Raises:
    ValueError: If `argv` is empty or starts with an override instead of the
      program name.
  """
  args = sys.argv if argv is None else argv
  if not args or "=" in args[0]:
    raise ValueError(
        f"argv must start with the program name, got {list(args)!r}."
    )
  rest = list(args[1:])
  pool_name: str | None = None
  if rest and rest[0].startswith("--pool="):
    pool_name = rest.pop(0).removeprefix("--pool=")
  hp = initialize(rest)
  if pool_name is not None:
    hp = pool_view(hp, pool_name)
  sys.stdout.write(render_bash_exports(hp))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
