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

"""CPU orchestrator node shared by every distributed RL task.

The TPU worker nodes in this directory (trainer, rollout, and the optional
reference inference node) host the models. This process registers them with
`ClusterOrchestrator` and runs `StandardRLProgram`, built from the same resolved
config (`resolve_config.DistHyperParameters`) as the workers. With
`run_mode: eval` it runs `EvalProgram` on the rollout workers instead, which
evaluates the weights they serve and needs no trainer.

There is no per-task code here. A task is selected by config keys shared with
the agentic `tunix.cli` path:

* `data_module` / `data_config`: the task records, from
  `create_dataset(**data_config) -> grain.MapDataset` as in `tunix.cli`. The
  record format is specific to this path (`{"prompt", "metadata", "task_name"}`
  with optional `metadata` and `task_name`, not `tunix.cli`'s flat columns);
  see `load_prompt_items`. The module may also define `prompt_items_context`
  to wrap the prompt items for the run; see `PromptItemsContext`.
* `reward_functions` and `agentic_grpo_config.reward_mode`: `reward_fn` scores
  completions with `reward_functions`; `env` uses the environment rewards, plus
  any `reward_functions`.
* `env_class_path` / `agent_class_path` and their kwargs: read by the rollout
  node, which imports `registry_module` to register them.
* `opd_config`: optional on-policy distillation from a frozen teacher server
  (see `build_opd`).

Importing this module has no side effects. `main` pins the control-plane JAX
platform to CPU (unless `JAX_PLATFORMS` is set) before any JAX use.

Run via the distributed runtime, e.g.
  python -m tunix.deployment.runtime.main --discovery_id=... \\
    --process_main=tunix.deployment.nodes.orchestrator.main \\
    override_config_file=<task>.yaml
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import importlib
import logging
import os
import pickle
import signal
import symtable
import threading
import time
import tokenize
from typing import Any, TypeAlias

import grain
import jax
from tunix.cli.utils import data as data_lib
from tunix.deployment.launch import resolve_config
from tunix.deployment.nodes import node_utils
from tunix.deployment.runtime import context as runtime_context
from tunix.rl import rl_program
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import reward_manager
from tunix.rl.common import datatypes
from tunix.rl.common import timeouts
from tunix.rl.distillation import on_policy
from tunix.rl.distillation import teacher
from tunix.rl.distillation import teacher_engines
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import dataset_utils
from tunix.rl.infra.orchestrator import eval_program
from tunix.rl.infra.orchestrator import orchestrator as cluster_orchestrator
from tunix.rl.infra.orchestrator import otel_events
from tunix.rl.weight_sync import weight_sync
from tunix.rl.weight_sync import weight_sync_coordinator
from tunix.sft import metrics_logger as metrics_logger_lib
from tunix.trajectory import store as trajectory_store_lib

# Lower bound for the worker RPC deadline derived from the weight-sync phase
# timeouts when `cluster_config.rpc_timeout_s` is null.
MIN_DERIVED_RPC_TIMEOUT_S = 1800.0

# Keys a `data_module` record may hold (see `load_prompt_items`).
_RECORD_KEYS = frozenset({"prompt", "metadata", "task_name"})
# Episode settings the rollout workers take from their `RolloutConfig`; records
# must not set them.
_RUN_WIDE_METADATA_KEYS = frozenset({"episode_timeout", "overlong_filter"})


def build_grpo_config(
    hp: resolve_config.DistHyperParameters,
) -> algorithm_config.GRPOConfig:
  """Builds `GRPOConfig` from `agentic_grpo_config` and `vllm_config`.

  Every `agentic_grpo_config` key that is a `GRPOConfig` field is forwarded, as
  in `tunix.cli.grpo_main`; the other keys (e.g. `max_turns`,
  `off_policy_steps`) configure the program and the rollout workers. The
  routing-replay encoding comes from the typed `vllm_config` keys shared with
  the rollout node.

  Args:
    hp: Resolved distributed RL configuration.

  Returns:
    The validated `GRPOConfig`.
  """
  init_fields = {
      field.name
      for field in dataclasses.fields(algorithm_config.GRPOConfig)
      if field.init
  }
  grpo = hp.config_mapping("agentic_grpo_config")
  vllm = hp.config_mapping("vllm_config")
  return algorithm_config.GRPOConfig(
      **{key: grpo[key] for key in init_fields & grpo.keys()},
      routed_experts_encode_mode=vllm["routed_experts_encode_mode"],
      routed_experts_num_experts=vllm["routed_experts_num_experts"],
  )


def _num_data_shards(hp: resolve_config.DistHyperParameters) -> int:
  """Returns the trainer's data-parallel shard count, `fsdp * dp * expert`.

  With sequence packing, the batch assembler packs this many rows per batch, so
  an unsharded trainer (e.g. a TP-only mesh) gets one row, as the MaxText
  trainer expects there (`maxtext_utils.build_maxtext_config`).

  Args:
    hp: Resolved distributed RL configuration.
  """
  axes = hp.mesh_axes("actor_model_config")
  return axes["fsdp"] * axes["dp"] * axes["expert"]


def build_batch_config(
    hp: resolve_config.DistHyperParameters, *, pad_id: int, eos_id: int
) -> batch_assembly.BatchConfig:
  """Builds the batch-assembly config (token ids, padding, sequence packing)."""
  rl_train = hp.config_mapping("rl_training_config")
  dist_train = hp.config_mapping("dist_training_config")
  # `create_rollout_config()` needs worker meshes for `rollout_engine=vllm`; the
  # CPU orchestrator only needs the length budgets.
  rollout = hp.config_mapping("rollout_config")
  max_seq_tokens_per_device = rl_train["max_seq_tokens_per_device"]
  max_segments_per_packed_row = rl_train["max_segments_per_packed_row"]
  max_packed_len = (
      int(max_seq_tokens_per_device) if max_seq_tokens_per_device else None
  )
  pack_pad_position, pack_pad_align = resolve_config.resolve_pack_padding(hp)
  segment_alignment_boundary = int(dist_train["segment_alignment_boundary"])
  return batch_assembly.BatchConfig(
      pad_id=pad_id,
      eos_id=eos_id,
      max_prompt_length=int(rollout["max_prompt_length"]),
      max_response_length=int(rollout["total_generation_steps"]),
      max_seq_tokens_per_device=max_packed_len,
      max_segments_per_packed_row=(
          None
          if max_segments_per_packed_row is None
          else int(max_segments_per_packed_row)
      ),
      segment_alignment_boundary=segment_alignment_boundary,
      pack_pad_position=pack_pad_position,
      pack_pad_align=pack_pad_align,
      num_data_shards=_num_data_shards(hp),
      mini_batch_size=int(rl_train["mini_batch_size"]),
      train_micro_batch_size=int(rl_train["train_micro_batch_size"]),
  )


def build_metrics_logging_options(
    hp: resolve_config.DistHyperParameters,
) -> metrics_logger_lib.MetricsLoggerOptions | None:
  """Builds `MetricsLoggerOptions` from `rl_training_config`.

  Uses `obtain_training_config_dict` rather than `create_rl_training_config()`:
  the distributed `train_micro_batch_size` counts trajectories, which
  `RLTrainingConfig` validation does not accept.

  Args:
    hp: Resolved distributed RL configuration.

  Returns:
    The metrics logger options, with the resolved config attached as
    `run_config` (preserving all `backend_kwargs` entries, including `None`
    disable signals); None when `rl_training_config.metrics_logging_options`
    is null, so the program creates no metrics backends and logs no
    trajectories unless `dist_training_config.trajectory_log_dir` is set.
  """
  options = hp.obtain_training_config_dict("rl_training_config")[
      "metrics_logging_options"
  ]
  if options is None:
    return None
  if not isinstance(options, metrics_logger_lib.MetricsLoggerOptions):
    raise TypeError(
        "rl_training_config.metrics_logging_options must be a mapping or"
        f" null, got {options!r}."
    )
  backend_kwargs = metrics_logger_lib.validate_backend_kwargs(
      options.backend_kwargs,
      key_prefix="rl_training_config.metrics_logging_options.backend_kwargs",
      null_label="null",
  )
  return dataclasses.replace(
      options,
      backend_kwargs=backend_kwargs,
      run_config=resolve_config.plain_config(hp),
  )


def build_opd(
    hp: resolve_config.DistHyperParameters,
    student_tokenizer: node_utils.HfTokenizer,
) -> tuple[
    on_policy.OnPolicyDistillationConfig | None,
    dict[str, teacher.TeacherScorer],
]:
  """Builds `StandardRLProgram`'s OPD objective and teacher scorers.

  Args:
    hp: Resolved distributed RL configuration.
    student_tokenizer: The student tokenizer (`node_utils.load_hf_tokenizer`).

  Returns:
    `(opd_config, teacher_scorers)`. Scorers are omitted when OPD is disabled
    or `coefficient == 0`.
  """
  opd = hp.config_mapping("opd_config")
  if not opd["enabled"]:
    return None, {}
  config = on_policy.OnPolicyDistillationConfig(
      coefficient=float(opd["coefficient"]),
      task_reward_coefficient=float(opd["task_reward_coefficient"]),
  )
  if config.coefficient == 0:
    return config, {}
  codec = teacher_engines.get_codec(str(opd["teacher_engine"]))
  teacher_tokenizer = node_utils.load_hf_tokenizer_from_path(
      str(opd["teacher_tokenizer_path"])
  )

  def build_scorer(name: str, teacher_url: str) -> teacher.TeacherScorer:
    client = teacher.TeacherScorerClient(
        teacher_url,
        codec=codec,
        student_tokenizer=student_tokenizer,
        teacher_tokenizer=teacher_tokenizer,
        timeout_seconds=float(opd["timeout_seconds"]),
        max_concurrency=int(opd["max_concurrency"]),
    )
    logging.info(
        "OPD teacher %s=%s (%s).", name, client.teacher_url, codec.name
    )
    return client.score

  logging.info("OPD %s.", config)
  scorers = {
      str(name): build_scorer(str(name), str(teacher_url))
      for name, teacher_url in opd["teacher_urls"].items()
  }
  return config, scorers


def _trajectory_log_dir(hp: resolve_config.DistHyperParameters) -> str | None:
  """Returns the `trajectory_log_dir` argument of `StandardRLProgram`.

  Args:
    hp: Resolved distributed RL configuration.

  Returns:
    "" when `dist_training_config.trajectory_logging` is false, which disables
    trajectory logging. Otherwise `dist_training_config.trajectory_log_dir`, or
    None when it is empty, so the program logs under the metrics
    `<log_dir>/trajectories` (nothing without metrics logging options).
  """
  dist_train = hp.config_mapping("dist_training_config")
  if not dist_train["trajectory_logging"]:
    return ""
  log_dir = str(dist_train["trajectory_log_dir"])
  return log_dir or None


def _weight_sync_mode(
    hp: resolve_config.DistHyperParameters,
) -> weight_sync.WeightSyncMode:
  """Returns `weight_sync_config.mode`."""
  return weight_sync.WeightSyncMode(
      str(hp.config_mapping("weight_sync_config")["mode"])
  )


def resolve_weight_sync_timeouts(
    hp: resolve_config.DistHyperParameters,
) -> tuple[weight_sync_coordinator.PhaseTimeouts, float]:
  """Derives weight-sync phase timeouts and the worker RPC deadline.

  The rollout drain window scales with `agentic_grpo_config.episode_timeout`.
  A null `cluster_config.rpc_timeout_s` is derived from the longest RPC-backed
  phase (at least `MIN_DERIVED_RPC_TIMEOUT_S`); an explicit value must cover it.

  Args:
    hp: Resolved distributed RL configuration.

  Returns:
    `(phase_timeouts, rpc_timeout_s)`.
  """
  episode_timeout = hp.config_mapping("agentic_grpo_config")["episode_timeout"]
  phase_timeouts = weight_sync_coordinator.PhaseTimeouts.for_drain_timeout(
      timeouts.drain_timeout_for(episode_timeout)
  )
  min_rpc_s = phase_timeouts.max_rpc_phase_s()
  raw_rpc = hp.config_mapping("cluster_config")["rpc_timeout_s"]
  if raw_rpc is None:
    return phase_timeouts, max(MIN_DERIVED_RPC_TIMEOUT_S, min_rpc_s)
  rpc_timeout_s = timeouts.validate_positive_finite(
      raw_rpc, "cluster_config.rpc_timeout_s"
  )
  if rpc_timeout_s < min_rpc_s:
    raise ValueError(
        f"cluster_config.rpc_timeout_s ({rpc_timeout_s}) must be >="
        f" weight_sync_timeouts.max_rpc_phase_s() ({min_rpc_s})."
    )
  return phase_timeouts, rpc_timeout_s


def load_task_records(
    hp: resolve_config.DistHyperParameters,
    data_config: Mapping[str, Any],
) -> grain.MapDataset[dict[str, object]]:
  """Loads the task records from `data_module` as rollout prompt items.

  `data_module` provides `create_dataset(**data_config) -> grain.MapDataset`, as
  in the agentic `tunix.cli` path. Each record is a mapping with a `prompt`, an
  optional `metadata`, and an optional `task_name`; other keys are rejected
  instead of being dropped by `DistributedRLEngine`. Reward functions get their
  inputs from `metadata`, the environment its settings from
  `metadata.env_config`, and the agent from `metadata.agent_config`.
  Environments build the model's first turn from `metadata.env_config`, so
  `prompt` only fills `RolloutRequest.prompt` (`""` is fine).

  The dataset and its first record are checked here, so a missing module or a
  malformed dataset fails before the orchestrator waits for workers.

  Args:
    hp: Resolved distributed RL configuration.
    data_config: Keyword arguments of `create_dataset`, a config section
      (`HyperParameters.config_mapping`).

  Returns:
    The prompt items, one per task record.

  Raises:
    ValueError: If `data_module` is empty, `task_name` is whitespace-only or
      empty when records omit `task_name`, the dataset is empty, or its first
      record is malformed (including an empty or whitespace-only `task_name`).
    TypeError: If `create_dataset` does not return a `grain.MapDataset`, or the
      first record, its `metadata`, or its `task_name` has an invalid type.
  """
  data_module = str(hp.config["data_module"])
  if not data_module:
    raise ValueError(
        "data_module must name the task's dataset module, which provides"
        " create_dataset(**data_config) -> grain.MapDataset."
    )
  default_task_name = str(hp.config["task_name"])
  if default_task_name and not default_task_name.strip():
    raise ValueError("task_name must be non-empty.")
  dataset = data_lib.get_dataset_from_module(data_module, **data_config)
  if not isinstance(dataset, grain.MapDataset):
    raise TypeError(
        f"data_module {data_module!r} returned a {type(dataset).__name__};"
        " create_dataset must return a grain.MapDataset."
    )
  if not len(dataset):
    raise ValueError(f"data_module {data_module!r} returned an empty dataset.")
  logging.info("Loaded %d task records from %s.", len(dataset), data_module)
  max_turns = int(hp.config_mapping("agentic_grpo_config")["max_turns"])

  # TODO(noghabi): Unify the rollout env construction
  # (`RolloutManager`: `env_cls(**metadata["env_config"])`) with the agentic
  # learner's (`AgenticRLLearner`: `env_class(single_example, **env_kwargs)`) so
  # `tunix.cli` data modules work unchanged, and drop `prompt` from records if
  # `RolloutRequest.prompt` stays unused. Also have `StandardRLProgram` stamp
  # `max_turns` (from `agentic_grpo_config.max_turns`), so prompt items carry
  # only task data.
  def to_prompt_item(record: object) -> dict[str, object]:
    if not isinstance(record, Mapping):
      raise TypeError(
          f"Dataset records must be mappings, got {type(record).__name__}."
      )
    unexpected = sorted(set(record) - _RECORD_KEYS)
    if unexpected:
      raise ValueError(
          f"Dataset record has unexpected keys {unexpected}; a record holds"
          " only 'prompt', 'metadata', and optional 'task_name'. Put reward"
          " function inputs in 'metadata' and environment settings in"
          " 'metadata.env_config'."
      )
    if "prompt" not in record:
      raise ValueError("Dataset record has no 'prompt'.")
    metadata = record["metadata"] if "metadata" in record else {}
    if not isinstance(metadata, Mapping):
      raise TypeError(
          "Dataset record 'metadata' must be a mapping, got"
          f" {type(metadata).__name__}."
      )
    run_wide = sorted(_RUN_WIDE_METADATA_KEYS & set(metadata))
    if run_wide:
      raise ValueError(
          f"Dataset record metadata sets {run_wide}, which come from the run"
          " configuration."
      )
    if "task_name" in record:
      task_name = record["task_name"]
      if not isinstance(task_name, str):
        raise TypeError(
            "Dataset record 'task_name' must be a str, got"
            f" {type(task_name).__name__}."
        )
      if not task_name.strip():
        raise ValueError("Dataset record 'task_name' must be non-empty.")
    elif default_task_name:
      task_name = default_task_name
    else:
      raise ValueError(
          "task_name must be non-empty when dataset records do not set"
          " 'task_name'."
      )
    return {
        "prompt": record["prompt"],
        "task_name": task_name,
        "max_turns": max_turns,
        "metadata": dict(metadata),
    }

  prompt_items = dataset.map(to_prompt_item)
  _ = prompt_items[0]  # Checks the record format before the run starts.
  return prompt_items


def load_prompt_items(
    hp: resolve_config.DistHyperParameters,
) -> grain.MapDataset[dict[str, object]]:
  """Loads the training prompt items: the task records, repeated endlessly.

  An upstream `shuffle` reshuffles each epoch. `StandardRLProgram` stops
  dispatching after `max_steps` and stamps each item's `prompt_id` and
  `max_response_length`.

  Args:
    hp: Resolved distributed RL configuration.

  Returns:
    The prompt items of `data_config` (see `load_task_records`), repeated
    indefinitely.
  """
  return load_task_records(hp, hp.config_mapping("data_config")).repeat()


def load_eval_prompt_items(
    hp: resolve_config.DistHyperParameters,
) -> grain.MapDataset[dict[str, object]]:
  """Loads the evaluation prompt items: one pass over the evaluation dataset.

  Args:
    hp: Resolved distributed RL configuration.

  Returns:
    The prompt items of `data_config` with `eval_config.data_config` merged
    over it (see `load_task_records`).
  """
  return load_task_records(
      hp,
      {
          **hp.config_mapping("data_config"),
          **hp.config_mapping("eval_config")["data_config"],
      },
  )


# Optional `prompt_items_context(hp, prompt_items)` that a task's dotted-module
# `data_module` defines next to `create_dataset` to wrap the prompt items for
# the run, e.g. to prepare per-task resources for upcoming batches and release
# them when the run ends (defining it in a `.py` file path raises `ValueError`).
# It returns a context manager that yields either the prompt items directly or
# a `dataset_utils.PromptItemsScope` pairing the items with an
# `on_prompt_finished` completion callback; `main` enters it around the
# program, and it exits after the program closes and before the cluster
# teardown. It must not install signal handlers:
# `managed_cluster_teardown` owns SIGTERM and unwinds it on abort.
PromptItemsContext: TypeAlias = Callable[
    [resolve_config.DistHyperParameters, grain.MapDataset[dict[str, object]]],
    contextlib.AbstractContextManager[
        Iterable[dict[str, object]]
        | dataset_utils.PromptItemsScope[dict[str, object]]
    ],
]


def load_prompt_items_context(
    hp: resolve_config.DistHyperParameters,
) -> PromptItemsContext | None:
  """Returns `data_module`'s `prompt_items_context`, or None if it has none."""
  data_module = str(hp.config["data_module"])
  module_name = data_module
  if (
      not module_name.endswith(".py")
      and "(" in module_name
      and ":" in module_name
  ):
    module_name, _ = module_name.rsplit("(", 1)
  if not module_name.endswith(".py") and ":" in module_name:
    module_name, _ = module_name.rsplit(":", 1)
  if module_name.endswith(".py"):
    with tokenize.open(module_name) as f:
      table = symtable.symtable(f.read(), module_name, "exec")
    if "prompt_items_context" in table.get_identifiers():
      symbol = table.lookup("prompt_items_context")
      if symbol.is_assigned() or symbol.is_imported():
        raise ValueError(
            f"data_module {data_module!r} defines prompt_items_context in a .py"
            " file; pass a dotted Python module name instead."
        )
    return None
  # Already imported by `load_prompt_items`, so this returns the same module.
  module = importlib.import_module(module_name)
  if not hasattr(module, "prompt_items_context"):
    return None
  context = module.prompt_items_context
  if not callable(context):
    raise TypeError(
        f"data_module {data_module!r} defines prompt_items_context as a"
        f" {type(context).__name__}, which is not callable."
    )
  logging.info(
      "Wrapping the prompt items with %s.prompt_items_context.",
      module.__name__,
  )
  return context


def required_workers(
    hp: resolve_config.DistHyperParameters,
) -> dict[datatypes.Role | str, int]:
  """Returns the minimum number of workers per role to wait for at startup.

  The rollout count is `cluster_config.startup_min_rollout_replicas` when set,
  or `cluster_config.rollout_replicas` otherwise (one on `target: local`). Any
  remaining rollout replicas register in the background after startup begins.
  The reference inference worker is only needed for a KL penalty
  (`agentic_grpo_config.beta != 0`). An evaluation (`run_mode: eval`) needs
  rollout workers only.

  Args:
    hp: Resolved distributed RL configuration.

  Returns:
    The minimum worker count per role.
  """
  cluster = hp.config_mapping("cluster_config")
  beta = float(hp.config_mapping("agentic_grpo_config")["beta"])
  if hp.config["run_mode"] == "eval":
    num_actors = num_references = 0
  else:
    num_actors = 1
    num_references = 1 if beta != 0.0 else 0
  return {
      datatypes.Role.ACTOR: num_actors,
      datatypes.Role.ROLLOUT: resolve_config.startup_rollout_replicas(cluster),
      datatypes.Role.REFERENCE: num_references,
  }


def create_cluster(
    hp: resolve_config.DistHyperParameters,
    *,
    weight_sync_timeouts: weight_sync_coordinator.PhaseTimeouts,
) -> cluster_orchestrator.ClusterOrchestrator:
  """Creates the `ClusterOrchestrator`; the workers register in `run_program`."""
  ft = hp.config_mapping("cluster_config")["fault_tolerance"]
  raiden = hp.config_mapping("weight_sync_config")["raiden"]
  delta_cfg = resolve_config.raiden_delta_config(hp)
  budget = ft["poll_retry_budget_s"]
  min_workers = ft["min_active_rollout_workers"]
  return cluster_orchestrator.ClusterOrchestrator(
      weight_sync_mode=_weight_sync_mode(hp).value,
      trajectory_store_config=node_utils.trajectory_store_config(hp),
      weight_sync_timeouts=weight_sync_timeouts,
      fault_tolerance_config=datatypes.FaultToleranceConfig(
          enabled=bool(ft["enabled"]),
          max_task_retries=int(ft["max_task_retries"]),
          poll_retry_budget_s=None if budget is None else float(budget),
          min_active_rollout_workers=(
              None if not min_workers else int(min_workers)
          ),
          min_active_rollout_grace_s=float(ft["min_active_rollout_grace_s"]),
      ),
      weight_sync_auto_h2d=bool(raiden["auto_h2d"]),
      weight_sync_delta_full_round_interval=(
          None if delta_cfg is None else delta_cfg.full_round_interval
      ),
      weight_sync_align_trainer_sharding=bool(
          raiden["align_trainer_sharding_to_rollout"]
      ),
  )


# How often `wait_for_workers` checks for a rejected worker while it waits for
# the required ones.
_REGISTRATION_POLL_S = 1.0


def _check_worker_config(
    hostname: str, metadata: bytes, config_sha256: str
) -> None:
  """Rejects a registering worker that resolved a different config.

  Args:
    hostname: The worker's discovered hostname.
    metadata: The worker's pickled registration metadata (`serve_worker`).
    config_sha256: The orchestrator's config fingerprint.

  Raises:
    ValueError: If the worker sent no fingerprint, or a different one.
  """
  # The pickled metadata `node_utils.serve_worker` registers, which
  # `WorkerRegistry.register_from_hostname` unpickles as well.
  md = pickle.loads(metadata)  # pylint: disable=g-unsafe-pickle-load
  worker = f"{md['service_type']} worker {md['worker_id']!r} at {hostname}"
  key = node_utils.CONFIG_SHA256_METADATA_KEY
  if key not in md:
    raise ValueError(f"The {worker} registered without a {key}.")
  if md[key] != config_sha256:
    raise ValueError(
        f"The {worker} resolved a different config than the orchestrator"
        f" ({key} {md[key]} vs {config_sha256}). Every process of a run must"
        " get the same config arguments; compare their"
        f" {node_utils.RESOLVED_CONFIG_LOG_MARKER} log lines."
    )


def wait_for_workers(
    hp: resolve_config.DistHyperParameters,
    cluster: cluster_orchestrator.ClusterOrchestrator,
    discovery: runtime_context.DiscoveryContext,
    *,
    rpc_timeout_s: float,
    config_sha256: str,
    min_workers: Mapping[datatypes.Role | str, int] | None = None,
) -> None:
  """Registers workers through `discovery` until `min_workers` are up.

  A worker whose config fingerprint differs from `config_sha256` is rejected:
  its registration fails, and while this waits, so does the wait. A worker
  that joins later is rejected the same way.

  Args:
    hp: Resolved distributed RL configuration.
    cluster: Cluster orchestrator to register the workers with.
    discovery: Discovery API the workers register through.
    rpc_timeout_s: Deadline for worker RPCs.
    config_sha256: The orchestrator's config fingerprint
      (`node_utils.log_resolved_config`); every worker must match it.
    min_workers: Workers per role to wait for; `required_workers(hp)` if None.

  Raises:
    ValueError: If a worker resolved a different config.
    TimeoutError: If `min_workers` do not register within
      `cluster_config.init_timeout_s`.
  """
  rejected: list[ValueError] = []

  def register(hostname: str, port: int, metadata: bytes) -> None:
    try:
      _check_worker_config(hostname, metadata, config_sha256)
    except ValueError as e:
      # Discovery runs this on its own thread and fails the worker's
      # registration with the error; the wait below raises the first one here.
      # The callback outlives the wait, so later rejections are only logged.
      logging.warning("Rejected a worker registration: %s", e)
      if not rejected:
        rejected.append(e)
      raise
    cluster.registry.register_from_hostname(
        hostname, port, metadata, rpc_timeout_s=rpc_timeout_s
    )

  discovery.on_register(register)
  if min_workers is None:
    min_workers = required_workers(hp)
  init_timeout_s = hp.config_mapping("cluster_config")["init_timeout_s"]
  deadline = (
      None
      if init_timeout_s is None
      else time.monotonic() + float(init_timeout_s)
  )
  logging.info("Waiting for workers to register: %s", min_workers)
  while not rejected:
    poll_s = _REGISTRATION_POLL_S
    if deadline is not None:
      poll_s = max(0.0, min(poll_s, deadline - time.monotonic()))
    try:
      cluster.registry.wait_for_workers(min_workers=min_workers, timeout=poll_s)
      break
    except TimeoutError as e:
      if rejected:
        # A worker was rejected while this poll waited; raise that, even when
        # the deadline has passed too.
        break
      if deadline is not None and time.monotonic() >= deadline:
        # `e` only reports the last poll's timeout, so count the registered
        # workers here.
        registered = {
            role: len(cluster.registry.infos(role)) for role in min_workers
        }
        raise TimeoutError(
            "Workers did not register within"
            f" cluster_config.init_timeout_s={init_timeout_s}s. Required:"
            f" {min_workers}, registered: {registered}."
        ) from e
  if rejected:
    raise rejected[0]
  cluster_cfg = hp.config_mapping("cluster_config")
  grace_s = float(cluster_cfg["startup_registration_grace_s"])
  target_rollouts = int(cluster_cfg["rollout_replicas"])
  if (
      grace_s > 0.0
      and datatypes.Role.ROLLOUT in min_workers
      and len(cluster.registry.infos(datatypes.Role.ROLLOUT)) < target_rollouts
  ):
    full_workers = {**min_workers, datatypes.Role.ROLLOUT: target_rollouts}
    grace_deadline = time.monotonic() + grace_s
    if deadline is not None:
      grace_deadline = min(grace_deadline, deadline)
    logging.info(
        "Minimum rollout quorum reached (%d/%d); waiting up to %.1fs grace"
        " window for remaining rollout replicas.",
        len(cluster.registry.infos(datatypes.Role.ROLLOUT)),
        target_rollouts,
        max(0.0, grace_deadline - time.monotonic()),
    )
    while not rejected:
      remaining = grace_deadline - time.monotonic()
      if remaining <= 0.0:
        break
      try:
        cluster.registry.wait_for_workers(
            min_workers=full_workers,
            timeout=min(_REGISTRATION_POLL_S, remaining),
        )
        break
      except TimeoutError:
        continue
    if rejected:
      raise rejected[0]
  logging.info("Registered workers: %s", cluster.registry.infos())


@contextlib.contextmanager
def _keeping_signal_handlers() -> Iterator[None]:
  """Restores the SIGINT, SIGTERM and SIGHUP handlers on exit.

  The programs create an `AsyncTrajectoryLogger`, whose `__init__` installs its
  own `SIG_DFL`+`os.kill` handlers for those signals on the main thread. The
  active handlers must stay: `managed_cluster_teardown` owns SIGTERM, and
  `run_program` flushes `program.close()` on unwind.

  Yields:
    None.
  """
  signals = (
      (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
      if threading.current_thread() is threading.main_thread()
      else ()
  )
  saved_handlers = [(sig, signal.getsignal(sig)) for sig in signals]
  try:
    yield
  finally:
    for sig, handler in saved_handlers:
      signal.signal(sig, signal.SIG_DFL if handler is None else handler)


def build_program(
    hp: resolve_config.DistHyperParameters,
    *,
    algo_config: algorithm_config.AlgorithmConfig,
    reward_fns: Sequence[reward_manager.RewardFn],
    pad_id: int,
    eos_id: int,
    prompt_items: Iterable[dict[str, object]],
    trajectory_store: trajectory_store_lib.TrajectoryStore | None,
    metrics_logging_options: metrics_logger_lib.MetricsLoggerOptions | None,
    opd_config: on_policy.OnPolicyDistillationConfig | None = None,
    teacher_scorers: Mapping[str, teacher.TeacherScorer] | None = None,
    on_prompt_finished: Callable[[int], None] | None = None,
) -> rl_program.StandardRLProgram:
  """Builds the `StandardRLProgram` from the configuration.

  Args:
    hp: Resolved distributed RL configuration.
    algo_config: Algorithm configuration (see `build_grpo_config`).
    reward_fns: Orchestrator-side reward functions (`reward_functions`).
    pad_id: Tokenizer padding id for batch assembly.
    eos_id: Tokenizer end-of-sequence id for the trainer loss and actor
      re-scoring.
    prompt_items: Prompt items to dispatch (see `load_prompt_items` and
      `PromptItemsContext`).
    trajectory_store: The cluster's trajectory store, if enabled.
    metrics_logging_options: Metrics logging (see
      `build_metrics_logging_options`), or None to log no metrics.
    opd_config: On-policy distillation objective (see `build_opd`), or None.
    teacher_scorers: OPD teacher scorers by name (see `build_opd`), or None.
      `"default"` scores prompts that name no teacher.
    on_prompt_finished: Optional callback invoked with a prompt's 0-based
      dataset index when its lifecycle completes (skipped, filtered, or scored).

  Returns:
    The RL program.
  """
  grpo = hp.config_mapping("agentic_grpo_config")
  raw_max_span = grpo["max_version_span"]
  max_version_span = int(raw_max_span) if raw_max_span is not None else None
  raw_first_stagger = grpo["initial_dispatch_first_stagger_s"]
  first_stagger_s = (
      float(raw_first_stagger) if raw_first_stagger is not None else None
  )
  with _keeping_signal_handlers():
    return rl_program.StandardRLProgram(
        algo_config=algo_config,
        dataset=prompt_items,
        max_steps=int(hp.config_mapping("rl_training_config")["max_steps"]),
        reward_fns=reward_fns,
        rollout_temperature=float(
            hp.config_mapping("rollout_config")["temperature"]
        ),
        rollout_returns_routed_experts=bool(
            hp.config_mapping("vllm_config")["return_routed_experts"]
        ),
        batch_size=int(hp.config["batch_size"]),
        batch_config=build_batch_config(hp, pad_id=pad_id, eos_id=eos_id),
        metrics_logging_options=metrics_logging_options,
        trajectory_log_dir=_trajectory_log_dir(hp),
        trajectory_store=trajectory_store,
        max_staleness=int(grpo["off_policy_steps"]),
        max_version_span=max_version_span,
        initial_dispatch_stagger_s=float(grpo["initial_dispatch_stagger_s"]),
        initial_dispatch_first_stagger_s=first_stagger_s,
        group_order=rl_program.GroupOrder(str(grpo["trajectory_group_order"])),
        sync_weights=_weight_sync_mode(hp) != weight_sync.WeightSyncMode.NONE,
        overlap_trainer_with_weight_sync=bool(
            hp.config_mapping("dist_training_config")[
                "overlap_trainer_with_weight_sync"
            ]
        ),
        precompile_trainer=bool(
            hp.config_mapping("dist_training_config")["precompile_trainer"]
        ),
        opd_config=opd_config,
        teacher_scorers=teacher_scorers,
        on_prompt_finished=on_prompt_finished,
    )


def _eval_trajectory_log_dir(
    hp: resolve_config.DistHyperParameters,
    metrics_logging_options: metrics_logger_lib.MetricsLoggerOptions | None,
) -> str:
  """Returns where an evaluation logs its attempts, or "" for nowhere.

  The `eval` subdirectory of the directory training logs its trajectories to
  (see `_trajectory_log_dir`), so the two never mix.

  Args:
    hp: Resolved distributed RL configuration.
    metrics_logging_options: Metrics logging, or None when no metrics are
      logged.
  """
  log_dir = _trajectory_log_dir(hp)
  if log_dir is None:
    if metrics_logging_options is None or not metrics_logging_options.log_dir:
      return ""
    log_dir = os.path.join(metrics_logging_options.log_dir, "trajectories")
  return os.path.join(log_dir, "eval") if log_dir else ""


def build_eval_program(
    hp: resolve_config.DistHyperParameters,
    *,
    reward_fns: Sequence[reward_manager.RewardFn],
    prompt_items: Iterable[dict[str, object]],
    metrics_logging_options: metrics_logger_lib.MetricsLoggerOptions | None,
    on_prompt_finished: Callable[[int], None] | None = None,
) -> eval_program.EvalProgram:
  """Builds the `EvalProgram` from the configuration.

  Evaluation shares the training settings except those in `eval_config`. As
  in training, `agentic_grpo_config.max_concurrency` limits each rollout
  worker, so that many attempts per worker are in flight at a time. The
  result is logged at `eval_config.checkpoint_step`, the step of the
  checkpoint the rollout workers loaded, or at step 0 without a checkpoint.

  Args:
    hp: Resolved distributed RL configuration.
    reward_fns: Orchestrator-side reward functions (`reward_functions`).
    prompt_items: The evaluation prompt items (see `load_eval_prompt_items` and
      `PromptItemsContext`).
    metrics_logging_options: Metrics logging (see
      `build_metrics_logging_options`), or None to log no metrics.
    on_prompt_finished: Optional callback invoked with a prompt's 0-based
      dataset index once all its evaluation attempts complete and are scored.

  Returns:
    The evaluation program.
  """
  eval_config = hp.config_mapping("eval_config")
  grpo = hp.config_mapping("agentic_grpo_config")
  attempts = int(eval_config["attempts_per_prompt"])
  checkpoint_step = eval_config["checkpoint_step"]
  with _keeping_signal_handlers():
    return eval_program.EvalProgram(
        prompt_items=prompt_items,
        config=eval_program.EvalConfig(
            attempts_per_prompt=attempts,
            max_in_flight_attempts=int(grpo["max_concurrency"])
            * int(hp.config_mapping("cluster_config")["rollout_replicas"]),
            max_response_length=int(
                hp.config_mapping("rollout_config")["total_generation_steps"]
            ),
        ),
        # Only the reward mode applies to an evaluation; the GRPO settings
        # (and `GRPOConfig`'s group size of at least 2) do not.
        algo_config=algorithm_config.AlgorithmConfig(
            reward_mode=str(grpo["reward_mode"]),
            num_generations=attempts,
        ),
        reward_fns=reward_fns,
        step=0 if checkpoint_step is None else int(checkpoint_step),
        fail_on_failed_attempts=bool(eval_config["fail_on_failed_attempts"]),
        metrics_logging_options=metrics_logging_options,
        trajectory_log_dir=_eval_trajectory_log_dir(
            hp, metrics_logging_options
        ),
        on_prompt_finished=on_prompt_finished,
    )


def run_program(
    hp: resolve_config.DistHyperParameters,
    cluster: cluster_orchestrator.ClusterOrchestrator,
    program: rl_program.RLProgram,
    *,
    discovery: runtime_context.DiscoveryContext,
    rpc_timeout_s: float,
    config_sha256: str,
) -> rl_program.RLStepResult | None:
  """Waits for the workers, brings them up, and runs `program`.

  Always closes `program`; the caller tears the cluster down
  (`managed_cluster_teardown`).

  Args:
    hp: Resolved distributed RL configuration.
    cluster: Cluster orchestrator to run on.
    program: The program to run: training or evaluation.
    discovery: Discovery API the workers register through.
    rpc_timeout_s: Deadline for worker RPCs.
    config_sha256: The orchestrator's config fingerprint (see
      `wait_for_workers`).

  Returns:
    The final step result, or None when no step completed.
  """
  try:
    wait_for_workers(
        hp,
        cluster,
        discovery,
        rpc_timeout_s=rpc_timeout_s,
        config_sha256=config_sha256,
    )
    logging.info("Bringing up remote workers...")
    cluster.bring_up_workers(
        dummy_data=None,
        trainer_setup=program.trainer_setup(),
    )
    logging.info(
        "Workers ready: %s. Running %s...",
        [info.worker_id for info in cluster.registry.infos()],
        type(program).__name__,
    )
    # The program stops by itself (`StandardRLProgram` after its `max_steps`);
    # `run` takes no step count.
    cluster.run(program=program, bring_up=False)
  except BaseException:
    logging.exception("The orchestrator run failed.")
    raise
  finally:
    program.close()
  return program.last_step_result


def _last_step(program: rl_program.RLProgram | None) -> int | None:
  if program is None or program.last_step_result is None:
    return None
  return program.last_step_result.step


def _pin_control_plane_to_cpu() -> None:
  """Defaults the control-plane JAX platform to CPU.

  The orchestrator's imports still load JAX transitively (e.g. through
  `tunix.rl.algo.algo_core`). On `cluster_config.target: local` it shares the
  host with the trainer and rollout nodes, so an unpinned JAX would claim the
  TPUs those nodes own.

  JAX reads `JAX_PLATFORMS` when it is imported, so an explicitly set value is
  already in `jax.config` and is kept. Must run before any JAX backend use.
  """
  # TODO(noghabi): Remove the orchestrator's JAX dependency (NumPy advantages,
  # no JAX-importing modules on the control plane), then drop this pin.
  if not jax.config.jax_platforms:
    jax.config.update("jax_platforms", "cpu")


@node_utils.flush_otel_on_exit
def main(
    argv: list[str], context: runtime_context.ProcessContext | None = None
) -> None:
  """Runs the orchestrator for the configured task: training or evaluation.

  Args:
    argv: `override_config_file=...` and `section.key=value` overrides.
    context: Runtime process context providing the discovery API.
  """
  _pin_control_plane_to_cpu()
  discovery = node_utils.require_discovery_context(context).ipc.discovery
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - [Orchestrator] %(message)s",
      force=True,
  )
  hp = resolve_config.initialize(argv)
  resolve_config.validate_task(hp)
  if hp.config_mapping("cluster_config")["debug"]:
    # Enables debug logging, including full sampler responses.
    logging.getLogger().setLevel(logging.DEBUG)
  config_sha256 = node_utils.log_resolved_config(hp, "orchestrator")
  logging.info("Control-plane JAX backend: %s", jax.default_backend())

  # Everything that can fail on the config runs before waiting for the
  # workers: the checks that need no download first, then the dataset, its
  # context and the tokenizer, then the program itself.
  weight_sync_timeouts, rpc_timeout_s = resolve_weight_sync_timeouts(hp)
  evaluating = hp.config["run_mode"] == "eval"
  algo_config = build_grpo_config(hp)
  reward_fns = hp.obtain_reward_fn()
  node_utils.setup_otel_metrics(hp, "orchestrator", worker_id_str=None)
  run_id = str(hp.config_mapping("cluster_config")["run_id"]).strip()
  task_name = str(hp.config["task_name"]).strip()
  program: rl_program.RLProgram | None = None
  result: rl_program.RLStepResult | None = None
  with (
      otel_events.OrchestratorEventLogger(
          mode="eval" if evaluating else "train"
      ).track_run(
          run_id=run_id,
          task_name=task_name,
          final_step_fn=lambda: _last_step(program),
      ),
      cluster_orchestrator.sigterm_raises_system_exit(),
  ):
    metrics_logging_options = build_metrics_logging_options(hp)
    prompt_items = (
        load_eval_prompt_items(hp) if evaluating else load_prompt_items(hp)
    )
    prompt_items_context = load_prompt_items_context(hp)
    tokenizer = node_utils.load_hf_tokenizer(hp)
    pad_id, eos_id = node_utils.pad_and_eos_ids(tokenizer)
    opd_config, teacher_scorers = build_opd(hp, tokenizer)

    cluster = create_cluster(hp, weight_sync_timeouts=weight_sync_timeouts)
    stop_workers_on_exit = bool(
        hp.config_mapping("cluster_config")["stop_workers_on_exit"]
    )
    with cluster_orchestrator.managed_cluster_teardown(
        cluster, stop_workers_on_exit=stop_workers_on_exit
    ):
      # Exits after `run_program` closes the program, before the teardown.
      with (
          contextlib.nullcontext(prompt_items)
          if prompt_items_context is None
          else prompt_items_context(hp, prompt_items)
      ) as yielded:
        if isinstance(yielded, dataset_utils.PromptItemsScope):
          items = yielded.items
          on_prompt_finished = yielded.on_prompt_finished
        else:
          items = yielded
          on_prompt_finished = None
        if evaluating:
          program = build_eval_program(
              hp,
              reward_fns=reward_fns,
              prompt_items=items,
              metrics_logging_options=metrics_logging_options,
              on_prompt_finished=on_prompt_finished,
          )
        else:
          program = build_program(
              hp,
              algo_config=algo_config,
              reward_fns=reward_fns,
              pad_id=pad_id,
              eos_id=eos_id,
              prompt_items=items,
              trajectory_store=cluster.trajectory_store,
              metrics_logging_options=metrics_logging_options,
              opd_config=opd_config,
              teacher_scorers=teacher_scorers,
              on_prompt_finished=on_prompt_finished,
          )
        result = run_program(
            hp,
            cluster,
            program,
            discovery=discovery,
            rpc_timeout_s=rpc_timeout_s,
            config_sha256=config_sha256,
        )

  if evaluating:
    # `EvalProgram` logged its result.
    return
  if result is None:
    logging.info("=== GRPO run finished without a completed step ===")
    return
  logging.info(
      "=== GRPO run finished ===\n"
      "  Final step: %d\n"
      "  Final policy version: %d\n"
      "  Rollouts in final step: %d\n"
      "  Microbatches in final step: %d\n"
      "  Final reward: mean=%.4f std=%.4f",
      result.step,
      result.policy_version,
      result.num_rollouts,
      result.num_microbatches,
      result.reward_mean,
      result.reward_std,
  )
