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

"""ICI-specific launch, config validation, and device-selection helpers.

Centralizes all ICI launch wiring so existing launch nodes (`trainer.py`,
`rollout.py`, `orchestrator.py`, `resolve_config.py`) can import this module at
top level while keeping heavy ICI transport/delegate/adapter imports lazy until
ICI mode is actually enabled.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
import math
import os
from typing import Any

from tunix.cli import config as cli_config
from tunix.common import datatypes as common_datatypes
from tunix.dist_rl.common import execution_target


def is_ici_mode(hp: cli_config.HyperParameters) -> bool:
  """Returns whether `weight_sync_config.mode` is `'ici'`."""
  return (
      hp.config_mapping("weight_sync_config")["mode"]
      == common_datatypes.WeightSyncMode.ICI.value
  )


def ici_chunk_bytes(hp: cli_config.HyperParameters) -> int:
  """Returns `weight_sync_config.ici_chunk_gb` converted to bytes."""
  chunk_gb = hp.config_mapping("weight_sync_config")["ici_chunk_gb"]
  return int(float(chunk_gb) * (1 << 30))


def validate_ici_config(hp: cli_config.HyperParameters) -> None:
  """Validates `weight_sync_config.ici_chunk_gb` and ICI mode invariants."""
  ws = hp.config_mapping("weight_sync_config")
  chunk_gb = ws["ici_chunk_gb"]
  if isinstance(chunk_gb, bool) or not isinstance(chunk_gb, (int, float)):
    raise TypeError(
        f"weight_sync_config.ici_chunk_gb must be a number, got {chunk_gb!r}."
    )
  if not math.isfinite(chunk_gb) or ici_chunk_bytes(hp) <= 0:
    raise ValueError(
        "weight_sync_config.ici_chunk_gb must be a finite positive number of"
        f" GiB (>= 1 byte), got {chunk_gb!r}."
    )
  if not is_ici_mode(hp):
    return
  rollout_engine = hp.config["rollout_engine"]
  if rollout_engine not in ("inprocess_vllm", "vanilla"):
    raise ValueError(
        "weight_sync_config.mode=ici needs the rollout weights in the rollout"
        " worker's own JAX process (rollout_engine 'inprocess_vllm' or"
        f" 'vanilla'), got rollout_engine={rollout_engine!r}."
    )
  cluster = hp.config_mapping("cluster_config")
  if cluster["fault_tolerance"]["enabled"]:
    raise ValueError(
        "weight_sync_config.mode=ici requires"
        " cluster_config.fault_tolerance.enabled=false: ICI runs trainer and"
        " rollouts in one shared JAX distributed world where worker eviction"
        " is unsupported (a worker loss fails the JobSet)."
    )
  rollout_replicas = cluster["rollout_replicas"]
  min_rollouts = cluster["min_rollout_replicas"]
  if min_rollouts is not None and min_rollouts != rollout_replicas:
    raise ValueError(
        "weight_sync_config.mode=ici requires"
        " cluster_config.min_rollout_replicas to be null or equal to"
        f" rollout_replicas ({rollout_replicas}), got {min_rollouts}."
    )


def validate_ici_cluster_targets(
    cluster_targets: execution_target.ClusterTargets,
) -> None:
  """Validates that ICI mode uses `jax:tpu` for both trainer and rollout."""
  if (
      cluster_targets.weight_sync_mode == common_datatypes.WeightSyncMode.ICI
      and (
          cluster_targets.trainer != execution_target.JAX_TPU
          or cluster_targets.rollout != execution_target.JAX_TPU
      )
  ):
    raise ValueError(
        "weight_sync_config.mode=ici requires jax:tpu execution targets for"
        f" both trainer and rollout, got trainer={cluster_targets.trainer!r}"
        f" and rollout={cluster_targets.rollout!r}."
    )


def ici_trainer_devices(
    hp: cli_config.HyperParameters,
    *,
    resolve_replica_index: Callable[[str, int, str], int | None],
    trainer_replica_env: str,
) -> list[Any]:
  """Returns the devices of every trainer process in a shared ICI JAX world.

  `tunix.dist_rl.ici.slice_worker`, the only launcher of more than one trainer,
  makes JAX process `r < trainer_replicas` the trainer with replica index `r`.

  Args:
    hp: Validated distributed RL configuration.
    resolve_replica_index: Helper parsing the replica index from env.
    trainer_replica_env: Environment variable holding the trainer replica index.

  Returns:
    The trainers' devices, ordered by process index then device id.

  Raises:
    ValueError: If `trainer_replicas` does not fit the JAX world.
    RuntimeError: If this trainer is not JAX process `replica`.
  """
  import jax  # pylint: disable=g-import-not-at-top

  trainer_replicas = hp.config_mapping("cluster_config")["trainer_replicas"]
  if jax.process_count() <= 1:
    if trainer_replicas > 1:
      raise ValueError(
          f"cluster_config.trainer_replicas={trainer_replicas} requires a"
          " multi-process JAX world."
      )
    return list(jax.devices())
  if trainer_replicas > jax.process_count():
    raise ValueError(
        f"cluster_config.trainer_replicas={trainer_replicas} exceeds"
        f" jax.process_count()={jax.process_count()}."
    )
  replica = resolve_replica_index(
      "trainer", trainer_replicas, trainer_replica_env
  )
  if jax.process_index() != (replica or 0):
    raise RuntimeError(
        f"Trainer replica {replica or 0} runs as JAX process"
        f" {jax.process_index()}; multi-host trainers must be launched by"
        " ici_slice_worker, which makes JAX process r trainer replica r."
    )
  from tunix.dist_rl.ici import transport as ici_transport  # pylint: disable=g-import-not-at-top

  return [
      d for p in range(trainer_replicas) for d in ici_transport.local_devices(p)
  ]


def validate_ici_rollout_env(hp: cli_config.HyperParameters) -> None:
  """Rejects `TPU_MULTIHOST_BACKEND` when ICI rollout mode is enabled."""
  multihost_backend = os.environ.get("TPU_MULTIHOST_BACKEND", "")
  if multihost_backend and is_ici_mode(hp):
    raise ValueError(
        f"TPU_MULTIHOST_BACKEND={multihost_backend!r} is incompatible with"
        " weight_sync_config.mode='ici': each ICI rollout replica must stay"
        " local to a single JAX process."
    )


def ici_rollout_devices(
    hp: cli_config.HyperParameters,
) -> list[Any] | None:
  """Returns this rollout process's local devices under ICI, else None."""
  if not is_ici_mode(hp):
    return None
  import jax  # pylint: disable=g-import-not-at-top

  return list(jax.local_devices())


def build_ici_tunix_worker_factory(
    hp: cli_config.HyperParameters, worker_id: str
) -> Callable[..., Any] | None:
  """Returns the ICI source synchronizer factory for Tunix trainers, or None."""
  if not is_ici_mode(hp):
    return None
  from tunix.dist_rl.ici import synchronizer as ici_synchronizer  # pylint: disable=g-import-not-at-top

  return functools.partial(ici_synchronizer.IciSourceSynchronizer, worker_id)


def wrap_ici_maxtext_engine(
    hp: cli_config.HyperParameters,
    engine: Any,
    *,
    worker_id: str,
    mesh: Any,
    maxtext_config: Any,
) -> Any:
  """Wraps `engine` in `IciMaxTextTrainerAdapter` under ICI, else unchanged."""
  if not is_ici_mode(hp):
    return engine
  from tunix.dist_rl.ici import maxtext_adapter as ici_maxtext_adapter  # pylint: disable=g-import-not-at-top

  return ici_maxtext_adapter.IciMaxTextTrainerAdapter(
      engine,
      job_name=worker_id,
      mesh=mesh,
      maxtext_config=maxtext_config,
  )
