# Copyright 2025 Google LLC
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

"""Abstract RL learner class."""

from __future__ import annotations

import abc
from collections.abc import Sized
from concurrent import futures
import hashlib
import itertools
import math
import re
from typing import Any, Callable, Dict, Generic, Iterable, Iterator, List, Sequence, TypeAlias, TypeVar

from absl import logging
import jax
from jax.experimental import multihost_utils
import numpy as np
from tunix.common import datatypes
from tunix.perf.experimental import constants as perf_constants
from tunix.rl.algo import algorithm_config as algo_config_lib
from tunix.rl.algo import function_registry
from tunix.rl.algo import reward_manager
from tunix.rl.common import packing
from tunix.rl.common import train_common as common
from tunix.rl.infra.queue import data_queue as queue_lib
from tunix.rl import per_host_routing
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl import utils as rl_utils
from tunix.sft import utils as sft_utils
from tunix.utils import compat

ABC = abc.ABC
abstractmethod = abc.abstractmethod

ArrayLike: TypeAlias = datatypes.ArrayLike
TrainingInputT = Dict[str, List[str] | ArrayLike]

# prompts, completions, **kargs -> rewards
RewardFn = Callable[..., List[float]]

MetricFn = Callable[..., rl_engine_lib.MetricsT]

TConfig = TypeVar("TConfig", bound=algo_config_lib.AlgorithmConfig)
_T = TypeVar("_T")


def _shard_column(value: Any, rows: slice | np.ndarray, num_rows: int) -> Any:
  """One process's rows of a batch column (see `shard_batch_by_process`).

  Args:
    value: A batch entry.
    rows: This process's rows.
    num_rows: The rows of the global batch.

  Returns:
    The `rows` of `value` if it is a batch-aligned column (a list, tuple or
    tensor of `num_rows` rows), else `value` itself.
  """
  if isinstance(value, datatypes.TensorLike):
    aligned = len(value.shape) > 0 and value.shape[0] == num_rows
  else:
    aligned = isinstance(value, (list, tuple)) and len(value) == num_rows
  if not aligned:
    return value
  if isinstance(value, (np.ndarray, jax.Array)):
    return value[rows]
  if isinstance(value, datatypes.TensorLike):
    # Other tensors (e.g. torch): a host copy, as the micro-batch iterator
    # (`_create_micro_batch_iterator`) makes of them.
    return np.asarray(value)[rows]
  value = list(value)
  return value[rows] if isinstance(rows, slice) else [value[i] for i in rows]


def shard_batch_by_process(
    batch: TrainingInputT,
    process_index: int,
    process_count: int,
    indices: Sequence[int] | None = None,
) -> TrainingInputT:
  """Returns one process's prompt shard of a global batch.

  Shards before the per-prompt repeat (`num_generations`), so every group of a
  prompt stays on one process and GRPO's within-group advantage is unchanged.

  Args:
    batch: A global batch; batch-aligned columns (lists, tuples and
      `datatypes.TensorLike` tensors such as NumPy, JAX or torch arrays) have
      `len(batch["prompts"])` rows, other entries are passed through.
    process_index: This process's index.
    process_count: The number of processes.
    indices: Rows of this process; defaults to the stride
      `[process_index::process_count]`.

  Returns:
    The process-local batch.
  """
  if not isinstance(batch, dict) or "prompts" not in batch:
    raise ValueError("per-host learner: batch must be a dict with 'prompts'.")
  num_rows = len(batch["prompts"])  # pyrefly: ignore[bad-argument-type]
  if num_rows % process_count:
    raise ValueError(
        f"per-host learner: global batch of {num_rows} prompts is not divisible"
        f" by the {process_count} processes; every process must run the same"
        " number of train steps."
    )
  if indices is None:
    rows = slice(process_index, None, process_count)
  else:
    rows = np.asarray(indices, dtype=np.int64)
  return {
      key: _shard_column(value, rows, num_rows) for key, value in batch.items()
  }


def balanced_shard_indices(
    lengths: Sequence[int], process_count: int
) -> List[List[int]]:
  """Equal-count, length-balanced partition of rows over processes.

  Sorts rows by length (longest first, ties by index) and deals them in rounds
  of `process_count`, reversing the direction every round (snake). Every
  process gets exactly `len(lengths) / process_count` rows when that divides,
  and per-process length totals end up nearly equal. Deterministic, so every
  process computes the same partition without communication.

  Args:
    lengths: Per-row length (a proxy for rollout cost).
    process_count: The number of processes.

  Returns:
    For every process, its sorted row indices.

  Raises:
    ValueError: If `process_count` is not positive.
  """
  if process_count <= 0:
    raise ValueError(f"process_count must be positive, got {process_count}.")
  order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
  bins = [[] for _ in range(process_count)]
  for round_index, start in enumerate(range(0, len(order), process_count)):
    hosts = range(process_count)
    if round_index % 2:
      hosts = reversed(hosts)
    for host, row in zip(hosts, order[start : start + process_count]):
      bins[host].append(row)
  return [sorted(b) for b in bins]


def _prompt_lengths(prompts: Iterable[Any]) -> list[int]:
  """The length of every prompt, 0 for a prompt without one.

  The lengths that "length_balanced" prompt sharding balances
  (`balanced_shard_indices`).

  Args:
    prompts: The prompts of a global batch.

  Returns:
    One length per prompt.
  """
  return [len(prompt) if isinstance(prompt, Sized) else 0 for prompt in prompts]


def _load_routing_calibration(path: str) -> dict[str, Any] | None:
  """The calibration at `path` for `prompt_sharding="calibrated"`, or None.

  Without a usable calibration the calibrated policy gives every batch the
  length-balanced shard (its planner fallback), so a missing or invalid file
  only warns.

  Args:
    path: `PerHostRoutingConfig.calibration_path`.

  Returns:
    The loaded calibration, or None if the file cannot be used.
  """
  try:
    calibration = per_host_routing.load_calibration(path)
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning(
        "prompt_sharding=calibrated: cannot use the calibration %s (%r);"
        " every batch gets the length-balanced shard.",
        path,
        e,
    )
    return None
  logging.info(
      "prompt_sharding=calibrated: loaded calibration %s (sha16 %s, %d"
      " prompts with history).",
      path,
      calibration["sha16"],
      len(calibration["history"] or {}),
  )
  return calibration


class _PerHostRouter:
  """One process's calibrated prompt routing (per-host learner).

  Built on the first batch with `prompt_sharding="calibrated"`: loads the
  calibration once, then checks that every process routes with the same seed
  and the same calibration content. Every process plans the partition of the
  global batch on its own, so the plans agree only if these do (and `str` of
  every prompt is the same on every process).
  """

  def __init__(self, config: rl_engine_lib.PerHostRoutingConfig):
    # `HostLocalRolloutConfig` requires it for "calibrated".
    assert config.calibration_path is not None
    self._seed = int(config.seed)
    self._calibration = _load_routing_calibration(config.calibration_path)
    # (policy used, fallback reasons) of the last routed batch.
    self._status = None
    self._check_processes_agree()

  def _check_processes_agree(self) -> None:
    """Asserts that all processes have this seed and calibration content."""
    sha16 = None
    if self._calibration is not None:
      sha16 = per_host_routing.calibration_sha16(self._calibration)
    digest = hashlib.sha256(
        f"calibrated|{self._seed}|{sha16}".encode("utf-8")
    ).digest()
    with jax.transfer_guard("allow"):
      multihost_utils.assert_equal(
          np.frombuffer(digest[:16], dtype=np.uint32),
          fail_message=(
              "prompt_sharding=calibrated: the processes route with different"
              f" settings; this process has routing.seed={self._seed},"
              f" calibration sha16={sha16}"
          ),
      )

  def shard_indices(
      self, prompts: Sequence[Any], num_generations: int
  ) -> List[int] | None:
    """This process's sorted rows of a global batch, or None to fall back.

    Fails closed: if routing raises, logs a rate-limited warning and returns
    None, and the batch gets the length-balanced shard. Every process routes
    the same batch with the same settings, so all processes fall back
    together.

    Args:
      prompts: The global batch's prompts.
      num_generations: Completions per prompt (G).

    Returns:
      This process's row indices, or None.
    """
    try:
      shards, plan = per_host_routing.route_indices(
          prompts,
          jax.process_count(),
          num_generations,
          self._calibration,
          self._seed,
          "calibrated",
      )
      indices = shards[jax.process_index()]
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._status = None
      logging.log_every_n(
          logging.WARNING,
          "prompt_sharding=calibrated: routing failed (%r); the batch gets the"
          " length-balanced shard.",
          100,
          e,
      )
      return None
    # INFO when the policy used or a fallback reason changes, else DEBUG;
    # counts and ids in the reasons (words with a digit) are masked.
    status = (
        plan.policy_used,
        tuple(re.sub(r"\w*\d\w*", "#", step) for step in plan.fallback_chain),
    )
    logging.log(
        logging.INFO if status != self._status else logging.DEBUG,
        "prompt_sharding=calibrated: %s shard (fallbacks: %s); prompt groups"
        " per process %s, %s with calibration history, %s out of the"
        " calibrated size range.",
        plan.policy_used,
        "; ".join(plan.fallback_chain) or "none",
        list(plan.counts),
        plan.n_history,
        plan.n_ood,
    )
    self._status = status
    return indices


# Status of one process's data fetch, gathered by `_next_on_every_process`.
_FETCHED = 0
_EXHAUSTED = 1
_FAILED = 2


def _allgather_fetch_status(status: int) -> np.ndarray:
  """Gathers one fetch status from every JAX process, in process order.

  This is a collective: every process must call it for the same fetch, from
  the same thread and in the same order relative to its other multi-process
  computations.

  Args:
    status: This process's status (`_FETCHED`, `_EXHAUSTED` or `_FAILED`).

  Returns:
    The status of every process, indexed by process index.
  """
  with jax.transfer_guard("allow"):
    gathered = multihost_utils.process_allgather(np.asarray([status], np.int32))
  return np.asarray(gathered).reshape(-1)


def _next_on_every_process(iterator: Iterator[_T], what: str) -> _T:
  """`next(iterator)`, stopping on every process when one process stops.

  Under the per-host learner every process iterates its own shard of the data
  and joins multi-process programs (trainer-side logprobs, train steps, the
  metrics reduction) for every item. If one process ran out of data and left
  the training loop while the others went on, its next collective would be
  matched with theirs, and they would wait forever. So every fetch gathers
  one status per process (fetched, exhausted or failed), and the item is used
  only if every process fetched one: if a process is exhausted, every process
  raises StopIteration; if one failed, it re-raises its error and the others
  raise RuntimeError.

  This is a collective (`_allgather_fetch_status`): every process must call it
  for the same fetch, from the same thread.

  Args:
    iterator: This process's iterator.
    what: The data, for messages.

  Returns:
    This process's next item.

  Raises:
    StopIteration: Some process's iterator is exhausted.
    RuntimeError: Fetching failed on another process.
  """
  item, error, status = None, None, _FETCHED
  try:
    item = next(iterator)
  except StopIteration:
    status = _EXHAUSTED
  except Exception as e:  # pylint: disable=broad-exception-caught
    error, status = e, _FAILED
  statuses = _allgather_fetch_status(status)
  failed = np.flatnonzero(statuses == _FAILED).tolist()
  if failed:
    if error is not None:
      raise error
    raise RuntimeError(
        f"Per-host learner: loading {what} data failed on process(es)"
        f" {failed}, so process {jax.process_index()} stops too."
    )
  exhausted = np.flatnonzero(statuses == _EXHAUSTED).tolist()
  if exhausted:
    if len(exhausted) < len(statuses):
      logging.warning(
          "Per-host learner: process(es) %s ran out of %s data before the"
          " others; every process stops here.",
          exhausted,
          what,
      )
    raise StopIteration
  return item  # pyrefly: ignore[bad-return]


class _ProcessSyncedIterator(Generic[_T]):
  """An iterator whose every `next` is `_next_on_every_process`.

  Once it is exhausted, it stays exhausted without further collectives.
  """

  def __init__(self, iterator: Iterator[_T], what: str):
    self._iterator = iterator
    self._what = what
    self._exhausted = False

  def __iter__(self) -> _ProcessSyncedIterator[_T]:
    return self

  def __next__(self) -> _T:
    if self._exhausted:
      raise StopIteration
    try:
      return _next_on_every_process(self._iterator, self._what)
    except StopIteration:
      self._exhausted = True
      raise


class _ProcessShardedIterable:
  """Re-iterable view of a batch iterable that yields this process's shards.

  With `what` set, every iteration is a `_ProcessSyncedIterator`: it stops on
  every process as soon as one process runs out of batches.
  """

  def __init__(
      self,
      iterable: Iterable[TrainingInputT],
      shard_fn: Callable[[TrainingInputT], TrainingInputT],
      what: str | None = None,
  ):
    self._iterable = iterable
    self._shard_fn = shard_fn
    self._what = what

  def __iter__(self) -> Iterator[TrainingInputT]:
    shards = map(self._shard_fn, self._iterable)
    if self._what is None:
      return shards
    return _ProcessSyncedIterator(shards, self._what)


def _shared_data_coordinates(
    devices: np.ndarray,
    axis_names: Sequence[str],
    data_axes: Sequence[str],
) -> dict[tuple[int, ...], list[int]]:
  """The coordinates of the data axes that devices of several processes hold.

  Args:
    devices: A mesh's devices (`Mesh.devices`).
    axis_names: The mesh's axis names.
    data_axes: The axes that shard the rows.

  Returns:
    For every coordinate along `data_axes` that devices of more than one
    process hold, the sorted indices of those processes.
  """
  positions = [list(axis_names).index(axis) for axis in data_axes]
  owners: dict[tuple[int, ...], set[int]] = {}
  for index, device in np.ndenumerate(devices):
    coordinate = tuple(index[i] for i in positions)
    owners.setdefault(coordinate, set()).add(device.process_index)
  return {
      coordinate: sorted(processes)
      for coordinate, processes in owners.items()
      if len(processes) > 1
  }


class RLLearner(abc.ABC, Generic[TConfig]):
  """Base class that should be extended by specific RL algorithms."""

  # Whether `train` runs the per-host learner (host-local rollout).
  _per_host_learner: bool = False

  # Calibrated routing state, built on the first calibrated batch.
  _per_host_router: _PerHostRouter | None = None

  def _uses_reward_model(self) -> bool:
    """Returns True if this learner scores completions via a reward model."""
    return (
        self.algo_config.algo_variant == "ppo"
        and "reward" in self.rl_engine.inference_worker._models
        and self.rl_engine.inference_worker._models["reward"] is not None
    )

  @compat.alias_init_param("rl_cluster", "rl_engine")
  def __init__(
      self,
      rl_engine: rl_engine_lib.RLEngine,
      algo_config: TConfig,
      reward_fns: RewardFn | Sequence[RewardFn] | None,
      metric_fns: Sequence[MetricFn] | None = None,
      data_shuffle_seed: int | None = None,
  ):
    """Initializes the `RLLearner`.

    Args:
      rl_engine: RL engine containing actor, reference and reward models.
      algo_config: An instance of `AlgorithmConfig` containing all
        training-specific configuration options.
      reward_fns: A single callable or a sequence of callables that compute a
        scalar reward for given prompts and completions. Each function should
        accept `prompts`, `completions` and optional keyword arguments, and
        return a list of float rewards. Pass `None` when rewards are supplied
        externally (e.g. `reward_mode='env'` trajectory rewards) or when the
        learner scores completions with a reward model on `rl_engine` instead
        (e.g. `PPOLearner`).
      metric_fns: A sequence of callables that compute metrics for the
        completions. Each callable should accept `prompts`, `completions`,
        `rewards`, `advantages` and optional keyword arguments, and return a
        dictionary of metric names to tuples of (metric_value, aggregation_fn):
        >>> def metric_fn(prompts, completions, rewards, advantages, **kargs):
        ...    return { ...        "prompt_min_len": (min(len(p) for p in
        prompts), np.min), ...        ... ...    }
      data_shuffle_seed: The seed for shuffling the data.
    """
    self.rl_engine = rl_engine
    self.algo_config = algo_config

    self.reward_manager: reward_manager.AbstractRewardManager | None = None
    if not (reward_fns is None and self._uses_reward_model()):
      reward_manager_fn = function_registry.get_reward_manager(
          algo_config.reward_mode
      )
      self.reward_manager = reward_manager_fn(
          reward_fns=reward_fns,
          algo_config=algo_config,
      )

    self.metric_fns = metric_fns or []
    self.rl_engine.actor_trainer.is_managed_externally = True
    if hasattr(self.rl_engine, "critic_trainer"):
      self.rl_engine.critic_trainer.is_managed_externally = True

    self._data_shuffle_seed = (
        jax.random.PRNGKey(data_shuffle_seed)
        if data_shuffle_seed is not None
        else None
    )

    self._training_config = self.rl_engine.cluster_config.training_config
    if isinstance(self._training_config, rl_engine_lib.RLTrainingConfig):
      if self._training_config.train_trajectory_micro_batch_size is not None:
        raise ValueError(
            "`train_trajectory_micro_batch_size` is only supported by"
            " `AgenticRLLearner`."
        )
      if (
          self._training_config.num_generations is not None
          and self._training_config.num_generations != self._num_generations()
      ):
        raise ValueError(
            "RLTrainingConfig num_generations"
            f" ({self._training_config.num_generations}) must match the"
            f" algorithm config ({self._num_generations()})."
        )
    self._packing_enabled = rl_engine_lib.configs.is_sequence_packing_enabled(
        self._training_config
    )

    if self._packing_enabled:
      assert self._training_config.max_seq_tokens_per_device is not None
      # Fail now rather than mid-run: a maximal sequence must fit one packed
      # row. `max_response_length` lives on the algo config for agentic
      # learners and on the rollout config elsewhere.
      rollout_config = self.rl_engine.cluster_config.rollout_config

      if isinstance(rollout_config, dict):
        r_config = rollout_config.get(rl_engine_lib.Mode.TRAIN) or next(
            iter(rollout_config.values())
        )
      else:
        r_config = rollout_config

      packing.validate_packing_budget(
          self._training_config.max_seq_tokens_per_device,
          getattr(r_config, "max_prompt_length", 1000000),
          getattr(algo_config, "max_response_length", None)
          or r_config.max_tokens_to_generate,
      )

    self.rl_engine.global_steps = (
        self.rl_engine.actor_trainer.restored_global_step()
    )
    # Current iter steps for micro-batch based training.
    self._iter_steps = 0
    self._eval_iter_steps = 0

    # Sync weights if the actor model and rollout model are not sharing weights.
    self.should_sync_weights = not (
        rl_utils.is_sharing_weights(
            self.rl_engine.actor_trainer.model,
            self.rl_engine.rollout.model(),
        )
    )

    # Enable async rollout if trainer and rollout are not colocated on the same
    # physical devices. If they are colocated, interleaving causes resource
    # contention.
    self.can_enable_async_rollout = not self.rl_engine.is_colocated(
        rl_engine_lib.Role.ACTOR, rl_engine_lib.Role.ROLLOUT
    )
    self.executor = futures.ThreadPoolExecutor(max_workers=1)
    self._last_iter_step = self.rl_engine.actor_trainer.iter_steps

    self._rollout_micro_batch_size = (
        self._training_config.rollout_micro_batch_size
    )
    self._compute_logps_micro_batch_size = (
        self._training_config.compute_logps_micro_batch_size
    )
    sft_utils.show_hbm_usage(title="RLLearner init")

  @abstractmethod
  def _generate_and_compute_advantage(
      self,
      training_input: TrainingInputT,
      mode: rl_engine_lib.Mode = rl_engine_lib.Mode.TRAIN,
  ) -> common.TrainExample:
    pass

  @abstractmethod
  def _compute_trajectory_ids(
      self, example: TrainingInputT, steps: int
  ) -> List[str]:
    pass

  @abstractmethod
  def _num_iterations(self) -> int:
    pass

  @abstractmethod
  def _num_generations(self) -> int:
    pass

  def _compute_rewards(
      self,
      prompts: List[str],
      completions: List[str],
      mode: rl_engine_lib.Mode,
      step: int | None = None,
      **kwargs,
  ) -> np.ndarray:
    """Computes the rewards for completions using the provided reward functions.

    Args:
      prompts: A list of input prompts.
      completions: A list of generated text completions.
      mode: The mode to use for logging metrics.
      step: The current training step.
      **kwargs: Additional keyword arguments passed to the reward functions.

    Returns:
      A numpy array (shape `[B]`) of scalar rewards for
      each prompt-completion pair. The rewards are the sum across all the
      provided reward functions.

    Raises:
      ValueError: If `self.reward_manager` is None or if `kwargs` already
        contains `mode` as a key.
      RuntimeError: If 'r' reward is None, indicating a failure to obtain the
        result, or if the length of 'r' reward does not match the length of
        'prompts'.
    """
    if self.reward_manager is None:
      raise ValueError(
          "reward_manager is not initialized because this learner uses a"
          " reward model instead of reward_fns."
      )
    if "mode" in kwargs:
      raise ValueError(f"kwargs already contains mode as a key: {kwargs}")
    kwargs["mode"] = str(mode)

    rewards_info = self.reward_manager(
        prompts=prompts,
        completions=completions,
        **kwargs,
    )

    if step is not None:
      self.rl_engine.buffer_metrics_async(
          rewards_info["log_metrics"], mode=mode, step=step
      )
    else:
      self.rl_engine.buffer_metrics(rewards_info["log_metrics"], mode=mode)

    return rewards_info["rewards"]

  def _process_accumulated_batches(
      self,
      micro_batches: list[TrainingInputT],
      micro_batch_sizes: list[int],
      mode: rl_engine_lib.Mode,
  ) -> list[common.TrainExample]:
    """Merges, repeats, and computes advantages for a buffer of examples.

    This function takes a buffer of micro-batches, merges them, repeats the
    samples, runs a single large forward pass to generate completions and
    compute advantages, and then splits the results back into micro-batches.

    Args:
      micro_batches: A list of training micro-batches.
      micro_batch_sizes: A list of the number of samples for each training
        micro-batch.
      mode: The mode to use for logging metrics.

    Returns:
      A list of small TrainExample chunks, split back by original micro
      boundaries.
    """
    if not micro_batches:
      return []

    # Merge multiple training micro-batches
    merged = rl_utils.merge_micro_batches(micro_batches)

    combined_batch = self._generate_and_compute_advantage(merged, mode)

    # Split back to original training micro size
    produced: list[common.TrainExample] = []
    offset = 0

    for n in micro_batch_sizes:
      cur_slice = slice(offset, offset + n)  # Calculate slice indices
      training_example = rl_utils.get_batch_slice(combined_batch, cur_slice)
      produced.append(training_example)
      offset += n

    return produced

  def _prepare_data(
      self,
      iterator: Iterator[TrainingInputT],
      proceed_num_steps: int,
      sample_repeat: int,
      batch_repeat: int,
      service_target_batch_size: int,
      data_queue: queue_lib.AbstractDataQueue[list[common.TrainExample] | None],
      async_loading: bool = False,
      mode: rl_engine_lib.Mode = rl_engine_lib.Mode.TRAIN,
  ) -> None:
    """Orchestrates the data preparation pipeline.

    This method is designed to efficiently process data in micro-batches while
    accommodating the requirements of different model computations (e.g.
    rollout, ref_logps, old_logps, training) that may have different optimal
    batch sizes.

    The pipeline follows these main steps:
    1. **Merge**: It consumes multiple small micro-batches from the input
       `iterator` and merges them into a single, larger batch. This is done to
       meet the `service_target_bs`, which is the least common multiple of the
       micro-batch sizes for different services, ensuring efficient hardware
       utilization.
    2. **Repeat (Sample)**: Each prompt in the merged batch is repeated
       `sample_repeat` times based on the algorithm needs(e.g. G in GRPO).
       For algorithmrs that don't repeat prompts, this will be 1 (e.g. PPO).
    3. **Single Large Forward Pass**: The resulting large batch of repeated
       prompts is then processed in a single call to
       `_generate_and_compute_advantage`. This function handles text generation,
       reward computation, and advantage calculation for the entire batch.
    4. **Split**: After processing, the large `TrainExample` is split back into
       smaller chunks that correspond to the original input micro-batches.
    5. **Enqueue**: These smaller `TrainExample` chunks are then put into the
       `data_queue` to be consumed by the training loop.

    Args:
      iterator: An iterator yielding `TrainingInputT` examples.
      proceed_num_steps: The number of training micro-batches to process before
        returning. If > 0, the function will stop after consuming this many
        steps. If -1, it will continue until the iterator is exhausted.
      sample_repeat: The number of times each sample in a micro-batch is
        repeated during the advantage computation. This is typically
        `grpo_config.num_generations`.
      batch_repeat: The number of times the produced `TrainExample` batch should
        `grpo_config.num_iterations`.
      service_target_batch_size: largest common multiple of rollout and
        compute_logps micro-batch sizes. This is used to accumulate
        micro-batches between the rollout and inference computation.
      data_queue: The queue to which lists of `TrainExample` are added.
      async_loading: If True, enqueue each produced micro-batch immediately in
        async mode. Otherwise, accumulate and enqueue at the boundary.
      mode: The metrics logger mode, either `metrics_logger.Mode.TRAIN` or
        `metrics_logger.Mode.EVAL`.
    """
    # A buffer to accumulate micro-batches before processing them together.
    # Num of examples per micro-batch is train_micro_batch_size * sample_repeat.
    micro_batches: list[TrainingInputT] = []
    # Number of samples for each micro-batch
    micro_batch_sizes: list[int] = []
    # Aggregated sample count (before repeating)
    accumulated_samples_num = 0
    # Number of consumed training micro-batches
    consumed_steps = 0

    pending_examples: list[common.TrainExample] = []

    def enqueue_examples(
        examples: list[common.TrainExample], repeats: int
    ) -> None:
      """Wrap each TrainExample as [TrainExample] and put it into the queue, repeated `repeats`."""
      if repeats <= 0 or not examples:
        return
      for _ in range(repeats):
        if self._data_shuffle_seed is not None:
          shuffle_seed, self._data_shuffle_seed = jax.random.split(
              self._data_shuffle_seed
          )
          shuffled_indices = jax.random.permutation(shuffle_seed, len(examples))
          for i in shuffled_indices:
            data_queue.put([examples[i]])
        else:
          for example in examples:
            data_queue.put([example])

    def _enqueue_or_buffer_examples(produced: list[common.TrainExample]):
      """Enqueues produced examples or adds them to a temporary buffer."""
      if not produced:
        return
      if async_loading:
        enqueue_examples(produced, 1)
      if not async_loading or batch_repeat > 1:
        pending_examples.extend(produced)

    def _process_and_enqueue_tail():
      """Processes any remaining micro-batches and enqueues them."""
      tail_examples = self._process_accumulated_batches(
          micro_batches=micro_batches,
          micro_batch_sizes=micro_batch_sizes,
          mode=mode,
      )
      micro_batches.clear()
      micro_batch_sizes.clear()

      repeats = 1 if mode == rl_engine_lib.Mode.EVAL else batch_repeat

      # For evaluation, or training without async loading, buffer the tail and
      # tail and enqueue all pending examples.
      if mode == rl_engine_lib.Mode.EVAL or not async_loading:
        if tail_examples:
          pending_examples.extend(tail_examples)
        if pending_examples:
          enqueue_examples(pending_examples, repeats)
          pending_examples.clear()
        return

      # --- Handle Asynchronous Training ---
      _enqueue_or_buffer_examples(tail_examples)
      if pending_examples:
        remaining_repeats = repeats - 1
        if remaining_repeats > 0:
          enqueue_examples(pending_examples, remaining_repeats)
        pending_examples.clear()

    try:
      while True:
        while (
            mode == rl_engine_lib.Mode.TRAIN
            and self._iter_steps < self._last_iter_step
        ):  # fast forward the iterator if loading from a previous checkpoint.
          next(iterator)
          self._iter_steps += 1
          if self._iter_steps == self._last_iter_step:
            logging.info("Fast forwarded %d micro-batches.", self._iter_steps)

        with self.rl_engine.perf.span(
            "data_loading"
        ), self.rl_engine.perf_v2.span(
            perf_constants.DATA_LOADING,
            tags={
                perf_constants.STEP: self.rl_engine.global_steps,
            },
        ):
          # Fetch one training micro-batch
          example = next(iterator)
          cur_batch_size = len(example["prompts"])  # pyrefly: ignore[bad-argument-type]

        # Buffer the fetched micro-batch. We accumulate micro-batches and track
        # their sizes and the total number of samples. This allows us to form a
        # larger batch for processing once `accumulated_samples_num` reaches the
        # `service_target_batch_size` threshold.
        micro_batch_sizes.append(cur_batch_size * sample_repeat)
        accumulated_samples_num += cur_batch_size
        consumed_steps += 1

        example = jax.tree.map(
            lambda x: np.repeat(x, sample_repeat, axis=0),
            example,
        )  # [B] -> [B * G]

        micro_batches.append(example)
        # Compute trajectory ids for the current batch.
        trajectory_ids = self._compute_trajectory_ids(
            example,
            self._iter_steps
            if mode == rl_engine_lib.Mode.TRAIN
            else self._eval_iter_steps,
        )
        if self._per_host_learner:
          # Every process numbers its own rows from 0: without the process
          # index, one id would name a different trajectory on every process.
          trajectory_ids = [
              f"p{jax.process_index()}-{t_id}" for t_id in trajectory_ids
          ]
        assert "trajectory_ids" not in example
        example["trajectory_ids"] = trajectory_ids

        for t_id in trajectory_ids:
          self.rl_engine.buffer_metrics(
              {
                  "trajectory_ids": (t_id, None),
              },
              mode=mode,
          )

        with jax.profiler.StepTraceAnnotation(
            "sampler",
            step_num=self._iter_steps
            if mode == rl_engine_lib.Mode.TRAIN
            else self._eval_iter_steps,
        ):
          # If the LCM threshold is reached, produce one batch
          produced_training_examples = []
          if accumulated_samples_num >= service_target_batch_size:
            produced_training_examples = self._process_accumulated_batches(
                micro_batches=micro_batches,
                micro_batch_sizes=micro_batch_sizes,
                mode=mode,
            )
            micro_batches.clear()
            micro_batch_sizes.clear()
            accumulated_samples_num = 0
          _enqueue_or_buffer_examples(produced_training_examples)

        if mode == rl_engine_lib.Mode.TRAIN:
          self._iter_steps += 1
        else:
          self._eval_iter_steps += 1

        # On proceed boundary: handle tail + enqueue repeats
        # The "tail" is the current buffer. If we haven't collected a large
        # enough batch of data, we don't process it immediately but instead
        # temporarily store it in the buffer.
        # There are two cases where we need to force a flush of the tail:
        # 1. The dataset is exhausted (see StopIteration handling).
        # 2. The gradient accumulation steps are reached, completing an
        #    effective batch for a parameter update, which requires a forced
        #    flush.
        if proceed_num_steps > 0 and consumed_steps == proceed_num_steps:
          _process_and_enqueue_tail()
          return
    except StopIteration as e:
      if proceed_num_steps > 0:
        raise e
      else:
        _process_and_enqueue_tail()
        return
    except Exception as e:
      raise e
    finally:
      # Signal no more iterable to be loaded.
      data_queue.put(None)

  def _create_micro_batch_iterator(
      self,
      full_batch_iterator: Iterator[TrainingInputT],
      micro_batch_size: int,
  ) -> Iterator[TrainingInputT]:
    """Re-batches large inputs into an iterator of micro-batches.

    Args:
      full_batch_iterator: Iterator yielding large `TrainingInputT` batches.
      micro_batch_size: The desired size of the micro-batches.

    Yields:
      `TrainingInputT` dicts, each with `micro_batch_size` samples.
    """
    buffer = {}

    def get_buffer_len(buf: dict[str, list[Any]]) -> int:
      if not buf:
        return 0
      return len(next(iter(buf.values())))

    for large_batch in full_batch_iterator:
      for key, values in large_batch.items():
        if key not in buffer:
          buffer[key] = []

        if isinstance(values, datatypes.TensorLike):
          buffer[key].extend(list(np.asarray(values).flatten()))
        elif isinstance(values, (list, tuple)):
          buffer[key].extend(values)
        else:
          buffer[key].append(values)

      while get_buffer_len(buffer) >= micro_batch_size:
        micro_batch = {}
        for key in buffer:
          micro_batch_list_slice = buffer[key][:micro_batch_size]
          micro_batch[key] = np.array(micro_batch_list_slice)
          buffer[key] = buffer[key][micro_batch_size:]

        yield micro_batch

  def train(
      self,
      train_ds: Iterable[TrainingInputT],
      eval_ds: Iterable[TrainingInputT] | None = None,
      skip_jit: bool = False,
  ) -> None:
    """Main entry point for the training loop."""
    # Under host-local rollout (multi-controller JAX with an in-process
    # rollout engine per host) the per-host learner runs: every process feeds
    # the same global batch stream, takes its own 1/N prompt shard, rolls it
    # out on its own engine, computes rewards and advantages for it, and feeds
    # it to the shared train step and the trainer-side logprob passes as
    # process-local rows. All configured batch sizes stay global and are
    # divided by the process count, so one optimizer update still covers one
    # global mini-batch.
    train_ds, eval_ds = self._init_per_host_learner(train_ds, eval_ds)
    per_host = self._per_host_learner
    local_size = self._per_host_size
    full_batch_iterator = iter(train_ds)
    if per_host:
      first_item = _next_on_every_process(full_batch_iterator, "train")
    else:
      first_item = next(full_batch_iterator)
    full_batch_size = len(first_item["prompts"])  # pyrefly: ignore[bad-argument-type]
    full_batch_iterator = itertools.chain([first_item], full_batch_iterator)
    # Initialize batch sizes.
    mini_batch_size = (
        local_size(self._training_config.mini_batch_size, "mini_batch_size")
        or full_batch_size
    )
    if self._packing_enabled:
      train_micro_batch_size = None
      grad_acc_steps = None
    else:
      train_micro_batch_size = (
          local_size(
              self._training_config.train_micro_batch_size,
              "train_micro_batch_size",
          )
          or mini_batch_size
      )
      grad_acc_steps = self._training_config.get_with_default(
          "gradient_accumulation_steps", 1
      )
    # Prompts fetched per iterator step (`mini_batch_size` when packing is on)
    # and the number of iterator steps needed to assemble one mini-batch.
    iterator_batch_size = train_micro_batch_size or mini_batch_size
    iterator_steps_per_mini_batch = mini_batch_size // iterator_batch_size
    self._rollout_micro_batch_size = (
        self._rollout_micro_batch_size or iterator_batch_size
    )
    self._compute_logps_micro_batch_size = (
        self._compute_logps_micro_batch_size or iterator_batch_size
    )
    for v, n in [
        (self._rollout_micro_batch_size, f"{self._rollout_micro_batch_size=}"),
        (
            self._compute_logps_micro_batch_size,
            f"{self._compute_logps_micro_batch_size=}",
        ),
        (mini_batch_size, f"{mini_batch_size=}"),
    ]:
      rl_utils.check_divisibility(v, full_batch_size, n, f"{full_batch_size=}")

    logging.info(  # pylint: disable=logging-fstring-interpolation
        f"Training with {full_batch_size=}, {mini_batch_size=},"
        f" {train_micro_batch_size=}, {self._rollout_micro_batch_size=},"
        f" {self._compute_logps_micro_batch_size=}, {grad_acc_steps=},"
        f" {iterator_steps_per_mini_batch=}"
    )

    service_target_batch_size = math.lcm(
        self._rollout_micro_batch_size,
        self._compute_logps_micro_batch_size,
    )
    self._check_per_host_batch_sizes(
        full_batch_size,
        mini_batch_size,
        train_micro_batch_size,
        iterator_batch_size,
    )
    train_iterator = self._train_iterator(
        full_batch_iterator, full_batch_size, iterator_batch_size
    )

    try:
      while True:  # loop over M
        try:
          initial_steps = self._iter_steps

          with self.rl_engine.perf.span_group("global_step"):
            self._run_global_step(
                full_batch_size,
                mini_batch_size,
                service_target_batch_size,
                iterator_steps_per_mini_batch,
                train_iterator,
                eval_ds,
                skip_jit,
            )

            if self.should_sync_weights:
              logging.debug(
                  "Syncing weights at global step %s mini batch step %s",
                  self.rl_engine.global_steps,
                  self._iter_steps,
              )
              with self.rl_engine.perf.span(
                  "weight_sync", self.rl_engine.perf.all_devices
              ), self.rl_engine.perf_v2.span(
                  perf_constants.WEIGHT_SYNC,
                  self.rl_engine.perf_v2.all_devices,
                  tags={
                      perf_constants.STEP: self.rl_engine.global_steps,
                  },
              ):
                with jax.profiler.StepTraceAnnotation(
                    "sync_sampler_weights", step_num=initial_steps
                ):
                  self.rl_engine.sync_weights()
            else:
              self.rl_engine.global_steps += (
                  1  # manually increment the global steps.
              )

          if per_host:
            # Collective on the main thread, once per global step on every
            # process: the completed step's metrics become global before the
            # next `buffer_metrics` call flushes them.
            self.rl_engine.reduce_metrics_across_processes()

          self.rl_engine.buffer_metrics(
              self.rl_engine.perf.export(),
              mode=rl_engine_lib.Mode.TRAIN,
          )
          self.rl_engine.buffer_metrics(
              self.rl_engine.perf_v2.export(),
              mode=rl_engine_lib.Mode.TRAIN,
          )

          if (
              self.rl_engine.actor_trainer.train_steps  # pyrefly: ignore[unsupported-operation]
              >= self.rl_engine.cluster_config.training_config.max_steps
          ):
            break
        except StopIteration:
          break
      if per_host:
        # Every process leaves the loop at the same step (running out of data
        # is agreed on by `_next_on_every_process`); `close` logs the
        # remaining buffers.
        self.rl_engine.reduce_metrics_across_processes(include_current=True)
    finally:
      self.rl_engine.close()

  def _init_per_host_learner(
      self,
      train_ds: Iterable[TrainingInputT],
      eval_ds: Iterable[TrainingInputT] | None,
  ) -> tuple[Iterable[TrainingInputT], Iterable[TrainingInputT] | None]:
    """Turns the per-host learner on under host-local rollout.

    Sets `_per_host_learner` from `RLEngine.is_host_local_rollout`. The
    per-host learner loads data synchronously, takes this process's prompt
    shard of every batch, and divides the rollout and logps micro-batch sizes
    by the process count.

    Args:
      train_ds: The global train batches.
      eval_ds: The global eval batches, if any.

    Returns:
      `train_ds` and `eval_ds`; under the per-host learner, as this process's
      shards.

    Raises:
      NotImplementedError: Sequence packing is on under the per-host learner.
    """
    self._per_host_learner = self.rl_engine.is_host_local_rollout
    if not self._per_host_learner:
      return train_ds, eval_ds
    if self._packing_enabled:
      raise NotImplementedError(
          "The per-host learner (host-local rollout) does not support"
          " sequence packing: the number of packed chunks is data dependent,"
          " so processes would run different numbers of train steps."
      )
    self._check_disjoint_data_coordinates()
    if self.can_enable_async_rollout:
      # Asynchronous loading runs `_prepare_data` (rollout and the per-host
      # reference/trainer logprob programs) on the executor thread while the
      # main thread runs train steps. Those are multi-process programs, which
      # every process must launch in the same order; from two threads they
      # can interleave differently on different processes and hang.
      logging.warning(
          "Per-host learner (host-local rollout): the actor and rollout are"
          " not colocated, but asynchronous rollout is turned off. Data"
          " loading stays synchronous so that every process launches its"
          " multi-process programs (logprobs, train steps) in the same order."
      )
      self.can_enable_async_rollout = False
    train_ds = _ProcessShardedIterable(train_ds, self._shard_batch_for_process)
    if eval_ds is not None:
      eval_ds = _ProcessShardedIterable(
          eval_ds, self._shard_eval_batch_for_process, what="eval"
      )
    self._rollout_micro_batch_size = self._per_host_size(
        self._training_config.rollout_micro_batch_size,
        "rollout_micro_batch_size",
    )
    self._compute_logps_micro_batch_size = self._per_host_size(
        self._training_config.compute_logps_micro_batch_size,
        "compute_logps_micro_batch_size",
    )
    return train_ds, eval_ds

  def _check_per_host_batch_sizes(
      self,
      full_batch_size: int,
      mini_batch_size: int,
      train_micro_batch_size: int | None,
      iterator_batch_size: int,
  ) -> None:
    """Checks the per-host batch sizes against the data axis and logs them.

    Does nothing unless the per-host learner runs. Every train micro-batch and
    trainer-side logprob chunk reaches `shard_input` with
    `leading_dim_factor=jax.process_count()` (`_check_per_host_rows`).

    Args:
      full_batch_size: Per-host prompts per batch.
      mini_batch_size: Per-host prompts per mini-batch.
      train_micro_batch_size: Per-host prompts per train micro-batch; None with
        sequence packing.
      iterator_batch_size: Per-host prompts per train iterator step.
    """
    if not self._per_host_learner:
      return
    logps_passes = self._trainer_side_logps_passes()
    process_count = jax.process_count()
    self._check_per_host_rows(
        iterator_batch_size,
        "train micro-batch",
        leading_dim_factor=process_count,
    )
    if logps_passes and self._compute_logps_micro_batch_size is not None:
      self._check_per_host_rows(
          self._compute_logps_micro_batch_size,
          "reference/trainer logps chunk",
          leading_dim_factor=process_count,
      )
    logging.info(
        "Per-host learner (host-local rollout): process %d/%d trains on its"
        " own prompt shard: full_batch_size=%d mini_batch_size=%d"
        " train_micro_batch_size=%s rollout_micro_batch_size=%d"
        " compute_logps_micro_batch_size=%d (global sizes / %d);"
        " trainer-side logprob passes: %s.",
        jax.process_index(),
        jax.process_count(),
        full_batch_size,
        mini_batch_size,
        train_micro_batch_size,
        self._rollout_micro_batch_size,
        self._compute_logps_micro_batch_size,
        jax.process_count(),
        ", ".join(logps_passes) or "none",
    )

  def _train_iterator(
      self,
      full_batch_iterator: Iterator[TrainingInputT],
      full_batch_size: int,
      iterator_batch_size: int,
  ) -> Iterator[TrainingInputT]:
    """The train batches of `iterator_batch_size` prompts each.

    Args:
      full_batch_iterator: The full batches.
      full_batch_size: Prompts per full batch.
      iterator_batch_size: Prompts per train batch.

    Returns:
      The train batches; under the per-host learner, every process stops at
      the same one.
    """
    # if the iterator batch size is the same as the full batch size, we can
    # use the full batch iterator directly.
    if iterator_batch_size == full_batch_size:
      train_iterator = full_batch_iterator
      if self._per_host_learner:
        # Batches are used as they come, so a smaller last batch is a train
        # micro-batch of its own: check every batch like the configured size.
        train_iterator = self._check_per_host_batches(
            train_iterator, "train batch"
        )
    else:
      train_iterator = self._create_micro_batch_iterator(
          full_batch_iterator, iterator_batch_size
      )
    if self._per_host_learner:
      # Every process stops at the same fetch, the first one that some process
      # has no data for, so all processes run the same multi-process programs.
      train_iterator = _ProcessSyncedIterator(train_iterator, "train")
    return train_iterator

  def _shard_batch_for_process(self, batch: TrainingInputT) -> TrainingInputT:
    """This process's prompt shard of a global batch (per-host learner).

    `HostLocalRolloutConfig.prompt_sharding` of the cluster config picks the
    rows. "stride" (the default) takes the `[process_index::process_count]`
    stride. "length_balanced" takes this process's part of
    `balanced_shard_indices` over the prompt lengths: the per-host rollouts
    end together, so fewer hosts wait at the train step for the host with the
    longest prompts. "calibrated" takes this process's part of the
    `per_host_routing` plan, which places the prompt groups by their predicted
    rollout cost from a frozen calibration (`PerHostRoutingConfig`); if the
    planner fails, the batch gets the "length_balanced" shard. Same rows per
    process; the union is unchanged.

    With "calibrated", the first batch compares the routing seed and the
    calibration content across processes, a collective that processes with
    another `prompt_sharding` do not join: set `prompt_sharding` identically
    on all processes, or the first batch can hang.

    Args:
      batch: A global batch.

    Returns:
      This process's shard.
    """
    indices = None
    host_local_rollout = self.rl_engine.cluster_config.host_local_rollout
    # A batch without prompts gets the error of `shard_batch_by_process`.
    if (
        host_local_rollout is not None
        and isinstance(batch, dict)
        and "prompts" in batch
    ):
      sharding = host_local_rollout.prompt_sharding
      if sharding == "calibrated":
        if self._per_host_router is None:
          self._per_host_router = _PerHostRouter(host_local_rollout.routing)
        indices = self._per_host_router.shard_indices(
            batch["prompts"],  # pyrefly: ignore[bad-argument-type]
            self._num_generations(),
        )
      # "length_balanced", and the fallback of "calibrated".
      if indices is None and sharding in ("length_balanced", "calibrated"):
        lengths = _prompt_lengths(
            batch["prompts"]  # pyrefly: ignore[bad-argument-type]
        )
        indices = balanced_shard_indices(lengths, jax.process_count())[
            jax.process_index()
        ]
    return shard_batch_by_process(
        batch, jax.process_index(), jax.process_count(), indices
    )

  def _shard_eval_batch_for_process(
      self, batch: TrainingInputT
  ) -> TrainingInputT:
    """`_shard_batch_for_process` for an eval batch, with its row check.

    Eval batches are not re-batched: each one, including a smaller last one,
    reaches `shard_input` in the trainer's eval step (and the per-host logprob
    chunks) with its own row count, so it gets the train micro-batch's check.

    Args:
      batch: A global eval batch.

    Returns:
      This process's shard.
    """
    local = self._shard_batch_for_process(batch)
    self._check_per_host_rows(
        len(local["prompts"]),  # pyrefly: ignore[bad-argument-type]
        "eval batch",
        leading_dim_factor=jax.process_count(),
    )
    return local

  def _check_per_host_batches(
      self, batches: Iterator[TrainingInputT], what: str
  ) -> Iterator[TrainingInputT]:
    """Yields `batches`, checking the rows of each (`_check_per_host_rows`)."""
    process_count = jax.process_count()
    for batch in batches:
      self._check_per_host_rows(
          len(batch["prompts"]),  # pyrefly: ignore[bad-argument-type]
          what,
          leading_dim_factor=process_count,
      )
      yield batch

  def _per_host_size(self, size: int | None, name: str) -> int | None:
    """Divides a configured global batch size by the process count.

    Only under the per-host learner (`_per_host_learner`); otherwise returns
    `size` as is.

    Args:
      size: The configured size, or None.
      name: Its name, for the error message.

    Returns:
      This process's share of `size`, or `size`.

    Raises:
      ValueError: `size` is not divisible by the process count.
    """
    if size is None or not self._per_host_learner:
      return size
    process_count = jax.process_count()
    if size % process_count:
      raise ValueError(
          f"Per-host learner: {name}={size} must be divisible by the"
          f" {process_count} processes (batch sizes are global)."
      )
    return size // process_count

  def _trainer_side_logps_passes(self) -> list[str]:
    """Logprob passes this learner runs on the trainer side.

    These passes (`RLEngine.get_ref_per_token_logps` and
    `get_actor_per_token_logps`) score the learner's rows with a model on a
    trainer-side mesh. Under the per-host learner they get process-local rows,
    which `RLEngine` globalises with `leading_dim_factor=jax.process_count()`,
    so their chunks are checked against the data axis
    (`_check_per_host_batch_sizes`). The base learner runs the reference pass
    when `beta != 0`; learners with other trainer-side passes extend this
    (see `GRPOLearner`).

    Returns:
      A description of each pass that runs; empty if none does.
    """
    if self.algo_config.beta != 0.0:
      return [f"reference logprobs (beta={self.algo_config.beta})"]
    return []

  def _data_axis_names(self) -> tuple[str, ...]:
    """The mesh axes that shard the rows (axis 0) of the trainer's inputs."""
    pspec = jax.sharding.PartitionSpec(
        *self._training_config.data_sharding_axis
    )
    if not pspec or pspec[0] is None:
      raise ValueError(
          "Per-host learner: data_sharding_axis"
          f" {self._training_config.data_sharding_axis} does not shard the"
          " rows, so shard_input would replicate process-local data."
      )
    if len(pspec) > 1:
      raise ValueError(
          "Per-host learner: data_sharding_axis"
          f" {self._training_config.data_sharding_axis} has {len(pspec)}"
          " entries, which cannot shard 1-D per-row tensors (e.g."
          " advantages) with leading_dim_factor > 1. Use a 1-entry axis"
          " spec such as ('fsdp',) or (('dp', 'fsdp'),)."
      )
    return pspec[0] if isinstance(pspec[0], tuple) else (pspec[0],)

  def _check_disjoint_data_coordinates(self) -> None:
    """Fails fast unless every process holds its own rows of the global meshes.

    Under the per-host learner the processes' rows differ. `shard_input` (via
    `jax.make_array_from_process_local_data`) places a process's rows on the
    coordinates of the data sharding axes that its devices hold. Were a
    coordinate held by devices of two processes (e.g. 2 hosts with an actor
    mesh of `fsdp=1, tp=8`, or 4 hosts with `fsdp=2, tp=8`), their different
    rows would be taken for replicas of the same rows, and the model would
    silently train on a wrong batch. Checks every mesh the per-host rows reach
    (all but the host-local rollout mesh) that has the data axes.

    Raises:
      ValueError: Devices of different processes hold the same coordinate of
        the data sharding axes of a mesh.
    """
    data_axes = self._data_axis_names()
    for role, mesh in self.rl_engine.cluster_config.role_to_mesh.items():
      if role == rl_engine_lib.Role.ROLLOUT or any(
          axis not in mesh.shape for axis in data_axes
      ):
        continue
      shared = _shared_data_coordinates(
          mesh.devices, mesh.axis_names, data_axes
      )
      if shared:
        coordinate, processes = next(iter(shared.items()))
        raise ValueError(
            f"Per-host learner: processes {processes} hold the same"
            f" coordinate {coordinate} of the data sharding axes {data_axes}"
            f" of the {role.value} mesh {dict(mesh.shape)}, so their"
            " different rows would be taken for replicas of the same rows."
            " Every process must hold its own coordinates of the data axes,"
            " e.g. with a data axis that spans the processes."
        )

  def _data_axis_size(self) -> int:
    """Actor-mesh size of the data sharding axis of the rows (axis 0)."""
    mesh = self.rl_engine.cluster_config.role_to_mesh[rl_engine_lib.Role.ACTOR]
    names = self._data_axis_names()
    for name in names:
      if name not in mesh.shape:
        raise ValueError(
            f"Per-host learner: data sharding axis {name!r} is not in the"
            f" actor mesh {dict(mesh.shape)}, so shard_input would replicate"
            " process-local data."
        )
    return math.prod(mesh.shape[name] for name in names)

  def _check_per_host_rows(
      self, prompts: int, what: str, leading_dim_factor: int | None = None
  ) -> None:
    """Fails fast where `shard_input` would fail to shard process-local rows.

    Under the per-host learner the processes' rows differ, so they must never
    be treated as replicated. Both the trainer's train/eval steps and the
    trainer-side logprob passes call `shard_input` with
    `leading_dim_factor=jax.process_count()`, so the global row count
    (`rows * leading_dim_factor`) must divide the data axis.

    Args:
      prompts: Per-host prompts of the batch, `_num_generations()` rows each.
      what: The batch, for the error message.
      leading_dim_factor: The `leading_dim_factor` the rows reach `shard_input`
        with; defaults to `jax.process_count()`.

    Raises:
      ValueError: The rows do not divide the data axis.
    """
    if leading_dim_factor is None:
      leading_dim_factor = jax.process_count()
    rows = prompts * (self._num_generations() or 1)
    axis_size = self._data_axis_size()
    if (rows * leading_dim_factor) % axis_size:
      counted = (
          "process-local rows"
          if leading_dim_factor == 1
          else f"local rows x {leading_dim_factor} processes"
      )
      raise ValueError(
          f"Per-host learner: the per-host {what} has {rows} rows;"
          f" shard_input judges {rows * leading_dim_factor} ({counted}), which"
          f" is not divisible by the data axis size {axis_size}."
      )

  def _run_global_step(
      self,
      full_batch_size: int,
      mini_batch_size: int,
      service_target_batch_size: int,
      iterator_steps_per_mini_batch: int,
      train_iterator: Iterator[TrainingInputT],
      eval_ds: Iterable[TrainingInputT] | None,
      skip_jit: bool,
  ) -> None:
    """Run one global step."""
    if self.algo_config.score_centering and mini_batch_size < full_batch_size:
      raise ValueError(
          "score_centering needs one on-policy update per batch:"
          " num_iterations=1 and mini_batch_size >= the batch size."
      )
    for _ in range(full_batch_size // mini_batch_size):
      initial_steps = self._iter_steps

      with self.rl_engine.perf.span_group("mini_batch_step"):
        self._run_mini_batch_step(
            initial_steps,
            mini_batch_size,
            service_target_batch_size,
            iterator_steps_per_mini_batch,
            train_iterator,
            eval_ds,
            skip_jit,
        )

      # sync the iter steps with internel trainer, this is based on the
      # assumption that the trainer internally doesn't reset the iter steps.
      # there is current a unit test to ensure this assumption.
      self._iter_steps = self.rl_engine.actor_trainer.iter_steps

  def _run_mini_batch_step(
      self,
      initial_steps: int,
      mini_batch_size: int,
      service_target_batch_size: int,
      iterator_steps_per_mini_batch: int,
      train_iterator: Iterator[TrainingInputT],
      eval_ds: Iterable[TrainingInputT] | None,
      skip_jit: bool,
  ) -> None:
    """Run one mini batch step."""
    with self.rl_engine.perf.span_group("micro_batch_steps"):
      self._run_all_micro_batch_steps(
          initial_steps,
          mini_batch_size,
          service_target_batch_size,
          iterator_steps_per_mini_batch,
          train_iterator,
          eval_ds,
          skip_jit,
      )

  def _run_all_micro_batch_steps(
      self,
      initial_steps: int,
      mini_batch_size: int,
      service_target_batch_size: int,
      iterator_steps_per_mini_batch: int,
      train_iterator: Iterator[TrainingInputT],
      eval_ds: Iterable[TrainingInputT] | None,
      skip_jit: bool,
  ) -> None:
    """Run all micro batch steps."""

    # reserve 1 for None and the other for repeated interable
    # if batch_repeat > 1
    train_data_queue = queue_lib.SimpleDataQueue(
        maxsize=iterator_steps_per_mini_batch * self._num_iterations() + 1
    )
    # Use an unbounded queue for evaluation data.
    eval_data_queue = queue_lib.SimpleDataQueue(maxsize=0)

    future = self.executor.submit(
        self._prepare_data,
        iterator=train_iterator,
        proceed_num_steps=iterator_steps_per_mini_batch,
        sample_repeat=self._num_generations(),
        batch_repeat=self._num_iterations(),
        service_target_batch_size=service_target_batch_size,
        data_queue=train_data_queue,
        async_loading=self.can_enable_async_rollout,
        mode=rl_engine_lib.Mode.TRAIN,
    )

    def queue_iterator():
      while True:
        item = train_data_queue.get(block=True)
        if item is None:
          break
        yield item

    train_data_gen = queue_iterator()
    if self._packing_enabled:
      assert self._training_config.max_seq_tokens_per_device is not None
      mesh = self.rl_engine.cluster_config.role_to_mesh[
          rl_engine_lib.Role.ACTOR
      ]
      # The packed batch size must be a multiple of the FSDP and DP mesh axis
      # sizes.
      pack_size = rl_utils.compute_pack_size(mesh)

      logging.info(
          "Using sequence packing with max_seq_tokens_per_device: %d, "
          " pack_size: %d",
          self._training_config.max_seq_tokens_per_device,
          pack_size,
      )
      # Update boundary in sequences (mini-batch semantics): packing is
      # independent of any micro-batch/streaming granularity.
      train_data_gen = rl_utils.pack_sequences(
          train_data_gen,
          self._training_config.max_seq_tokens_per_device,
          sequences_per_update=mini_batch_size * self._num_generations(),
          pack_size=pack_size,
          max_segments_per_packed_row=getattr(
              self._training_config, "max_segments_per_packed_row", None
          ),
      )

    curr_eval_ds = None
    with jax.profiler.StepTraceAnnotation("trainer", step_num=initial_steps):
      while True:
        with sft_utils.time_measure(suppress_logging=True) as timer:
          try:
            curr_train_ds = next(train_data_gen)
          except StopIteration:
            break

        if self.can_enable_async_rollout:
          self.rl_engine.buffer_metrics(
              {
                  "actor_dequeue_time": (
                      timer(),
                      np.mean,
                  ),
              },
              mode=rl_engine_lib.Mode.TRAIN,
          )

        if (
            eval_ds
            and not curr_eval_ds
            and self.rl_engine.actor_trainer.train_steps
            % self.rl_engine.cluster_config.training_config.eval_every_n_steps
            == 0
        ):
          self._eval_iter_steps = 0
          self._prepare_data(
              iterator=iter(eval_ds),
              proceed_num_steps=-1,
              sample_repeat=self._num_generations(),
              batch_repeat=1,
              service_target_batch_size=service_target_batch_size,
              data_queue=eval_data_queue,
              async_loading=False,
              mode=rl_engine_lib.Mode.EVAL,
          )
          curr_eval_ds = eval_data_queue.get(block=True)
        self.rl_engine.update_actor(
            curr_train_ds,
            curr_eval_ds,
            skip_jit,
        )  # loop over μ num_iterations
        if hasattr(self.rl_engine, "critic_trainer"):
          self.rl_engine.update_critic(
              curr_train_ds,
              curr_eval_ds,
              skip_jit,
          )  # loop over μ num_iterations

    # call to throw stop iteration as a signal to break the loop
    future.result()

  @property
  def rl_cluster(self) -> rl_engine_lib.RLEngine:
    """Alias for backward compatibility."""
    return self.rl_engine

  @rl_cluster.setter
  def rl_cluster(self, value: rl_engine_lib.RLEngine) -> None:
    self.rl_engine = value
