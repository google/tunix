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
from concurrent import futures
import hashlib
import itertools
import math
import os
import re
from typing import Any, Callable, Dict, Generic, Iterable, Iterator, List, Sequence, TypeAlias, TypeVar

from absl import logging
import jax
from jax.experimental import multihost_utils
import numpy as np
from tunix.common import datatypes
from tunix.perf.experimental import constants as perf_constants
from tunix.rl import algorithm_config as algo_config_lib
from tunix.rl import common
from tunix.rl import function_registry
from tunix.rl import packing
from tunix.rl import per_host_routing
from tunix.rl import reward_manager
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl import utils as rl_utils
from tunix.rl.queue import data_queue as queue_lib
from tunix.sft import sharding_utils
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


def _env_flag(name: str, default: str = "0") -> bool:
  """True iff the environment variable `name` is set to 1/true/True."""
  return (os.environ.get(name, default) or default).strip() in (
      "1",
      "true",
      "True",
  )


def per_host_learner_enabled() -> bool:
  """Whether the per-host learner is on (TUNIX_PER_HOST_LEARNER=1, >1 process).

  Multi-controller JAX (one process per host, `jax.distributed`, no Pathways)
  with a host-local in-process rollout engine: every process feeds the same
  global batch stream, takes its own 1/N prompt shard, rolls it out on its
  own engine, computes rewards and advantages for it, and feeds it to the
  shared train step as process-local data (`shard_input` assembles the global
  array with `jax.make_array_from_process_local_data`). The train step's
  gradient reduction is the only cross-host step of a cycle besides the
  weight publish. All configured batch sizes stay GLOBAL and are divided by
  the process count, so one optimizer update still covers one global
  mini-batch.
  """
  return _env_flag("TUNIX_PER_HOST_LEARNER") and jax.process_count() > 1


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
  num_rows = len(batch["prompts"])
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
  out = {}
  for key, value in batch.items():
    if isinstance(value, datatypes.TensorLike):
      aligned = len(value.shape) > 0 and value.shape[0] == num_rows
    else:
      aligned = isinstance(value, (list, tuple)) and len(value) == num_rows
    if not aligned:
      out[key] = value
    elif isinstance(value, (np.ndarray, jax.Array)):
      out[key] = value[rows]
    elif isinstance(value, datatypes.TensorLike):
      # Other tensors (e.g. torch): a host copy, as the micro-batch iterator
      # (`_create_micro_batch_iterator`) makes of them.
      out[key] = np.asarray(value)[rows]
    else:
      value = list(value)
      out[key] = (
          value[rows] if isinstance(rows, slice) else [value[i] for i in rows]
      )
  return out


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
  """
  order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
  bins = [[] for _ in range(process_count)]
  for round_index, start in enumerate(range(0, len(order), process_count)):
    hosts = range(process_count)
    if round_index % 2:
      hosts = reversed(hosts)
    for host, row in zip(hosts, order[start : start + process_count]):
      bins[host].append(row)
  return [sorted(b) for b in bins]


_ROUTING_ENV = "TUNIX_PER_HOST_ROUTING"
_ROUTING_CALIBRATION_ENV = "TUNIX_PER_HOST_ROUTING_CALIBRATION"
_ROUTING_SEED_ENV = "TUNIX_PER_HOST_ROUTING_SEED"
# TUNIX_PER_HOST_ROUTING values (lower-cased) that leave routing off.
_ROUTING_OFF = ("", "0", "off", "false", "none")


def _routing_setting() -> str | None:
  """The TUNIX_PER_HOST_ROUTING value, or None when routing is off.

  Returns:
    The value, or None if the variable is unset or off (the default).
    `_PerHostRouter` checks that it is one of `per_host_routing.POLICIES`.
  """
  value = os.environ.get(_ROUTING_ENV, "").strip()
  return None if value.lower() in _ROUTING_OFF else value


def _routing_seed(value: str) -> int:
  """A TUNIX_PER_HOST_ROUTING_SEED value as an int >= 0."""
  try:
    seed = int(value)
  except ValueError:
    seed = -1
  if seed < 0:
    raise ValueError(f"{_ROUTING_SEED_ENV}={value!r} must be an int >= 0.")
  return seed


def _load_routing_calibration() -> dict[str, Any] | None:
  """The TUNIX_PER_HOST_ROUTING_CALIBRATION calibration, or None.

  Without a usable calibration the calibrated policy gives every batch the
  balanced shard (its planner fallback), so a missing or invalid file only
  warns.

  Returns:
    The loaded calibration, or None if the variable is unset or the file
    cannot be used.
  """
  path = os.environ.get(_ROUTING_CALIBRATION_ENV, "").strip()
  if not path:
    logging.warning(
        "%s=calibrated without %s: every batch gets the balanced shard.",
        _ROUTING_ENV,
        _ROUTING_CALIBRATION_ENV,
    )
    return None
  try:
    calibration = per_host_routing.load_calibration(path)
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning(
        "%s: cannot use the calibration %s (%r): every batch gets the"
        " balanced shard.",
        _ROUTING_CALIBRATION_ENV,
        path,
        e,
    )
    return None
  logging.info(
      "%s: loaded calibration %s (sha16 %s, %d prompts with history).",
      _ROUTING_CALIBRATION_ENV,
      path,
      calibration["sha16"],
      len(calibration["history"] or {}),
  )
  return calibration


class _PerHostRouter:
  """One process's TUNIX_PER_HOST_ROUTING state (per-host learner).

  Built on the first routed batch: reads the seed and, for "calibrated", the
  calibration once, then checks that every process routes with the same
  TUNIX_PER_HOST_ROUTING and TUNIX_PER_HOST_ROUTING_SEED values and the same
  calibration content. Every process plans the partition of the global batch
  on its own, so the plans agree only if these do (and `str` of every prompt
  is the same on every process). The values are validated after the check,
  so a value that is wrong on some processes fails on all of them instead of
  leaving the others waiting in the check.
  """

  def __init__(self, setting: str):
    seed_text = os.environ.get(_ROUTING_SEED_ENV, "").strip() or "0"
    self._calibration = (
        _load_routing_calibration() if setting == "calibrated" else None
    )
    # (policy used, fallback reasons) of the last routed batch.
    self._status = None
    self._check_processes_agree(setting, seed_text)
    if setting not in per_host_routing.POLICIES:
      raise ValueError(
          f"{_ROUTING_ENV}={setting!r}: expected off or one of"
          f" {', '.join(per_host_routing.POLICIES)}."
      )
    self._policy = setting
    self._seed = _routing_seed(seed_text)

  def _check_processes_agree(self, setting: str, seed_text: str) -> None:
    """Asserts that all processes have these values and calibration content."""
    sha16 = None
    if self._calibration is not None:
      sha16 = per_host_routing.calibration_sha16(self._calibration)
    digest = hashlib.sha256(
        f"{setting}|{seed_text}|{sha16}".encode("utf-8")
    ).digest()
    multihost_utils.assert_equal(
        np.frombuffer(digest[:16], dtype=np.uint32),
        fail_message=(
            f"{_ROUTING_ENV}: the processes route with different settings;"
            f" this process has {_ROUTING_ENV}={setting!r},"
            f" {_ROUTING_SEED_ENV}={seed_text!r}, calibration sha16={sha16}"
        ),
    )

  def shard_indices(
      self, prompts: Sequence[Any], num_generations: int
  ) -> List[int] | None:
    """This process's sorted rows of a global batch, or None to fall back.

    Fails closed: if routing raises, logs a rate-limited warning and returns
    None, and the batch gets the shard it would get without
    TUNIX_PER_HOST_ROUTING. Every process routes the same batch with the same
    settings, so all processes fall back together.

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
          self._policy,
      )
      indices = shards[jax.process_index()]
    except Exception as e:  # pylint: disable=broad-exception-caught
      self._status = None
      logging.log_every_n(
          logging.WARNING,
          "%s=%s failed (%r): the batch gets the shard it would get without"
          " %s.",
          100,
          _ROUTING_ENV,
          self._policy,
          e,
          _ROUTING_ENV,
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
        "%s=%s: %s shard (fallbacks: %s); prompt groups per process %s, %s"
        " with calibration history, %s out of the calibrated size range.",
        _ROUTING_ENV,
        self._policy,
        plan.policy_used,
        "; ".join(plan.fallback_chain) or "none",
        list(plan.counts),
        plan.n_history,
        plan.n_ood,
    )
    self._status = status
    return indices


class _ProcessShardedIterable:
  """Re-iterable view of a batch iterable that yields this process's shards."""

  def __init__(
      self,
      iterable: Iterable[TrainingInputT],
      shard_fn: Callable[[TrainingInputT], TrainingInputT],
  ):
    self._iterable = iterable
    self._shard_fn = shard_fn

  def __iter__(self) -> Iterator[TrainingInputT]:
    for batch in self._iterable:
      yield self._shard_fn(batch)


class RLLearner(abc.ABC, Generic[TConfig]):
  """Base class that should be extended by specific RL algorithms."""

  # TUNIX_PER_HOST_ROUTING state, built on the first routed batch.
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
    per_host = per_host_learner_enabled()
    local_size = self._per_host_size if per_host else (lambda size, _: size)
    if per_host:
      if self._packing_enabled:
        raise NotImplementedError(
            "TUNIX_PER_HOST_LEARNER=1 does not support sequence packing: the"
            " number of packed chunks is data dependent, so processes would"
            " run different numbers of train steps."
        )
      logps_passes = self._per_host_trainer_side_logps()
      if logps_passes and not sharding_utils.per_host_safe_logps_enabled():
        raise ValueError(
            "TUNIX_PER_HOST_LEARNER=1 with "
            + " and ".join(logps_passes)
            + " needs TUNIX_PER_HOST_SAFE_LOGPS=1: the stock"
            " RLCluster.get_ref_per_token_logps/get_actor_per_token_logps"
            " slice the globalised batch with process-local offsets, so every"
            " process but the first would score another process's rows."
        )
      if self.can_enable_async_rollout:
        # Asynchronous loading runs `_prepare_data` (rollout and the per-host
        # reference/trainer logprob programs) on the executor thread while the
        # main thread runs train steps. Those are multi-process programs, which
        # every process must launch in the same order; from two threads they
        # can interleave differently on different processes and hang.
        logging.warning(
            "TUNIX_PER_HOST_LEARNER=1: the actor and rollout are not"
            " colocated, but asynchronous rollout is turned off. Data loading"
            " stays synchronous so that every process launches its"
            " multi-process programs (logprobs, train steps) in the same order."
        )
        self.can_enable_async_rollout = False
      train_ds = _ProcessShardedIterable(
          train_ds, self._shard_batch_for_process
      )
      if eval_ds is not None:
        eval_ds = _ProcessShardedIterable(
            eval_ds, self._shard_eval_batch_for_process
        )
      self._rollout_micro_batch_size = local_size(
          self._training_config.rollout_micro_batch_size,
          "rollout_micro_batch_size",
      )
      self._compute_logps_micro_batch_size = local_size(
          self._training_config.compute_logps_micro_batch_size,
          "compute_logps_micro_batch_size",
      )
      # Rewards, completion lengths and metric fns see this process's shard
      # only: reduce them across processes before they are logged (see
      # `RLEngine.reduce_metrics_across_processes` for which are exact).
      self.rl_engine.enable_cross_process_metrics()
    full_batch_iterator = iter(train_ds)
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
    if per_host:
      self._check_per_host_data_axis(
          iterator_batch_size,
          self._compute_logps_micro_batch_size
          if self._per_host_trainer_side_logps()
          else None,
      )
      logging.info(
          "Per-host learner (TUNIX_PER_HOST_LEARNER=1): process %d/%d trains"
          " on its own prompt shard: full_batch_size=%d mini_batch_size=%d"
          " train_micro_batch_size=%s rollout_micro_batch_size=%d"
          " compute_logps_micro_batch_size=%d (global sizes / %d).",
          jax.process_index(),
          jax.process_count(),
          full_batch_size,
          mini_batch_size,
          train_micro_batch_size,
          self._rollout_micro_batch_size,
          self._compute_logps_micro_batch_size,
          jax.process_count(),
      )

    # if the iterator batch size is the same as the full batch size, we can
    # use the full batch iterator directly.
    if iterator_batch_size == full_batch_size:
      train_iterator = full_batch_iterator
      if per_host:
        # Batches are used as they come, so a smaller last batch is a train
        # micro-batch of its own: check every batch like the configured size.
        train_iterator = self._check_per_host_batches(
            train_iterator, "train batch"
        )
    else:
      train_iterator = self._create_micro_batch_iterator(
          full_batch_iterator, iterator_batch_size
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
        # Every process leaves the loop at the same step; `close` logs the
        # remaining buffers.
        self.rl_engine.reduce_metrics_across_processes(include_current=True)
    finally:
      self.rl_engine.close()

  def _shard_batch_for_process(self, batch: TrainingInputT) -> TrainingInputT:
    """This process's prompt shard of a global batch (per-host learner).

    With TUNIX_PER_HOST_BALANCED_SHARD=1 the shard is length-balanced instead
    of the `[process_index::process_count]` stride: the per-host rollouts end
    together, so fewer hosts wait at the train step for the host with the
    longest prompts. Same rows per process; the union is unchanged.

    TUNIX_PER_HOST_ROUTING=calibrated|balanced|stride supersedes it with the
    `per_host_routing` planner: "calibrated" places prompt groups by their
    predicted rollout cost from a frozen calibration
    (TUNIX_PER_HOST_ROUTING_CALIBRATION; seed TUNIX_PER_HOST_ROUTING_SEED),
    "balanced" and "stride" are the two shards above. If routing fails, the
    batch gets the shard it would get without TUNIX_PER_HOST_ROUTING. Set
    every TUNIX_PER_HOST_ROUTING* variable identically on all processes: the
    first routed batch compares the settings across processes, and a process
    with routing off does not take part in that check, so a process that has
    routing off while the others have it on can hang the first batch.

    Args:
      batch: A global batch.

    Returns:
      This process's shard.
    """
    indices = None
    setting = _routing_setting()
    # A batch without prompts gets the error of `shard_batch_by_process`.
    if setting is not None and isinstance(batch, dict) and "prompts" in batch:
      if self._per_host_router is None:
        self._per_host_router = _PerHostRouter(setting)
      indices = self._per_host_router.shard_indices(
          batch["prompts"],  # pyrefly: ignore[bad-argument-type]
          self._num_generations(),
      )
    if indices is None and _env_flag("TUNIX_PER_HOST_BALANCED_SHARD"):
      lengths = []
      for prompt in batch["prompts"]:  # pyrefly: ignore[not-iterable]
        try:
          lengths.append(len(prompt))
        except TypeError:
          lengths.append(0)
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
    self._check_per_host_rows(len(local["prompts"]), "eval batch")  # pyrefly: ignore[bad-argument-type]
    return local

  def _check_per_host_batches(
      self, batches: Iterator[TrainingInputT], what: str
  ) -> Iterator[TrainingInputT]:
    """Yields `batches`, checking the rows of each (`_check_per_host_rows`)."""
    for batch in batches:
      self._check_per_host_rows(len(batch["prompts"]), what)  # pyrefly: ignore[bad-argument-type]
      yield batch

  def _per_host_size(self, size: int | None, name: str) -> int | None:
    """Divides a configured global batch size by the process count."""
    if size is None:
      return None
    process_count = jax.process_count()
    if size % process_count:
      raise ValueError(
          f"TUNIX_PER_HOST_LEARNER=1: {name}={size} must be divisible by the"
          f" {process_count} processes (batch sizes are global)."
      )
    return size // process_count

  def _per_host_trainer_side_logps(self) -> list[str]:
    """Trainer-side logprob passes the algorithm config turns on.

    Under the per-host learner they need TUNIX_PER_HOST_SAFE_LOGPS=1. Mirrors
    GRPOLearner: reference logps when beta != 0; trainer (actor) logps when
    score_centering is off and use_rollout_logps is off or sampler_is/
    sampler_rs/seq_logprob_error_threshold is set.

    Returns:
      A description of each pass that runs; empty if none does.
    """
    cfg = self.algo_config
    passes = []
    if cfg.beta != 0.0:
      passes.append(f"reference logprobs (beta={cfg.beta})")
    reasons = [] if cfg.use_rollout_logps else ["use_rollout_logps=False"]
    reasons += [
        f"{name}={value!r}"
        for name, value in (
            ("sampler_is", cfg.sampler_is),
            ("sampler_rs", cfg.sampler_rs),
            ("seq_logprob_error_threshold", cfg.seq_logprob_error_threshold),
        )
        if value is not None
    ]
    if reasons and not cfg.score_centering:
      passes.append(f"trainer logprobs ({', '.join(reasons)})")
    return passes

  def _data_axis_size(self) -> int:
    """Actor-mesh size of the trainer's data sharding axes (their product)."""
    mesh = self.rl_engine.cluster_config.role_to_mesh[rl_engine_lib.Role.ACTOR]
    axis_size = 1
    for axis in self._training_config.data_sharding_axis:
      for name in axis if isinstance(axis, tuple) else (axis,):
        if name is None:
          continue
        if name not in mesh.shape:
          raise ValueError(
              f"TUNIX_PER_HOST_LEARNER=1: data sharding axis {name!r} is not"
              f" in the actor mesh {dict(mesh.shape)}; shard_input would"
              " replicate process-local data."
          )
        axis_size *= mesh.shape[name]
    return axis_size

  def _check_per_host_rows(self, prompts: int, what: str) -> None:
    """Fails fast where `shard_input` would silently replicate local data.

    `shard_input` falls back to a replicated sharding when the leading
    dimension of the input is not divisible by the global data axis size
    (judged by the process-local rows, or by local rows x process count with
    TUNIX_PER_HOST_SAFE_LOGPS=1). Process-local rows that differ between
    processes must never be treated as replicated.

    Args:
      prompts: Per-host prompts of the batch, `_num_generations()` rows each.
      what: The batch, for the error message.

    Raises:
      ValueError: `shard_input` would replicate the batch.
    """
    rows = prompts * (self._num_generations() or 1)
    global_rows = sharding_utils.per_host_safe_logps_enabled()
    factor = jax.process_count() if global_rows else 1
    axis_size = self._data_axis_size()
    if (rows * factor) % axis_size:
      counted = (
          "local rows x process count (TUNIX_PER_HOST_SAFE_LOGPS=1)"
          if global_rows
          else "process-local rows"
      )
      raise ValueError(
          f"TUNIX_PER_HOST_LEARNER=1: the per-host {what} has {rows} rows;"
          f" shard_input judges {rows * factor} ({counted}), which is not"
          f" divisible by the data axis size {axis_size}, so it would"
          " replicate process-local data."
      )

  def _check_per_host_data_axis(
      self,
      train_micro_batch_size: int,
      logps_micro_batch_size: int | None,
  ) -> None:
    """Checks the configured per-host batch sizes (`_check_per_host_rows`).

    Args:
      train_micro_batch_size: Per-host prompts per train micro-batch.
      logps_micro_batch_size: Per-host prompts per reference/trainer logps
        chunk, or None if no trainer-side logps pass runs.
    """
    self._check_per_host_rows(train_micro_batch_size, "train micro-batch")
    if logps_micro_batch_size is not None:
      self._check_per_host_rows(
          logps_micro_batch_size, "reference/trainer logps chunk"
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
