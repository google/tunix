# Copyright 2026 Google LLC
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

"""Base class for Agentic RL Learners."""

from __future__ import annotations
import abc
import time
import asyncio
import collections
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import dataclasses
import itertools
import math
import os
import queue
import threading
from typing import Any, AsyncIterator, Callable, Dict, Generic, Iterable, Iterator, List, Sequence, Type, TypeAlias, TypeVar, Optional, Set

from absl import logging
import flax
import jax
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint import v1 as ocp
from tunix.common import datatypes as common_datatypes
from tunix.perf.experimental import constants as perf_constants
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.agents import base_agent
from tunix.rl.agentic.agents import model_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.environments import task_environment
from tunix.rl.agentic.pipeline import rollout_orchestrator
from tunix.rl.agentic.rewards import reward  # pylint: disable=unused-import
from tunix.rl.agentic import utils as agentic_utils
from tunix.rl.algo import algorithm_config as algo_config_lib
from tunix.rl.algo import function_registry
from tunix.rl.algo import reward_manager  # pylint: disable=unused-import
from tunix.rl.common import packing
from tunix.rl.common import train_common as common
from tunix.rl.infra.orchestrator import sub_batch_checkpoint
from tunix.rl.infra.queue import data_queue as queue_lib
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import trajectory_collect_engine
from tunix.rl import utils as rl_utils
from tunix.sft import checkpoint_options
from tunix.sft import utils as sft_utils
from tunix.utils import compat

ArrayLike: TypeAlias = common_datatypes.ArrayLike
TrainingInputT = Dict[str, List[str] | ArrayLike]
RewardFn = Callable[..., List[float]]
MetricFn = Callable[..., rl_engine_lib.MetricsT]


@flax.struct.dataclass(frozen=True)
class TrainExample(common.TrainExample):
  policy_version: np.ndarray | None = None

  # Includes environment/template tokens; distinct from sampled-token loss mask.
  completion_attention_mask: jax.Array | None = None


# What training consumes of a group: its train examples, or the group itself
# when the consumer converts it.
_TrainItem: TypeAlias = TrainExample | list[agent_types.TrajectoryItem]


@dataclasses.dataclass(slots=True, kw_only=True)
class AgenticRLConfig(algo_config_lib.AlgorithmConfig):
  """Base configuration for Agentic RL algorithms.

  Attributes:
    system_prompt: System prompt for the agent.
    reward_mode: The reward computation mode. Defaults to `"env"`, which uses
      environment `trajectory_rewards` (`AgenticSequenceRewardManager`) and
      sums `reward_fns` on top when `reward_fns` are provided.
    max_response_length: Maximum number of tokens for each episode.
    max_concurrency: Maximum number of concurrent requests to the rollout
      engines.
    off_policy_steps: Number of off-policy steps can be accepted before a
      policy update.
    num_generations: Number of samples per prompt.
    num_iterations: Number of iterations per batch.
    episode_timeout: Timeout for each episode in seconds.
    sub_batch_checkpointing: Whether to persist each global step's generated
      rollouts so that a restart resumes the step instead of regenerating them.
      Requires `training_config.checkpoint_root_directory` and a trainer
      checkpoint at every global-step boundary and none inside a step. A
      restart retrains the step from its start, scoring the restored rollouts
      again, and must keep the dataset and its order, the batch sizes,
      `gradient_accumulation_steps`, `num_generations` and `num_iterations`;
      other settings may change.
  """

  system_prompt: str = ""
  # TODO(tsbao): we need to update the scripts that uses max_tokens_to_generate
  # once this new agentic_rl_learner is used.
  reward_mode: str = "env"
  max_response_length: int = 1024
  max_concurrency: int = 32
  off_policy_steps: int = 0
  num_generations: int = 1
  num_iterations: int = 1
  episode_timeout: float = 1800.0
  filter_statuses: Optional[Set] = None
  overlong_filter: bool = False
  use_rollout_logps: bool = True
  sub_batch_checkpointing: bool = False


TConfig = TypeVar("TConfig", bound=AgenticRLConfig)


class AgenticRLLearner(abc.ABC, Generic[TConfig]):
  """Base class for Agentic RL Learners using asynchronous rollouts."""

  class _AsyncQueueIterator:
    """Async iterator that yields items from a sync queue."""

    def __init__(
        self,
        q: queue.Queue[TrainingInputT | None],
        loop: asyncio.AbstractEventLoop,
    ):
      self.q = q
      self.loop = loop

    def __aiter__(self):
      return self

    async def __anext__(self):
      item = await self.loop.run_in_executor(None, self.q.get)
      if item is None:
        raise StopAsyncIteration
      return item

  @compat.alias_init_param("rl_cluster", "rl_engine")
  def __init__(
      self,
      rl_engine: rl_engine_lib.RLEngine,
      algo_config: TConfig,
      reward_fns: RewardFn | List[RewardFn] | None = None,
      chat_parser: Any | None = None,
      metric_fns: Sequence[MetricFn] | None = None,
      agent_class: Type[
          base_agent.ConversationAgentBase
      ] = model_agent.ModelAgent,
      agent_kwargs: Dict[str, Any] | None = None,
      env_class: Type[
          base_environment.BaseTaskEnv
      ] = task_environment.TaskEnvironment,
      env_kwargs: Dict[str, Any] | None = None,
  ):
    """Initializes the `AgenticRLLearner`.

    Args:
      rl_engine: RL engine containing actor, reference and reward models.
      algo_config: Configuration object.
      reward_fns: Reward functions.
      chat_parser: A parser to handle chat message formatting.
      metric_fns: A sequence of callables that compute metrics for the
        completions. Each callable should accept ``prompts``, ``completions``,
        ``rewards``, ``advantages`` and optional keyword arguments, and return a
        dictionary of metric names to tuples of ``(metric_value,
        aggregation_fn)``:  >>> def metric_fn( ...     prompts, completions,
        rewards, advantages, **kargs ... ): ...     return { ...       # ... ...
        "prompt_min_len": (min(len(p) for p in prompts), np.min), ...       #
        ... }
      agent_class: User defined agent class.
      agent_kwargs: Keyword arguments for the agent class.
      env_class: User defined environment class.
      env_kwargs: Keyword arguments for the environment class.
    """
    self.rl_engine = rl_engine
    if self.rl_engine.is_host_local_rollout:
      raise NotImplementedError(
          "AgenticRLLearner does not yet support host_local_rollout: per-host"
          " prompt sharding, synchronous collective ordering, and cross-process"
          " metric reduction are not implemented for agentic learners."
      )
    self.algo_config = algo_config
    self._training_config = self.rl_engine.cluster_config.training_config
    self._packing_enabled = rl_engine_lib.configs.is_sequence_packing_enabled(
        self._training_config
    )
    self._validate_rollout_config()
    self._validate_training_config()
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

    self.agent_class = agent_class
    self.agent_kwargs = agent_kwargs or {}
    self.env_class = env_class
    self.env_kwargs = env_kwargs or {}

    self.rl_engine.global_steps = (
        self.rl_engine.actor_trainer.restored_global_step()
    )
    # Current iter steps for micro-batch based training.
    self._iter_steps = self.rl_engine.actor_trainer.iter_steps
    self._eval_iter_steps = 0
    # Tracks the last train_step value at which evaluation was run. The
    # optimizer is wrapped in ``optax.MultiSteps(grad_accum_steps)``, which
    # keeps ``actor_trainer.train_steps`` constant for ``grad_accum_steps``
    # consecutive micro-iterations. Without this guard, the
    # ``train_steps % eval_every_n_steps == 0`` check would fire at every
    # micro-iteration during an eval boundary, causing the full evaluation
    # rollout to be replayed ``grad_accum_steps`` times for the same step.
    self._last_eval_train_step = -1

    # Sync weights if the actor model and rollout model are not sharing weights.
    self.should_sync_weights = not (
        rl_utils.is_sharing_weights(
            self.rl_engine.actor_trainer.model,
            self.rl_engine.rollout.model(),
        )
    )
    self._sub_batch: sub_batch_checkpoint.SubBatchCheckpointManager | None = (
        None
    )
    # The global step restored at train start; its groups train first.
    self._sub_batch_resume: sub_batch_checkpoint.SubBatchState | None = None
    if self.algo_config.sub_batch_checkpointing:
      self._check_sub_batch_config()

    # Enable async rollout if trainer and rollout are not colocated on the same
    # physical devices. If they are colocated, interleaving causes resource
    # contention.
    self.can_enable_async_rollout = not self.rl_engine.is_colocated(
        rl_engine_lib.Role.ACTOR, rl_engine_lib.Role.ROLLOUT
    )

    self._rollout_micro_batch_size = (
        self._training_config.rollout_micro_batch_size
    )
    self._compute_logps_micro_batch_size = (
        self._training_config.compute_logps_micro_batch_size or 1
    )
    sft_utils.show_hbm_usage(title="AgenticRLLearner init")

    self.chat_parser = chat_parser
    self.tokenizer = rl_engine.tokenizer
    self.policy_version = self.rl_engine.global_steps
    self._rollout_sync_lock = agentic_utils.RolloutSyncLock()
    self._background_tasks: Set[asyncio.Task] = set()
    self._full_batch_size = 0
    self._groups_dequeued_in_global_step: int = 0
    self._process_in_consumer: bool = False

    loop_queue = queue.Queue()

    def run_loop_forever():
      loop = agentic_utils.get_or_create_loop()
      loop.set_default_executor(
          ThreadPoolExecutor(max_workers=algo_config.max_concurrency + 1)
      )
      loop_queue.put(loop)
      loop.run_forever()

    loop_thread = threading.Thread(target=run_loop_forever, daemon=True)
    loop_thread.start()
    self.loop = loop_queue.get()
    self._global_step_start_time = time.time()

    # Per-step reward accumulators populated inside ``_compute_rewards``.
    # Drained at the global-step boundary to emit a one-line per-step
    # summary that mirrors what an external metric logger would show.
    # Each bin keeps at most ``full_batch_size``-worth of recent values
    # so a producer that races one batch ahead of the consumer does not
    # double-count.
    self._train_rewards_window: List[float] = []
    self._eval_rewards_window: List[float] = []
    self._rewards_window_lock = threading.Lock()

  def _init_sub_batch_checkpointing(
      self, geometry: sub_batch_checkpoint.BatchGeometry
  ) -> None:
    """Restores the in-progress global step, or saves a fresh run's weights.

    The trainer's save cadence is checked first, so that snapshots are only
    restored, and later steps' deleted, at a restored global-step boundary.

    Args:
      geometry: The batch geometry this run trains with.
    """
    trainer = self.rl_engine.actor_trainer
    options = checkpoint_options.resolve_checkpointing_defaults(
        self._training_config.checkpointing_options
    )
    policy = options.save_decision_policy
    updates_per_step = geometry.updates_per_step
    fixed_interval = ocp.training.save_decision_policies.FixedIntervalPolicy
    if not (
        isinstance(policy, fixed_interval)
        and policy.interval == updates_per_step
        and trainer.train_steps
        == self.rl_engine.global_steps * updates_per_step
    ):
      raise ValueError(
          "sub_batch_checkpointing needs a trainer checkpoint at every"
          " global-step boundary and none inside a step:"
          f" FixedIntervalPolicy({updates_per_step}), the optimizer updates"
          " per global step, and a trainer step at the start of the global"
          f" step. Got {policy!r} at trainer step {trainer.train_steps} and"
          f" global step {self.rl_engine.global_steps}."
      )
    root = self._training_config.checkpoint_root_directory
    assert root is not None
    self._sub_batch = sub_batch_checkpoint.SubBatchCheckpointManager(
        os.path.join(root, "sub_batch"),
        enable_async=bool(options.enable_async_checkpointing),
    )
    if trainer.checkpoint_manager.latest_step() is not None:
      # The trainer restarts at the start of a global step; restore the
      # rollouts that step already generated.
      self._sub_batch_resume = self._sub_batch.restore(
          self.rl_engine.global_steps
      )
    elif self._sub_batch.has_snapshots():
      raise ValueError(
          f"Found sub-batch snapshots but no trainer checkpoint under {root}."
          " Use a new checkpoint root or delete the sub_batch directory."
      )
    else:
      # Snapshots of the first step need its weights to resume from. The
      # optimizer is not saved: a relaunch rebuilds its initial state.
      saved = trainer.checkpoint_manager.save(
          0,
          trainer.model,
          save_only_lora_params=sft_utils.is_lora_enabled(trainer.model),
          force=True,
          custom_metadata={
              "global_step": 0,
              "role": rl_engine_lib.Role.ACTOR.value,
          },
      )
      if not saved:
        raise RuntimeError(
            "sub_batch_checkpointing could not save the initial weights."
        )
      trainer.checkpoint_manager.wait()
    self._sub_batch.set_geometry(geometry)

  def _check_sub_batch_config(self) -> None:
    """Rejects configurations that sub-batch checkpointing cannot resume."""
    if not self._training_config.checkpoint_root_directory:
      raise ValueError(
          "sub_batch_checkpointing requires"
          " training_config.checkpoint_root_directory."
      )
    if self._packing_enabled:
      raise ValueError(
          "sub_batch_checkpointing does not support sequence packing yet."
      )
    if hasattr(self.rl_engine, "critic_trainer"):
      raise ValueError("sub_batch_checkpointing does not support a critic.")
    if self.algo_config.off_policy_steps:
      raise ValueError("sub_batch_checkpointing requires off_policy_steps=0.")
    if jax.process_count() > 1:
      raise ValueError(
          "sub_batch_checkpointing supports single-process runs only."
      )

  def _validate_rollout_config(self):
    """Validates that the rollout config is properly aligned with the algo config."""
    rollout_config = self.rl_engine.cluster_config.rollout_config
    if not isinstance(rollout_config, dict):
      configs_to_check = {"train": rollout_config}
    else:
      configs_to_check = rollout_config

    for mode, config in configs_to_check.items():
      if self.algo_config.use_rollout_logps and not config.return_logprobs:
        raise ValueError(
            f"RolloutConfig ({mode}) must have return_logprobs=True for "
            "AgenticRLLearner when use_rollout_logps=True. Please set this "
            "before initializing RLEngine."
        )
      if config.return_routed_experts and self._packing_enabled:
        raise ValueError(
            "AgenticRLLearner does not replay expert routing when"
            " sequence packing (max_seq_tokens_per_device) is enabled"
        )
      if config.max_tokens_to_generate != self.algo_config.max_response_length:
        raise ValueError(
            f"RolloutConfig ({mode}) max_tokens_to_generate "
            f"({config.max_tokens_to_generate}) must match AgenticRLConfig "
            f"max_response_length ({self.algo_config.max_response_length}). "
            "Please align these configurations before initializing RLEngine."
        )
      if (
          self.rl_engine.cluster_config.rollout_engine == "vllm"
          and not config.rollout_vllm_server_mode
      ):
        raise ValueError(
            f"RolloutConfig ({mode}) must have rollout_vllm_server_mode set to "
            "True for AgenticRLLearner if using vLLM engine. Please set this "
            "before initializing RLEngine."
        )

  def _validate_training_config(self) -> None:
    """Validates `RLTrainingConfig` invariants known before rollout starts."""
    if not isinstance(self._training_config, rl_engine_lib.RLTrainingConfig):
      return
    if (
        self._training_config.num_generations is not None
        and self._training_config.num_generations != self._num_generations()
    ):
      raise ValueError(
          "RLTrainingConfig num_generations"
          f" ({self._training_config.num_generations}) must match the"
          f" algorithm config ({self._num_generations()})."
      )
    traj_mbs = self._training_config.train_trajectory_micro_batch_size
    if traj_mbs is None or self._packing_enabled:
      return
    actor_mesh = self.rl_engine.cluster_config.role_to_mesh[
        rl_engine_lib.Role.ACTOR
    ]
    if not isinstance(actor_mesh, jax.sharding.Mesh) or actor_mesh.empty:
      return
    pspec = jax.sharding.PartitionSpec(
        *self._training_config.data_sharding_axis
    )
    if not pspec or pspec[0] is None:
      return
    batch_axes = pspec[0] if isinstance(pspec[0], tuple) else (pspec[0],)
    if any(axis not in actor_mesh.shape for axis in batch_axes if axis):
      return
    actor_data_shards = math.prod(
        actor_mesh.shape[axis] for axis in batch_axes if axis
    )
    rl_utils.check_divisibility(
        actor_data_shards,
        traj_mbs,
        f"actor data_sharding_axis shards={actor_data_shards}",
        f"{self._training_config.train_trajectory_micro_batch_size=}",
    )

  def _compute_rewards(
      self,
      prompts: List[str],
      completions: List[str],
      mode: rl_engine_lib.Mode,
      expected_step: int | None = None,
      **kwargs,
  ) -> np.ndarray:
    """Computes the rewards for completions using the provided reward functions.

    Args:
      prompts: A list of input prompts.
      completions: A list of generated text completions.
      mode: The mode to use for logging metrics.
      expected_step: The expected training step.
      **kwargs: Additional keyword arguments passed to the reward functions.

    Returns:
      A JAX array (shape `[num_prompts]`) of scalar rewards for each
      prompt-completion pair. The rewards are the sum across all the provided
      reward functions.

    Raises:
        RuntimeError: If 'r' reward is None, indicating a failure to obtain the
        result, or if the length of 'r' reward does not match the length of
        'prompts'.
    """
    if "mode" in kwargs:
      raise ValueError(f"kwargs already contains mode as a key: {kwargs}")
    kwargs["mode"] = str(mode)

    rewards_info = self.reward_manager(
        prompts=prompts,
        completions=completions,
        **kwargs,
    )

    # Pass the expected_step explicitly because it is calculated based on
    # the batch index (predicted step) to align metrics with the correct
    # training step in the asynchronous execution.
    expected_step = 0 if expected_step is None else expected_step
    self.rl_engine.buffer_metrics_async(
        rewards_info["log_metrics"], mode=mode, step=expected_step
    )

    rewards_array = np.asarray(rewards_info["rewards"])
    with self._rewards_window_lock:
      target = (
          self._train_rewards_window
          if mode == rl_engine_lib.Mode.TRAIN
          else self._eval_rewards_window
      )
      target.extend(rewards_array.tolist())
      # Cap train window at full_batch_size * num_generations (one full step's
      # worth of per-sequence rewards) to bound the producer-vs-consumer
      # race: the producer can race up to ``off_policy_steps + 1`` batches
      # ahead, so without a cap the window would over-count next-step rewards
      # at the current step's boundary.
      if mode == rl_engine_lib.Mode.TRAIN and self._full_batch_size > 0:
        cap = self._full_batch_size * self.algo_config.num_generations
        excess = len(target) - cap
        if excess > 0:
          del target[:excess]

    return rewards_info["rewards"]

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

        if isinstance(values, common_datatypes.TensorLike):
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

  def _create_agent_env_pair(
      self, single_example: TrainingInputT, group_id: int, pair_index: int
  ) -> tuple[base_agent.ConversationAgentBase, base_environment.BaseTaskEnv]:
    """Constructs an (agent, environment) pair for a single input sample.

    This is used to set up a rollout for one generation within a group.

    Args:
      single_example: A training input containing a single prompt.
      group_id: An identifier for group generations from the same original
        prompt.
      pair_index: The index of the pair within the group.

    Returns:
      A tuple of agent and environment.
    """

    agent = self.agent_class(
        **{"system_prompt": self.algo_config.system_prompt, **self.agent_kwargs}
    )  # if agent_kwargs contains "system_prompt", it will be honored.

    assert "group_id" not in self.env_kwargs
    assert "pair_index" not in self.env_kwargs
    env = self.env_class(
        single_example,
        **{"group_id": group_id, "pair_index": pair_index, **self.env_kwargs},  # pyrefly: ignore[bad-argument-type]
    )

    return agent, env

  def _model_call(
      self,
      chat_lists: List[Dict[str, str]] | None,
      env: Any = None,
      max_generation_steps: int | None = None,
      *,
      prompt_token_ids: np.ndarray | None = None,
  ) -> base_rollout.RolloutOutput:
    """Calls model generation from chat messages or from recorded token ids."""
    if env:
      env.task["policy_version"] = self.policy_version

    tags = {}
    if env and hasattr(env, "extra_kwargs"):
      if "group_id" in env.extra_kwargs:
        tags[perf_constants.GROUP_ID] = env.extra_kwargs["group_id"]
        if self._full_batch_size > 0:
          tags[perf_constants.STEP] = (
              env.extra_kwargs["group_id"] // self._full_batch_size
          )
      if "pair_index" in env.extra_kwargs:
        tags[perf_constants.PAIR_INDEX] = env.extra_kwargs["pair_index"]

    # Every turn of a trajectory runs in the same data parallel rank, where it
    # reuses the KV cache of its earlier turns.
    route_key = None
    if (
        env
        and hasattr(env, "extra_kwargs")
        and "group_id" in env.extra_kwargs
        and "pair_index" in env.extra_kwargs
    ):
      route_key = (
          f"g{env.extra_kwargs['group_id']}_p{env.extra_kwargs['pair_index']}"
      )

    if prompt_token_ids is None:
      if chat_lists is None:
        raise ValueError(
            "chat_lists is required when prompt_token_ids is None."
        )
      # `_create_micro_batch_iterator` leaves task fields as 1-element arrays
      # and agents copy them into messages as is. Unwrap them as
      # `tokenize_and_generate_masks` does, so that the sampled and the trained
      # prompts are built from the same strings.
      messages = [
          agentic_utils.convert_messages_to_string(message)
          for message in chat_lists
      ]
      if self.chat_parser:
        prompt = self.chat_parser.parse(
            messages=messages,
            add_generation_prompt=True,
            is_first_msg=True,  # no op if system msg is populated in reset
        )
      else:
        prompt = messages
      return self.rl_engine.generate(
          prompts=[prompt],  # pyrefly: ignore[bad-argument-type]
          apply_chat_template=not self.chat_parser,
          mode=rl_engine_lib.Mode.TRAIN,
          trace_tags=tags,
          max_generation_steps=max_generation_steps,
          route_key=route_key,
      )

    return self.rl_engine.generate(
        prompts=None,
        apply_chat_template=False,
        mode=rl_engine_lib.Mode.TRAIN,
        trace_tags=tags,
        max_generation_steps=max_generation_steps,
        prompt_token_ids=[packing.as_token_ids(prompt_token_ids)],
        route_key=route_key,
    )

  def _build_orchestrator(self) -> rollout_orchestrator.RolloutOrchestrator:
    """Builds and configures a RolloutOrchestrator for parallel rollouts."""
    engine_kwargs = dict(
        model_call=self._model_call,
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
        timeout=self.algo_config.episode_timeout,
        max_response_length=self.algo_config.max_response_length,
        overlong_filter=self.algo_config.overlong_filter,
        filter_statuses=self.algo_config.filter_statuses,
        perf_v2=self.rl_engine.perf_v2,
    )
    return rollout_orchestrator.RolloutOrchestrator(
        engine_cls=trajectory_collect_engine.TrajectoryCollectEngine,
        engine_kwargs=engine_kwargs,
        max_concurrency=self.algo_config.max_concurrency,
        rollout_sync_lock=self._rollout_sync_lock,
    )

  async def _orchestrator_producer(
      self,
      orchestrator: rollout_orchestrator.RolloutOrchestrator,
      prompt_iterator: Iterable[TrainingInputT] | AsyncIterator[TrainingInputT],
      num_generations: int = 1,
      collect_mode: str = "Token",
      skip_group: Callable[[int], bool] | None = None,
      first_group_id: int | None = None,
  ):
    """Generates trajectory groups using the orchestrator pattern.

    Args:
      orchestrator: The RolloutOrchestrator instance to use.
      prompt_iterator: An iterable yielding single `TrainingInputT` examples.
      num_generations: The number of episodes to run per agent-environment pair.
      collect_mode: The mode for trajectory collection (e.g., "Token").
      skip_group: Returns True for group ids that must not be generated.
      first_group_id: The first prompt's group id. Defaults to the current
        global step's first.

    Yields:
      A list of trajectories for a group.
    """
    is_async_iterator = hasattr(prompt_iterator, "__aiter__")

    async def pairs_stream_generator():
      """Yield (agent, env) pairs with unique group_id per original prompt."""
      group_id = (
          self.rl_engine.global_steps * self._full_batch_size
          if first_group_id is None
          else first_group_id
      )
      if is_async_iterator:
        async for single_example in prompt_iterator:  # pyrefly: ignore[not-iterable]
          if skip_group is not None and skip_group(group_id):
            group_id += 1
            continue
          # Create agent-env pairs in parallel for a group to handle potential
          # cold start latency on env creation.
          agent_env_pairs = await asyncio.gather(*[
              self.loop.run_in_executor(
                  None,
                  self._create_agent_env_pair,
                  copy.deepcopy(single_example),
                  group_id,
                  pair_index,
              )
              for pair_index in range(num_generations)
          ])
          for agent, env in agent_env_pairs:
            yield agent, env
          group_id += 1
      else:
        for single_example in prompt_iterator:  # pyrefly: ignore[not-iterable]
          if skip_group is not None and skip_group(group_id):
            group_id += 1
            continue
          agent_env_pairs = await asyncio.gather(*[
              self.loop.run_in_executor(
                  None,
                  self._create_agent_env_pair,
                  copy.deepcopy(single_example),
                  group_id,
                  pair_index,
              )
              for pair_index in range(num_generations)
          ])
          for agent, env in agent_env_pairs:
            yield agent, env
          group_id += 1

    # Start producers in the background.
    producer_task = asyncio.create_task(
        orchestrator.run_producers_from_stream(
            pairs_stream=pairs_stream_generator(),
            num_generations=self.algo_config.num_generations,
            group_key_fn=lambda i, env, traj: env.extra_kwargs["group_id"],
            collect_mode=collect_mode,
        )
    )

    # Let the producer start and initialize its manager before consuming.
    await asyncio.sleep(0)

    # Consume full groups and yield them with their original input.
    async_generator = orchestrator.yield_batches(
        batch_size=self.algo_config.num_generations
    )
    try:
      async with contextlib.aclosing(async_generator) as stream:
        async for group in stream:
          if group:
            # Retrieve the original input embedded in the task.
            yield group
    except (GeneratorExit, asyncio.CancelledError):
      # This is the normal shutdown path for a generator.
      return
    finally:
      # Ensure the background producer task is cancelled and cleaned up.
      if not producer_task.done():
        producer_task.cancel()

        async def await_cancellation():
          with contextlib.suppress(asyncio.CancelledError):
            await producer_task

        cancellation_task = asyncio.create_task(await_cancellation())
        self._background_tasks.add(cancellation_task)
        cancellation_task.add_done_callback(self._background_tasks.discard)

  def _batch_to_train_example(
      self,
      batch_results: list[Any],
      mode: rl_engine_lib.Mode,
  ) -> List[TrainExample]:
    """Converts a group of trajectories into a list of `TrainExample`s.

    Args:
      batch_results: A list of trajectories from the same generation group.
      mode: The current mode (TRAIN or EVAL).

    Returns:
      A list of `TrainExample` instances, ready for training.
    """
    # Create a merged training_input where each field from the original input
    # is repeated G times to align with the G completions.
    if mode == rl_engine_lib.Mode.TRAIN:
      expected_step = batch_results[0].group_id // self._full_batch_size
    else:
      expected_step = self.rl_engine.global_steps

    return self._process_results(
        trajectories=batch_results,
        mode=mode,
        expected_step=expected_step,
    )

  def _compute_packed_logps(self, example: TrainExample) -> TrainExample:
    # pack-first hook: algorithms that defer old/ref logp under packing compute
    # them on the packed buffer here. Base is a no-op.
    return example

  @abc.abstractmethod
  def _process_results(
      self,
      trajectories: List[Any],
      mode: rl_engine_lib.Mode = rl_engine_lib.Mode.TRAIN,
      expected_step: int | None = None,
  ) -> List[TrainExample]:
    """Processes generation results, computes rewards and advantages."""
    pass

  def _generate_and_compute_advantage(
      self,
      training_input: TrainingInputT,
      mode: rl_engine_lib.Mode = rl_engine_lib.Mode.TRAIN,
  ) -> TrainExample:
    """Unused in AgenticRLLearner."""
    raise NotImplementedError(
        "_generate_and_compute_advantage is not used in AgenticRLLearner"
    )

  def _num_iterations(self) -> int:
    """Returns the number of iterations per batch."""
    return self.algo_config.num_iterations

  def _num_generations(self) -> int:
    """Returns the number of generations per prompt."""
    return self.algo_config.num_generations

  async def _producer(
      self,
      orchestrator,
      prompt_queue: queue.Queue[TrainingInputT | None],
      train_data_queue,
      first_group_id: int,
  ):
    """Generates a group per prompt in `prompt_queue` and queues its items.

    Args:
      orchestrator: Runs the rollouts.
      prompt_queue: The prompts to generate groups for, until a None.
      train_data_queue: Receives each generated group's training items.
      first_group_id: The group id of the first prompt.
    """
    loop = asyncio.get_running_loop()
    async_queue_iter = self._AsyncQueueIterator(prompt_queue, loop)

    async def _iterate_micro_batches():
      async for item in async_queue_iter:
        for prompt in self._create_micro_batch_iterator(iter([item]), 1):
          yield prompt

    prompt_iterator = _iterate_micro_batches()
    sub_batch = self._sub_batch
    try:
      async for batch in self._orchestrator_producer(
          orchestrator=orchestrator,
          prompt_iterator=prompt_iterator,
          num_generations=self.algo_config.num_generations,
          collect_mode="Token",
          skip_group=None if sub_batch is None else sub_batch.should_skip_group,
          first_group_id=first_group_id,
      ):
        try:
          if sub_batch is not None:
            sub_batch.record_rollout_group(
                batch[0].prompt_id // self._full_batch_size, batch
            )
          for item in self._group_train_items(batch):
            train_data_queue.put(item)
        except Exception as e:
          if not isinstance(e, RuntimeError):
            logging.exception(
                "Exception in _producer while processing batch: %s", e
            )
          raise
    finally:
      # Signal production is complete for this batch, even if errors occurred.
      train_data_queue.put(None)
      # Ensure that any background threads waiting on the prompt queue are
      # unblocked.
      prompt_queue.put(None)

  def _group_train_items(
      self, group: list[agent_types.TrajectoryItem]
  ) -> Sequence[_TrainItem]:
    """Returns the items training consumes of one generated group."""
    if self._process_in_consumer:
      # The raw batch (list of trajectories) is one item; the consumer
      # converts it and handles iterations.
      return [group]
    return self._batch_to_train_example(
        batch_results=group,
        mode=rl_engine_lib.Mode.TRAIN,
    )

  def _train_item_stream(
      self,
      restored_groups: collections.deque[list[agent_types.TrajectoryItem]],
      train_data_queue: queue_lib.AbstractDataQueue,
  ) -> Iterator[_TrainItem]:
    """Yields the training items: the restored groups', then generated ones'.

    A restored group is converted only when the consumer takes it, so a
    resumed step converts its restored groups one at a time rather than all
    before training starts.

    Args:
      restored_groups: The restored groups, in training order. Each is popped,
        and so freed, as the consumer takes it.
      train_data_queue: The queue the producer puts generated items on.

    Yields:
      Train examples, or raw groups when the consumer converts them.
    """
    while restored_groups:
      yield from self._group_train_items(restored_groups.popleft())
    yield from iter(lambda: train_data_queue.get(block=True), None)

  def _data_consumer_batch_generator(
      self, items: Iterable[_TrainItem], batch_size: int
  ):
    """Yields micro-batches of `batch_size` items until `items` runs out."""
    item_iterator = iter(items)
    drain_full_step = (
        not self.can_enable_async_rollout
        and self.algo_config.off_policy_steps == 0
        and self._full_batch_size > batch_size
    )
    while True:
      if drain_full_step:
        step_items = list(
            itertools.islice(item_iterator, self._full_batch_size)
        )
        if not step_items:
          return
        self._groups_dequeued_in_global_step += len(step_items)
        for i in range(0, len(step_items), batch_size):
          yield step_items[i : i + batch_size]
      else:
        batch = list(itertools.islice(item_iterator, batch_size))
        if not batch:
          return
        self._groups_dequeued_in_global_step += len(batch)
        yield batch

  def train(
      self,
      train_dataset: Iterable[TrainingInputT],
      eval_dataset: Iterable[TrainingInputT] | None = None,
      skip_jit: bool = False,
  ) -> None:
    """Main training loop for the AgenticRLLearner."""
    try:
      self._train_impl(train_dataset, eval_dataset, skip_jit)
    finally:
      sub_batch, self._sub_batch = self._sub_batch, None
      if sub_batch is not None:
        sub_batch.close()

  def _train_impl(
      self,
      train_dataset: Iterable[TrainingInputT],
      eval_dataset: Iterable[TrainingInputT] | None,
      skip_jit: bool,
  ) -> None:
    """The body of `train`, which closes the sub-batch manager after it."""
    full_batch_iterator = iter(train_dataset)

    if self.rl_engine.global_steps > 0:
      logging.info(
          "Skipping %d batches from train_dataset to fast-forward to step %d",
          self.rl_engine.global_steps,
          self.rl_engine.global_steps,
      )
      # TODO(b/483779605): Current implementation of fast-forwarding does not
      # take into account the mini-batch size. Follow-up CL will address this.
      for _ in range(self.rl_engine.global_steps):
        try:
          next(full_batch_iterator)
        except StopIteration:
          logging.warning("Train dataset exhausted while skipping batches.")
          self.rl_engine.close()
          return

    try:
      first_item = next(full_batch_iterator)
    except StopIteration:
      logging.warning("Training dataset is empty.")
      self.rl_engine.close()
      return

    full_batch_size = len(next(iter(first_item.values())))  # pyrefly: ignore[bad-argument-type]
    self._full_batch_size = full_batch_size
    # Initialize batch sizes.
    mini_batch_size = self._training_config.mini_batch_size or full_batch_size
    if self._packing_enabled:
      train_micro_batch_size = None
      grad_acc_steps = None
    else:
      train_micro_batch_size = (
          self._training_config.train_micro_batch_size or mini_batch_size
      )
      grad_acc_steps = self._training_config.get_with_default(
          "gradient_accumulation_steps", 1
      )
    # Prompt groups dequeued per consumer step (`mini_batch_size` when packed).
    iterator_batch_size = train_micro_batch_size or mini_batch_size
    # Rollout micro batch size has to be 1 since we only process individual
    # prompts.
    self._rollout_micro_batch_size = 1
    self._process_in_consumer = False

    # pack-first: with packing on, the pack is the logp batch, so logp is
    # computed on the packed buffer after pack_sequences; do not defer
    # conversion to the consumer (which would enqueue raw lists pack_sequences
    # cannot consume).
    if self._compute_logps_micro_batch_size > 1 and not self._packing_enabled:
      if self._compute_logps_micro_batch_size != train_micro_batch_size:
        raise ValueError(
            "compute_logps_micro_batch_size"
            f" ({self._compute_logps_micro_batch_size}) must be equal to"
            f" train_micro_batch_size ({train_micro_batch_size})"
        )
      self._process_in_consumer = True

    for v, n in [
        (self._rollout_micro_batch_size, f"{self._rollout_micro_batch_size=}"),
        (
            self._compute_logps_micro_batch_size,
            f"{self._compute_logps_micro_batch_size=}",
        ),
        (mini_batch_size, f"{mini_batch_size=}"),
    ]:
      rl_utils.check_divisibility(v, full_batch_size, n, f"{full_batch_size=}")

    if self.algo_config.sub_batch_checkpointing:
      assert train_micro_batch_size is not None and grad_acc_steps is not None
      self._init_sub_batch_checkpointing(
          sub_batch_checkpoint.BatchGeometry(
              full_batch_size=full_batch_size,
              mini_batch_size=mini_batch_size,
              train_micro_batch_size=train_micro_batch_size,
              gradient_accumulation_steps=grad_acc_steps,
              num_generations=self._num_generations(),
              num_iterations=self._num_iterations(),
          )
      )

    logging.info(  # pylint: disable=logging-fstring-interpolation
        f"Training with {full_batch_size=}, {mini_batch_size=},"
        f" {train_micro_batch_size=}, {self._rollout_micro_batch_size=},"
        f" {self._compute_logps_micro_batch_size=}, {grad_acc_steps=},"
        f" {iterator_batch_size=}"
    )

    logging.info("Starting AgenticRLLearner training loop.")
    full_dataset_iterator = itertools.chain([first_item], full_batch_iterator)

    all_eval_prompts = (
        list(self._create_micro_batch_iterator(iter(eval_dataset), 1))
        if eval_dataset
        else []
    )

    training_config = self.rl_engine.cluster_config.training_config

    train_data_queue = queue_lib.SimpleDataQueue(maxsize=0)

    # 1. Start producer thread to generate rollouts and training examples.
    orchestrator = self._build_orchestrator()

    prompt_queue = queue.Queue()
    initial_buffer_size = self.algo_config.off_policy_steps + 1
    logging.info(
        "Prefilling prompt queue with %d batches.", initial_buffer_size
    )
    for _ in range(initial_buffer_size):
      try:
        self._put_prompts_to_queue(prompt_queue, next(full_dataset_iterator))
      except StopIteration:
        prompt_queue.put(None)
        break

    self._groups_dequeued_in_global_step = 0
    # Read before restored groups let training advance `global_steps`.
    first_group_id = self.rl_engine.global_steps * full_batch_size
    producer_future = asyncio.run_coroutine_threadsafe(
        self._producer(
            orchestrator, prompt_queue, train_data_queue, first_group_id
        ),
        self.loop,
    )

    # 2. Consume training examples and train.
    restored_groups = collections.deque(
        ()
        if self._sub_batch_resume is None
        else self._sub_batch_resume.active_groups
    )
    self._sub_batch_resume = None
    train_data_gen = self._data_consumer_batch_generator(
        self._train_item_stream(restored_groups, train_data_queue),
        iterator_batch_size,
    )
    if self._packing_enabled:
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
          self._training_config.max_seq_tokens_per_device,  # pyrefly: ignore[bad-argument-type]
          sequences_per_update=mini_batch_size * self._num_generations(),
          pack_size=pack_size,
          max_segments_per_packed_row=getattr(
              self._training_config, "max_segments_per_packed_row", None
          ),
      )
    update_steps_since_last_sync = 0
    update_steps_per_full_batch = full_batch_size // mini_batch_size
    unpacked_micro_step_counter = 0
    did_eval_this_global_step = False
    full_batch_chunks = []
    for train_micro_batch in train_data_gen:
      if (
          self._training_config.max_steps
          and self.rl_engine.global_steps >= self._training_config.max_steps
      ):
        logging.info(
            "Reached max_steps: %d >= %d",
            self.rl_engine.global_steps,
            self._training_config.max_steps,
        )
        prompt_queue.put(None)
        break

      # TODO(tsbao): Re-enable this once off-policy filtering is needed.
      # Filter out examples that are too old (off-policy).
      # filtered_train_micro_batch = self._filter_outdated_offpolicy_examples(
      #     train_micro_batch
      # )
      # if not filtered_train_micro_batch:
      #   continue
      # train_micro_batch = filtered_train_micro_batch

      # --- Evaluation Logic on FIRST microbatch ---
      # Run evaluation rollouts before releasing rollout HBM or computing
      # packed logps for training.
      current_eval_dataset = None
      if update_steps_since_last_sync == 0:
        current_train_step = self.rl_engine.actor_trainer.train_steps
        if (
            all_eval_prompts
            and current_train_step % training_config.eval_every_n_steps == 0
            and current_train_step != self._last_eval_train_step
        ):
          self._last_eval_train_step = current_train_step
          self._eval_iter_steps = 0
          eval_orchestrator = self._build_orchestrator()

          async def _eval_runner_async(current_eval_orchestrator):
            eval_examples = []
            async for batch in self._orchestrator_producer(
                current_eval_orchestrator,
                all_eval_prompts,
                num_generations=self._num_generations(),
            ):
              eval_example = self._batch_to_train_example(
                  batch,
                  rl_engine_lib.Mode.EVAL,
              )
              eval_examples.extend(eval_example)
            return eval_examples

          eval_future = asyncio.run_coroutine_threadsafe(
              _eval_runner_async(eval_orchestrator), self.loop
          )
          eval_examples = eval_future.result()
          self._eval_iter_steps += 1
          current_eval_dataset = eval_examples
          did_eval_this_global_step = True

      if (
          self._groups_dequeued_in_global_step >= full_batch_size
          and self.algo_config.off_policy_steps == 0
      ):
        self.rl_engine.release_rollout_for_training()

      if self._process_in_consumer:
        all_trajectories = list(
            itertools.chain.from_iterable(train_micro_batch)
        )
        train_micro_batch = self._batch_to_train_example(
            batch_results=all_trajectories,
            mode=rl_engine_lib.Mode.TRAIN,
        )

      # `train_micro_batch` is always a Sequence[TrainExample] now:
      #  - _process_in_consumer: converted above (GRPO -> single-element list)
      #  - producer-side processing: TrainExamples straight from the queue
      #  - _packing_enabled: a single packed TrainExample from pack_sequences
      # jax.tree.map(concatenate) over a single-element list is a no-op, so this
      # equals the old `train_examples[0]` for the GRPO consumer path.
      merged_train_micro_batch = jax.tree.map(
          lambda *xs: jnp.concatenate(xs, axis=0), *train_micro_batch
      )

      if self._packing_enabled:
        # pack-first: old/ref logp were deferred (left None) so they can be
        # computed here on the packed buffer (segment-aware forward), sharing
        # the same packed representation training uses.
        merged_train_micro_batch = self._compute_packed_logps(
            merged_train_micro_batch
        )
        # Packing efficiency: segment_ids==0 marks padding and dummy packs, so
        # this is the wasted fraction. As a WeightedMetric it reduces by
        # Sum(pad)/Sum(total), which stays correct if pack shapes ever differ.
        seg = np.asarray(merged_train_micro_batch.segment_ids)
        dummy_ratio = sft_utils.WeightedMetric(
            jnp.array(float((seg == 0).sum())), jnp.array(float(seg.size))
        )
        self.rl_engine.buffer_metrics_async(
            {
                "packing/dummy_ratio": (  # pyrefly: ignore[bad-assignment]
                    dummy_ratio,
                    common.global_weighted_mean,
                ),
                "packing/seqs_per_pack": (
                    float(seg.max(axis=-1).mean()),
                    np.mean,
                ),
            },
            mode=rl_engine_lib.Mode.TRAIN,
            step=self.rl_engine.global_steps,
        )

      # When ``train_micro_batch_size < mini_batch_size`` we want the trainer
      # to invoke ``train_step`` multiple times per outer iteration so the
      # optimizer (which fires every ``gradient_accumulation_steps`` micro-
      # steps) sees ``mini_batch_size``-shaped gradients while peak HBM is
      # only ``train_micro_batch_size``-shaped. Slice the merged train
      # example along its batch axis into chunks sized to one micro-step,
      # and pass the list to ``update_actor``; ``peft_trainer.train``
      # iterates the list and calls ``train_step`` once per chunk.
      is_packed = (
          hasattr(merged_train_micro_batch, "segment_ids")
          and getattr(merged_train_micro_batch, "segment_ids") is not None
      )
      if not is_packed:
        assert train_micro_batch_size is not None
        seqs_per_chunk = (
            self._training_config.train_trajectory_micro_batch_size
            or train_micro_batch_size * self.algo_config.num_generations
        )
        n_total = merged_train_micro_batch.completion_ids.shape[0]
        if n_total > seqs_per_chunk:
          chunked_train_micro_batch = [
              jax.tree_util.tree_map(
                  lambda x: (
                      x[i : i + seqs_per_chunk]
                      if hasattr(x, "shape")
                      and x.shape
                      and x.shape[0] == n_total
                      else x
                  ),
                  merged_train_micro_batch,
              )
              for i in range(0, n_total, seqs_per_chunk)
          ]
        else:
          chunked_train_micro_batch = [merged_train_micro_batch]
      else:
        chunked_train_micro_batch = [merged_train_micro_batch]

      self._iter_steps += len(chunked_train_micro_batch)
      full_batch_chunks.extend(chunked_train_micro_batch)

      # --- First iteration Training Step (Parallelized with Rollout) ---
      # Note: Suppose one full batch has m minibatches, each minibatch has n
      # microbatches, and #iterations=K, we will:
      #   1. Train on the m * n microbatches once as we get them from rollout.
      #   2. When we get the full batch, repeat K-1 times on the entire batch.
      self.rl_engine.update_actor(
          chunked_train_micro_batch,
          current_eval_dataset,
          skip_jit,
          release_rollout=False,
      )
      if hasattr(self.rl_engine, "critic_trainer"):
        self.rl_engine.update_critic(
            chunked_train_micro_batch, current_eval_dataset, skip_jit
        )

      # --- Weight Sync Logic ---
      if is_packed:
        # `merged_train_micro_batch.is_update_step` is a 0-d jax scalar set
        # by `pack_sequences`; pull the host-side value before deciding.
        is_update = bool(
            np.asarray(merged_train_micro_batch.is_update_step).item()
        )
      else:
        # Mirror `peft_trainer._train_step`'s derivation:
        # `is_update_step` flips True every `grad_acc_steps` micro-batches.
        assert grad_acc_steps is not None
        unpacked_micro_step_counter += len(chunked_train_micro_batch)
        is_update = unpacked_micro_step_counter % grad_acc_steps == 0

      if is_update:
        update_steps_since_last_sync += 1

      if update_steps_since_last_sync == update_steps_per_full_batch:
        # --- Remaining Iterations Training Step ---
        iterations = self._num_iterations()

        for i in range(1, iterations):
          # TODO(b/483779605) Sub-step checkpointing.
          self._iter_steps += len(full_batch_chunks)

          # TODO(yixuanm): Eval during iteration too. Skipping for now as we
          # will refactor the learner soon.
          self.rl_engine.update_actor(
              full_batch_chunks,
              None, skip_jit,
              release_rollout=False
          )
          if hasattr(self.rl_engine, "critic_trainer"):
            self.rl_engine.update_critic(full_batch_chunks, None, skip_jit)
        full_batch_chunks.clear()

        global_step_time = time.time() - self._global_step_start_time
        logging.info(
            f"Global step {self.rl_engine.global_steps} completed in"
            f" {global_step_time:.2f} seconds."
        )
        # One-line per-step diagnostic: raw rewards, solve rate, completion
        # length, advantage scale, and eval (when an eval just fired this
        # step). Mirrors the per-iter view a wandb dashboard would show
        # without depending on the async metric logger pipeline.
        with self._rewards_window_lock:
          train_rewards = np.asarray(
              self._train_rewards_window, dtype=np.float32
          )
          eval_rewards = np.asarray(self._eval_rewards_window, dtype=np.float32)
          self._train_rewards_window.clear()
          if did_eval_this_global_step:
            self._eval_rewards_window.clear()
        adv = np.asarray(merged_train_micro_batch.advantages, dtype=np.float32)
        cmask = np.asarray(
            merged_train_micro_batch.completion_mask, dtype=np.float32
        )
        compl_len = cmask.sum(axis=-1).mean() if cmask.size else 0.0
        adv_abs_mean = float(np.abs(adv).mean()) if adv.size else float("nan")
        train_r_mean = (
            float(train_rewards.mean()) if train_rewards.size else float("nan")
        )
        train_solve = (
            float((train_rewards > 0.1).mean())
            if train_rewards.size
            else float("nan")
        )
        if eval_rewards.size and did_eval_this_global_step:
          eval_r_mean = float(eval_rewards.mean())
          eval_solve = float((eval_rewards > 0.1).mean())
          eval_str = (
              f" eval_reward={eval_r_mean:.3f}"
              f" eval_solve={eval_solve:.3f}"
              f" eval_n={eval_rewards.size}"
          )
        else:
          eval_str = ""
        # Best-effort read of trainer-side per-step metrics (grad_norm,
        # pg_loss, entropy, kl) directly from the actor trainer's metric
        # buffer so they appear in the per-step absl log alongside the
        # rollout metrics, independently of any external metric logger.
        trainer_str = ""
        try:
          actor_trainer = self.rl_engine.actor_trainer
          trainer_buf = getattr(
              actor_trainer, "_prev_buffered_train_metrics", None
          ) or getattr(actor_trainer, "_buffered_train_metrics", None)
          if trainer_buf is not None:
            extras = []
            if trainer_buf.losses:
              extras.append(f"loss={float(trainer_buf.loss):.4f}")
            am = trainer_buf.additional_metrics
            for key, label in (
                ("grad_norm", "grad_norm"),
                ("reduced_pg_loss", "reduced_pg_loss"),
                ("entropy", "entropy"),
                ("kl", "kl"),
                ("log_ratio/abs_mean", "log_ratio_abs"),
                ("pg_clipfrac", "clipfrac"),
            ):
              if key in am:
                vals, _ = am[key]
                if vals:
                  v = float(
                      np.mean(
                          [np.asarray(common._metric_scalar(x)) for x in vals]
                      )
                  )
                  extras.append(f"{label}={v:.4f}")
            if extras:
              trainer_str = " " + " ".join(extras)
        except Exception as e:  # pylint: disable=broad-except
          logging.debug("Failed to read trainer buffered metrics: %s", e)
        logging.info(
            "[step %d] train_reward=%.3f train_solve=%.3f n=%d"
            " adv_abs_mean=%.3f compl_len=%.1f time=%.1fs%s%s",
            self.rl_engine.global_steps,
            train_r_mean,
            train_solve,
            int(train_rewards.size),
            adv_abs_mean,
            float(compl_len),
            global_step_time,
            trainer_str,
            eval_str,
        )
        did_eval_this_global_step = False
        self.rl_engine.buffer_metrics_async(
            {"perf/global_step_time": (global_step_time, np.mean)},
            mode=rl_engine_lib.Mode.TRAIN,
            step=self.rl_engine.global_steps,
        )
        self._groups_dequeued_in_global_step = 0
        if self.should_sync_weights:
          logging.info("Requesting sync lock to sync weights...")
          self._rollout_sync_lock.acquire_weight_sync()
          try:
            logging.info("Sync lock acquired. Syncing weights.")
            with self.rl_engine.perf_v2.span(
                perf_constants.WEIGHT_SYNC,
                self.rl_engine.perf_v2.all_devices,
                tags={
                    perf_constants.STEP: self.rl_engine.global_steps,
                },
            ):
              self.rl_engine.sync_weights()
            self.policy_version += 1
            logging.info(
                "Weights synced. Policy version incremented to %d.",
                self.policy_version,
            )
            try:
              with self.rl_engine.perf_v2.span(
                  perf_constants.DATA_LOADING,
                  tags={
                      perf_constants.STEP: self.rl_engine.global_steps,
                  },
              ):
                batch = next(full_dataset_iterator)
              self._put_prompts_to_queue(prompt_queue, batch)
            except StopIteration:
              prompt_queue.put(None)
          finally:
            self._rollout_sync_lock.release_weight_sync()
            logging.info("Sync lock released.")
        else:
          # The rollout shares the actor's weights, so it already runs the
          # updated policy; still bump the version so off-policy staleness
          # filtering sees it.
          self.rl_engine.maybe_restore_rollout_for_generation()
          self.policy_version += 1
          self.rl_engine.global_steps += 1
          try:
            with self.rl_engine.perf_v2.span(
                perf_constants.DATA_LOADING,
                tags={
                    perf_constants.STEP: self.rl_engine.global_steps,
                },
            ):
              batch = next(full_dataset_iterator)
            self._put_prompts_to_queue(prompt_queue, batch)
          except StopIteration:
            prompt_queue.put(None)

        self.rl_engine.buffer_metrics(
            self.rl_engine.perf_v2.export(),
            mode=rl_engine_lib.Mode.TRAIN,
        )
        update_steps_since_last_sync = 0
        did_eval_this_global_step = False
        self._global_step_start_time = time.time()

    _ = producer_future.result()
    self.rl_engine.close()

  def _put_prompts_to_queue(
      self,
      prompt_queue: queue.Queue[TrainingInputT | None],
      batch,
  ):
    """Puts a batch of prompts into the queue.

    If the batch size does not match the expected full batch size, a warning is
    logged, and a StopIteration is raised to signal the end of the dataset.
    A None is put into the queue upon StopIteration to signal completion.

    Args:
      prompt_queue: The queue to put the batch into.
      batch: The batch of prompts (TrainingInputT).
    """
    current_batch_size = len(next(iter(batch.values())))
    if (
        self._training_config.max_steps
        and self.rl_engine.global_steps >= self._training_config.max_steps
    ):
      logging.info(
          "Reached max_steps: %d >= %d",
          self.rl_engine.global_steps,
          self._training_config.max_steps,
      )
      prompt_queue.put(None)
    elif current_batch_size != self._full_batch_size:
      logging.warning(
          "partial batch %d vs %d detected. The rest of the batch will be"
          " skipped.",
          current_batch_size,
          self._full_batch_size,
      )
      prompt_queue.put(None)
    else:
      prompt_queue.put(batch)

  def _filter_outdated_offpolicy_examples(
      self,
      train_micro_batch: List[TrainExample],
  ) -> List[TrainExample]:
    """Filters out outdated off-policy examples."""
    filtered_train_micro_batch = []
    for train_example in train_micro_batch:
      if train_example.policy_version is not None and (
          train_example.policy_version[0] == -1
          or (
              self.policy_version - train_example.policy_version[0]
              <= self.algo_config.off_policy_steps
          )
      ):
        filtered_train_micro_batch.append(train_example)
    if not filtered_train_micro_batch:
      logging.warning(
          "Skipping microbatch: all %d examples are too old."
          " Current policy version: %d, data versions: %s,"
          " off_policy_steps: %d",
          len(train_micro_batch),
          self.policy_version,
          str([
              train_example.policy_version[0]  # pyrefly: ignore[unsupported-operation]
              for train_example in train_micro_batch
          ]),
          self.algo_config.off_policy_steps,
      )
    return filtered_train_micro_batch
