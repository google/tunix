# Copyright 2025 Google LLC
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

"""Client facing abstraction for interacting with RL training engine."""

import collections
import contextlib
import copy
import dataclasses
import enum
import functools
import gc
import itertools
import operator
import os
import threading
import time
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence, cast

from absl import logging
import flax
from flax import nnx
from flax.linen import partitioning as nn_partitioning
from flax.nnx import filterlib
from flax.nnx import statelib
import jax
import jax.numpy as jnp
from jax.sharding import Mesh  # pylint: disable=g-importing-member
import jaxtyping
import numpy as np
import optax
from tunix.common import configs
from tunix.common import datatypes
from tunix.experimental.rollout import vanilla_rollout as vanilla_rollout_v2
from tunix.generate import tokenizer_adapter
from tunix.perf import metrics as perf_metrics
from tunix.perf import trace as perf_trace
from tunix.perf.experimental import constants as perf_constants
from tunix.perf.experimental import tracer as perf_tracer_v2
from tunix.rl import packing
from tunix.rl import trainer as rl_trainer
from tunix.rl import utils as rl_utils
from tunix.rl.common import train_common as common
from tunix.rl.inference import inference_worker
from tunix.rl.infra.profiler import profiler as profiler_lib
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import vanilla_rollout
from tunix.sft import metrics_logger
from tunix.sft import peft_trainer
from tunix.sft import sharding_utils
from tunix.sft import utils as sft_utils
from tunix.trajectory import base_store
from tunix.trajectory import file_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.utils import reshard

Mode = datatypes.Mode
Role = datatypes.Role


RLTrainingConfig = configs.RLTrainingConfig
RLProfileConfig = configs.RLProfileConfig
RLProfiler = profiler_lib.RLProfiler
ProfileScope = profiler_lib.ProfileScope
ClusterConfig = configs.ClusterConfig

ModelOrPath = nnx.Module | str
MetricsT = perf_metrics.MetricsT
MetricsBuffer = perf_metrics.MetricsBuffer

# Subdirectory of the metrics log dir that holds the trajectory store.
_TRAJECTORY_STORE_SUBDIR = "trajectories"


class WeightPlacement(enum.Enum):
  """How the actor and the rollout hold the policy weights."""

  # The actor and rollout run the same arrays, with the same sharding, so
  # syncing weights is a no-op.
  SHARED = "shared"
  # The actor and rollout hold one copy of the weights, which is resharded
  # between their shardings in place: onto the actor before training and back
  # onto the rollout when weights are synced.
  SWAPPED = "swapped"
  # The actor and rollout hold separate copies of the weights, so syncing
  # weights copies the actor's into the rollout.
  SEPARATE = "separate"


@contextlib.contextmanager
def _profile_scope(
    engine: Any,
    role: Role | str,
    future_output: Any = None,
):
  """Context manager to activate and deactivate targeted profiling around a role execution block.

  Acts as a nullcontext if engine has no profiler.
  """
  profiler = getattr(engine, "profiler", None)
  scope = ProfileScope(future_output)
  if not profiler:
    yield scope
    return

  role_str = role.value if isinstance(role, Role) else role
  profiler.maybe_activate(role_str)
  try:
    yield scope
  finally:
    profiler.maybe_deactivate(role_str, future_output=scope.future_output)


class _HeldMode(threading.local):
  """Per-thread lock mode: None, "shared" or "exclusive"."""

  def __init__(self) -> None:
    super().__init__()
    self.mode: Literal["shared", "exclusive"] | None = None


class _SharedExclusiveLock:
  """Many shared holders or one exclusive holder.

  A thread waiting for exclusive access blocks new shared holders, so a
  steady stream of rollout calls cannot starve training. Reentrant per thread:
  a thread that already holds the lock in either mode passes through nested
  acquisitions, except that a shared holder cannot upgrade to exclusive.
  """

  def __init__(self):
    self._cond = threading.Condition()
    self._shared = 0
    self._exclusive = False
    self._exclusive_waiting = 0
    self._held = _HeldMode()

  @contextlib.contextmanager
  def shared(self) -> Iterator[None]:
    if self._held.mode:
      yield
      return
    with self._cond:
      while self._exclusive or self._exclusive_waiting:
        self._cond.wait()
      self._shared += 1
    self._held.mode = "shared"
    try:
      yield
    finally:
      self._held.mode = None
      with self._cond:
        self._shared -= 1
        if not self._shared:
          self._cond.notify_all()

  @contextlib.contextmanager
  def exclusive(self) -> Iterator[None]:
    mode = self._held.mode
    if mode == "exclusive":
      yield
      return
    if mode == "shared":
      raise RuntimeError("Cannot take the rollout lock exclusively while"
                         " holding it shared.")
    with self._cond:
      self._exclusive_waiting += 1
      try:
        while self._exclusive or self._shared:
          self._cond.wait()
      finally:
        self._exclusive_waiting -= 1
      self._exclusive = True
    self._held.mode = "exclusive"
    try:
      yield
    finally:
      self._held.mode = None
      with self._cond:
        self._exclusive = False
        self._cond.notify_all()


class RLEngine:
  """RLEngine."""

  def __init__(
      self,
      *,
      actor: ModelOrPath,
      critic: ModelOrPath | None = None,
      reference: ModelOrPath | None = None,
      reward: ModelOrPath | None = None,
      tokenizer: Any | None,
      cluster_config: ClusterConfig,
      perf_config: perf_metrics.PerfMetricsConfig | None = None,
  ):
    self.cluster_config = cluster_config
    self.perf_config = perf_config
    self._physical_r2m = dict(cluster_config.role_to_mesh)
    self.r2m = dict(cluster_config.role_to_mesh)

    self.profiler = None
    if getattr(cluster_config.training_config, "rl_profiler_config", None):
      self.profiler = RLProfiler(
          cluster_config.training_config.rl_profiler_config
      )

    if self.cluster_config.rollout_config is None:
      raise ValueError("`cluster_config.rollout_config` cannot be None.")
    if isinstance(
        self.cluster_config.rollout_config, dict
    ) and not self.cluster_config.rollout_config.get(Mode.TRAIN):
      raise ValueError(
          "Rollout config is a dict but missing a train config. Provided"
          f" config: {self.cluster_config.rollout_config}"
      )

    self._default_memory_kind = jax.devices()[0].default_memory().kind
    self.train_actor = self._load_model(actor, self.r2m[Role.ACTOR])
    self._weight_placement: WeightPlacement = self._get_weight_placement(
        self.train_actor
    )
    # Rollout calls share it; training and weight changes take it
    # exclusively. Only used with `WeightPlacement.SHARED`.
    self._shared_weights_lock = _SharedExclusiveLock()
    # Serializes `maybe_restore_rollout_for_generation` across rollout calls
    # that hold the shared lock together.
    self._restore_lock = threading.Lock()
    self._init_backbone_sharing_map(actor, reference)
    self._anchor_policy_state = None

    if self.cluster_config.rollout_engine == "vanilla_v2":
      # The engine runs each DP rank on its own slice of the rollout devices,
      # with weights replicated across ranks.
      self.r2m[Role.ROLLOUT] = self._create_vanilla_v2_sharding_mesh()

    if self._weight_placement is not WeightPlacement.SEPARATE:
      self.rollout_actor = self.train_actor
    elif self.cluster_config.rollout_engine in ("vanilla", "vanilla_v2"):
      rollout_data_type = (
          self.cluster_config.rollout_config[Mode.TRAIN].data_type
          if isinstance(self.cluster_config.rollout_config, dict)
          else self.cluster_config.rollout_config.data_type
      )
      self.rollout_actor = self._load_model(
          actor,
          self.r2m[Role.ROLLOUT],
          rollout_data_type,
      )
    else:
      # Provide initial weights for non vanilla rollout engines.
      self.rollout_actor = self.train_actor

    if reference:
      self.reference = self._load_model(reference, self.r2m[Role.REFERENCE])
      if Role.REFERENCE in self._backbone_sharing_map[Role.ACTOR]:
        if not rl_utils.is_sharing_backbone(self.reference, self.train_actor):
          logging.warning(
              "Reference model and actor model are colocated but do not share"
              " the same backbone. This will result in an unnecessary model"
              " copy and increased HBM usage."
          )
    else:
      self.reference = None
    self.critic = (
        self._load_model(critic, self.r2m[Role.CRITIC]) if critic else None
    )
    if Role.CRITIC in self._backbone_sharing_map[Role.ACTOR]:
      critic_state = nnx.state(self.train_actor, filterlib.Not(nnx.LoRAParam))
      nnx.update(self.critic, critic_state)
    self.reward = (
        self._load_model(reward, self.r2m[Role.REWARD]) if reward else None
    )

    self.tokenizer = tokenizer_adapter.TokenizerAdapter(tokenizer)
    self._rl_metrics_logger = metrics_logger.MetricsLogger(
        self.cluster_config.training_config.metrics_logging_options
    )
    self._buffered_train_metrics: list[MetricsBuffer] = []
    self._buffered_eval_metrics: list[MetricsBuffer] = []
    self._external_metrics_logger = None
    self._trajectory_store = self._create_trajectory_store()
    self._rollout_released_for_training: bool = False

    self._init_engine()
    gc.collect()

    # NB: global steps should be adjusted properly based on the actual RL
    # algorithm. E.g. when loading from a checkpoint with additional inner loops
    # that update the model, we should properly update the global steps.
    self.global_steps = 0

  def _init_backbone_sharing_map(
      self,
      actor: ModelOrPath,
      reference: ModelOrPath | None = None,
  ):
    """Initializes the backbone sharing map."""
    self._backbone_sharing_map: dict[Role, list[Role]] = (
        collections.defaultdict(list)
    )

    if self._weight_placement is WeightPlacement.SHARED:
      self._backbone_sharing_map[Role.ACTOR].append(Role.ROLLOUT)
      self._backbone_sharing_map[Role.ROLLOUT].append(Role.ACTOR)

    # TODO(linchai): support loadding model from path and backbone sharing for
    # such case.
    if not isinstance(actor, nnx.Module) or (
        reference and not isinstance(reference, nnx.Module)
    ):
      return
    if sft_utils.is_lora_enabled(actor):
      if (
          reference
          and self._physical_r2m[Role.ACTOR]
          == self._physical_r2m[Role.REFERENCE]
      ):
        self._backbone_sharing_map[Role.ACTOR].append(Role.REFERENCE)
        self._backbone_sharing_map[Role.REFERENCE].append(Role.ACTOR)
      # TODO(linchai): maybe support critic backbone sharing.

    self._propagate_backbone_sharing_map()

  def _create_vanilla_v2_sharding_mesh(self) -> Mesh:
    """Creates the `('dp', 'tp')` rollout sharding mesh from the physical rollout mesh and `RolloutConfig`."""
    physical_mesh = self._physical_r2m[Role.ROLLOUT]
    if physical_mesh.empty:
      return physical_mesh
    rollout_cfg = self.get_rollout_config(Mode.TRAIN)
    num_devices = physical_mesh.devices.size
    tp_size = rollout_cfg.tensor_parallel_size
    dp_size = rollout_cfg.data_parallel_size

    if tp_size < 0 and dp_size < 0:
      tp_size = physical_mesh.shape.get("tp", 1)
    if tp_size < 0:
      tp_size = num_devices // dp_size
    if dp_size < 0:
      dp_size = num_devices // tp_size

    if dp_size * tp_size != num_devices:
      raise ValueError(
          f"data_parallel_size ({dp_size}) * tensor_parallel_size ({tp_size})"
          f" must equal the number of rollout devices ({num_devices})."
      )
    return Mesh(
        physical_mesh.devices.reshape(dp_size, tp_size),
        ("dp", "tp"),
    )

  def is_colocated(self, role_a: Role, role_b: Role) -> bool:
    """Returns whether `role_a` and `role_b` share any physical JAX devices."""
    mesh_a = self.r2m[role_a]
    mesh_b = self.r2m[role_b]
    if mesh_a == mesh_b:
      return True
    if mesh_a.empty or mesh_b.empty:
      return False
    devices_a = set(mesh_a.devices.flatten().tolist())
    devices_b = set(mesh_b.devices.flatten().tolist())
    return bool(devices_a & devices_b)

  def _get_weight_placement(self, actor: nnx.Module) -> WeightPlacement:
    """Returns how the actor and rollout hold the policy weights.

    Only `vanilla`/`vanilla_v2` rollouts on the actor's devices and in the
    actor's dtype can hold the actor's weights; external rollout engines
    (`vllm`, `sglang_jax`) allocate their own weight buffers. A `vanilla_v2`
    rollout shards weights differently from the actor (replicated over `'dp'`,
    sharded over `'tp'`), so it swaps a single copy with the actor, or keeps
    its own copy when weights are offloaded to the host or LoRA shares frozen
    base weights with the reference model. A LoRA actor whose weights already
    have the rollout shardings shares them with the rollout instead.

    Args:
      actor: The actor model.
    """
    rollout_cfg = self.get_rollout_config(Mode.TRAIN)
    param_leaves = jax.tree.leaves(nnx.state(actor, nnx.Param))
    same_rollout_dtype = bool(param_leaves) and (
        rollout_cfg.data_type is None
        or all(
            x.dtype == jnp.dtype(rollout_cfg.data_type) for x in param_leaves
        )
    )
    actor_mesh = self._physical_r2m[Role.ACTOR]
    rollout_mesh = self._physical_r2m[Role.ROLLOUT]
    if not same_rollout_dtype or self.cluster_config.rollout_engine not in (
        "vanilla",
        "vanilla_v2",
    ):
      return WeightPlacement.SEPARATE
    if self.cluster_config.rollout_engine == "vanilla_v2":
      same_devices = (
          not actor_mesh.empty
          and not rollout_mesh.empty
          and (
              actor_mesh == rollout_mesh
              or set(actor_mesh.devices.flatten().tolist())
              == set(rollout_mesh.devices.flatten().tolist())
          )
      )
      if not same_devices or self.cluster_config.offload_to_cpu:
        return WeightPlacement.SEPARATE
      if sft_utils.is_lora_enabled(actor):
        # Swapping would donate the frozen base the reference shares. When
        # the actor's weights already have the rollout's shardings (e.g. one
        # device, or a rollout mesh matching the actor's), the rollout runs
        # the actor's own arrays, LoRA applied in the forward pass.
        if self._has_vanilla_v2_rollout_shardings(actor):
          return WeightPlacement.SHARED
        return WeightPlacement.SEPARATE
      return WeightPlacement.SWAPPED
    return (
        WeightPlacement.SHARED
        if actor_mesh == rollout_mesh
        else WeightPlacement.SEPARATE
    )

  def _has_vanilla_v2_rollout_shardings(self, actor: nnx.Module) -> bool:
    """Returns whether all actor state has the rollout mesh shardings.

    The rollout runs the whole module, so every variable counts, not only
    `nnx.Param` (e.g. RNG keys and other non-parameter state). A variable whose
    value is neither an array nor None makes this return False. Shardings are
    compared with `is_equivalent_to`, which also requires the same device
    order, so the actor's arrays (on the actor mesh) can be passed to the
    engine's jitted steps next to arrays on the rollout mesh.

    Args:
      actor: The actor model.
    """
    rollout_mesh = self._create_vanilla_v2_sharding_mesh()
    if rollout_mesh.empty:
      return False
    arrays = []
    for path, variable in nnx.state(actor).flat_state():
      value = variable.value if hasattr(variable, "value") else variable
      if value is None:
        continue
      if not isinstance(value, jax.Array):
        # E.g. an `nnx.Intermediate` tuple or a quantized array: not checked,
        # so keep the rollout's own copy.
        return False
      arrays.append((path, variable))
    state = nnx.State.from_flat_path(arrays)
    rollout_shardings = reshard.get_shardings_on_mesh(
        state, rollout_mesh, self._default_memory_kind
    )
    return all(
        x.sharding.is_equivalent_to(sharding, x.ndim)
        for x, sharding in zip(
            jax.tree.leaves(state), jax.tree.leaves(rollout_shardings)
        )
    )

  def _restore_resharded_rollout_weights(self) -> None:
    """Reshards shared weights from `actor_trainer.model` back to `rollout` in place."""
    self._anchor_policy_state = rl_utils.put_params_on_memory_kind(
        nnx.state(self.actor_trainer.model), "pinned_host"
    )
    actor_params = nnx.state(self.actor_trainer.model, nnx.Param)
    rollout_params = nnx.state(self.rollout.model(), nnx.Param)
    # The rollout's buffers were donated to the actor, but keep their sharding.
    resharded_rollout_params = reshard.reshard_in_place(
        actor_params, jax.tree.map(lambda x: x.sharding, rollout_params)
    )
    self.rollout.update_params(resharded_rollout_params)
    self.rollout.restore_after_training()
    self._rollout_released_for_training = False

  def release_rollout_for_training(self) -> None:
    """Releases colocated rollout HBM (KV cache and unshared weights) before training."""
    with self._rollout_weights_guard(exclusive=True):
      self._release_rollout_for_training()

  def _release_rollout_for_training(self) -> None:
    if self._rollout_released_for_training:
      return
    if not self.is_colocated(Role.ACTOR, Role.ROLLOUT):
      return

    if self._weight_placement is WeightPlacement.SWAPPED:
      self.rollout.release_for_training(free_weights=False)
      rollout_params = nnx.state(self.rollout.model(), nnx.Param)
      actor_params = nnx.state(self.actor_trainer.model, nnx.Param)
      # The actor's buffers were donated to the rollout, but keep their
      # sharding.
      resharded_actor_params = reshard.reshard_in_place(
          rollout_params, jax.tree.map(lambda x: x.sharding, actor_params)
      )
      nnx.update(self.actor_trainer.model, resharded_actor_params)
      self._rollout_released_for_training = True
      return

    free_weights = (
        self._weight_placement is WeightPlacement.SEPARATE
        and not self.cluster_config.offload_to_cpu
    )
    src_state = None
    if free_weights:
      filter_types = (
          nnx.LoRAParam
          if sft_utils.is_lora_enabled(self.actor_trainer.model)
          else nnx.Param,
      )
      src_state = nnx.state(self.actor_trainer.model, filter_types)
    self.rollout.release_for_training(
        free_weights=free_weights,
        src_state=src_state,
    )
    self._rollout_released_for_training = True

  def maybe_restore_rollout_for_generation(self) -> None:
    """Restores rollout KV cache (and weights if needed) if released for training."""
    # Rollout calls holding the shared lock together may all get here; the
    # first restores and the others see the flag cleared.
    with self._rollout_weights_guard(), self._restore_lock:
      self._maybe_restore_rollout_for_generation()

  def _maybe_restore_rollout_for_generation(self) -> None:
    if not self._rollout_released_for_training:
      return
    if self._weight_placement is WeightPlacement.SWAPPED:
      self._restore_resharded_rollout_weights()
      return
    if (
        self._weight_placement is WeightPlacement.SEPARATE
        and not self.cluster_config.offload_to_cpu
    ):
      filter_types = (
          nnx.LoRAParam
          if sft_utils.is_lora_enabled(self.actor_trainer.model)
          else nnx.Param,
      )
      src_state = (
          statelib.filter_state(self._anchor_policy_state, filter_types)
          if self._anchor_policy_state is not None
          else nnx.state(self.actor_trainer.model, filter_types)
      )
      staged_src = not self._is_state_on_device(src_state)
      if staged_src:
        src_state = rl_utils.put_params_on_memory_kind(
            src_state, self._default_memory_kind
        )
      self.rollout.update_params(src_state, filter_types)
      if staged_src:
        del src_state
        gc.collect()
    self.rollout.restore_after_training()
    self._rollout_released_for_training = False

  def _load_model(
      self,
      model_or_path: ModelOrPath,
      mesh: Mesh,
      data_type: jnp.dtype | None = None,
  ) -> nnx.Module:
    """Loads model with given mesh to the given memory_kind.

    If input is already an NNX model, check if the model is sharded on the
    target mesh. If not, reshard the model.

    Args:
      model_or_path: either a nnx.Module or a path to a model.
      mesh: the mesh to load the model on.
      data_type: optional data type to cast the model parameters to.

    Returns:
      The model loaded on the given mesh.
    """
    if isinstance(model_or_path, nnx.Module):
      model_mesh = rl_utils.get_pytree_mesh_info(nnx.state(model_or_path))
      original_shardings = jax.tree_util.tree_map(
          lambda x: x.sharding, nnx.state(model_or_path)
      )
      is_on_device = jax.tree_util.tree_reduce(
          operator.or_,
          jax.tree.map(
              lambda x: x.memory_kind == self._default_memory_kind,
              original_shardings,
          ),
      )
      if not mesh.empty and model_mesh != mesh:
        logging.warning("Resharding model from %s to %s", model_mesh, mesh)
        graph, state = nnx.split(model_or_path)
        dst_shardings = reshard.get_shardings_on_mesh(
            state,
            mesh,
            self._default_memory_kind if is_on_device else "pinned_host",
        )
        if data_type and data_type != jax.tree.leaves(state)[0].dtype:
          tmp_state = jax.tree.map(lambda x: x.astype(data_type), state)
        else:
          tmp_state = state
        model_or_path = nnx.merge(
            graph, reshard.reshard_pytree(tmp_state, dst_shardings)
        )
        del tmp_state
        gc.collect()
      if is_on_device and self.cluster_config.offload_to_cpu:
        graph, state = nnx.split(model_or_path)
        new_params = rl_utils.put_params_on_memory_kind(state, "pinned_host")
        model_or_path = nnx.merge(graph, new_params)
      return model_or_path
    else:
      raise NotImplementedError("Loading from path is not supported yet.")

  def _init_engine(self):
    """Initializes the RL engine."""
    if isinstance(
        self.cluster_config.rollout_engine, str
    ) and self.cluster_config.rollout_engine not in [
        "vanilla",
        "vanilla_v2",
        "vllm",
    ]:
      raise ValueError(
          "`cluster_config.rollout_engine` should be one of `'vanilla'`, "
          "`'vanilla_v2'`, or `'vllm'`. Received:"
          f" '{self.cluster_config.rollout_engine}'."
      )

    # Initialize the performance tracer before building trainers and rollout.
    self._perf = perf_trace.NoopTracer()
    self._perf_v2 = perf_tracer_v2.NoopTracer()

    if self.perf_config:
      export_fn_v1 = self.perf_config.custom_export_fn
      export_fn_v2 = self.perf_config.custom_export_fn_v2

      if export_fn_v1 or export_fn_v2:
        devices = list(
            itertools.chain.from_iterable(
                mesh.devices.flatten().tolist()
                for mesh in self.cluster_config.role_to_mesh.values()
            )
        )

        if export_fn_v1:
          self._perf = perf_trace.PerfTracer(devices, export_fn_v1)

        if export_fn_v2:
          self._perf_v2 = perf_tracer_v2.PerfTracer(
              devices,
              export_fn=export_fn_v2,
              concurrent_device_spans=[
                  perf_constants.ROLLOUT,
                  perf_constants.ENVIRONMENT,
              ],
          )

    # 1. Initialize inference worker.
    inference_models = {}
    if self.critic is not None:
      inference_models["critic"] = self.critic
    if self.reference is not None:
      inference_models["reference"] = self.reference
      del self.reference
    if self.reward is not None:
      inference_models["reward"] = self.reward
      del self.reward
    self._inference_worker = inference_worker.InferenceWorker(inference_models)

    # 2. Initialize trainer before rollout so resident trainer optimizer state
    # is already accounted for when the rollout engine sizes its KV cache from
    # available device HBM (`hbm_utilization`).
    if (
        self.critic
        and Role.CRITIC not in self._backbone_sharing_map[Role.ACTOR]
    ):
      critic_config = copy.deepcopy(self.cluster_config.training_config)
      critic_config.metrics_prefix = "critic"
      critic_config.pbar_description = "Critic Training"
      if critic_config.checkpoint_root_directory:
        critic_config.checkpoint_root_directory = os.path.join(
            critic_config.checkpoint_root_directory, "critic"
        )
      with self._get_mesh_and_logical_axis_rules_cm(Role.CRITIC):
        self._critic_trainer = rl_trainer.Trainer(
            model=self.critic,
            optimizer=self.cluster_config.training_config.critic_optimizer,  # pyrefly: ignore[bad-argument-type]
            training_config=critic_config,
            custom_checkpoint_metadata_fn=lambda: {
                "global_step": self.global_steps + 1,
                "role": Role.CRITIC.value,
            },  # offset by 1 since global_step is incremented after the training loop in rl_learner. # pylint: disable=line-too-long
            metrics_logger=self._rl_metrics_logger,
            perf_tracer=self._perf,
            perf_tracer_v2=self._perf_v2,
        )
      del self.critic
      self._maybe_offload_model_to_cpu(self._critic_trainer.model, Role.CRITIC)

    self._maybe_load_model_from_cpu(self.train_actor, Role.ACTOR)
    actor_config = copy.deepcopy(self.cluster_config.training_config)
    actor_config.metrics_prefix = "actor"
    actor_config.pbar_description = "Actor Training"
    if actor_config.checkpoint_root_directory:
      actor_config.checkpoint_root_directory = os.path.join(
          actor_config.checkpoint_root_directory, "actor"
      )
    with self._get_mesh_and_logical_axis_rules_cm(Role.ACTOR):
      self._actor_trainer = rl_trainer.Trainer(
          model=self.train_actor,
          optimizer=self.cluster_config.training_config.actor_optimizer,
          training_config=actor_config,
          custom_checkpoint_metadata_fn=lambda: {
              "global_step": self.global_steps + 1,
              "role": Role.ACTOR.value,
          },  # offset by 1 since global_step is incremented after the training loop in rl_learner. # pylint: disable=line-too-long
          metrics_logger=self._rl_metrics_logger,
          perf_tracer=self._perf,
          perf_tracer_v2=self._perf_v2,
      )
    self._anchor_policy_state = rl_utils.put_params_on_memory_kind(
        nnx.state(self.actor_trainer.model), "pinned_host"
    )

    # 3. Initialize rollout.
    if isinstance(self.cluster_config.rollout_config, dict):
      # train_cfg should always be provided.
      train_cfg = self.cluster_config.rollout_config[Mode.TRAIN]
      eval_cfg = self.cluster_config.rollout_config.get(Mode.EVAL)
      max_kv_cache_size = max(
          train_cfg.kv_cache_size,
          eval_cfg.kv_cache_size if eval_cfg is not None else 0,
      )
    else:
      max_kv_cache_size = self.cluster_config.rollout_config.kv_cache_size

    if self.cluster_config.rollout_engine == "vanilla":
      if not hasattr(self.rollout_actor, "config"):
        raise ValueError("`self.rollout_actor` must have a config attribute.")
      # We must load the model from CPU before initializing the rollout,
      # otherwise the prefill and decode programs might be initialized on CPU.
      self._maybe_load_model_from_cpu(self.rollout_actor, Role.ROLLOUT)
      self._rollout = vanilla_rollout.VanillaRollout(
          self.rollout_actor,
          self.tokenizer,
          cache_config_or_size=base_rollout.CacheConfig(
              cache_size=max_kv_cache_size,
              num_layers=self.rollout_actor.config.num_layers,
              num_kv_heads=self.rollout_actor.config.num_kv_heads,
              head_dim=self.rollout_actor.config.head_dim,
          ),
      )
      self._maybe_offload_model_to_cpu(self._rollout.model(), Role.ROLLOUT)
    elif self.cluster_config.rollout_engine == "vanilla_v2":
      if not hasattr(self.rollout_actor, "config"):
        raise ValueError("`self.rollout_actor` must have a config attribute.")
      # The engine compiles its programs for the devices the model is on.
      self._maybe_load_model_from_cpu(self.rollout_actor, Role.ROLLOUT)
      if isinstance(self.cluster_config.rollout_config, dict):
        train_cfg = self.cluster_config.rollout_config[Mode.TRAIN]
        all_cfgs = self.cluster_config.rollout_config.values()
      else:
        train_cfg = self.cluster_config.rollout_config
        all_cfgs = [train_cfg]
      if self._weight_placement is WeightPlacement.SWAPPED:
        # Move the single weight copy from the actor sharding to the rollout
        # sharding. `rollout_actor` becomes a separate module; the actor's
        # buffers are donated and restored in `release_rollout_for_training`.
        graph, params, rest = nnx.split(self.rollout_actor, nnx.Param, ...)
        rollout_mesh = self.r2m[Role.ROLLOUT]
        rollout_params = reshard.reshard_in_place(
            params,
            reshard.get_shardings_on_mesh(
                params, rollout_mesh, self._default_memory_kind
            ),
        )
        rollout_rest = reshard.reshard_pytree(
            rest,
            reshard.get_shardings_on_mesh(
                rest, rollout_mesh, self._default_memory_kind
            ),
        )
        self.rollout_actor = nnx.merge(graph, rollout_params, rollout_rest)
      # The engine is built once, from the train config. Configs passed to
      # `generate` only set per-request parameters, so sequences must fit the
      # longest prompt plus generation of any mode.
      self._rollout = vanilla_rollout_v2.VanillaRollout(
          self.rollout_actor,
          self.tokenizer,
          rollout_config=train_cfg,
          mesh=self.r2m[Role.ROLLOUT],
          max_model_len=max(
              cfg.max_prompt_length + cfg.max_tokens_to_generate
              for cfg in all_cfgs
          ),
      )
    elif self.cluster_config.rollout_engine == "vllm":
      # OSS Placeholder for vllm rollout worker, don't change this line.

      if isinstance(self.cluster_config.rollout_config, dict):
        loaded_vllm_config = self.cluster_config.rollout_config[Mode.TRAIN]
        max_num_logprobs = max(
            cfg.num_logprobs
            for cfg in self.cluster_config.rollout_config.values()
        )
        if max_num_logprobs != loaded_vllm_config.num_logprobs:
          loaded_vllm_config = dataclasses.replace(
              loaded_vllm_config, num_logprobs=max_num_logprobs
          )
      else:
        loaded_vllm_config = self.cluster_config.rollout_config

      if loaded_vllm_config.rollout_vllm_model_version is None:
        raise ValueError("Rollout vllm model version or path is missing!")

      # TODO(linchai): maybe support offloading for vllm rollout.
      with self._get_mesh_and_logical_axis_rules_cm(Role.ROLLOUT):
        # vLLM handles model initialization and loading internally, so we need
        # to provide logical axis rules for vLLM to correctly shard the model on
        # the rollout mesh. This is important for out-of-tree models in vLLM
        # that are implemented with custom logical axis rules, like is the case
        # for MaxText models.
        from tunix.rl.rollout import vllm_rollout  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-module-attribute]

        self._rollout = vllm_rollout.VllmRollout(
            self.rollout_actor,
            self.tokenizer,
            cache_config_or_size=max_kv_cache_size,
            mesh=self.r2m[Role.ROLLOUT],
            rollout_config=loaded_vllm_config,
        )
    elif (
        isinstance(self.cluster_config.rollout_engine, type)
        and issubclass(
            self.cluster_config.rollout_engine, base_rollout.BaseRollout
        )
    ) or (
        isinstance(self.cluster_config.rollout_engine, functools.partial)
        and issubclass(
            self.cluster_config.rollout_engine.func,  # pyrefly: ignore[bad-argument-type]
            base_rollout.BaseRollout,
        )
    ):
      if isinstance(self.cluster_config.rollout_config, dict):
        loaded_config = self.cluster_config.rollout_config[Mode.TRAIN]
      else:
        loaded_config = self.cluster_config.rollout_config

      self._rollout = self.cluster_config.rollout_engine(
          rollout_actor=self.rollout_actor,
          tokenizer=self.tokenizer,
          mesh=self.r2m[Role.ROLLOUT],
          rollout_config=loaded_config,
      )
    else:
      raise NotImplementedError(
          f"Rollout engine {self.cluster_config.rollout_engine} not supported"
      )

    # If the rollout engine constructs its own mesh, it could potentially
    # rearanges the devices for better performance. Use that mesh instead of the
    # one provided in the cluster config.
    if hasattr(self._rollout, "mesh") and self._rollout.mesh is not None:
      self.r2m[Role.ROLLOUT] = self._rollout.mesh

    del self.rollout_actor
    del self.train_actor
    self._maybe_offload_model_to_cpu(self.actor_trainer.model, Role.ACTOR)
    restored = self.actor_trainer.checkpoint_manager.latest_step() is not None
    if (
        restored
        and self._weight_placement is not WeightPlacement.SWAPPED
        and not rl_utils.is_sharing_weights(
            self.actor_trainer.model, self.rollout.model()
        )
    ):
      # The rollout was built from the actor's weights before the restore. A
      # swapped rollout was built from the restored weights, and custom rollout
      # engines may run the actor's arrays.
      self.sync_weights(increment_global_steps=False)

  def _propagate_backbone_sharing_map(self):
    """Propagates backbone sharing map."""
    for role in self._backbone_sharing_map[Role.ACTOR]:
      for other_role in self._backbone_sharing_map[Role.ACTOR]:
        if other_role != role:
          self._backbone_sharing_map[role].append(other_role)

  def _put_model_on_memory_kind(self, model: nnx.Module, memory_kind: str):
    """Puts model on the given memory kind."""
    if memory_kind not in ["pinned_host", "device"]:
      raise ValueError(f"Unsupported memory kind. Received: {memory_kind}")
    original_variables = nnx.variables(model)
    new_variables = rl_utils.put_params_on_memory_kind(
        original_variables, memory_kind
    )
    nnx.update(model, new_variables)

  def _update_models_sharing_weights(
      self,
      params: jaxtyping.PyTree,
      role: Role,
  ):
    """Updates models sharing weights."""
    for role in self._backbone_sharing_map[role]:
      if role == Role.ROLLOUT:
        if hasattr(self, "rollout_actor"):
          nnx.update(self.rollout_actor, params)
        else:
          self.rollout.update_params(params)
      elif role == Role.REFERENCE:
        ref_model = (
            self.reference
            if hasattr(self, "reference")
            else self.inference_worker.get_model("reference")
        )
        if ref_model:
          nnx.update(
              ref_model,
              statelib.filter_state(params, filterlib.Not(nnx.LoRAParam)),
          )
      elif role == Role.ACTOR:
        actor_model = (
            self.train_actor
            if hasattr(self, "train_actor")
            else self.actor_trainer.model
        )
        nnx.update(actor_model, params)

  def _is_state_on_device(self, state: jaxtyping.PyTree) -> bool:
    shardings = jax.tree.map(
        lambda x: x.sharding if hasattr(x, "sharding") else None, state
    )
    return jax.tree_util.tree_reduce(
        operator.or_,
        jax.tree.map(
            lambda x: x is not None
            and x.memory_kind == self._default_memory_kind,
            shardings,
        ),
        initializer=False,
    )

  def _maybe_load_model_from_cpu(self, model: nnx.Module, role: Role):
    """Loads model from CPU if needed."""
    if not self.cluster_config.offload_to_cpu:
      return
    self._put_model_on_memory_kind(model, "device")
    self._update_models_sharing_weights(nnx.state(model), role)

  def _maybe_offload_model_to_cpu(self, model: nnx.Module, role: Role):
    """Offloads model to CPU if needed."""
    if not self.cluster_config.offload_to_cpu:
      return
    self._put_model_on_memory_kind(model, "pinned_host")
    self._update_models_sharing_weights(nnx.state(model), role)

  @property
  def rollout(self) -> base_rollout.BaseRollout:
    return self._rollout

  @property
  def inference_worker(self) -> inference_worker.InferenceWorker:
    return self._inference_worker

  @property
  def actor_trainer(self) -> rl_trainer.Trainer:
    return self._actor_trainer

  @property
  def critic_trainer(self) -> rl_trainer.Trainer:
    return self._critic_trainer

  @property
  def perf(self) -> perf_trace.Tracer:
    """The v1 performance tracer."""
    return self._perf

  @property
  def perf_v2(self) -> perf_tracer_v2.Tracer:
    """The v2 performance tracer."""
    return self._perf_v2

  def close(self):
    """Closes engine components and flushes buffered metrics and profiler traces."""
    for m in self._buffered_train_metrics + self._buffered_eval_metrics:
      self._log_metrics(m)
    self.rollout.close()
    if self._weight_placement is WeightPlacement.SWAPPED:
      self.release_rollout_for_training()
    self.actor_trainer.close()
    if getattr(self, "critic_trainer", None):
      self.critic_trainer.close()
    if self.profiler:
      self.profiler.close()
    trajectory_store = getattr(self, "_trajectory_store", None)
    if trajectory_store is not None:
      trajectory_store.close()

  def _create_trajectory_store(self) -> base_store.TrajectoryWriter | None:
    """Creates the per-trajectory metrics store if a metrics log dir is set.

    Like the metrics logging backends, the store only lives on the main process
    so that multi-host runs do not write the same trajectories once per host.

    Returns:
      A `FileTrajectoryStore` under `<log_dir>/trajectories/`, or None.
    """
    options = self.cluster_config.training_config.metrics_logging_options
    if not options or not options.log_dir or jax.process_index() != 0:
      return None
    # A new run directory per engine, so a relaunch does not overwrite the
    # trajectories of an earlier launch (trajectory ids restart at 0).
    return file_store.FileTrajectoryStore(
        root_dir=os.path.join(options.log_dir, _TRAJECTORY_STORE_SUBDIR),
        run_id=f"run_{int(time.time())}",
    )

  @property
  def trajectory_store(self) -> base_store.TrajectoryWriter | None:
    """The store per-trajectory metrics are written to, or None if disabled."""
    return self._trajectory_store

  def log_trajectory_metrics(
      self,
      trajectory_metrics: Sequence[tuple[str, Mapping[str, Any]]],
      mode: Mode,
      step: int | None,
  ) -> None:
    """Persists per-trajectory metrics to the trajectory store.

    Each entry's metrics are recorded via `TrajectoryStore.update_metrics`,
    with `mode` and `global_step` added. No-op if there is no store. Failures
    are logged and never interrupt training.

    Args:
      trajectory_metrics: `(trajectory_id, metrics)` pairs, where `metrics` is
        a JSON-serializable dict stored in `TrajectoryMetrics.extra`.
      mode: The mode (TRAIN or EVAL) the trajectories were generated in.
      step: The global step the trajectories belong to.
    """
    if self._trajectory_store is None:
      return
    for trajectory_id, metrics in trajectory_metrics:
      try:
        self._trajectory_store.update_metrics(
            trajectory_id,
            trajectory_lib.TrajectoryMetrics(
                extra={**metrics, "mode": str(mode), "global_step": step}
            ),
        )
      except Exception:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Failed to log metrics for trajectory %s.",
            trajectory_id,
            exc_info=True,
        )

  def _log_metrics(self, metrics_buffer: MetricsBuffer) -> None:
    """Log metrics."""
    for metric_name, (value, op) in metrics_buffer.metrics.items():
      # Convert to numpy array immediately.
      # This handles nested lists, mixed types, and JAX arrays automatically.
      try:
        agg_value = np.array(value)
      except Exception:
        logging.warning(
            "Skipping metric %s: Could not convert to numpy array.", metric_name
        )
        continue

      if agg_value.dtype.kind in {"U", "S"}:
        logging.info(
            "Rollout string metric %s: %s",
            metric_name,
            agg_value,
        )
        continue

      if agg_value.dtype.kind == "O":
        # Try to infer if it contains strings by checking the first flattened element
        if agg_value.size > 0 and isinstance(
            agg_value.ravel()[0], (str, np.str_)
        ):
          logging.info("Rollout string metric %s: %s", metric_name, agg_value)
          continue

      # Apply aggregation and Log
      if op is not None:
        # Ensure op doesn't crash on empty arrays
        if agg_value.size > 0:
          agg_value = op(agg_value)

      if "/" in metric_name:
        prefix, metric_name = metric_name.split("/", maxsplit=1)
      else:
        prefix = "global"
      self._rl_metrics_logger.log(
          prefix,
          metric_name,
          agg_value,  # pyrefly: ignore[bad-argument-type]
          metrics_buffer.mode,
          metrics_buffer.global_steps,
      )

    if self._external_metrics_logger is not None:
      self._external_metrics_logger(metrics_buffer)

  def with_external_metrics_logger(
      self, external_metrics_logger: Callable[[MetricsBuffer], None]
  ):
    self._external_metrics_logger = external_metrics_logger
    return self

  def buffer_metrics(
      self,
      metrics: MetricsT,
      mode: Mode = Mode.TRAIN,
  ) -> None:
    """Buffers rl metrics to be logged.

    Actual logging will happen when global steps are incremented.

    Args:
      metrics: A dictionary mapping metric names to a tuple containing the
        metric value and an optional aggregation function.
      mode: The mode of the workload, either TRAIN or EVAL.
    """
    if mode == Mode.TRAIN:
      buffered_metrics = self._buffered_train_metrics
    else:
      buffered_metrics = self._buffered_eval_metrics

    if not buffered_metrics:
      buffered_metrics.append(MetricsBuffer(self.global_steps, mode=str(mode)))

    # Global steps are incremented, log the previous metrics.
    if self._buffered_train_metrics[0].global_steps != self.global_steps:
      self._buffered_train_metrics.append(
          MetricsBuffer(self.global_steps, mode=str(mode))
      )
      for m in [self._buffered_train_metrics.pop(0)] + (
          [self._buffered_eval_metrics.pop(0)]
          if self._buffered_eval_metrics
          else []
      ):
        self._log_metrics(m)

    cur_metrics = buffered_metrics[-1]
    for metric_name, (value, op) in metrics.items():
      if metric_name not in cur_metrics.metrics:
        cur_metrics.metrics[metric_name] = (
            [value],
            op,
        )
      else:
        cur_metrics.metrics[metric_name][0].append(value)

  def buffer_metrics_async(
      self,
      metrics: MetricsT,
      mode: Mode = Mode.TRAIN,
      step: int = 0,
  ) -> None:
    """Buffers rl metrics to be logged for async training.

    Actual logging will happen when global steps are incremented.

    Args:
      metrics: A dictionary mapping metric names to a tuple containing the
        metric value and an optional aggregation function.
      mode: The mode of the workload, either TRAIN or EVAL.
      step: The step number for the metrics. Only used in TRAIN mode.
    """
    if mode == Mode.TRAIN:
      buffered_metrics = self._buffered_train_metrics
    else:
      buffered_metrics = self._buffered_eval_metrics

    if not buffered_metrics:
      buffered_metrics.append(MetricsBuffer(self.global_steps, mode=str(mode)))
    else:
      if step != buffered_metrics[-1].global_steps:
        buffered_metrics.append(MetricsBuffer(step, mode=str(mode)))

    cur_metrics = buffered_metrics[-1]
    for metric_name, (value, op) in metrics.items():
      if metric_name not in cur_metrics.metrics:
        cur_metrics.metrics[metric_name] = (
            [value],
            op,
        )
      else:
        cur_metrics.metrics[metric_name][0].append(value)

    # Global steps are incremented, log the previous metrics.
    if (
        self._buffered_train_metrics
        and self._buffered_train_metrics[0].global_steps < self.global_steps
    ):
      for m in [self._buffered_train_metrics.pop(0)]:
        self._log_metrics(m)
    if (
        self._buffered_eval_metrics
        and self._buffered_eval_metrics[0].global_steps < self.global_steps
    ):
      for m in [self._buffered_eval_metrics.pop(0)]:
        self._log_metrics(m)

  def train(
      self,
      role: Role,
      train_ds: Any,
      eval_ds: Any,
      skip_jit: bool = False,
  ) -> None:
    """Runs a training update for the specified role."""
    if role == Role.ACTOR:
      self.update_actor(train_ds, eval_ds, skip_jit=skip_jit)
    elif role == Role.CRITIC:
      self.update_critic(train_ds, eval_ds, skip_jit=skip_jit)
    else:
      raise ValueError(f"Unsupported role for train: {role}")

  def update_actor(
      self,
      train_ds,
      eval_ds,
      skip_jit: bool = False,
      release_rollout: bool = True,
  ):
    """Runs a training update step for the actor model."""
    with self._rollout_weights_guard(exclusive=True):
      if release_rollout:
        self.release_rollout_for_training()
      train_steps_before = self.actor_trainer.train_steps
      try:
        with _profile_scope(
            self, Role.ACTOR, future_output=self.actor_trainer.model
        ):
          with self._get_mesh_and_logical_axis_rules_cm(Role.ACTOR):
            self._maybe_load_model_from_cpu(
                self.actor_trainer.model, Role.ACTOR
            )
            with self._perf.span_group("actor_training"):
              self.actor_trainer.train(train_ds, eval_ds, skip_jit)
            self._maybe_offload_model_to_cpu(
                self.actor_trainer.model, Role.ACTOR
            )
      except BaseException:
        # train() may have raised after some optimizer steps. Do not let a
        # failing cache reset mask the training error.
        if self.actor_trainer.train_steps != train_steps_before:
          try:
            self._on_actor_weights_changed()
          except Exception:  # pylint: disable=broad-exception-caught
            logging.exception(
                "Resetting the rollout KV cache after a failed actor update"
                " also failed; re-raising the training error."
            )
        raise
      if self.actor_trainer.train_steps != train_steps_before:
        self._on_actor_weights_changed()

  @contextlib.contextmanager
  def _rollout_weights_guard(self, exclusive: bool = False) -> Iterator[None]:
    """Holds the shared-weights lock when the rollout runs the actor's arrays.

    With `WeightPlacement.SHARED` an optimizer step changes the arrays the
    rollout reads, and the step ends by resetting the rollout's KV cache. A
    learner may generate while the actor trains (the agentic learner with
    `off_policy_steps > 0`), so rollout calls hold the lock shared (they run
    together) and training and other weight or KV changes hold it exclusively
    (they wait for rollout calls in flight, and new ones wait for them).
    Other placements do nothing.

    Args:
      exclusive: Whether to hold the lock exclusively.
    """
    if self._weight_placement is not WeightPlacement.SHARED:
      yield
      return
    lock = self._shared_weights_lock
    with lock.exclusive() if exclusive else lock.shared():
      yield

  def _on_actor_weights_changed(self) -> None:
    """Discards rollout KV computed with weights the optimizer just replaced.

    With `WeightPlacement.SHARED` the rollout runs the actor's own arrays, so
    there is no `sync_weights` (learners skip it when the models share
    weights) and nothing else tells the engine its weights changed: cached
    prefixes (and the KV of any request in flight) would still hold keys and
    values from the previous policy. Requests in flight re-prefill.
    """
    if (
        self._weight_placement is WeightPlacement.SHARED
        and not self._rollout_released_for_training
    ):
      self.rollout.reinitialize_cache()

  def eval_actor(self, eval_ds: Any) -> Any:
    """Runs an explicit actor evaluation phase."""
    if eval_ds is None:
      return None

    with self._rollout_weights_guard(exclusive=True):
      return self._eval_actor(eval_ds)

  def _eval_actor(self, eval_ds: Any) -> Any:
    self.release_rollout_for_training()
    with _profile_scope(
        self, Role.ACTOR, future_output=self.actor_trainer.model
    ):
      with self._get_mesh_and_logical_axis_rules_cm(Role.ACTOR):
        self._maybe_load_model_from_cpu(self.actor_trainer.model, Role.ACTOR)
        run_eval = getattr(self.actor_trainer, "_run_eval", None)
        if callable(run_eval):
          res = run_eval(eval_ds)
        else:
          eval_step = getattr(self.actor_trainer, "eval_step", None)
          if not callable(eval_step):
            raise TypeError(
                "actor_trainer must expose _run_eval(...) or eval_step(...)."
            )
          res = None
          for chunk in eval_ds:
            eval_step(chunk)
        self._maybe_offload_model_to_cpu(self.actor_trainer.model, Role.ACTOR)
        return res

  def update_critic(self, train_ds, eval_ds, skip_jit=False):
    with self._get_mesh_and_logical_axis_rules_cm(Role.CRITIC):
      self._maybe_load_model_from_cpu(self.critic_trainer.model, Role.CRITIC)
      with self._perf.span_group("critic_training"):
        self._critic_trainer.train(train_ds, eval_ds, skip_jit)
      self._maybe_offload_model_to_cpu(self.critic_trainer.model, Role.CRITIC)

  def generate(
      self,
      prompts: list[str] | list[list[dict[str, str]]] | None = None,
      apply_chat_template: bool = False,
      mode: Mode = Mode.TRAIN,
      micro_batch_size: int | None = None,
      trace_tags: Mapping[str, Any] | None = None,
      max_generation_steps: int | None = None,
      *,
      prompt_token_ids: Sequence[Sequence[int] | np.ndarray] | None = None,
      route_key: int | str | None = None,
  ) -> base_rollout.RolloutOutput:
    """Generates text from the given prompts.

    Args:
      prompts: A list of prompts to generate text from. If `apply_chat_template`
        is True, this should be a list of conversations (each a list of
        dictionaries with 'role' and 'content'). Otherwise, it should be a list
        of strings.
      apply_chat_template: Whether to apply chat template to the prompts.
      mode: The mode of rollout, either TRAIN or EVAL.
      micro_batch_size: The micro-batch size for generation. If None, no
        micro-batching is performed.
      trace_tags: Optional tags to add to the performance tracer.
      prompt_token_ids: Explicit unpadded token rows. Mutually exclusive with
        text prompts and chat templating; requires backend token-input support.
      route_key: Optional key of the prompts' data parallel rank in a
        `vanilla_v2` rollout. Prompts with the same key run in the same rank,
        and so can share its prefix cache. Other rollouts ignore it.

    Returns:
      A `RolloutOutput` object containing the generated text and other info.
    """
    exact_input = prompt_token_ids is not None
    if exact_input:
      if prompts is not None:
        raise ValueError("Provide exactly one of prompts or prompt_token_ids.")
      prompt_rows: list[Any] = [
          packing.as_token_ids(row)
          for row in prompt_token_ids
      ]
    else:
      if prompts is None:
        raise ValueError("Cannot generate from an empty list of prompts.")
      if apply_chat_template:
        if self.tokenizer is None:
          raise ValueError(
              "Tokenizer must be initialized to use chat templates."
          )
        prompt_rows = [
            self.tokenizer.apply_chat_template(
                prompt,  # pyrefly: ignore[bad-argument-type]
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            for prompt in prompts
        ]
      else:
        prompt_rows = list(prompts)

    if len(prompt_rows) == 0:
      raise ValueError("Cannot generate from an empty list of prompts.")
    micro_batch_size = micro_batch_size or len(prompt_rows)

    with (
        self._rollout_weights_guard(),
        self._get_mesh_and_logical_axis_rules_cm(Role.ROLLOUT) as (mesh, _),
    ):
      self.maybe_restore_rollout_for_generation()
      model = self.rollout.model()
      self._maybe_load_model_from_cpu(model, Role.ROLLOUT)
      if self.cluster_config.offload_to_cpu:
        self.rollout.update_params(nnx.state(model))

      if isinstance(self.cluster_config.rollout_config, dict):
        rollout_config = self.cluster_config.rollout_config[mode]
      else:
        rollout_config = self.cluster_config.rollout_config

      if max_generation_steps is not None:
        rollout_config = dataclasses.replace(
            rollout_config,
            max_tokens_to_generate=max_generation_steps,
        )

      perf_tags = {
          perf_constants.ROLE: Role.ROLLOUT.value,
      }
      if trace_tags:
        perf_tags.update(trace_tags)

      with _profile_scope(self, Role.ROLLOUT) as scope:
        with self._perf.span(
            "rollout", mesh.devices
        ) as span, self._perf_v2.span(
            perf_constants.ROLLOUT,
            mesh.devices,
            tags=perf_tags,
        ) as span_v2:
          # Only `vanilla_v2` routes prompts to data parallel ranks.
          generate_kwargs = (
              {"route_key": route_key}
              if self.cluster_config.rollout_engine == "vanilla_v2"
              else {}
          )
          outputs = [
              self.rollout.generate(
                  cast(Any, None),
                  rollout_config,
                  prompt_token_ids=prompt_rows[s],
                  **generate_kwargs,
              )
              if exact_input
              else self.rollout.generate(
                  cast(list[str], prompt_rows[s]),
                  rollout_config,
                  **generate_kwargs,
              )
              for s in rl_utils.chunk_slices_by_size(
                  stop=len(prompt_rows), step=micro_batch_size
              )
          ]
          scope.set_future_output([o.tokens for o in outputs])
          span.device_end([o.tokens for o in outputs])
          span_v2.async_end([o.tokens for o in outputs])
      self._maybe_offload_model_to_cpu(model, Role.ROLLOUT)
      if self.cluster_config.offload_to_cpu:
        self.rollout.update_params(nnx.state(model))
        gc.collect()

    texts = list(itertools.chain.from_iterable(out.text for out in outputs))

    logprobs = None
    if outputs[0].logprobs is not None:
      logprobs = list(
          itertools.chain.from_iterable(out.logprobs for out in outputs)  # pyrefly: ignore[bad-argument-type]
      )

    logits = None
    if outputs[0].logits is not None:
      logits = list(
          itertools.chain.from_iterable(out.logits for out in outputs)  # pyrefly: ignore[bad-argument-type]
      )

    prompt_lengths = None
    if all(out.prompt_lengths is not None for out in outputs):
      prompt_lengths = np.concatenate(
          [cast(np.ndarray, out.prompt_lengths) for out in outputs]
      )

    topk_token_ids = topk_logprobs = None
    if outputs[0].topk_token_ids is not None:
      topk_token_ids = list(
          itertools.chain.from_iterable(out.topk_token_ids for out in outputs)  # pyrefly: ignore[bad-argument-type]
      )
      topk_logprobs = list(
          itertools.chain.from_iterable(out.topk_logprobs for out in outputs)  # pyrefly: ignore[bad-argument-type]
      )

    return base_rollout.RolloutOutput(
        text=texts,
        logits=logits,
        tokens=list(
            itertools.chain.from_iterable(out.tokens for out in outputs)
        ),
        left_padded_prompt_tokens=np.concatenate(
            [out.left_padded_prompt_tokens for out in outputs], axis=0
        ),
        logprobs=logprobs,
        prompt_lengths=prompt_lengths,
        topk_token_ids=topk_token_ids,
        topk_logprobs=topk_logprobs,
    )

  def per_token_logps(
      self,
      role: Role,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
      pad_id: int,
      eos_id: int,
      micro_batch_size: int | None = None,
      segment_ids: jax.Array | None = None,
      **kwargs: Any,
  ) -> jax.Array:
    """Computes per-token logprobs under the specified model role."""
    if role == Role.REFERENCE:
      return self.get_ref_per_token_logps(
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          pad_id=pad_id,
          eos_id=eos_id,
          micro_batch_size=micro_batch_size,
          segment_ids=segment_ids,
          **kwargs,
      )
    elif role == Role.ACTOR:
      return self.get_actor_per_token_logps(
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          pad_id=pad_id,
          eos_id=eos_id,
          micro_batch_size=micro_batch_size,
          segment_ids=segment_ids,
          **kwargs,
      )
    else:
      raise ValueError(f"Unsupported role for per_token_logps: {role}")

  def get_ref_per_token_logps(
      self,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
      pad_id: int,
      eos_id: int,
      micro_batch_size: int | None = None,
      segment_ids: jax.Array | None = None,
      segment_positions: jax.Array | None = None,
      token_mask: jax.Array | None = None,
  ) -> jax.Array:
    """Gets the per-token logps of the reference model."""
    batch_size = prompt_tokens.shape[0]
    if batch_size == 0:
      raise ValueError(
          "Cannot get reference log probabilities from an empty batch."
      )
    micro_batch_size = micro_batch_size or batch_size

    with self._get_mesh_and_logical_axis_rules_cm(Role.REFERENCE):
      # This assumes reference model shards same data sharding as actor, which
      # should be true as ref model and policy model shares same architecture.
      dest_prompt_tokens = sharding_utils.shard_input(
          prompt_tokens,
          self.cluster_config.training_config.data_sharding_axis,
      )
      dest_completion_tokens = sharding_utils.shard_input(
          completion_tokens,
          self.cluster_config.training_config.data_sharding_axis,
      )
      dest_segment_ids = (
          None
          if segment_ids is None
          else sharding_utils.shard_input(
              segment_ids,
              self.cluster_config.training_config.data_sharding_axis,
          )
      )
      dest_segment_positions = (
          None
          if segment_positions is None
          else sharding_utils.shard_input(
              segment_positions,
              self.cluster_config.training_config.data_sharding_axis,
          )
      )
      dest_token_mask = (
          None
          if token_mask is None
          else sharding_utils.shard_input(
              token_mask, self.cluster_config.training_config.data_sharding_axis
          )
      )
      self._maybe_load_model_from_cpu(
          self.inference_worker.get_model("reference"), Role.REFERENCE
      )
      temperature = self.get_rollout_config(mode=Mode.TRAIN).temperature
      outs = []
      for batch_slice in rl_utils.chunk_slices_by_size(
          stop=batch_size, step=micro_batch_size
      ):
        outs.append(
            self.inference_worker.get_ref_per_token_logps(
                dest_prompt_tokens[batch_slice],
                dest_completion_tokens[batch_slice],
                pad_id,
                eos_id,
                temperature=temperature,
                segment_ids=(
                    None
                    if dest_segment_ids is None
                    else dest_segment_ids[batch_slice]
                ),
                segment_positions=(
                    None
                    if dest_segment_positions is None
                    else dest_segment_positions[batch_slice]
                ),
                token_mask=(
                    None
                    if dest_token_mask is None
                    else dest_token_mask[batch_slice]
                ),
            )
        )
      ref_per_token_logps = jnp.concatenate(outs, axis=0)
      self._maybe_offload_model_to_cpu(
          self.inference_worker.get_model("reference"), Role.REFERENCE
      )
      return ref_per_token_logps

  def get_old_per_token_logps(
      self,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
      micro_batch_size: int | None = None,
  ) -> jax.Array:
    """Gets the per-token logps of the current policy model."""
    batch_size = prompt_tokens.shape[0]
    if batch_size == 0:
      raise ValueError("Cannot get old log probabilities from an empty batch.")
    micro_batch_size = micro_batch_size or batch_size

    with (
        self._rollout_weights_guard(),
        self._get_mesh_and_logical_axis_rules_cm(Role.ROLLOUT),
    ):
      self.maybe_restore_rollout_for_generation()
      model = self.rollout.model()
      self._maybe_load_model_from_cpu(model, Role.ROLLOUT)
      if self.cluster_config.offload_to_cpu:
        self.rollout.update_params(nnx.state(model))
      outs = []
      for batch_slice in rl_utils.chunk_slices_by_size(
          stop=batch_size, step=micro_batch_size
      ):
        outs.append(
            self.rollout.get_per_token_logps(
                prompt_tokens[batch_slice],
                completion_tokens[batch_slice],
            )
        )
      per_token_logps = jnp.concatenate(outs, axis=0)
      model = self.rollout.model()
      self._maybe_offload_model_to_cpu(model, Role.ROLLOUT)
      if self.cluster_config.offload_to_cpu:
        self.rollout.update_params(nnx.state(model))
        gc.collect()
      return per_token_logps

  def get_actor_per_token_logps(
      self,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
      pad_id: int,
      eos_id: int,
      micro_batch_size: int | None = None,
      temperature: float | None = None,
      segment_ids: jax.Array | None = None,
      segment_positions: jax.Array | None = None,
      token_mask: jax.Array | None = None,
  ) -> jax.Array:
    """Gets per-token logps from the actor model on the trainer side.

    Mirrors `get_ref_per_token_logps` — must pass through the rollout
    temperature
    so the actor's recomputed logps match the temperature scaling used at
    sampling time (otherwise log_softmax(logits/T_sample) vs log_softmax(logits)
    yields a multi-nat artifact diff vs vllm's `processed_logprobs`).
    """
    if temperature is None:
      temperature = self.get_rollout_config(mode=Mode.TRAIN).temperature
    batch_size = prompt_tokens.shape[0]
    if batch_size == 0:
      raise ValueError(
          "Cannot get actor log probabilities from an empty batch."
      )
    if self._anchor_policy_state is None:
      raise ValueError(
          "Anchor policy state is not initialized. Please run `sync_weights`"
          " first."
      )
    self.release_rollout_for_training()
    micro_batch_size = micro_batch_size or batch_size
    with self._get_mesh_and_logical_axis_rules_cm(Role.ACTOR) as (mesh, _):
      dest_prompt_tokens = sharding_utils.shard_input(
          prompt_tokens,
          self.cluster_config.training_config.data_sharding_axis,
      )
      dest_completion_tokens = sharding_utils.shard_input(
          completion_tokens,
          self.cluster_config.training_config.data_sharding_axis,
      )
      dest_segment_ids = (
          None
          if segment_ids is None
          else sharding_utils.shard_input(
              segment_ids,
              self.cluster_config.training_config.data_sharding_axis,
          )
      )
      dest_segment_positions = (
          None
          if segment_positions is None
          else sharding_utils.shard_input(
              segment_positions,
              self.cluster_config.training_config.data_sharding_axis,
          )
      )

      dest_token_mask = (
          None
          if token_mask is None
          else sharding_utils.shard_input(
              token_mask, self.cluster_config.training_config.data_sharding_axis
          )
      )

      # Use the anchor (start-of-global-step) actor weights so old_per_token_logps
      # reference the same policy vllm sampled with even when mini_batch_size <
      # full_batch_size or num_iterations > 1. Only offload the live actor when
      # `offload_to_cpu` is enabled cluster-wide; otherwise the host round-trip
      # was both unnecessary and risked leaving stray weights pinned to host.
      actor_trainer_state_on_device = self._is_state_on_device(
          nnx.state(self.actor_trainer.model)
      )
      if actor_trainer_state_on_device and self.cluster_config.offload_to_cpu:
        self._put_model_on_memory_kind(self.actor_trainer.model, "pinned_host")
        gc.collect()
      graphdef, _ = nnx.split(self.actor_trainer.model)
      anchor_on_device = self._is_state_on_device(self._anchor_policy_state)
      if anchor_on_device:
        anchor_policy_state = self._anchor_policy_state
      else:
        anchor_policy_state = rl_utils.put_params_on_memory_kind(
            self._anchor_policy_state, self._default_memory_kind
        )
      outs = []
      for batch_slice in rl_utils.chunk_slices_by_size(
          stop=batch_size, step=micro_batch_size
      ):
        outs.append(
            common.compute_per_token_logps(
                graphdef,
                anchor_policy_state,
                prompt_tokens=dest_prompt_tokens[batch_slice],
                completion_tokens=dest_completion_tokens[batch_slice],
                pad_id=pad_id,
                eos_id=eos_id,
                stop_gradient=True,
                temperature=temperature,
                chunk_size=self.cluster_config.training_config.compute_logps_chunk_size,
                segment_ids=(
                    None
                    if dest_segment_ids is None
                    else dest_segment_ids[batch_slice]
                ),
                segment_positions=(
                    None
                    if dest_segment_positions is None
                    else dest_segment_positions[batch_slice]
                ),
                token_mask=(
                    None
                    if dest_token_mask is None
                    else dest_token_mask[batch_slice]
                ),
            )
        )
      actor_per_token_logps = jnp.concatenate(outs, axis=0)
      if not anchor_on_device:
        del anchor_policy_state
      if actor_trainer_state_on_device and self.cluster_config.offload_to_cpu:
        # Release the host-side references the log-prob pass leaves behind
        # before the model moves back; without offloading there is nothing
        # to reclaim and a full collection is a pure stall.
        gc.collect()
        self._put_model_on_memory_kind(
            self.actor_trainer.model, self._default_memory_kind
        )
      return actor_per_token_logps

  def sync_weights(self, *, increment_global_steps: bool = True):
    """Syncs the weights of between the sampler model and trainer model.

    Args:
      increment_global_steps: Whether this sync ends a global step.
    """
    with self._rollout_weights_guard(exclusive=True):
      self._sync_weights(increment_global_steps=increment_global_steps)

  def _sync_weights(self, *, increment_global_steps: bool) -> None:
    if (
        jax.devices()
        and jax.default_backend() not in ["tpu", "gpu"]
        and self._weight_placement is not WeightPlacement.SWAPPED
    ):
      cm = contextlib.ExitStack()
      cm.enter_context(jax.transfer_guard_device_to_host("disallow_explicit"))
      cm.enter_context(jax.transfer_guard_host_to_device("disallow_explicit"))
    else:
      cm = contextlib.nullcontext()
    with cm:
      if self._weight_placement is WeightPlacement.SWAPPED:
        if self._rollout_released_for_training:
          self._restore_resharded_rollout_weights()
        else:
          # The weights already live on the rollout; the actor has not trained
          # since, as training requires `release_rollout_for_training`.
          self.rollout.restore_after_training()
      else:
        filter_types = (
            nnx.LoRAParam
            if sft_utils.is_lora_enabled(self.actor_trainer.model)
            else nnx.Param,
        )
        src_filtered_params = nnx.state(self.actor_trainer.model, filter_types)
        self.rollout.update_params(src_filtered_params, filter_types)
        self.rollout.restore_after_training()
        self._rollout_released_for_training = False
        # The anchor policy state is snapshotted from actor_trainer.model.
        self._anchor_policy_state = rl_utils.put_params_on_memory_kind(
            nnx.state(self.actor_trainer.model), "pinned_host"
        )
      if self.cluster_config.gc_collect_after_weight_sync:
        gc.collect()

    if increment_global_steps:
      # sync weights marks the end of a full batch, so increment the global
      # steps.
      self.global_steps += 1

  def get_values(
      self,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
      pad_id: int,
      eos_id: int,
  ) -> jax.Array:
    with self._get_mesh_and_logical_axis_rules_cm(Role.CRITIC):
      return self.inference_worker.get_values(
          prompt_tokens,
          completion_tokens,
          pad_id,
          eos_id,
      )

  def get_rewards(
      self,
      prompt_tokens: jax.Array,
      completion_tokens: jax.Array,
      pad_id: int,
      eos_id: int,
  ) -> jax.Array:
    with self._get_mesh_and_logical_axis_rules_cm(Role.REWARD):
      return self.inference_worker.get_rewards(
          prompt_tokens,
          completion_tokens,
          pad_id,
          eos_id,
      )

  def get_rollout_config(self, mode: Mode) -> base_rollout.RolloutConfig:
    """Returns the rollout config for the given mode."""
    if isinstance(self.cluster_config.rollout_config, dict):
      return self.cluster_config.rollout_config[mode]
    else:
      return self.cluster_config.rollout_config

  @contextlib.contextmanager
  def _get_mesh_and_logical_axis_rules_cm(self, role: Role):
    """Returns a context manager for the mesh and logical axis rules.

    This is used for models that uses logical sharding, so XLA can generate the
    correct graph based on physical mesh.

    Args:
      role: The role of the model (e.g., ACTOR, CRITIC, REFERENCE, etc.).
    """
    role_logical_axis_rule = self.cluster_config.role_to_logical_axis_rule
    logical_axis_rule_ctx = contextlib.nullcontext()
    if role_logical_axis_rule and role in role_logical_axis_rule:
      logical_axis_rule_ctx = nn_partitioning.axis_rules(
          role_logical_axis_rule[role]
      )
    with contextlib.ExitStack() as stack:
      yield (
          stack.enter_context(self.r2m[role]),
          stack.enter_context(logical_axis_rule_ctx),
      )


# Alias for backward compatibility.
RLCluster = RLEngine
