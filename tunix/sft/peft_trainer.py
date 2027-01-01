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

"""PEFT trainer."""

from collections.abc import Iterable, Mapping
import contextlib
import dataclasses
import functools
import time
from typing import Any, Callable, Concatenate, Dict, List, ParamSpec, Tuple, TypeAlias, TypeVar, cast

from absl import logging
import flax
from flax import nnx
import jax
from jax.interpreters import pxla
import jax.numpy as jnp
import jax.sharding as shd
from jax.typing import DTypeLike  # pylint: disable=g-importing-member
import numpy as np
import optax
from tunix.common import configs
from tunix.common import datatypes
from tunix.models import hf_mapping
from tunix.models import safetensors_saver
from tunix.perf import metrics as perf_metrics
from tunix.perf import trace as perf_trace
from tunix.perf.experimental import constants as perf_constants
from tunix.perf.experimental import tracer as perf_tracer_lib
from tunix.sft import checkpoint_manager
from tunix.sft import checkpoint_options
from tunix.sft import hooks
from tunix.sft import inflight_throttler
from tunix.sft import metrics_logger as sft_metrics_logger
from tunix.sft import profiler
from tunix.sft import profiler_jax
from tunix.sft import progress_bar
from tunix.sft import sharding_utils
from tunix.sft import utils

ArrayLike: TypeAlias = datatypes.ArrayLike
TrainingConfig = configs.TrainingConfig

_ModelInputT = Dict[str, ArrayLike]
P = ParamSpec("P")
_R = TypeVar("_R")
MetricsLogger = sft_metrics_logger.MetricsLogger
MetricsLoggerOptions = sft_metrics_logger.MetricsLoggerOptions
_MetricValue = ArrayLike | utils.WeightedMetric | Any
_MetricReducer = Callable[[Any], Any]


@flax.struct.dataclass(frozen=True)
class TrainingInput:
  # Input tokens provided to the model.
  input_tokens: jax.Array | np.ndarray

  # A mask that determines which input tokens are valid.
  input_mask: jax.Array | np.ndarray

  # Optional images for vision models.
  images: jax.Array | np.ndarray | None = None


def _addressable_scalar(value: Any) -> Any:
  """Returns a host-fetchable view of a (replicated) scalar metric.

  Scalar metrics such as loss and learning rate are replicated across the mesh.
  Under a multi-process / multi-host mesh the resulting ``jax.Array`` spans
  non-process-local (non-addressable) devices, and ``jax.device_get`` /
  ``np.asarray`` on it raises ``RuntimeError: Fetching value for jax.Array that
  spans non-addressable ... devices``. Since the value is replicated, this
  process's local addressable shard holds the correct scalar, so reduce to it
  before the host fetch.

  Only reduces to the local shard when the array is a *replicated scalar* (a
  local shard whose shape matches the global shape) -- so a genuinely sharded,
  non-scalar array is never silently truncated to a partial shard. Fully
  addressable arrays and plain Python / NumPy scalars pass through unchanged.
  """
  if isinstance(value, jax.Array) and not getattr(
      value, "is_fully_addressable", True
  ):
    shards = value.addressable_shards
    if shards and shards[0].data.shape == value.shape:
      return shards[0].data
  return value


@dataclasses.dataclass(slots=True, kw_only=True)
class MetricsBuffer:
  """Metrics collected for a specific step.

  Attributes:
    step: The training step number.
    losses: A list of loss values recorded within this step (e.g., across
      gradient accumulation steps).
    additional_metrics: Dictionary for storing additional metrics. The key is
      the metric name, and the value is a tuple containing a list of metric
      values and a callable to aggregate them.
  """

  step: int
  losses: List[_MetricValue]
  additional_metrics: Dict[str, Tuple[List[_MetricValue], _MetricReducer]] = (
      dataclasses.field(default_factory=dict)
  )

  @property
  def loss(self):
    """Returns the mean of the recorded losses for the step."""
    weighted = [utils.is_weighted_metric(value) for value in self.losses]
    if any(weighted):
      if not all(weighted):
        raise TypeError("loss values must not mix weighted and scalar metrics")
      return utils.weighted_metric_mean(self.losses)
    return np.mean(
        np.array([np.asarray(_addressable_scalar(x)) for x in self.losses])
    )


def _calculate_global_batch_size(train_example: Any) -> int:
  """Calculates the global batch size from a training example.

  Args:
    train_example: A training example, which can be a dataclass, a dict, or an
      object with attributes.

  Returns:
    The global batch size.

  Raises:
    TypeError: If the batch size cannot be determined from the training example.
  """
  if dataclasses.is_dataclass(train_example):
    attributes = dataclasses.asdict(train_example)
  elif isinstance(train_example, dict):
    attributes = train_example
  else:
    attributes = vars(train_example)

  for field_value in attributes.values():
    if isinstance(field_value, (jax.Array, np.ndarray)):
      # Assume the first array we find has the batch dimension.
      return field_value.shape[0]

  raise TypeError(
      "Could not automatically determine batch size. No JAX or NumPy "
      "array found in the training example."
  )


def _zero_safe_reciprocal(denom: jax.Array) -> jax.Array:
  return jnp.where(denom == 0, jnp.zeros_like(denom), 1.0 / denom)


def _opt_state_dtypes(optimizer: nnx.Optimizer) -> Any:
  """Returns the array dtype of every optimizer-state variable."""
  return jax.tree_util.tree_map(
      lambda value: value.get_value().dtype,
      nnx.state(optimizer, nnx.optimizer.OptState),
      is_leaf=lambda value: isinstance(value, nnx.Variable),
  )


def _restore_opt_state_float_dtypes(
    optimizer: nnx.Optimizer, dtypes: Any
) -> None:
  """Restores floating optimizer-state leaves to their pre-update dtypes."""

  def _restore(value, dtype):
    array = value.get_value()
    if jnp.issubdtype(array.dtype, jnp.floating) and array.dtype != dtype:
      value.set_value(array.astype(dtype))

  jax.tree_util.tree_map(
      _restore,
      nnx.state(optimizer, nnx.optimizer.OptState),
      dtypes,
      is_leaf=lambda value: isinstance(value, nnx.Variable),
  )


class GradientAccumulator(nnx.Module):
  """Accumulates gradients over multiple micro-steps.

  Unifies standard (unweighted) micro-batch averaging with sequence packing
  (weighted, denom-aware) accumulation.

  Averaging behavior (optax.MultiSteps semantics):
    When `add(grads)` is called without a denom, each micro-step implicitly
    adds 1.0 to the denominator. `get()` computes `Σ_grads / Σ_1`, which
    is the exact mean of the micro-step gradients. This is mathematically
    equivalent to a single optimization step on a batch of size `B =
    micro_batch_size * grad_acc_steps` when the loss is a mean-reduction
    (e.g., standard cross-entropy).

  Packing-aware behavior (Sum of Grads / Sum of Sizes):
    Under sequence packing, each yielded micro-batch contains a varying
    number of valid target tokens or training examples. The loss is
    computed as an *unreduced sum* over the packed batch. Callers pass the
    true size of the pack via `add(grads, denom=size)`. `get()` computes
    `Σ_grad(sum_loss_i) / Σ_size_i`, recovering the true global mean
    gradient across all items in the accumulated batch, avoiding the bias
    introduced by averaging pre-scaled micro-batch gradients of unequal
    sizes.
  """

  def __init__(
      self,
      model: nnx.Module,
      wrt: type[nnx.Variable],
      *,
      allocate_grads: bool = True,
      accumulator_dtype: DTypeLike = jnp.float32,
  ):
    """Initializes the gradient accumulator.

    Args:
      model: The model whose state to accumulate gradients for.
      wrt: The target variable type (e.g., `nnx.Param` or `nnx.LoRAParam`).
      allocate_grads: Whether to allocate an accumulated gradient buffer
        matching the model's parameter structure. When `False` (used on depth-1
        fast paths where accumulation is skipped), an empty dictionary is
        allocated to save HBM without altering the JIT signature.
      accumulator_dtype: The dtype used for accumulated gradient buffers.
        Defaults to `jnp.float32` to prevent low-precision underflow and
        rounding errors during multi-step accumulation. When returning
        accumulated gradients via `get`, they are cast back to the model's
        native parameter dtypes (e.g. `bfloat16`). Using lower-precision dtypes
        saves HBM but incurs numerical precision trade-offs without upcasting
        for large gradients.
    """
    state = nnx.state(model, wrt)
    self._param_dtypes = nnx.data(
        jax.tree_util.tree_map(
            lambda x: getattr(getattr(x, "value", x), "dtype", None),
            state,
            is_leaf=lambda x: isinstance(x, nnx.Variable),
        )
    )
    if allocate_grads:
      self.grads = nnx.data(
          jax.tree_util.tree_map(
              lambda x: jnp.zeros_like(x, dtype=accumulator_dtype), state
          )
      )
    else:
      # Fast path never reads the accumulator: skip the model-sized grad-tree
      # allocation. Empty grads keep it a valid tiny jit arg (signature and
      # compilation unchanged).
      self.grads = nnx.data({})
      self._param_dtypes = nnx.data({})
    self.denom = nnx.Variable(jnp.zeros((), dtype=jnp.float32))

  def add(self, grads: Any, denom: jax.Array | None = None):
    def _add(acc_var, g_var):
      g = g_var[...] if isinstance(g_var, nnx.Variable) else g_var
      # set_value (no index) avoids the indexed __setitem__ "slow" path, whose
      # `.sharding` check on tracers triggers a per-leaf provenance scan that
      # dominates trace time; the stored value is identical.
      acc_var.set_value(acc_var[...] + g)

    jax.tree_util.tree_map(
        _add,
        self.grads,
        grads,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

    if denom is None:
      denom_val = jnp.asarray(1.0, dtype=jnp.float32)
    else:
      denom_val = denom.astype(jnp.float32)
    self.denom.set_value(self.denom[...] + denom_val)

  def get(self):
    scale = _zero_safe_reciprocal(self.denom[...])

    def _scale_and_cast(v, target_dtype):
      res = v[...] * scale.astype(v[...].dtype)
      return type(v)(res.astype(target_dtype) if target_dtype else res)

    return jax.tree_util.tree_map(
        _scale_and_cast,
        self.grads,
        self._param_dtypes,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

  def reset(self):
    def _zero_in_place(v):
      # set_value (no index); see `add` for why.
      v.set_value(jnp.zeros_like(v[...]))

    jax.tree_util.tree_map(
        _zero_in_place,
        self.grads,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
    self.denom.set_value(jnp.zeros_like(self.denom[...]))


_FROZEN_BASE = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))


def _frozen_base_variables(node: nnx.Module) -> list[nnx.Variable]:
  """Returns the frozen base Variables (`nnx.Param`, not LoRA) under `node`."""
  is_frozen = nnx.filterlib.to_predicate(_FROZEN_BASE)
  return [
      v
      for path, v in nnx.graph.iter_graph(node)
      if isinstance(v, nnx.Variable) and is_frozen(path, v)
  ]


def _frozen_base_input_only(
    step: Callable[Concatenate[nnx.Module, P], _R],
) -> Callable[Concatenate[nnx.Module, P], _R]:
  """Wraps a step so `nnx.jit` does not return the model's frozen base.

  `nnx.jit` returns every Variable of its graph arguments, so without donating
  the model the frozen base weights are written to new buffers on every step:
  a second full copy of the base in HBM. The wrapped step leaves those
  Variables empty (`None`) when it returns, so they are inputs only; the
  caller must put the original arrays back (see `_restore_frozen_base`).

  Args:
    step: a step function taking the model first.

  Returns:
    The wrapped step.
  """

  @functools.wraps(step)
  def wrapped(model: nnx.Module, *args: P.args, **kwargs: P.kwargs) -> _R:
    frozen = _frozen_base_variables(model)
    inputs = [v.get_raw_value() for v in frozen]
    out = step(model, *args, **kwargs)
    for v, x in zip(frozen, inputs):
      if v.get_raw_value() is not x:
        raise ValueError(
            "A LoRA train or eval step wrote a frozen base parameter"
            f" ({type(v).__name__}); only LoRA parameters and non-Param state"
            " may change in a step."
        )
      v.set_raw_value(None)
    return out

  return wrapped


def _restore_frozen_base(
    jitted: Callable[P, _R], model: nnx.Module, cache_nnx_graph: bool
) -> Callable[P, _R]:
  """Puts the frozen base arrays back after a `_frozen_base_input_only` step.

  The arrays are the same objects before and after every step, so other
  holders (a reference model, a colocated rollout) keep them.

  Args:
    jitted: the jitted step, or a partial of it.
    model: the model whose frozen base the step leaves empty.
    cache_nnx_graph: whether to find the frozen base Variables once (the graph
      is cached too) instead of on every call.

  Returns:
    The step, with the `jitted_fn` attribute the train loop logs from.
  """

  cached = _frozen_base_variables(model) if cache_nnx_graph else None

  @functools.wraps(jitted)
  def call(*args: P.args, **kwargs: P.kwargs) -> _R:
    frozen = cached if cached is not None else _frozen_base_variables(model)
    arrays = [v.get_raw_value() for v in frozen]
    try:
      return jitted(*args, **kwargs)
    finally:
      for v, x in zip(frozen, arrays):
        v.set_raw_value(x)

  call.jitted_fn = jitted.jitted_fn
  return call


class PeftTrainer:
  """PEFT trainer for LoRA. Only LoRA parameters are updated.

  Attributes:
    model: The model to train.
    config: The training config.
    optimizer: The optimizer to use. To monitor the learning rate at each step,
      use `optax.schedules.inject_hyperparams` to inject learning rate as a
      hyperparameter. For example: ``optimizer =
      optax.schedules.inject_hyperparams(optax.sgd)(learning_rate=learning_rate_schedule)``
    grad_accumulator: The gradient accumulator to use for accumulating gradients
      over multiple micro-steps.
    loss_fn: The loss function to use.
    eval_loss_fn: The loss function to use for evaluation.
    gen_model_input_fn: The function to generate model input from training
      input.
    checkpoint_manager: The checkpoint manager to use.
    metrics_logger: The metrics logger to use.
    metrics_prefix: The prefix for metric names for logging.
    is_managed_externally: Whether the trainer is managed externally.
    training_hooks: The training hooks to use.
    data_hooks: The data hooks to use.
  """

  supports_sequence_packing = True

  def __init__(
      self,
      model: nnx.Module,
      optimizer: optax.GradientTransformation,
      training_config: TrainingConfig,
      metrics_logger: MetricsLogger | None = None,
      perf_tracer: perf_trace.Tracer | None = None,
      perf_tracer_v2: perf_tracer_lib.Tracer | None = None,
  ):
    # TODO(noghabi): Implement sequence packing for SFT and remove this check.
    if (
        configs.is_sequence_packing_enabled(training_config)
        and not self.supports_sequence_packing
    ):
      raise ValueError(
          "Sequence packing is not supported in SFT PeftTrainer yet."
      )

    if not training_config.get_with_default(
        "resume_from_checkpoint_on_init", True
    ):
      raise ValueError(
          "resume_from_checkpoint_on_init=False is not supported in SFT"
          " PeftTrainer (v1). Checkpoint restoration control is only supported"
          " in distributed RL PeftTrainer v2"
          " (tunix.rl.train.peft_trainer_v2)."
      )

    if training_config.get_with_default("skip_step_on_nan", False):
      raise ValueError(
          "skip_step_on_nan is not supported in SFT PeftTrainer (v1). Gradient"
          " NaN skipping is only supported in distributed RL PeftTrainer v2"
          " (tunix.rl.train.peft_trainer_v2)."
      )

    self.model = model
    self.config = training_config
    self._lora_enabled = utils.is_lora_enabled(self.model)
    wrt_target = nnx.LoRAParam if self._lora_enabled else nnx.Param
    self.optimizer = nnx.Optimizer(self.model, optimizer, wrt=wrt_target)
    # Adam moments follow the param dtype by default (optax inits them as
    # zeros_like(params)).
    # Depth-1 non-packing fast path never reads the accumulator; skip its
    # model-sized grad-tree allocation there.
    _uses_cond_path = not (
        self.config.get_with_default("gradient_accumulation_steps", 1) == 1
        and not configs.is_sequence_packing_enabled(self.config)
    )
    self.grad_accumulator = GradientAccumulator(
        self.model, wrt_target, allocate_grads=_uses_cond_path
    )

    self.loss_fn: Callable[
        ..., jax.Array | Tuple[jax.Array, Any] | utils.LossOutput
    ] = _default_loss_fn
    self.eval_loss_fn: Callable[
        ..., jax.Array | Tuple[jax.Array, Any] | utils.LossOutput
    ] = _default_loss_fn
    self.gen_model_input_fn = lambda x: x
    self.checkpoint_manager = checkpoint_manager.CheckpointManager(
        root_directory=self.config.checkpoint_root_directory,
        options=self.config.checkpointing_options,
    )
    self.metrics_logger = metrics_logger
    self.metrics_prefix = self.config.metrics_prefix
    if self.metrics_logger is None:
      self.metrics_logger = MetricsLogger(
          self.config.metrics_logging_options,
      )
    self.is_managed_externally = False
    self._perf_tracer = (
        perf_tracer if perf_tracer is not None else perf_trace.NoopTracer()
    )
    self._perf_tracer_v2 = (
        perf_tracer_v2
        if perf_tracer_v2 is not None
        else perf_tracer_lib.NoopTracer()
    )

    self._train_steps = 0  # represent # of times model has been updated
    self._iter_steps = 0  # represent # of times trainer has looped
    self._throttler = inflight_throttler.InflightThrottler(
        max_inflight=training_config.max_inflight_computations
    )
    self._mode: sft_metrics_logger.Mode = sft_metrics_logger.Mode.TRAIN
    self._has_aux = False
    self._pbar = None

    self._train_steps, self._restored_custom_metadata = (
        self.checkpoint_manager.maybe_restore(
            self.model,
            self.optimizer,
            restore_only_lora_params=self._lora_enabled,
        )
    )
    self._iter_steps = self._train_steps * self.config.get_with_default(
        "gradient_accumulation_steps", 1
    )

    self._jitted_train_step_fn = None
    self._jitted_eval_step_fn = None
    max_step = None
    if self.config.max_steps is not None:
      max_step = self.config.max_steps * self.config.get_with_default(
          "gradient_accumulation_steps", 1
      )
    self._prof = profiler.Profiler(
        initial_step=self._iter_steps,
        max_step=max_step,
        profiler_options=self.config.profiler_options,
        backend=profiler_jax.JaxProfilerBackend(),
    )
    self._buffered_train_metrics: MetricsBuffer | None = None
    self._prev_buffered_train_metrics: MetricsBuffer | None = None
    self._buffered_eval_metrics: MetricsBuffer | None = None
    self.training_hooks = None
    self.data_hooks = None
    self._jit_cache = set()
    self._mini_batch_size = None
    self._data_leading_dim_factor = 1

  def with_training_hooks(self, training_hooks: hooks.TrainingHooks):
    self.training_hooks = training_hooks

  def with_data_hooks(self, data_hooks: hooks.DataHooks):
    self.data_hooks = data_hooks

  def with_data_leading_dim_factor(self, factor: int):
    """Sets `leading_dim_factor` passed to `sharding_utils.shard_input`.

    Under multi-process per-host data loading, each process supplies its own
    distinct rows, so `factor` should equal `jax.process_count()` to prevent
    `shard_input` from silently replicating process-local leaves.

    Args:
      factor: Positive integer multiplier applied to the leading batch dimension
        when sharding inputs.

    Returns:
      `self` for method chaining.
    """
    if factor < 1:
      raise ValueError(
          f"data_leading_dim_factor must be >= 1, got {factor}."
      )
    self._data_leading_dim_factor = factor
    return self

  def clear_jit_cache(self):
    """Clears the JIT cache of the train and eval step functions.

    This function should be called when the trainer is being reused after
    overriding the training related states, for example, the loss function.
    """
    self._jitted_train_step_fn = None
    self._jitted_eval_step_fn = None

  def with_loss_fn(
      self,
      loss_fn: Callable[
          Concatenate[nnx.Module, P],
          jax.Array | Tuple[jax.Array, Any] | utils.LossOutput,
      ],
      has_aux: bool = False,
  ):
    self.clear_jit_cache()
    self.loss_fn = loss_fn
    self.eval_loss_fn = loss_fn
    self._has_aux = has_aux
    return self

  def with_gen_model_input_fn(
      self, gen_model_input_fn: Callable[[Any], _ModelInputT]
  ):
    """Generates model input from training input.

    NB: output of this function will be passed to the loss function, so the args
    should match what loss function expects.

    Args:
      gen_model_input_fn: A function that generates model input from training
        input.

    Returns:
      PeftTrainer.
    """
    self.clear_jit_cache()
    self.gen_model_input_fn = gen_model_input_fn  # pyrefly: ignore[bad-assignment]
    return self

  def _train_step(
      self,
      model: nnx.Module,
      optimizer: nnx.Optimizer,
      grad_accumulator: GradientAccumulator,
      inputs: Any,
      is_update_step: jax.Array,
  ) -> Tuple[jax.Array, Any | None, jax.Array]:
    """Main body for one train step.

    Args:
      model: The model to train.
      optimizer: The optimizer to use.
      grad_accumulator: The gradient accumulator to use.
      inputs: The training input.
      is_update_step: Whether to update the model.

    Returns:
      A tuple containing the loss, auxiliary data (or None if has_aux is False),
      and the gradient norm.
    """
    inputs = self.gen_model_input_fn(inputs)

    @functools.wraps(self.loss_fn)
    def diff_fn(model, *args, **kwargs):
      out = self.loss_fn(model, *args, **kwargs)
      if isinstance(out, utils.LossOutput):
        return out.primary_loss.unreduced_sum, out
      elif self._has_aux:
        out_tuple = cast(Tuple[Any, Any], out)
        return out_tuple[0], out_tuple[1]
      else:
        return out, None

    grad_fn = nnx.value_and_grad(
        diff_fn,
        argnums=nnx.DiffState(0, nnx.LoRAParam) if self._lora_enabled else 0,
        has_aux=True,
    )
    (loss_val, aux), grads = grad_fn(model, **inputs)

    if isinstance(aux, utils.LossOutput):
      # Compute exactly equivalent legacy loss val for logging.
      loss_val = aux.primary_loss.compute()

    def apply_updates(model, optimizer, grad_accumulator):
      acc_grads = grad_accumulator.get()
      # Compute the norm in float32 to 1) match `skip_updates()` return type and
      # meet the requirement of `nnx.cond` that both branches return the same
      # dtype, 2) for production-size models the sum-of-squares over bf16 grads
      # quickly exhausts bf16 and float32 is needed for numerical stability.
      norm = optax.global_norm(
          jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), acc_grads)
      )
      opt_state_dtypes = _opt_state_dtypes(optimizer)
      optimizer.update(model, acc_grads)
      _restore_opt_state_float_dtypes(optimizer, opt_state_dtypes)
      grad_accumulator.reset()
      return norm

    def skip_updates(model, optimizer, grad_accumulator):
      return jnp.array(0.0, dtype=jnp.float32)

    # At depth 1 the accumulator is a no-op and the cond predicate is always
    # True, so update directly from `grads` (no per-leaf accumulator writes,
    # no XLA Conditional, accumulator shardings untouched); sequence packing
    # keeps the cond path since its cadence comes from `is_update_step`.
    if (
        self.config.get_with_default("gradient_accumulation_steps", 1) == 1
        and not configs.is_sequence_packing_enabled(self.config)
    ):
      if isinstance(aux, utils.LossOutput):
        denom = jnp.asarray(aux.primary_loss.denominator, dtype=jnp.float32)
        scale = _zero_safe_reciprocal(denom)
        grads = jax.tree_util.tree_map(
            lambda x: x * scale.astype(x.dtype), grads
        )
      grad_norm = optax.global_norm(
          jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), grads)
      )
      opt_state_dtypes = _opt_state_dtypes(optimizer)
      optimizer.update(model, grads)
      _restore_opt_state_float_dtypes(optimizer, opt_state_dtypes)
    else:
      if isinstance(aux, utils.LossOutput):
        # Accumulate the UNREDUCED gradients (d/dparam of the sum) weighted by the
        # loss's real denominator, so the optimizer step sees the GLOBAL weighted
        # mean (Sum grads / Sum denom) across micro-batches rather than a
        # mean-of-means.
        grad_accumulator.add(grads, denom=aux.primary_loss.denominator)
      else:
        grad_accumulator.add(grads, denom=jnp.asarray(1.0, dtype=jnp.float32))

      # If the mesh is not empty, then we need to replicate the is_update_step
      # across all devices to avoid deadlock so that all devices see the same
      # update step.
      mesh = pxla.thread_resources.env.physical_mesh
      if not mesh.empty:
        is_update_step = jax.lax.with_sharding_constraint(
            is_update_step, jax.sharding.PartitionSpec()
        )

      grad_norm = nnx.cond(
          is_update_step,
          apply_updates,
          skip_updates,
          model,
          optimizer,
          grad_accumulator,
      )

    if isinstance(aux, utils.LossOutput):
      return loss_val, aux, grad_norm
    elif self._has_aux:
      return loss_val, aux, grad_norm
    else:
      return loss_val, None, grad_norm

  def _eval_step(
      self, model: nnx.Module, inputs: Any
  ) -> Tuple[jax.Array, Any | None]:
    inputs = self.gen_model_input_fn(inputs)
    out = self.eval_loss_fn(model, **inputs)
    if isinstance(out, utils.LossOutput):
      return out.primary_loss.compute(), out
    elif self._has_aux:
      loss, aux = out
      return loss, aux
    else:
      return out, None  # pyrefly: ignore[bad-return]

  def create_train_step_fn(
      self,
  ) -> Callable[..., Tuple[jax.Array, Any | None, jax.Array]]:
    """Creates the train step function."""
    return self._train_step

  def create_eval_step_fn(
      self,
  ) -> Callable[..., Tuple[jax.Array, Any | None]]:
    """Creates the eval step function."""
    return self._eval_step

  def _shard_optimizer(self, mesh: shd.Mesh) -> None:
    """Optimizer states should be sharded before calling the jit function.

    If not, the _train_step will be compiled 2 times.

    Args:
      mesh: The mesh used for sharding.
    """
    if mesh.empty:
      return

    def _shard(x: Any, p: shd.PartitionSpec | None) -> Any:
      if not isinstance(x, (jax.Array, np.ndarray)):
        return x
      sharding = sharding_utils.get_sharding(
          x, mesh, shd.PartitionSpec() if p is None else p
      )
      return sharding_utils.place_array_on_target(x, sharding)

    optimizer_state = nnx.state(self.optimizer, nnx.optimizer.OptState)
    optimizer_pspecs = nnx.get_partition_spec(optimizer_state)
    optimizer_sharded_state = jax.tree.map(
        _shard, optimizer_state, optimizer_pspecs
    )
    nnx.update(self.optimizer, optimizer_sharded_state)

    # Partition Gradients same as the model
    grad_pspecs = nnx.get_partition_spec(self.grad_accumulator.grads)
    self.grad_accumulator.grads = jax.tree.map(
        _shard, self.grad_accumulator.grads, grad_pspecs
    )

    # Denominator is a scalar — replicate across all devices
    self.grad_accumulator.denom[...] = _shard(
        self.grad_accumulator.denom[...],
        shd.PartitionSpec(),
    )

  def jit_train_and_eval_step(
      self, skip_jit: bool = False, cache_nnx_graph: bool = False
  ):
    """Creates and returns the train and eval step functions.

    This function will return the cached ones if available.

    Args:
      skip_jit: If True, the train and eval step functions will not be JITed.
      cache_nnx_graph: If True, the nnx graph will be cached.

    Returns:
      A tuple of train and eval step functions.
    """
    train_step = self.create_train_step_fn()
    eval_step = self.create_eval_step_fn()
    if skip_jit:
      return train_step, eval_step

    if self._jitted_train_step_fn is None:
      self._shard_optimizer(pxla.thread_resources.env.physical_mesh)
      # For LoRA, the frozen base is an input only: it is not written to new
      # buffers every step, and its arrays stay the same objects.
      frozen_base_input_only = self._lora_enabled
      if frozen_base_input_only:
        train_step = _frozen_base_input_only(train_step)
        eval_step = _frozen_base_input_only(eval_step)
      self._jitted_train_step_fn = nnx.jit(
          train_step, donate_argnames=("optimizer", "grad_accumulator")
      )
      self._jitted_eval_step_fn = nnx.jit(eval_step)

      def maybe_cache_and_partial(f, *args):
        if cache_nnx_graph:
          f, args = nnx.cached_partial(f, *args), ()
        if frozen_base_input_only:
          f = _restore_frozen_base(f, self.model, cache_nnx_graph)
        # wrap with partial so we can access jitted_fn in a consistent way.
        return functools.partial(f, *args)

      self._jitted_train_step_fn = maybe_cache_and_partial(
          self._jitted_train_step_fn,
          self.model,
          self.optimizer,
          self.grad_accumulator,
      )
      self._jitted_eval_step_fn = maybe_cache_and_partial(
          self._jitted_eval_step_fn, self.model
      )
    return self._jitted_train_step_fn, self._jitted_eval_step_fn

  def _prepare_inputs(self, input_data: Any) -> Any:
    """Override this function for additional input preparation."""
    return input_data

  def _post_process_train_step(self, aux: Any) -> None:
    """Override this function for post processing aux data from train step."""
    pass

  def _post_process_eval_step(self, aux: Any) -> None:
    """Override this function for post processing aux data from eval step."""
    pass

  def _try_get_learning_rate(self) -> float | jax.Array | None:
    """Returns the learning rate from the optimizer state if available."""
    return utils.try_get_learning_rate(self.optimizer.opt_state)

  def _log_metrics(
      self,
      loss: ArrayLike,
      step: int | None = None,
      additional_metrics: dict[str, ArrayLike] | None = None,
  ):
    """Logs the metrics to the metrics logger and console."""
    perplexity = np.exp(jax.device_get(_addressable_scalar(loss)))
    self.metrics_logger.log(self.metrics_prefix, "loss", loss, self._mode, step)  # pyrefly: ignore[missing-attribute]
    self.metrics_logger.log(  # pyrefly: ignore[missing-attribute]
        self.metrics_prefix, "perplexity", perplexity, self._mode, step
    )
    learning_rate = self._try_get_learning_rate()
    if learning_rate is not None:
      self.metrics_logger.log(  # pyrefly: ignore[missing-attribute]
          self.metrics_prefix,
          "learning_rate",
          jax.device_get(_addressable_scalar(learning_rate)),
          self._mode,
          step,
      )

    if self._mode == sft_metrics_logger.Mode.TRAIN:
      logging.info(
          "Train step %d training loss: %f  - training perplexity: %f",
          step,
          loss,
          perplexity,
      )
    for k, v in (additional_metrics or {}).items():
      if k.startswith(sft_metrics_logger.TOP_LEVEL_METRIC_PREFIXES):
        prefix, metric_name = k.split("/", maxsplit=1)
        self.metrics_logger.log(prefix, metric_name, v, self._mode, step)  # pyrefly: ignore[missing-attribute]
      else:
        self.metrics_logger.log(self.metrics_prefix, k, v, self._mode, step)  # pyrefly: ignore[missing-attribute]

  def _buffer_metrics(
      self,
      metrics_buffer: MetricsBuffer | None,
      loss: _MetricValue,
      step: int,
      additional_metrics: (
          Mapping[str, Tuple[_MetricValue, _MetricReducer]] | None
      ) = None,
  ) -> MetricsBuffer:
    """Buffers metrics for the current step."""
    if metrics_buffer is None:
      metrics_buffer = MetricsBuffer(
          step=step,
          losses=[loss],
      )
    else:
      assert metrics_buffer.step == step
      if utils.is_weighted_metric(
          metrics_buffer.losses[0]
      ) != utils.is_weighted_metric(loss):
        raise TypeError("loss values must not mix weighted and scalar metrics")
      metrics_buffer.losses.append(loss)
    if additional_metrics is not None:
      for k, (v, op) in additional_metrics.items():
        if k not in metrics_buffer.additional_metrics:
          metrics_buffer.additional_metrics[k] = ([v], op)
        else:
          values = metrics_buffer.additional_metrics[k][0]
          if utils.is_weighted_metric(values[0]) != utils.is_weighted_metric(v):
            raise TypeError(
                f"additional metric {k!r} must not mix weighted and scalar"
                " values"
            )
          values.append(v)
    return metrics_buffer

  def _write_train_metrics(self):
    """Writes previous buffered train metrics."""
    if self._prev_buffered_train_metrics is None:
      # skip the first step so we can overlap I/O with next step.
      self._prev_buffered_train_metrics = self._buffered_train_metrics
      self._buffered_train_metrics = None
      return
    # increment the step by one for logging purpose, because train_step is not
    # incremented until the next model update.
    self._prev_buffered_train_metrics.step += 1
    self._write_metrics(self._prev_buffered_train_metrics)
    self._may_update_pbar(
        self._tqdm_train_metrics,
        step=self._prev_buffered_train_metrics.step,
        loss=self._prev_buffered_train_metrics.loss,
    )
    self._prev_buffered_train_metrics = self._buffered_train_metrics
    self._buffered_train_metrics = None

  def _write_metrics(self, metrics_buffer: MetricsBuffer):
    def _to_np_array(v):
      if isinstance(v, jax.Array):
        return np.asarray(_addressable_scalar(v), dtype=np.float32)
      elif isinstance(v, list):
        return [_to_np_array(x) for x in v]
      return v

    def _apply_op(v, op):
      if isinstance(v, list) and v:
        weighted = [utils.is_weighted_metric(x) for x in v]
        if any(weighted) and not all(weighted):
          raise TypeError("metrics must not mix weighted and scalar values")
        if all(weighted):
          if getattr(op, "__name__", "") in (
              "weighted_metric_mean",
              "global_weighted_mean",
              "mean_of_means",
          ):
            return op(v)
          v = [x.compute() for x in v]
      return op(_to_np_array(v))

    self._log_metrics(
        loss=metrics_buffer.loss,
        step=metrics_buffer.step,
        additional_metrics={
            k: _apply_op(v, op)
            for k, (
                v,
                op,
            ) in metrics_buffer.additional_metrics.items()
        },
    )

  @contextlib.contextmanager
  def _switch_mode(self, mode: sft_metrics_logger.Mode):
    original_mode = self._mode
    self._mode = mode
    try:
      yield
    finally:
      self._mode = original_mode

  @property
  def _tqdm_train_metrics(self) -> list[str]:
    return ["loss", "perplexity", "learning_rate"]

  def _may_update_pbar(
      self,
      metrics: list[str],
      step: int | None = None,
      loss: ArrayLike | None = None,
  ):
    """Updates the progress bar with the given metrics if available."""
    if self._pbar is not None:
      self._pbar.update_metrics(metrics, self._mode, ndigits=3)
      self._pbar.update()

    if self.training_hooks and self._mode == sft_metrics_logger.Mode.TRAIN:
      self.training_hooks.on_train_step_end(self, step, loss)

  def train(
      self,
      train_ds: Iterable[Any],
      eval_ds: Iterable[Any] | None = None,
      skip_jit: bool = False,
      *,
      cache_nnx_graph: bool = True,
  ) -> None:
    """Training loop."""
    logging.log_first_n(
        logging.INFO,
        f"Training with mesh: {pxla.thread_resources.env.physical_mesh}",
        1,
    )
    train_step, eval_step = self.jit_train_and_eval_step(
        skip_jit, cache_nnx_graph
    )
    if not skip_jit:
      cache_size = train_step.func.jitted_fn._cache_size()
      logging.log_if(
          logging.INFO,
          f"Compiled train_step cache size: {cache_size}",
          condition=cache_size not in self._jit_cache,
      )
      self._jit_cache.add(cache_size)

    if eval_ds:
      self._run_eval(eval_ds, eval_step)

    if self.config.max_steps is not None and self._pbar is None:
      self._pbar = progress_bar.ProgressBar(
          metrics_prefix=self.metrics_prefix,
          metrics_logger=self.metrics_logger,  # pyrefly: ignore[bad-argument-type]
          initial_steps=self._train_steps,
          max_steps=self.config.max_steps,
          description=self.config.pbar_description,
      )

    if self.training_hooks:
      self.training_hooks.on_train_start(self)

    train_iterator = iter(train_ds)
    index = 0
    last_step_completion_time = time.perf_counter()
    while True:
      self._prof.maybe_activate(self._iter_steps)
      with jax.profiler.StepTraceAnnotation("train", step_num=self._iter_steps):
        train_example = None
        if self.data_hooks:
          train_example = self.data_hooks.load_next_train_batch(self)
        else:
          try:
            train_example = next(train_iterator)
            if not self.is_managed_externally:
              # TODO(mridulsahu): Add support to restore the iterator state
              # instead of skipping the already trained examples.
              if index < self._iter_steps:
                # Skip the examples that are already trained.
                index += 1
                continue
            index += 1
          except StopIteration:
            pass

        if train_example is None:
          break

        # Stop training if max_steps is reached.
        if (
            not self.is_managed_externally
            and self.config.max_steps is not None
            and self._train_steps >= self.config.max_steps
        ):
          break

        train_example = self._prepare_inputs(train_example)
        shard_kwargs = (
            {"leading_dim_factor": self._data_leading_dim_factor}
            if self._data_leading_dim_factor > 1
            else {}
        )
        train_example = sharding_utils.shard_input(
            train_example, self.config.data_sharding_axis, **shard_kwargs
        )

        self._throttler.wait_for_next()
        if self.training_hooks:
          self.training_hooks.on_train_step_start(self)

        # Collect tags for the span
        metadata = self.custom_checkpoint_metadata()
        global_step = metadata.get("global_step")

        if global_step is not None:
          # Offset by 1 since global_step is incremented for checkpointing.
          global_step -= 1
          if global_step > 0:
            if self._mini_batch_size is None:
              self._mini_batch_size = max(1, self._train_steps // global_step)
            mini_batch = self._train_steps % self._mini_batch_size
          else:
            mini_batch = self._train_steps
        else:
          mini_batch = None
          global_step = None
        micro_batch = self._iter_steps % self.config.get_with_default(
            "gradient_accumulation_steps", 1
        )
        tags = {
            perf_constants.STEP: global_step,
            perf_constants.ROLE: metadata.get("role"),
            perf_constants.MICRO_BATCH: micro_batch,
            perf_constants.MINI_BATCH: mini_batch,
        }

        self._iter_steps += 1

        is_update_step_val = None
        if (
            isinstance(train_example, dict)
            and "is_update_step" in train_example
        ):
          val = train_example["is_update_step"]
          if val is not None:
            is_update_step_val = bool(np.asarray(val).item())
        elif hasattr(train_example, "is_update_step"):
          val = train_example.is_update_step
          if val is not None:
            is_update_step_val = bool(np.asarray(val).item())

        if is_update_step_val is None:
          is_update_step_val = (
              self._iter_steps
              % self.config.get_with_default("gradient_accumulation_steps", 1)
              == 0
          )
        elif (
            not is_update_step_val
            and self.config.get_with_default("gradient_accumulation_steps", 1)
            == 1
            and not configs.is_sequence_packing_enabled(self.config)
        ):
          # The depth-1 direct-update path in `_train_step` updates on every
          # step; a data-driven skip flag would be silently ignored there.
          raise ValueError(
              "data-driven is_update_step=False conflicts with the depth-1"
              " direct-update path; set gradient_accumulation_steps>1 or"
              " max_seq_tokens_per_device."
          )

        with self._perf_tracer.span(
            "peft_train_step",
            pxla.thread_resources.env.physical_mesh.devices,
        ) as span, self._perf_tracer_v2.span(
            perf_constants.PEFT_TRAIN,
            pxla.thread_resources.env.physical_mesh.devices,
            tags=tags,
        ) as span_v2:
          train_loss, aux, grad_norm = train_step(
              train_example,
              is_update_step=jnp.array(is_update_step_val, dtype=jnp.bool_),
          )
          span.device_end([train_loss])
          span_v2.async_end([train_loss])

        self._throttler.add_computation(train_loss)
        buffered_loss = (
            aux.primary_loss
            if isinstance(aux, utils.LossOutput)
            else train_loss
        )
        additional_metrics: dict[str, tuple[_MetricValue, _MetricReducer]] = {
            "grad_norm": (grad_norm, np.mean)
        }
        post_process_aux = aux
        if isinstance(aux, utils.LossOutput):
          additional_metrics.update({
              name: (metric, utils.metric_reducer(metric))
              for name, metric in aux.aux_metrics.items()
          })
          post_process_aux = aux.aux_metrics
        self._buffered_train_metrics = self._buffer_metrics(
            self._buffered_train_metrics,
            loss=buffered_loss,
            step=self._train_steps,
            additional_metrics=additional_metrics,
        )
        # NB: put this after self._buffer_metrics is important
        self._post_process_train_step(post_process_aux)

        if is_update_step_val:
          self._train_steps += 1
          self._write_train_metrics()

          # Checkpoint frequency is configured by checkpointing_options.
          self.checkpoint_manager.save(
              self._train_steps,
              self.model,
              self.optimizer,
              save_only_lora_params=self._lora_enabled,
              custom_metadata=self.custom_checkpoint_metadata(),
          )

          if (
              eval_ds
              and self._train_steps % self.config.eval_every_n_steps == 0
          ):
            self._run_eval(eval_ds, eval_step)

      self._prof.maybe_deactivate(self._iter_steps)

    self._throttler.wait_for_all()
    logging.info(
        "Train loop finished in: %.4f seconds",
        time.perf_counter() - last_step_completion_time,
    )
    if self.training_hooks:
      self.training_hooks.on_train_end(self)
    if not self.is_managed_externally:
      self.close()

  def _save_last_checkpoint(self):
    last_saved_step = self.checkpoint_manager.latest_step()
    if last_saved_step is None or last_saved_step < self._train_steps:
      self.checkpoint_manager.save(
          self._train_steps,
          self.model,
          self.optimizer,
          save_only_lora_params=self._lora_enabled,
          force=True,
      )

  @property
  def train_steps(self) -> int:
    """Returns the number of train steps taken."""
    return self._train_steps

  @property
  def iter_steps(self) -> int:
    """Returns the number of iterator steps taken."""
    return self._iter_steps

  def custom_checkpoint_metadata(self) -> dict[str, Any]:
    """Override this function to return the custom metadata for the checkpoint manager."""
    return {}

  def close(self):
    """Closes the trainer and its associated resources.

    This includes writing any buffered metrics, saving the last checkpoint,
    and closing the checkpoint manager and metrics logger.
    """
    self._write_train_metrics()
    self._save_last_checkpoint()
    self.checkpoint_manager.close()
    self.metrics_logger.close()  # pyrefly: ignore[missing-attribute]
    if self._pbar is not None:
      self._pbar.close()
      self._pbar = None

  def export_safetensors(
      self,
      *,
      to_hf_manifest: hf_mapping.RuleSpec,
      output_dir: str | None = None,
  ) -> safetensors_saver.SafetensorsSaveResult:
    """Exports the full model weights at the current step as safetensors.

    Export is independent of the Orbax async save and close lifecycle, so it
    may be called after `train()` returns; it reads the current weights. See
    `CheckpointManager.export_safetensors`; LoRA models are rejected.

    Args:
      to_hf_manifest: `hf_mapping` manifest to canonical HF tensor names.
      output_dir: Destination; defaults to `<root>/safetensors/<step>`.

    Returns:
      The committed safetensors paths (commit marker last) and checksums.
    """
    return self.checkpoint_manager.export_safetensors(
        self._train_steps,
        self.model,
        to_hf_manifest=to_hf_manifest,
        output_dir=output_dir,
    )

  def _run_eval(
      self,
      eval_ds: Iterable[Any],
      eval_step_fn: Callable[..., Any],
  ) -> None:
    """Runs evaluation loop."""
    logging.info("Running evaluation on train step %d.", self._train_steps)
    eval_iterator = iter(eval_ds)
    with self._switch_mode(sft_metrics_logger.Mode.EVAL):
      eval_loss, eval_steps = 0, 0
      uses_weighted_loss = False
      while True:
        if self.data_hooks:
          eval_example = self.data_hooks.load_next_eval_batch(self)
        else:
          try:
            eval_example = next(eval_iterator)
          except StopIteration:
            eval_example = None
        if eval_example is None:
          break
        eval_example = self._prepare_inputs(eval_example)
        shard_kwargs = (
            {"leading_dim_factor": self._data_leading_dim_factor}
            if self._data_leading_dim_factor > 1
            else {}
        )
        eval_example = sharding_utils.shard_input(
            eval_example, self.config.data_sharding_axis, **shard_kwargs
        )
        if self.training_hooks:
          self.training_hooks.on_eval_step_start(self)
        loss, aux = eval_step_fn(eval_example)
        loss = jax.lax.stop_gradient(loss)
        buffered_loss = (
            aux.primary_loss if isinstance(aux, utils.LossOutput) else loss
        )
        additional_metrics: (
            dict[str, tuple[_MetricValue, _MetricReducer]] | None
        ) = None
        post_process_aux = aux
        if isinstance(aux, utils.LossOutput):
          uses_weighted_loss = True
          additional_metrics = {
              name: (metric, utils.metric_reducer(metric))
              for name, metric in aux.aux_metrics.items()
          }
          post_process_aux = aux.aux_metrics
        self._buffered_eval_metrics = self._buffer_metrics(
            self._buffered_eval_metrics,
            loss=buffered_loss,
            step=self._train_steps,
            additional_metrics=additional_metrics,
        )
        self._post_process_eval_step(post_process_aux)
        eval_loss += loss
        eval_steps += 1

      if eval_steps == 0:
        logging.warning(
            "No eval examples found. Skipping eval metrics logging."
        )
        return

      metrics_buffer = self._buffered_eval_metrics
      assert metrics_buffer is not None
      if uses_weighted_loss:
        eval_loss = metrics_buffer.loss
      self._write_metrics(metrics_buffer)
      logging.info(
          "Train step %d eval loss: %f - eval perplexity: %f",
          self._train_steps,
          self.metrics_logger.get_metric(self.metrics_prefix, "loss", "eval"),  # pyrefly: ignore[missing-attribute]
          self.metrics_logger.get_metric(  # pyrefly: ignore[missing-attribute]
              self.metrics_prefix, "perplexity", "eval"
          ),
      )
      self._buffered_eval_metrics = None
      if self.training_hooks:
        self.training_hooks.on_eval_step_end(self, eval_loss)


def _default_loss_fn(
    model: nnx.Module,
    input_tokens: jax.Array,
    input_mask: jax.Array,
    positions: jax.Array,
    attention_mask: jax.Array,
    images: jax.Array | None = None,
) -> utils.LossOutput:
  """Default loss function for PEFT training."""
  # Weird kwargs workaround because not all models support `images` right now.
  kwargs = {} if images is None else {"images": images}
  logits, _ = model(input_tokens, positions, None, attention_mask, **kwargs)

  # Exclude the last step as it does not appear in the targets.
  logits = logits[:, :-1, :]
  target_tokens = input_tokens[:, 1:]
  target_mask = input_mask[:, 1:]

  # Convert the target labels to one-hot encoded vectors.
  one_hot = jax.nn.one_hot(target_tokens, logits.shape[-1])

  # Don't update on unwanted tokens.
  one_hot = one_hot * target_mask.astype(one_hot.dtype)[..., None]

  # Define the normalization factor.
  denominator = jnp.sum(target_mask)

  # Return the negative log likelihood (NLL) loss.
  # Equivalent to: optax.softmax_cross_entropy(logits, one_hot).mean()
  unreduced_loss = -jnp.sum(jax.nn.log_softmax(logits) * one_hot)
  return utils.LossOutput(
      primary_loss=utils.WeightedMetric(unreduced_loss, denominator, eps=1e-8),
      aux_metrics={},
  )
