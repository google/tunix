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
import os
import time
from typing import Any, Callable, Concatenate, Dict, List, ParamSpec, Protocol, Tuple, TypeAlias, cast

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
from tunix.common import datatypes as common_datatypes
from tunix.models import hf_mapping
from tunix.perf.experimental import constants as perf_constants
from tunix.perf.experimental import tracer as perf_tracer_lib
from tunix.perf import metrics as perf_metrics
from tunix.perf import trace as perf_trace
from tunix.rl.common import datatypes
from tunix.rl.train import abstract_trainer
from tunix.rl.train import jax_pytrees  # pylint: disable=unused-import
from tunix.rl.weight_sync import weight_utils
from tunix.sft import checkpoint_manager
from tunix.sft import flops_spec as flops_spec_lib
from tunix.sft import hooks
from tunix.sft import inflight_throttler
from tunix.sft import metrics_logger as sft_metrics_logger
from tunix.sft import profiler
from tunix.sft import profiler_jax
from tunix.sft import progress_bar
from tunix.sft import sharding_utils
from tunix.sft import system_metrics_calculator
from tunix.sft import utils
from typing_extensions import override

ArrayLike: TypeAlias = common_datatypes.ArrayLike
_ModelInputT = dict[str, ArrayLike]
P = ParamSpec("P")
MetricsLogger = sft_metrics_logger.MetricsLogger
MetricsLoggerOptions = sft_metrics_logger.MetricsLoggerOptions


def _addressable_scalar(value: Any) -> Any:
  """Returns a host-fetchable view of a replicated scalar metric."""
  if isinstance(value, jax.Array) and not getattr(
      value, "is_fully_addressable", True
  ):
    shards = value.addressable_shards
    if shards and shards[0].data.shape == value.shape:
      return shards[0].data
  return value


TrainingConfig = configs.TrainingConfig


@flax.struct.dataclass(frozen=True)
class TrainingInput:
  # Input tokens provided to the model.
  input_tokens: jax.Array | np.ndarray

  # A mask that determines which input tokens are valid.
  input_mask: jax.Array | np.ndarray

  # Optional images for vision models.
  images: jax.Array | np.ndarray | None = None


_MetricValue = ArrayLike | utils.WeightedMetric | Any
_MetricReducer = Callable[[Any], Any]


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
    return np.mean(np.array([np.array(x) for x in self.losses]))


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

  Persistent vs. non-persistent mode (`self.persistent`):
    Controlled by `allocate_grads` at initialization:
    * Persistent mode (`allocate_grads=True`, `self.persistent=True`): Used
      when accumulating across multiple micro-steps
      (`gradient_accumulation_steps
      > 1`). A parameter-sized buffer is allocated at initialization and zeroed
      in-place when `reset()` is called so the buffer persists across updates.
    * Non-persistent mode (`allocate_grads=False`, `self.persistent=False`):
      Used on single-microstep fast paths (`gradient_accumulation_steps == 1`).
      No buffer is allocated at initialization (`self.grads` starts as `{}`).
      `add()` adopts the reference to incoming backward-pass gradients directly,
      and `reset()` drops the reference (`self.grads = nnx.data({})`) instead of
      writing a full parameter-sized copy of zeros that would never be read.

  Attributes:
    persistent: Whether the accumulator operates in persistent mode
      (`allocate_grads=True`) or non-persistent mode (`allocate_grads=False`).
    grads: The accumulated gradient pytree (`nnx.data`), or an empty dictionary
      `{}` before gradients are added in non-persistent mode.
    denom: The denominator (`nnx.Variable`) used for averaging or packing-aware
      normalization.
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
            lambda x: getattr(
                x, "dtype", getattr(getattr(x, "value", None), "dtype", None)
            ),
            state,
            is_leaf=lambda x: isinstance(x, nnx.Variable),
        )
    )
    self.persistent = allocate_grads
    if allocate_grads:
      self.grads = nnx.data(
          jax.tree_util.tree_map(
              lambda x: jnp.zeros_like(x, dtype=accumulator_dtype), state
          )
      )
    else:
      # When every update consumes exactly one micro-batch, `set()` overwrites
      # the whole tree before anything reads it, so the initial zeros are dead
      # on arrival. Skipping them avoids writing a full copy of the parameter
      # tree (~3.5 GiB per device for gemma4-e2b at 12 layers in fp32).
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

    if jax.tree_util.tree_leaves(self.grads):
      jax.tree_util.tree_map(
          _add,
          self.grads,
          grads,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )
    else:
      # No buffer held: either it was never allocated, or a non-persistent
      # `reset()` released it.
      self.grads = nnx.data(grads)

    if denom is None:
      denom_val = jnp.asarray(1.0, dtype=jnp.float32)
    else:
      denom_val = denom.astype(jnp.float32)
    self.denom.set_value(self.denom[...] + denom_val)

  def get(self):
    scale = 1.0 / jnp.maximum(self.denom[...], jnp.asarray(1.0, jnp.float32))

    def _scale(v):
      return type(v)(v[...] * scale.astype(v[...].dtype))

    def _scale_and_cast(v, target_dtype):
      res = v[...] * scale.astype(v[...].dtype)
      return type(v)(res.astype(target_dtype) if target_dtype else res)

    if not jax.tree_util.tree_leaves(self.grads):
      # Fail here rather than inside optax, where the same problem surfaces as
      # "Mismatch custom node data: ('embedder', ...) != (); value: State({})".
      raise ValueError(
          "The gradient accumulator is empty. Either get() was called without a"
          " preceding add()/set(), or the gradients written by an earlier"
          " executable were discarded on the way out of jit --"
          " nnx.cached_partial (cache_nnx_graph=True) freezes the bound"
          " module's graphdef, so a step that changes the accumulator's pytree"
          " structure cannot hand it to a later executable."
      )

    if not jax.tree_util.tree_leaves(self._param_dtypes):
      # When `allocate_grads=False` dtype map is empty. Gradients already carry
      # the right parameter dtype.
      return jax.tree_util.tree_map(
          _scale, self.grads, is_leaf=lambda x: isinstance(x, nnx.Variable)
      )

    return jax.tree_util.tree_map(
        _scale_and_cast,
        self.grads,
        self._param_dtypes,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

  def reset(self):
    """Clears the accumulator, either by zeroing the buffer or by dropping it.

    When self.persistent, the buffer must survive and be zeroed in place. If
    not persistent: zeroing would write a full parameter-sized copy that is
    never read. Drop the reference instead; `add()` re-adopts the incoming
    gradients.
    """
    if self.persistent:

      def _zero_in_place(v):
        # `jnp.where(False, x, 0)` rather than `jnp.zeros_like(x)` to preserve
        # the buffer's sharding, and rather than `x * 0` because `NaN * 0` and
        # `Inf * 0` evaluate to `NaN`.
        v.set_value(
            jnp.where(False, v[...], jnp.asarray(0, dtype=v[...].dtype))
        )
      jax.tree_util.tree_map(
          _zero_in_place,
          self.grads,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )
    else:
      self.grads = nnx.data({})
    self.denom.set_value(jnp.zeros_like(self.denom[...]))


class SourceWeightSynchronizer(Protocol):
  """Structural contract for trainer-side weight sync workers."""

  stages_native_weights: bool

  def bind(self, state: Any) -> None:
    ...

  def d2h(self, sync_request: Any = None) -> None:
    ...

  def work_unit_metadata(self) -> Any:
    ...

  def checksums(self) -> Mapping[str, float | int]:
    ...

  def metrics(self) -> Mapping[str, Any]:
    ...

  def release(self, sync_request: Any = None) -> None:
    ...

  def close(self) -> None:
    ...


class _NativeStagingSynchronizer(SourceWeightSynchronizer, Protocol):
  """Source synchronizer that stages native weights and supports `unbind()`."""

  def unbind(self) -> None:
    ...


def _compile_hf_manifest_converter(
    to_hf_manifest: Mapping[str, Any],
    from_hf_manifest: str,
    param_order: tuple[str, ...],
) -> Callable[[Any], weight_utils.OrderedWeights]:
  """Builds a jitted converter emitting destination `OrderedWeights`."""
  src = hf_mapping.parse_manifest(to_hf_manifest)
  dst = hf_mapping.parse_manifest(from_hf_manifest)
  expected_keys = frozenset(param_order)

  @jax.jit
  def _convert_flat(
      weights: Mapping[str, jax.Array],
  ) -> weight_utils.OrderedWeights:
    converted = hf_mapping.from_hf_impl(
        dst, hf_mapping.to_hf_impl(src, weights), mesh=None
    )
    # Manifests pass unmatched keys (e.g. LoRA) through unchanged; destinations
    # only bind keys listed in `param_order`.
    unknown = sorted(converted.keys() - expected_keys)
    if unknown:
      raise ValueError(
          "Converted weights have no destination counterpart:"
          f" {unknown[:5]!r} ({len(unknown)} total)."
      )
    return weight_utils.OrderedWeights(
        (key, converted[key]) for key in param_order if key in converted
    )

  def _convert(state: Any) -> weight_utils.OrderedWeights:
    names, arrays = weight_utils.flatten_weights(state)
    return _convert_flat(
        {weight_utils.param_key(n): a for n, a in zip(names, arrays)}
    )

  return _convert


def _default_weight_sync_worker() -> SourceWeightSynchronizer:
  from tunix.rl.weight_sync import raiden_synchronizer  # pylint: disable=g-import-not-at-top

  return raiden_synchronizer.RaidenSynchronizer("trainer")


def _cast_state_to_target_dtypes(
    src_state: nnx.State, target_state: nnx.State
) -> nnx.State:
  """Matches `src_state` to `target_state` by path and casts floating leaves."""
  is_var_leaf = lambda x: isinstance(x, nnx.Variable)
  src_leaves_with_path, src_treedef = jax.tree_util.tree_flatten_with_path(
      src_state, is_leaf=is_var_leaf
  )
  tgt_leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(
      target_state, is_leaf=is_var_leaf
  )

  src_by_key = {
      jax.tree_util.keystr(path): leaf for path, leaf in src_leaves_with_path
  }
  tgt_by_key = {
      jax.tree_util.keystr(path): leaf for path, leaf in tgt_leaves_with_path
  }

  missing_in_src = sorted(set(tgt_by_key) - set(src_by_key))
  extra_in_src = sorted(set(src_by_key) - set(tgt_by_key))
  if missing_in_src or extra_in_src:
    raise ValueError(
        "Direct weight sync state path mismatch between trainer and target:"
        f" missing_in_source={missing_in_src}, extra_in_source={extra_in_src}"
    )

  converted_leaves = []
  for path, src_leaf in src_leaves_with_path:
    key = jax.tree_util.keystr(path)
    tgt_leaf = tgt_by_key[key]
    src_arr = src_leaf.value
    tgt_spec = tgt_leaf.value

    if src_arr.shape != tgt_spec.shape:
      raise ValueError(
          f"Direct weight sync shape mismatch at {key}: trainer shape"
          f" {src_arr.shape} != target shape {tgt_spec.shape}"
      )

    if (
        jnp.issubdtype(src_arr.dtype, jnp.floating)
        and src_arr.dtype != tgt_spec.dtype
    ):
      converted_leaves.append(src_leaf.replace(src_arr.astype(tgt_spec.dtype)))
    else:
      converted_leaves.append(src_leaf)

  return jax.tree_util.tree_unflatten(src_treedef, converted_leaves)


def _to_nnx_target_state(
    target_state: datatypes.WeightSyncTargetState | nnx.State | None,
) -> nnx.State | None:
  """Converts a `WeightSyncParamSpec` mapping tree into `nnx.State`."""
  if target_state is None or isinstance(target_state, nnx.State):
    return target_state
  if not isinstance(target_state, Mapping):
    raise TypeError(
        "Expected target_state to be None, nnx.State, or a Mapping of"
        f" WeightSyncParamSpec, got {type(target_state).__name__}."
    )

  def _convert(node: Any) -> Any:
    if isinstance(node, datatypes.WeightSyncParamSpec):
      return nnx.Param(
          jax.ShapeDtypeStruct(
              shape=node.shape, dtype=jnp.dtype(node.dtype)
          )
      )
    if isinstance(node, Mapping):
      return nnx.State({k: _convert(v) for k, v in node.items()})
    raise TypeError(
        "Expected WeightSyncParamSpec or Mapping inside target_state,"
        f" got {type(node).__name__}."
    )

  return _convert(target_state)


class PeftTrainer(abstract_trainer.AbstractTrainer):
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
  _MAX_CONSECUTIVE_SKIPPED_STEPS = 10

  def __init__(
      self,
      model: nnx.Module,
      optimizer: optax.GradientTransformation,
      training_config: TrainingConfig,
      metrics_logger: MetricsLogger | None = None,
      perf_tracer: perf_trace.Tracer | None = None,
      perf_tracer_v2: perf_tracer_lib.Tracer | None = None,
      weight_sync_worker_factory: (
          Callable[[], SourceWeightSynchronizer] | None
      ) = None,
      sampler_type: str = "inprocess_vllm",
      rollout_tp_size: int = 1,
      to_hf_manifest: Mapping[str, Any] | None = None,
  ):
    # TODO(noghabi): Implement sequence packing for SFT and remove this check.
    if (
        configs.is_sequence_packing_enabled(training_config)
        and not self.supports_sequence_packing
    ):
      raise ValueError(
          "Sequence packing is not supported in SFT PeftTrainer yet."
      )

    self.model = model
    self.config = training_config
    self._lora_enabled = utils.is_lora_enabled(self.model)
    wrt_target = nnx.LoRAParam if self._lora_enabled else nnx.Param
    self.optimizer = nnx.Optimizer(self.model, optimizer, wrt=wrt_target)
    self.grad_accumulator = GradientAccumulator(
        self.model, wrt_target, allocate_grads=not self._is_single_microstep()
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
    self._last_fwd_bwd_loss: jax.Array | None = None
    self._last_eval_loss: jax.Array | float = 0.0
    self._last_update_grad_norm: jax.Array | None = None
    self._consecutive_skipped_steps = 0
    self._max_consecutive_skipped_steps = self._MAX_CONSECUTIVE_SKIPPED_STEPS
    self._restored_custom_metadata: Mapping[str, Any] = {}
    if self.config.get_with_default("resume_from_checkpoint_on_init", True):
      self._train_steps, self._restored_custom_metadata = (
          self.checkpoint_manager.maybe_restore(
              self.model,
              self.optimizer,
              restore_only_lora_params=self._lora_enabled,
          )
      )
    self._metric_steps = self._train_steps
    self._last_saved_checkpoint_step: int | None = (
        self._train_steps if self._train_steps > 0 else None
    )

    self._jitted_fwd_bwd_step_fn = None
    self._jitted_update_step_fn = None
    self._jitted_eval_step_fn = None
    self._jitted_train_step_fn = None
    self._fwd_only_fn: Callable[..., Any] | None = None
    self._jitted_fwd_only_fn: Callable[..., Any] | None = None
    self._prof: profiler.Profiler | None = None
    self._sync_step_derived_state()
    self._buffered_train_metrics: MetricsBuffer | None = None
    self._prev_buffered_train_metrics: MetricsBuffer | None = None
    self._buffered_eval_metrics: MetricsBuffer | None = None
    # TODO(b/532722958): mitigation for current metrics logging implementations.
    # Buffered_train[eval]_metrics will be None after metrics are logged. For
    # get_metrics to retrieve metrics from trainer, we need to write metrics to
    # a buffer. We should delete this once the metrics logging implementations
    # are updated according to the new design.
    self._written_metrics: datatypes.MetricsBuffer | None = None
    self.training_hooks = None
    self.data_hooks = None
    self._jit_cache = set()
    self._mini_batch_size = None
    # Weight-sync destination descriptors. They describe the rollout the
    # trainer stages weights for, not how the model is trained, so they stay
    # off `TrainingConfig` and are only read by `prepare_weight_sync`.
    # TODO(haoyugao): source these from the rollout handshake
    # (`set_target_state` / the destination's weight-sync metadata, which
    # already reports `sharding.tensor_parallel_size`) instead of having each
    # launcher re-declare the rollout topology on the trainer side.
    self._target_state = None
    self._sampler_type = sampler_type
    self._rollout_tp_size = rollout_tp_size
    # Set under `weight_sync_config.use_hf_mapping`: composed with the
    # rollout's manifest into one jitted converter, rebuilt per destination.
    self._to_hf_manifest = to_hf_manifest
    self._weight_mapping_manifest: str | None = None
    self._target_param_order: tuple[str, ...] | None = None
    self._hf_manifest_fn: (
        Callable[[Any], weight_utils.OrderedWeights] | None
    ) = None
    self._weight_sync_worker: SourceWeightSynchronizer | None = None
    self._weight_sync_worker_factory: Callable[[], SourceWeightSynchronizer] = (
        weight_sync_worker_factory or _default_weight_sync_worker
    )

  def _sync_step_derived_state(self) -> None:
    """Recomputes everything derived from `_train_steps`"""
    self._iter_steps = self._train_steps * self.config.get_with_default(
        "gradient_accumulation_steps", 1
    )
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

  def with_training_hooks(self, training_hooks: hooks.TrainingHooks):
    self.training_hooks = training_hooks

  def with_data_hooks(self, data_hooks: hooks.DataHooks):
    self.data_hooks = data_hooks

  def set_target_metadata(
      self, metadata: datatypes.WeightSyncTargetMetadata
  ) -> None:
    """Stores target metadata (`state`, `hf_manifest`, `param_order`)."""
    if not isinstance(metadata, datatypes.WeightSyncTargetMetadata):
      raise TypeError(
          "Expected metadata to be a WeightSyncTargetMetadata, got"
          f" {type(metadata).__name__}."
      )
    if isinstance(metadata.state, nnx.State):
      raise TypeError(
          "WeightSyncTargetMetadata.state must be a WeightSyncTargetState or"
          " None, got nnx.State; nnx.State is only accepted by the deprecated"
          " set_target_state."
      )
    self._target_state = _to_nnx_target_state(metadata.state)
    self._weight_mapping_manifest = metadata.hf_manifest
    self._target_param_order = metadata.param_order
    self._hf_manifest_fn = None

  def set_target_state(self, target_state: Any) -> None:
    """DEPRECATED: Migrate to `set_target_metadata`.

    Removal planned in the next release.
    TODO(lancewang): Remove `set_target_state` once all callers migrate to
    `set_target_metadata`.

    Args:
      target_state: The target state pytree from the rollout worker
        (`WeightSyncTargetState`, `nnx.State`, or `None`).
    """
    self._target_state = _to_nnx_target_state(target_state)

  def clear_jit_cache(self):
    """Clears the JIT cache of the train and eval step functions.

    This function should be called when the trainer is being reused after
    overriding the training related states, for example, the loss function.
    """
    self._jitted_fwd_bwd_step_fn = None
    self._jitted_update_step_fn = None
    self._jitted_eval_step_fn = None
    self._jitted_train_step_fn = None
    self._jitted_fwd_only_fn = None

  @override
  def with_loss_fn(
      self,
      loss_fn: Callable[
          Concatenate[nnx.Module, P],
          jax.Array | Tuple[jax.Array, Any] | utils.LossOutput,
      ],
      has_aux: bool = False,
  ) -> "PeftTrainer":
    self.clear_jit_cache()
    self.loss_fn = loss_fn
    self.eval_loss_fn = loss_fn
    self._has_aux = has_aux
    return self

  @override
  def with_gen_model_input_fn(
      self, gen_model_input_fn: Callable[[Any], dict[str, Any]]
  ) -> "PeftTrainer":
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

  def _is_single_microstep(self) -> bool:
    return self.config.get_with_default(
        "gradient_accumulation_steps", 1
    ) == 1 and not configs.is_sequence_packing_enabled(self.config)

  def _fwd_bwd_step(
      self,
      model: nnx.Module,
      grad_accumulator: GradientAccumulator,
      inputs: Any,
  ) -> Tuple[jax.Array, Any | None]:
    """Forward and backward passes through grad_fn.

    Args:
      model: The model to train.
      grad_accumulator: The gradient accumulator to use.
      inputs: The training input.

    Returns:
      A tuple containing the loss, and auxiliary data (or None if has_aux is
      False).
    """
    inputs = self.gen_model_input_fn(inputs)

    @functools.wraps(self.loss_fn)
    def diff_fn(model, *args, **kwargs):
      out = self.loss_fn(model, *args, **kwargs)
      if isinstance(out, utils.LossOutput):
        return out.primary_loss.unreduced_sum, out
      elif self._has_aux:
        return out[0], out[1]
      else:
        return out, None

    grad_fn = nnx.value_and_grad(
        diff_fn,
        argnums=nnx.DiffState(0, nnx.LoRAParam) if self._lora_enabled else 0,
        has_aux=True,
    )
    (loss_val, aux), grads = grad_fn(model, **inputs)

    if isinstance(aux, utils.LossOutput):
      # Compute exactly equivalent legacy loss val
      loss_val = aux.primary_loss.compute()
      # Accumulate the UNREDUCED gradients (d/dparam of the sum) weighted by the
      # loss's real denominator, so the optimizer step sees the GLOBAL weighted
      # mean (Sum grads / Sum denom) across micro-batches rather than a
      # mean-of-means.
      grad_accumulator.add(grads, denom=aux.primary_loss.denominator)
      return loss_val, aux
    else:
      grad_accumulator.add(grads, denom=jnp.asarray(1.0, dtype=jnp.float32))
      if self._has_aux:
        return loss_val, aux
      else:
        return loss_val, None

  def _update_step(
      self,
      model: nnx.Module,
      optimizer: nnx.Optimizer,
      grad_accumulator: GradientAccumulator,
  ) -> Tuple[jax.Array, jax.Array]:
    """Updates the model weights.

    Args:
      model: The model to train.
      optimizer: The optimizer to use.
      grad_accumulator: The gradient accumulator to use.

    Returns:
      A tuple of (gradient norm, step_skipped).
    """
    acc_grads = grad_accumulator.get()
    # Compute the norm in float32. For production-size models the sum-of-squares
    # over bf16 grads quickly exhausts bf16, and float32 is needed for numerical
    # stability.
    norm = optax.global_norm(
        jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), acc_grads)
    )

    def _apply_updates(
        m: nnx.Module,
        opt: nnx.Optimizer,
        grads: Any,
    ) -> None:
      opt_state_dtypes = _opt_state_dtypes(opt)
      opt.update(m, grads)
      _restore_opt_state_float_dtypes(opt, opt_state_dtypes)

    def _skip_updates(
        m: nnx.Module,
        opt: nnx.Optimizer,
        grads: Any,
    ) -> None:
      del m, opt, grads

    if self.config.skip_step_on_nan:
      is_ok = jnp.isfinite(norm)
      mesh = pxla.thread_resources.env.physical_mesh
      if not mesh.empty:
        is_ok = jax.lax.with_sharding_constraint(
            is_ok, shd.PartitionSpec()
        )
      nnx.cond(
          is_ok,
          _apply_updates,
          _skip_updates,
          model,
          optimizer,
          acc_grads,
      )
      step_skipped = jnp.logical_not(is_ok)
    else:
      _apply_updates(model, optimizer, acc_grads)
      step_skipped = jnp.asarray(False)
    grad_accumulator.reset()
    return norm, step_skipped

  def _train_step(
      self,
      model: nnx.Module,
      optimizer: nnx.Optimizer,
      grad_accumulator: GradientAccumulator,
      inputs: Any,
  ) -> Tuple[jax.Array, Any | None, jax.Array, jax.Array]:
    """`_fwd_bwd_step` followed by `_update_step`, in one traced function.

    Only valid when `_is_single_microstep()`: there is exactly one micro-batch
    per update, so nothing needs to happen between the two halves. Tracing them
    together lets XLA treat the gradient tree as a module-internal temporary --
    overlappable with backward-pass scratch and dead at the end of the step --
    instead of a program output that has to survive until a second executable
    reads it. That is worth roughly one full copy of the parameter tree.

    The bodies are reused verbatim, so the fused and split paths are the same
    arithmetic in the same order; only XLA's buffer assignment differs.

    Args:
      model: The model to train.
      optimizer: The optimizer to use.
      grad_accumulator: The gradient accumulator to use.
      inputs: The training input.

    Returns:
      A tuple containing the loss, auxiliary data (or None if has_aux is False),
      the gradient norm, and whether the update was skipped.
    """
    loss, aux = self._fwd_bwd_step(model, grad_accumulator, inputs)
    grad_norm, step_skipped = self._update_step(
        model, optimizer, grad_accumulator
    )
    return loss, aux, grad_norm, step_skipped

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

  def create_fwd_bwd_step_fn(
      self,
  ) -> Callable[..., Tuple[jax.Array, Any | None]]:
    """Creates the forward and backward step function."""
    return self._fwd_bwd_step

  def create_update_step_fn(
      self,
  ) -> Callable[..., Tuple[jax.Array, jax.Array]]:
    """Creates the update step function."""
    return self._update_step

  def create_train_step_fn(
      self,
  ) -> Callable[..., Tuple[jax.Array, Any | None, jax.Array, jax.Array]]:
    """Creates the fused forward/backward/update step function."""
    return self._train_step

  def create_eval_step_fn(
      self,
  ) -> Callable[..., Tuple[jax.Array, Any | None]]:
    """Creates the eval step function."""
    return self._eval_step

  def _shard_optimizer(self, mesh: shd.Mesh) -> None:
    """Optimizer states should be sharded before calling the jit function.

    If not, the update step will be compiled 2 times.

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

    # Partition Gradients similar to the model. Skipped when the accumulator was
    # not allocated: there is nothing to shard, and the gradients that flow
    # `fwd_bwd` -> `update` are jit outputs whose sharding XLA derives from the
    # parameters.
    if jax.tree_util.tree_leaves(self.grad_accumulator.grads):
      grad_pspecs = nnx.get_partition_spec(self.grad_accumulator.grads)
      self.grad_accumulator.grads = jax.tree.map(
          _shard, self.grad_accumulator.grads, grad_pspecs
      )

    # Denominator is a scalar — replicate across all devices
    self.grad_accumulator.denom[...] = _shard(
        self.grad_accumulator.denom[...],
        shd.PartitionSpec(),
    )

  def jit_fwd_bwd_update_and_eval_step(
      self, skip_jit: bool = False, cache_nnx_graph: bool = True
  ):
    """Creates and returns the train and eval step functions.

    This function will return the cached ones if available.

    Args:
      skip_jit: If True, the train and eval step functions will not be JITed.
      cache_nnx_graph: If True, the nnx graph will be cached.

    Returns:
      A tuple of fwd_bwd, update, and eval step functions.
    """
    fwd_bwd_step = self.create_fwd_bwd_step_fn()
    update_step = self.create_update_step_fn()
    eval_step = self.create_eval_step_fn()
    if skip_jit:
      self._jitted_train_step_fn = None
      return (
          functools.partial(fwd_bwd_step, self.model),
          functools.partial(
              update_step, self.model, self.optimizer, self.grad_accumulator
          ),
          functools.partial(eval_step, self.model),
      )

    if getattr(self, "_jitted_fwd_bwd_step_fn", None) is None:
      self._shard_optimizer(pxla.thread_resources.env.physical_mesh)
      if not self.grad_accumulator.persistent:
        # No grad_accumulator buffer is allocated on the fused single-microstep
        # path.
        donate_argnames = ("model",)
      else:
        donate_argnames = ("model", "grad_accumulator")
      self._jitted_fwd_bwd_step_fn = nnx.jit(
          fwd_bwd_step,
          donate_argnames=donate_argnames,
      )
      self._jitted_update_step_fn = nnx.jit(
          update_step, donate_argnames=("optimizer", "grad_accumulator")
      )
      self._jitted_eval_step_fn = nnx.jit(eval_step)

      def maybe_cache_and_partial(f, *args):
        if cache_nnx_graph:
          # wrap with partial so we can access jitted_fn in a consistent way.
          return functools.partial(nnx.cached_partial(f, *args))
        else:
          return functools.partial(f, *args)

      self._jitted_fwd_bwd_step_fn = maybe_cache_and_partial(
          self._jitted_fwd_bwd_step_fn,
          self.model,
      )
      self._jitted_update_step_fn = maybe_cache_and_partial(
          self._jitted_update_step_fn,
          self.model,
          self.optimizer,
          self.grad_accumulator,
      )
      self._jitted_eval_step_fn = maybe_cache_and_partial(
          self._jitted_eval_step_fn, self.model
      )

      # Fused single-executable step, used by `train()` when each update
      # consumes one micro-batch. Donation deliberately mirrors the split path
      # (`optimizer` + `grad_accumulator`, model not donated) so the two are
      # structurally comparable and switching between them cannot change
      # numerics. Compilation is lazy, so building the wrapper here costs
      # nothing if the fused path is never called.
      _jitted_train_step_fn = nnx.jit(
          self.create_train_step_fn(),
          donate_argnames=("optimizer", "grad_accumulator"),
      )
      if self._is_single_microstep():
        self._jitted_train_step_fn = maybe_cache_and_partial(
            _jitted_train_step_fn,
            self.model,
            self.optimizer,
            self.grad_accumulator,
        )
      else:
        self._jitted_train_step_fn = None
    return (
        self._jitted_fwd_bwd_step_fn,
        self._jitted_update_step_fn,
        self._jitted_eval_step_fn,
    )

  def _prepare_inputs(self, input_data: Any) -> Any:
    """Override this function for additional input preparation."""
    return input_data

  def _buffer_aux_metrics(
      self, metrics_buffer: MetricsBuffer | None, aux: Any
  ) -> None:
    """Appends auxiliary metrics to `metrics_buffer` with canonical reducers."""
    if not isinstance(aux, Mapping) or metrics_buffer is None:
      return
    metrics = metrics_buffer.additional_metrics
    for k, v in aux.items():
      if k not in metrics:
        op = (
            utils.weighted_metric_mean
            if utils.is_weighted_metric(v)
            else sft_metrics_logger.default_scalar_reducer(k)
        )
        metrics[k] = ([v], op)
      else:
        metrics[k][0].append(v)

  def _post_process_train_step(self, aux: Any) -> None:
    """Override this function for post processing aux data from train step."""
    self._buffer_aux_metrics(self._buffered_train_metrics, aux)

  def _post_process_eval_step(self, aux: Any) -> None:
    """Override this function for post processing aux data from eval step."""
    self._buffer_aux_metrics(self._buffered_eval_metrics, aux)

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
    perplexity = np.exp(jax.device_get(loss))
    self.metrics_logger.log(self.metrics_prefix, "loss", loss, self._mode, step)  # pyrefly: ignore[missing-attribute]
    self.metrics_logger.log(  # pyrefly: ignore[missing-attribute]
        self.metrics_prefix, "perplexity", perplexity, self._mode, step
    )
    learning_rate = self._try_get_learning_rate()
    if learning_rate is not None:
      self.metrics_logger.log(  # pyrefly: ignore[missing-attribute]
          self.metrics_prefix,
          "learning_rate",
          jax.device_get(learning_rate),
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
    self._metric_steps += 1
    self._prev_buffered_train_metrics.step = self._metric_steps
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
        return np.asarray(v, dtype=np.float32)
      elif isinstance(v, list):
        return [_to_np_array(x) for x in v]
      return v

    def _apply_op(v, op):
      if isinstance(v, list) and v:
        weighted = [utils.is_weighted_metric(x) for x in v]
        if any(weighted) and not all(weighted):
          raise TypeError("metrics must not mix weighted and scalar values")
      return op(_to_np_array(v))

    loss = metrics_buffer.loss
    additional_metrics = {
        k: _apply_op(v, op)
        for k, (v, op) in metrics_buffer.additional_metrics.items()
    }
    self._log_metrics(
        loss=loss,
        step=metrics_buffer.step,
        additional_metrics=additional_metrics,
    )
    weighted_metrics = {}
    scalar_metrics = {"loss": loss}
    for k, val in additional_metrics.items():
      if isinstance(val, utils.WeightedMetric):
        weighted_metrics[k] = val
      else:
        scalar_metrics[k] = val
    if weighted_metrics:
      weighted_metrics = jax.device_get(weighted_metrics)
    self._written_metrics = datatypes.MetricsBuffer(
        id=metrics_buffer.step,
        weighted_metrics=weighted_metrics,
        scalar_metrics=scalar_metrics,
        mode=self._mode.value,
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

  def _prepare_payload(self, payload: Any) -> Any:
    """Applies input preparation and sharding to one training payload."""
    payload = self._prepare_inputs(payload)
    if dataclasses.is_dataclass(payload) and hasattr(payload, "metadata"):
      payload = dataclasses.replace(payload, metadata={})
    return sharding_utils.shard_input(payload, self.config.data_sharding_axis)

  def _record_fwd_bwd(self, train_loss: jax.Array, aux: Any) -> None:
    """Bookkeeping for one forward/backward pass, independent of how it ran."""
    self._last_fwd_bwd_loss = train_loss
    buffered_loss = (
        aux.primary_loss if isinstance(aux, utils.LossOutput) else train_loss
    )
    post_process_aux = (
        aux.aux_metrics if isinstance(aux, utils.LossOutput) else aux
    )
    self._buffered_train_metrics = self._buffer_metrics(
        self._buffered_train_metrics,
        loss=buffered_loss,
        step=self._train_steps,
    )
    self._post_process_train_step(post_process_aux)

  def _record_update(
      self, grad_norm: jax.Array, step_skipped: jax.Array | bool = False
  ) -> int:
    """Bookkeeping for one optimizer update, independent of how it ran."""
    self._last_update_grad_norm = grad_norm
    skipped = (
        bool(np.asarray(_addressable_scalar(step_skipped)).item())
        if self.config.skip_step_on_nan
        else False
    )
    if self._buffered_train_metrics is not None:
      metrics = self._buffered_train_metrics.additional_metrics
      if "grad_norm" not in metrics:
        metrics["grad_norm"] = ([grad_norm], np.mean)
      else:
        metrics["grad_norm"][0].append(grad_norm)
      if self.config.skip_step_on_nan:
        if "step_skipped" not in metrics:
          metrics["step_skipped"] = ([float(skipped)], np.mean)
        else:
          metrics["step_skipped"][0].append(float(skipped))
    if skipped:
      self._consecutive_skipped_steps += 1
      logging.warning(
          "Skipped optimizer update at train step %d due to non-finite"
          " gradient norm (%s). Consecutive skipped steps: %d/%d.",
          self._train_steps,
          _addressable_scalar(grad_norm),
          self._consecutive_skipped_steps,
          self._max_consecutive_skipped_steps,
      )
      self._write_train_metrics()
      if self._consecutive_skipped_steps >= self._max_consecutive_skipped_steps:
        raise RuntimeError(
            f"Aborted training after {self._consecutive_skipped_steps}"
            " consecutive skipped optimizer updates due to non-finite"
            " gradients."
        )
      return self._train_steps
    self._consecutive_skipped_steps = 0
    self._train_steps += 1
    self._write_train_metrics()
    return self._train_steps

  def _ensure_persistent_grad_accumulator(self) -> None:
    """Allocates a persistent gradient buffer when split fwd_bwd/update is used.

    Non-persistent mode (`allocate_grads=False`) leaves `grad_accumulator.grads`
    as `{}` so the fused `train_step()` executable can keep gradients as an
    internal XLA temporary. Split `fwd_bwd()` + `update()` executables, however,
    must hand accumulated gradients across a JIT boundary; under
    `nnx.cached_partial` (`cache_nnx_graph=True`) the bound accumulator's
    pytree structure is frozen, and dynamic sequence packing may also invoke
    `fwd_bwd()` multiple times before `update()` even when
    `gradient_accumulation_steps == 1`. Promoting the accumulator on first
    `fwd_bwd()` preserves the zero-allocation fused path for `train()` /
    `train_step()` while ensuring split `fwd_bwd()` + `update()` always works.
    """
    if self.grad_accumulator.persistent:
      return
    wrt_target = nnx.LoRAParam if self._lora_enabled else nnx.Param
    self.grad_accumulator = GradientAccumulator(
        self.model, wrt_target, allocate_grads=True
    )
    self.clear_jit_cache()

  @override
  def fwd_bwd(
      self,
      payload: datatypes.TrainerPayload | Any,
      *,
      skip_jit: bool = False,
      cache_nnx_graph: bool = True,
  ) -> jax.Array:
    """Executes forward and backward passes and returns the micro-batch loss."""
    self._ensure_persistent_grad_accumulator()
    fwd_bwd_step, _, _ = self.jit_fwd_bwd_update_and_eval_step(
        skip_jit, cache_nnx_graph
    )
    train_loss, aux = fwd_bwd_step(
        grad_accumulator=self.grad_accumulator,
        inputs=self._prepare_payload(payload),
    )
    self._record_fwd_bwd(train_loss, aux)
    return jnp.asarray(train_loss)

  @override
  def update(
      self, *, skip_jit: bool = False, cache_nnx_graph: bool = True
  ) -> int:
    """Applies the accumulated gradients."""
    _, update_step, _ = self.jit_fwd_bwd_update_and_eval_step(
        skip_jit, cache_nnx_graph
    )
    grad_norm, step_skipped = update_step()
    return self._record_update(grad_norm, step_skipped)

  def train_step(
      self,
      payload: datatypes.TrainerPayload | Any,
      *,
      skip_jit: bool = False,
      cache_nnx_graph: bool = True,
  ) -> int:
    """Runs forward, backward and update as a single executable.

    Equivalent to `fwd_bwd(payload)` followed by `update()` -- same arithmetic
    in the same order -- but traced as one function, which lets XLA keep the
    gradient tree as an internal temporary instead of a program output. Only
    available in the single-microstep regime; when accumulating there is work
    between the two halves, so they must stay separate.
    """
    self.jit_fwd_bwd_update_and_eval_step(skip_jit, cache_nnx_graph)
    if self._jitted_train_step_fn is None:
      raise ValueError(
          "train_step() requires exactly one micro-batch per update. Use"
          " fwd_bwd() followed by update() when gradient_accumulation_steps > 1"
          " or sequence packing is enabled."
      )
    train_loss, aux, grad_norm, step_skipped = self._jitted_train_step_fn(
        self._prepare_payload(payload)
    )
    self._record_fwd_bwd(train_loss, aux)
    return self._record_update(grad_norm, step_skipped)

  @override
  def compile(self, dummy_data: datatypes.TrainerPayload | None = None) -> None:
    """Pre-compiles jitted trainer step executables ahead of time."""
    if dummy_data is None:
      return

    self._ensure_persistent_grad_accumulator()
    fwd_bwd_step, update_step, eval_step = (
        self.jit_fwd_bwd_update_and_eval_step()
    )
    inputs = self._prepare_payload(
        abstract_trainer.resolve_dummy_routed_experts(self, dummy_data)
    )
    # maybe_cache_and_partial wraps nnx.cached_partial(jitted, ...) in
    # functools.partial so the jitted fn stays reachable via .func;
    # .func.__wrapped__ is the nnx.jit whose cache serves the real steps.
    update_step.func.__wrapped__.lower(
        self.model,
        self.optimizer,
        self.grad_accumulator,
    ).compile()
    fwd_bwd_step.func.__wrapped__.lower(
        self.model,
        grad_accumulator=self.grad_accumulator,
        inputs=inputs,
    ).compile()
    eval_step.func.__wrapped__.lower(
        self.model,
        inputs,
    ).compile()

  @override
  def eval_step(
      self,
      payload: datatypes.TrainerPayload | Any,
      *,
      skip_jit: bool = False,
      cache_nnx_graph: bool = True,
  ) -> None:
    """Executes one eval micro-batch step.

    Prepares inputs, runs the (cached) jitted eval step function, buffers
    eval metrics, and calls _post_process_eval_step.  Callers should bracket
    a sequence of eval_step calls with eval_context() so that the metrics
    mode is set to EVAL and buffered metrics are written on exit.
    """
    _, _, eval_step_fn = self.jit_fwd_bwd_update_and_eval_step(
        skip_jit=skip_jit,
        cache_nnx_graph=cache_nnx_graph,
    )
    loss, aux = eval_step_fn(self._prepare_payload(payload))
    loss = jax.lax.stop_gradient(loss)
    self._last_eval_loss = loss
    buffered_loss = (
        aux.primary_loss if isinstance(aux, utils.LossOutput) else loss
    )
    post_process_aux = (
        aux.aux_metrics if isinstance(aux, utils.LossOutput) else aux
    )
    self._buffered_eval_metrics = self._buffer_metrics(
        self._buffered_eval_metrics,
        loss=buffered_loss,
        step=self._train_steps,
    )
    self._post_process_eval_step(post_process_aux)

  @contextlib.contextmanager
  def eval_context(self):
    """Context manager for bracketing eval sessions.

    Switches metrics mode to EVAL and writes buffered eval metrics on exit.
    Usage:

        with trainer.eval_context():
            for micro_batch in eval_ds:
                trainer.eval_step(micro_batch)
    """
    logging.info("Running evaluation on train step %d.", self._train_steps)
    with self._switch_mode(sft_metrics_logger.Mode.EVAL):
      try:
        yield
      finally:
        if self._buffered_eval_metrics is not None:
          self._write_metrics(self._buffered_eval_metrics)
          self._buffered_eval_metrics = None

  @override
  def with_fwd_only_fn(self, fn: Callable[..., Any]) -> "PeftTrainer":
    def _step(
        graphdef: nnx.GraphDef,
        state: nnx.State,
        payload: datatypes.TrainerPayload,
    ) -> Any:
      model = nnx.merge(graphdef, state, copy=True)
      model.eval()
      return fn(model, payload)

    self._fwd_only_fn = _step
    self._jitted_fwd_only_fn = None
    return self

  @override
  def fwd_only(self, payload: datatypes.TrainerPayload) -> Any:
    """Runs the registered `with_fwd_only_fn` callback under `jax.jit`.

    Prepares and shards `payload` via `_prepare_payload` (stripping host
    `metadata` and sharding arrays on `config.data_sharding_axis`),
    reconstructs a read-only copy of the model (`nnx.merge(graphdef, state,
    copy=True)` so live trainer state is never mutated), and invokes
    `fn(model, payload)`.

    Args:
      payload: Input payload to prepare and shard on
        `config.data_sharding_axis`.

    Returns:
      Whatever the callback returns.

    Raises:
      ValueError: If `with_fwd_only_fn` has not been called.
    """
    if self._fwd_only_fn is None:
      raise ValueError(
          "PeftTrainer.fwd_only needs a callback: call with_fwd_only_fn()"
          " first."
      )
    payload = self._prepare_payload(payload)
    if self._jitted_fwd_only_fn is None:
      self._jitted_fwd_only_fn = jax.jit(self._fwd_only_fn)
    graphdef, state = nnx.split(self.model)
    return self._jitted_fwd_only_fn(graphdef, state, payload)

  @override
  def save_checkpoint(
      self,
      metadata: Mapping[str, Any] | None = None,
      *,
      step: int | None = None,
      force: bool = False,
      save_only_lora_params: bool | None = None,
  ) -> None:
    """Saves a checkpoint of the trainer state (model + optimizer).

    Vanilla implementation of save_checkpoint on a train_steps. Sub-batch
    checkpointing will be added later once it is supported in the checkpoint
    manager.

    Args:
      metadata: Metadata to save alongside the checkpoint. Defaults to
        `custom_checkpoint_metadata()`.
      step: The step to save under. Defaults to `metadata["step"]`, then to the
        current train step.
      force: Save even if the checkpoint manager's save interval would skip this
        step.
      save_only_lora_params: Save only the LoRA params. Defaults to whether LoRA
        is enabled.
    """
    if metadata is None:
      metadata = self.custom_checkpoint_metadata()
    if step is None:
      step = metadata.get("step", self._train_steps)
    if not force and (
        step <= 0
        or (
            self._last_saved_checkpoint_step is not None
            and step <= self._last_saved_checkpoint_step
        )
    ):
      return
    if save_only_lora_params is None:
      save_only_lora_params = self._lora_enabled
    if self.checkpoint_manager.save(
        step,
        self.model,
        self.optimizer,
        save_only_lora_params=save_only_lora_params,
        force=force,
        custom_metadata=metadata,
    ):
      self._last_saved_checkpoint_step = step

  @override
  def restore_checkpoint(self, *, step: int | None = None) -> Any:
    """Restores model, optimizer and step count from a checkpoint.

    Args:
      step: Checkpoint step to restore. If None, restores the latest one.

    Returns:
      The restored custom metadata, with `step` set to the restored step.
    """
    self._train_steps, self._restored_custom_metadata = (
        self.checkpoint_manager.maybe_restore(
            self.model,
            self.optimizer,
            step=step,
            restore_only_lora_params=self._lora_enabled,
        )
    )
    self._metric_steps = self._train_steps
    latest_step = self.checkpoint_manager.latest_step()
    self._last_saved_checkpoint_step = (
        latest_step
        if isinstance(latest_step, int)
        else (self._train_steps if self._train_steps > 0 else None)
    )
    self._sync_step_derived_state()
    metadata = dict(self._restored_custom_metadata or {})
    metadata["step"] = self._train_steps
    logging.info(
        "restore_checkpoint restored step=%d (requested step=%s).",
        self._train_steps,
        "latest" if step is None else step,
    )
    return metadata

  @override
  def prepare_weight_sync(self, *, sync_request: Any = None) -> Any:
    """Stages this round's weights on the sync transport, returns metadata."""
    worker = self._weight_sync_worker
    if worker is None:
      worker = self._weight_sync_worker_factory()
      self._weight_sync_worker = worker

    if worker.stages_native_weights:
      worker.bind(nnx.state(self.model))
      try:
        worker.d2h(sync_request=sync_request)
        return [worker.work_unit_metadata()]
      finally:
        # Release the bound weight references before the next training step
        # so trainer HBM does not pin an extra model copy during fwd/bwd.
        cast(_NativeStagingSynchronizer, worker).unbind()

    if self._to_hf_manifest is not None:
      if self._hf_manifest_fn is None:
        if (
            self._weight_mapping_manifest is None
            or self._target_param_order is None
        ):
          raise RuntimeError(
              "weight_sync_config.use_hf_mapping needs the rollout's"
              " weight-mapping manifest and param_order before the first"
              " sync; is the rollout a Tunix `vanilla` or `inprocess_vllm`?"
          )
        self._hf_manifest_fn = _compile_hf_manifest_converter(
            self._to_hf_manifest,
            self._weight_mapping_manifest,
            self._target_param_order,
        )
      worker.bind(self._hf_manifest_fn(nnx.state(self.model, nnx.Param)))
    else:
      self._bind_mapping_config_state(worker)

    worker.d2h(sync_request=sync_request)
    if os.environ.get("VERIFY_WEIGHTS", "").lower() == "true":
      logging.info("source checksums: %s", worker.checksums())
    return [worker.work_unit_metadata()]

  def _bind_mapping_config_state(
      self, worker: SourceWeightSynchronizer
  ) -> None:
    """Binds the weights converted by the per-family `MappingConfig`."""
    backend = "vllm_jax" if "vllm" in self._sampler_type else self._sampler_type
    mapping_config = getattr(self.config, "mapping_config", None)
    if (
        mapping_config is None
        and hasattr(self.model, "to_hf_mappings")
        and backend != "vanilla"
    ):
      try:
        from tunix.generate import mappings as mappings_lib  # pylint: disable=g-import-not-at-top

        mapping_config = mappings_lib.MappingConfig.build(
            model=self.model, backend=backend
        )
      except Exception:  # pylint: disable=broad-exception-caught
        mapping_config = None

    if (
        self._target_state is not None
        and mapping_config is not None
        and mapping_config.to_hf_mappings
    ):
      from tunix.generate import utils as gen_utils  # pylint: disable=g-import-not-at-top

      src_state = nnx.state(self.model)
      if mapping_config.preprocess_src_state is not None:
        src_state = mapping_config.preprocess_src_state(
            src_state, tp_size=self._rollout_tp_size
        )
      # `transfer_state_with_mappings` assigns the converted arrays into
      # `dst_state`'s Variables in place. Give it fresh Variable containers
      # each round so `_target_state` stays a spec and does not keep the
      # converted copy alive after `release_weight_sync()`.
      round_dst_state = jax.tree.map(lambda leaf: leaf, self._target_state)
      converted_state = gen_utils.transfer_state_with_mappings(
          src_state=src_state,
          dst_state=round_dst_state,
          key_mappings=mapping_config.to_hf_mappings,
          key_mapping_hook_fns=mapping_config.to_hf_hook_fns,
          transpose_keys=mapping_config.to_hf_transpose_keys,
          reshard_fn=None,
          tp_size=self._rollout_tp_size,
      )
      worker.bind(converted_state)
    else:
      # TODO(lancewang): Handle LoRA parameter synchronization.
      src_state = nnx.state(self.model)
      if self._target_state is not None:
        src_state = _cast_state_to_target_dtypes(src_state, self._target_state)
      worker.bind(src_state)

  @override
  def release_weight_sync(self, *, sync_request: Any = None) -> Any:
    """Ends this round's staging hold."""
    worker = self._weight_sync_worker
    if worker is not None:
      logging.vlog(1, "weight sync metrics: %s", worker.metrics())
      worker.release(sync_request=sync_request)
    return True

  @override
  def get_metrics(self) -> datatypes.MetricsBuffer:
    if (
        self._written_metrics is None
        and self._prev_buffered_train_metrics is not None
    ):
      self._write_train_metrics()
    if self._written_metrics is None:
      return datatypes.MetricsBuffer(id=-1)
    ret = self._written_metrics
    self._written_metrics = None
    return ret

  def flops_spec(self) -> flops_spec_lib.ModelFlopsSpec:
    """Returns the per-token FLOPs specification for `self.model`."""
    return system_metrics_calculator.estimate_model_flops(self.model)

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
    fwd_bwd_step, _, _ = self.jit_fwd_bwd_update_and_eval_step(
        skip_jit, cache_nnx_graph
    )
    if not skip_jit:
      # Report the step function this loop will actually drive: in the fused
      # regime `fwd_bwd_step`'s executable is never compiled, so its cache size
      # would stay at zero and the log would say nothing.
      traced_step = self._jitted_train_step_fn or fwd_bwd_step
      cache_size = traced_step.func.jitted_fn._cache_size()
      logging.log_if(
          logging.INFO,
          f"Compiled fwd_bwd_step cache size: {cache_size}",
          condition=cache_size not in self._jit_cache,
      )
      self._jit_cache.add(cache_size)

    if eval_ds:
      self._run_eval(eval_ds)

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
      if self._prof is not None:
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

        prev_train_steps = self._train_steps
        with self._perf_tracer.span(
            "peft_train_step",
            pxla.thread_resources.env.physical_mesh.devices,
        ) as span, self._perf_tracer_v2.span(
            perf_constants.PEFT_TRAIN,
            pxla.thread_resources.env.physical_mesh.devices,
            tags=tags,
        ) as span_v2:
          if (
              self._jitted_train_step_fn is not None
              and not self.grad_accumulator.persistent
              and is_update_step_val
          ):
            self.train_step(
                train_example,
                skip_jit=skip_jit,
                cache_nnx_graph=cache_nnx_graph,
            )
            computation_to_track = self._last_update_grad_norm
          else:
            self.fwd_bwd(
                train_example,
                skip_jit=skip_jit,
                cache_nnx_graph=cache_nnx_graph,
            )
            computation_to_track = self._last_fwd_bwd_loss
            if is_update_step_val:
              self.update(skip_jit=skip_jit, cache_nnx_graph=cache_nnx_graph)
              computation_to_track = self._last_update_grad_norm

          span.device_end([computation_to_track])
          span_v2.async_end([computation_to_track])

        assert computation_to_track is not None
        self._throttler.add_computation(computation_to_track)
        if is_update_step_val and self._train_steps > prev_train_steps:
          self.save_checkpoint()
          if (
              eval_ds
              and self._train_steps % self.config.eval_every_n_steps == 0
          ):
            self._run_eval(eval_ds)

      if self._prof is not None:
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
    and closing the checkpoint manager, weight-sync worker, and metrics logger.
    """
    self._write_train_metrics()
    self._save_last_checkpoint()
    self.checkpoint_manager.close()
    if self._weight_sync_worker is not None:
      self._weight_sync_worker.close()
      self._weight_sync_worker = None
    self.metrics_logger.close()  # pyrefly: ignore[missing-attribute]
    if self._pbar is not None:
      self._pbar.close()
      self._pbar = None

  def _run_eval(
      self,
      eval_ds: Iterable[Any],
  ) -> None:
    """Runs evaluation loop."""
    eval_iterator = iter(eval_ds)
    with self.eval_context():
      eval_loss, eval_steps = 0, 0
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
        if self.training_hooks:
          self.training_hooks.on_eval_step_start(self)
        self.eval_step(eval_example)
        eval_loss += self._last_eval_loss
        eval_steps += 1

      if eval_steps == 0:
        logging.warning(
            "No eval examples found. Skipping eval metrics logging."
        )
        # Clear so eval_context doesn't attempt to write empty metrics.
        self._buffered_eval_metrics = None
        return

      assert self._buffered_eval_metrics is not None
      uses_weighted_loss = utils.is_weighted_metric(
          self._buffered_eval_metrics.losses[-1]
      )
      if uses_weighted_loss:
        eval_loss = self._buffered_eval_metrics.loss
      logging.info(
          "Train step %d eval loss: %f",
          self._train_steps,
          eval_loss if uses_weighted_loss else eval_loss / eval_steps,
      )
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
