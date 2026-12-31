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

"""TrainerWorker implementation for role-based isolation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import enum
import functools
import threading
import time
from typing import Any, ContextManager, Protocol, TYPE_CHECKING, cast, runtime_checkable

from absl import logging
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import packing
from tunix.rl.common import train_common as rl_common
from tunix.rl.infra.worker import abstract_worker
from tunix.rl.infra.worker import otel_events as worker_otel_events
from tunix.rl.infra.worker import otel_metrics
from tunix.rl.train import abstract_trainer
from tunix.sft import flops_spec
from tunix.sft import utils as sft_utils
from tunix.utils import topology

if TYPE_CHECKING:
  from opentelemetry import _logs as otel_logs_types  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import metrics as otel_api_types  # pylint: disable=g-bad-import-order,g-import-not-at-top

WorkerState = datatypes.WorkerState


@runtime_checkable
class _RolloutMeshShapeAlignable(Protocol):
  """Optional trainer hook for aligning converted weights to rollout sharding."""

  def set_rollout_mesh_shapes(
      self,
      mesh_shapes: Mapping[str, Sequence[int]] | None,
      *,
      replicate_max_bytes: int = ...,
  ) -> None:
    ...


def _as_metrics_buffer(
    raw: datatypes.MetricsBufferLike,
    *,
    microbatch_data_waits: tuple[float, ...] = (),
) -> datatypes.MetricsBuffer:
  """Wraps a host `MetricsBufferLike` into a wire `datatypes.MetricsBuffer`."""
  if isinstance(raw, datatypes.MetricsBuffer):
    return dataclasses.replace(raw, microbatch_data_waits=microbatch_data_waits)
  mode = raw.mode.value if isinstance(raw.mode, enum.Enum) else raw.mode
  return datatypes.MetricsBuffer(
      id=raw.id,
      weighted_metrics=cast(Any, dict(raw.weighted_metrics)),
      scalar_metrics=cast(Any, dict(raw.scalar_metrics)),
      aggregation_fns=dict(raw.aggregation_fns),
      mode=str(mode),
      microbatch_data_waits=microbatch_data_waits,
  )


def _validate_policy_loss_fn(
    loss_fn: algorithm_config.PolicyLossFn,
    algo_config: algorithm_config.AlgorithmConfig,
) -> None:
  """Runs a minimal CPU dry-run verifying a custom `PolicyLossFn` contract."""
  with jax.default_device(jax.devices("cpu")[0]):
    dummy_logps = jnp.full((2, 4), -0.5, dtype=jnp.float32)
    dummy_inputs = algorithm_config.PolicyLossInputs(
        per_token_logps=dummy_logps,
        completion_mask=jnp.ones((2, 4), dtype=jnp.float32),
        advantages=jnp.array([1.0, -1.0], dtype=jnp.float32),
        old_per_token_logps=(
            dummy_logps if algo_config.use_rollout_logps else None
        ),
        ref_per_token_logps=(
            dummy_logps if algo_config.requires_reference_kl else None
        ),
    )
    out = loss_fn(dummy_inputs, algo_config)
  if not isinstance(out, algorithm_config.PolicyLossOutput):
    raise TypeError(
        "Custom PolicyLossFn must return algorithm_config.PolicyLossOutput,"
        f" got {type(out).__name__}."
    )
  if not isinstance(out.loss_sum, jax.Array):
    raise TypeError(
        "PolicyLossOutput.loss_sum must be a jax.Array, got"
        f" {type(out.loss_sum).__name__}."
    )
  if not isinstance(out.denominator, jax.Array):
    raise TypeError(
        "PolicyLossOutput.denominator must be a jax.Array, got"
        f" {type(out.denominator).__name__}."
    )
  if out.token_denom is not None and not isinstance(out.token_denom, jax.Array):
    raise TypeError(
        "PolicyLossOutput.token_denom must be a jax.Array or None, got"
        f" {type(out.token_denom).__name__}."
    )
  for metric_name, metric_val in out.metrics.items():
    if not isinstance(metric_val, jax.Array):
      raise TypeError(
          f"PolicyLossOutput.metrics[{metric_name!r}] must be a jax.Array, got"
          f" {type(metric_val).__name__}."
      )


def _wrap_policy_loss_fn(
    loss_fn: algorithm_config.PolicyLossFn,
) -> Callable[..., sft_utils.LossOutput]:
  """Adapts a custom `PolicyLossFn` to trainer `LossOutput`."""

  def _adapted_loss_fn(
      model: nnx.Module,
      train_example: rl_common.TrainExample,
      algo_config: algorithm_config.AlgorithmConfig,
      pad_id: int,
      eos_id: int,
      **kwargs: Any,
  ) -> sft_utils.LossOutput:
    graphdef, state = nnx.split(model)
    temperature = (
        1.0
        if algo_config.temperature is None
        else float(algo_config.temperature)
    )
    per_token_logps, token_entropy = cast(
        tuple[jax.Array, jax.Array],
        rl_common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens=train_example.prompt_ids,
            completion_tokens=train_example.completion_ids,
            pad_id=pad_id,
            eos_id=eos_id,
            stop_gradient=False,
            return_entropy=True,
            segment_ids=train_example.segment_ids,
            segment_positions=train_example.segment_positions,
            temperature=temperature,
            chunk_size=kwargs.get("compute_logps_chunk_size", 0),
            routed_experts=train_example.routed_experts,
            token_mask=algo_core.explicit_token_mask(train_example),
        ),
    )
    per_token_logps = jnp.astype(per_token_logps, jnp.float32)
    completion_mask = jnp.asarray(train_example.completion_mask)
    advantages = jnp.astype(train_example.advantages, jnp.float32)
    segment_ids = (
        None
        if train_example.segment_ids is None
        else jnp.asarray(train_example.segment_ids)
    )
    old_per_token_logps = (
        None
        if train_example.old_per_token_logps is None
        else jnp.asarray(train_example.old_per_token_logps)
    )
    ref_per_token_logps = (
        None
        if train_example.ref_per_token_logps is None
        else jnp.asarray(train_example.ref_per_token_logps)
    )
    sampler_is_weights = (
        None
        if train_example.sampler_is_weights is None
        else jnp.asarray(train_example.sampler_is_weights)
    )
    out = loss_fn(
        algorithm_config.PolicyLossInputs(
            per_token_logps=per_token_logps,
            completion_mask=completion_mask,
            advantages=advantages,
            old_per_token_logps=old_per_token_logps,
            ref_per_token_logps=ref_per_token_logps,
            sampler_is_weights=sampler_is_weights,
            segment_ids=segment_ids,
            num_segments=train_example.num_segments,
            sampler_agreement_applied=bool(
                train_example.sampler_agreement_applied
            ),
        ),
        algo_config,
    )
    token_denom = (
        out.token_denom
        if out.token_denom is not None
        else jnp.sum(completion_mask)
    )
    loss_agg_mode = (
        algo_config.loss_agg_mode
        if isinstance(algo_config, algorithm_config.GRPOConfig)
        else "sequence-mean-token-mean"
    )
    entropy = rl_common.aggregate_loss(
        jnp.where(completion_mask > 0, token_entropy, 0.0),
        completion_mask,
        loss_agg_mode,
        segment_ids=segment_ids,
        num_segments=train_example.num_segments,
    )
    aux_metrics: dict[str, jax.Array | sft_utils.WeightedMetric] = {
        k: sft_utils.WeightedMetric(v, token_denom, min_denom=1.0)
        for k, v in out.metrics.items()
    }
    aux_metrics.setdefault("entropy", entropy)
    return sft_utils.LossOutput(
        primary_loss=sft_utils.WeightedMetric(
            out.loss_sum, out.denominator, min_denom=1.0
        ),
        aux_metrics=aux_metrics,
    )

  return _adapted_loss_fn


def _compute_per_token_logps(
    model: nnx.Module,
    payload: datatypes.LogprobsScoringPayload,
    *,
    chunk_size: int,
) -> jax.Array:
  """Computes per-token log-probabilities on the read-only model copy.

  Args:
    model: The NNX Module instance to score with.
    payload: The `LogprobsScoringPayload` micro-batch containing prompt,
      completion, static scoring parameters (`pad_id`, `eos_id`, `temperature`),
      and optional packing/routing arrays.
    chunk_size: Sequence chunk size for computing log-probabilities (0 computes
      all at once).

  Returns:
    A JAX Array containing the computed per-token log-probabilities.
  """
  graphdef, state = nnx.split(model)
  logps = rl_common.compute_per_token_logps(
      graphdef,
      state,
      prompt_tokens=jnp.asarray(payload.prompt_ids),
      completion_tokens=jnp.asarray(payload.completion_ids),
      pad_id=payload.pad_id,
      eos_id=payload.eos_id,
      stop_gradient=True,
      return_entropy=False,
      segment_ids=(
          None
          if payload.segment_ids is None
          else jnp.asarray(payload.segment_ids)
      ),
      segment_positions=(
          None
          if payload.segment_positions is None
          else jnp.asarray(payload.segment_positions)
      ),
      temperature=payload.temperature,
      chunk_size=chunk_size,
      routed_experts=(
          None
          if payload.routed_experts is None
          else jnp.asarray(payload.routed_experts)
      ),
      token_mask=(
          None
          if payload.token_mask is None
          else jnp.asarray(payload.token_mask)
      ),
  )
  return cast(jax.Array, logps)


class TrainerWorker(abstract_worker.Worker):
  """Worker wrapper for a Trainer.

  The TrainerWorker owns an AbstractTrainer and orchestrates its initialization,
  compilation, and execution. It exposes the trainer's API so it can be called
  by an orchestrator (either locally or via RPC).
  """

  def __init__(
      self,
      trainer_factory: Callable[[], abstract_trainer.AbstractTrainer],
      *,
      worker_id: str = "trainer_worker",
      logps_chunk_size: int = 0,
      logps_micro_batch_size: int | None = None,
      execution_context: Any = None,
      otel_meter_provider: otel_api_types.MeterProvider | None = None,
      otel_logger_provider: otel_logs_types.LoggerProvider | None = None,
      idle_clock: Callable[[], float] | None = None,
      allocated_chips: int | None = None,
  ):
    """Initializes the TrainerWorker.

    Args:
      trainer_factory: A callable that returns an instantiated AbstractTrainer.
      worker_id: Unique identifier for this worker.
      execution_context: Optional context manager or zero-arg callable returning
        a context manager (e.g., a JAX Mesh) to enter during trainer
        initialization and worker method execution.
      logps_chunk_size: Optionally chunk the vocab (final-logits) computation.
      logps_micro_batch_size: Row chunk size for `per_token_logps`. If `None`,
        the whole request is scored in one forward.
      otel_meter_provider: Optional OpenTelemetry MeterProvider override for
        testing; defaults to the global MeterProvider when None.
      otel_logger_provider: Optional OpenTelemetry LoggerProvider override for
        testing; defaults to the global LoggerProvider when None.
      idle_clock: Optional monotonic clock override for device idle tracking in
        tests.
      allocated_chips: Optional physical chip count from `ProcessContext`, used
        to compute hardware peak bf16 TFLOP/s for MFU telemetry.
    """
    self._execution_context = execution_context
    self._trainer_factory = trainer_factory
    self._trainer: abstract_trainer.AbstractTrainer | None = None
    self._pending_loss_fn: tuple[Callable[..., Any], bool] | None = None
    self._pending_gen_model_input_fn: Callable[[Any], dict[str, Any]] | None = (
        None
    )
    self._logps_chunk_size = logps_chunk_size
    self._logps_micro_batch_size = logps_micro_batch_size
    self._is_running = False
    self._worker_id = worker_id
    self._allocated_chips = allocated_chips
    self._state = WorkerState.PENDING
    self._last_error: str | None = None
    # Set when `stop()` failed to close the trainer; later stops re-raise it.
    self._stop_error: str | None = None
    self._otel = otel_metrics.TrainerWorkerOtelMetrics(
        worker_id=worker_id,
        meter_provider=otel_meter_provider,
        **(dict(idle_clock=idle_clock) if idle_clock is not None else {}),
    )
    self._events = worker_otel_events.TrainerEventLogger(
        worker_id=worker_id,
        idle_tracker=self._otel.idle_tracker,
        logger_provider=otel_logger_provider,
    )
    # Keeps `release_weight_sync`, which runs on its own thread, apart from
    # the trainer calls that own the same staging: prepare and close.
    self._weight_sync_lock = threading.Lock()

  def _policy_version(self) -> int:
    trainer = self._trainer
    if trainer is None:
      return 0
    return int(getattr(trainer, "policy_version", 0))

  def _response(self, **metadata: Any) -> datatypes.Response:
    return datatypes.Response(
        metadata={
            "worker_id": self._worker_id,
            "state": self.state.value,
            "policy_version": self._policy_version(),
            **metadata,
        }
    )

  def _ensure_ready(self) -> abstract_trainer.AbstractTrainer:
    if self.state == WorkerState.PENDING:
      self.initialize()
    if self.state != WorkerState.READY or self._trainer is None:
      raise RuntimeError(f"TrainerWorker is not ready: {self.state.value}.")
    return self._trainer

  @abstract_worker.offload_to_thread
  def initialize(self) -> datatypes.Response:
    """Initializes the worker and the underlying trainer."""
    if self.state == WorkerState.READY:
      return self._response(initialized=True, ready=True)
    self.state = WorkerState.INITIALIZING
    try:
      if self._trainer is None:
        with self.execution_context():
          trainer = self._trainer_factory()
          trainer.with_fwd_only_fn(
              functools.partial(
                  _compute_per_token_logps, chunk_size=self._logps_chunk_size
              )
          )
          if self._pending_loss_fn is not None:
            trainer.with_loss_fn(*self._pending_loss_fn)
            self._pending_loss_fn = None
          if self._pending_gen_model_input_fn is not None:
            trainer.with_gen_model_input_fn(self._pending_gen_model_input_fn)
            self._pending_gen_model_input_fn = None
          self._trainer = trainer
      self._otel.configure_mfu(flops_model=None, peak_bf16_tflops=None)
      if isinstance(self._trainer, flops_spec.SupportsFlopsSpec):
        try:
          spec = flops_spec.ModelFlopsSpec.from_like(self._trainer.flops_spec())
          self._otel.configure_mfu(
              flops_model=spec,
              peak_bf16_tflops=topology.total_peak_bf16_tflops(
                  jax.devices(), allocated_chips=self._allocated_chips
              ),
          )
        except Exception:  # pylint: disable=broad-exception-caught
          logging.warning(
              "[%s] Failed to configure MFU telemetry; disabling.",
              self._worker_id,
              exc_info=True,
          )
      self._last_error = None
      self._otel.reset_idle()
      return self._response(initialized=True)
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise
    finally:
      if self.state == WorkerState.INITIALIZING:
        self.state = WorkerState.READY

  @abstract_worker.offload_to_thread
  def compile(self, dummy_data: Any = None) -> datatypes.Response:
    """Triggers JIT compilation using the provided dummy_data."""
    trainer = self._ensure_ready()
    self.state = WorkerState.COMPILING
    logging.info(
        "[%s] Starting trainer compilation (trainer=%s, has_dummy_data=%s)...",
        self._worker_id,
        type(trainer).__name__,
        dummy_data is not None,
    )
    t0 = time.perf_counter()
    try:
      with self._otel.track_rpc():
        dummy_data = abstract_trainer.resolve_dummy_routed_experts(
            trainer, dummy_data
        )
        trainer.compile(dummy_data)
      self._otel.reset_idle()
      logging.info(
          "[%s] Finished trainer compilation in %.2fs.",
          self._worker_id,
          time.perf_counter() - t0,
      )
      return self._response(compiled=True)
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise
    finally:
      if self.state == WorkerState.COMPILING:
        self.state = WorkerState.READY

  @abstract_worker.offload_to_thread
  def start(self) -> datatypes.Response:
    """Starts the worker's main loop."""
    self._ensure_ready()
    self._is_running = True
    return self._response(started=True)

  @abstract_worker.offload_to_thread
  def stop(self, *, abort: bool = False) -> datatypes.Response:
    """Gracefully stops the worker, closing the trainer at most once.

    If closing the trainer fails, the worker still ends up `STOPPED` so that
    teardown never re-runs a partially failed close. The failure is kept instead
    of dropped: it is recorded as the worker's last error, escalated to an abort
    for the `set_on_stop` callback, and re-raised by every later `stop()` call,
    so local node teardown still exits non-zero.

    Args:
      abort: Whether the stop is part of an abnormal cluster teardown; see
        `Worker.stop`.

    Returns:
      A response with `stopped=True` and the requested `abort` flag, plus
      `already_stopped=True` if the worker was already stopped.

    Raises:
      RuntimeError: If an earlier `stop()` failed to close the trainer.
    """
    try:
      if self.state == WorkerState.STOPPED:
        if self._stop_error is not None:
          raise RuntimeError(
              f"TrainerWorker {self._worker_id!r} failed to stop cleanly"
              f" earlier: {self._stop_error}"
          )
        return self._response(
            stopped=True, already_stopped=True, abort=bool(abort)
        )
      self._is_running = False
      if self.state == WorkerState.READY:
        self.state = WorkerState.DRAINING
      try:
        if self._trainer is not None:
          with self._weight_sync_lock:
            self._trainer.close()
      except Exception as exc:
        self._stop_error = self._last_error = str(exc)
        abort = True
        raise
      finally:
        self._otel.close(wait=not abort)
        self.state = WorkerState.STOPPED
      return self._response(stopped=True, abort=bool(abort))
    finally:
      self._notify_stopped(abort)

  def info(self) -> datatypes.WorkerInfo:
    trainer = self._trainer
    return datatypes.WorkerInfo(
        worker_id=self._worker_id,
        instance_id=self.instance_id,
        roles=frozenset({"trainer", "weight_sync"}),
        resources={
            "trainer": (
                type(trainer).__name__
                if trainer is not None
                else "UninitializedTrainer"
            ),
            "policy_version": self._policy_version(),
        },
    )

  def heartbeat(self) -> datatypes.HealthReport:
    return datatypes.HealthReport(
        state=self.state,
        policy_version=self._policy_version(),
        last_error=self._last_error,
    )

  def _install_loss_fn(
      self,
      loss_fn: Callable[..., Any],
      *,
      has_aux: bool,
      gen_model_input_fn: Callable[[Any], dict[str, Any]] | None = None,
  ) -> None:
    """Applies chunking and installs the resolved loss (and optional adapter)."""
    if self._logps_chunk_size and self._logps_chunk_size > 0:
      loss_fn = functools.partial(
          loss_fn, compute_logps_chunk_size=self._logps_chunk_size
      )
    if self._trainer is None:
      self._pending_loss_fn = (loss_fn, has_aux)
      if gen_model_input_fn is not None:
        self._pending_gen_model_input_fn = gen_model_input_fn
    else:
      self._trainer.with_loss_fn(loss_fn, has_aux)
      if gen_model_input_fn is not None:
        self._trainer.with_gen_model_input_fn(gen_model_input_fn)

  @abstract_worker.offload_to_thread
  def configure(
      self,
      algo_config: algorithm_config.AlgorithmConfig,
      *,
      loss_fn: str | Callable[..., Any] | None = None,
      role: datatypes.Role = datatypes.Role.ACTOR,
      pad_id: int = 0,
      eos_id: int = 0,
  ) -> datatypes.Response:
    """Configures RL algorithm loss and model-input adapter from `algo_config`.

    Resolves built-in registered loss names and constructs the matching
    `gen_model_input_fn` locally on the trainer worker, or validates a custom
    `PolicyLossFn` via a minimal CPU dry-run before installing it.

    Args:
      algo_config: Algorithm configuration for loss resolution and input
        adaptation.
      loss_fn: Registered loss name (`str`), `PolicyLossFn`, or `None`
        to use `algo_config.policy_loss_fn` (or `value_loss_fn` for `CRITIC`).
      role: Trainer role (`Role.ACTOR` or `Role.CRITIC`).
      pad_id: Pad token ID forwarded to the model-input builder.
      eos_id: End-of-sequence token ID forwarded to the model-input builder.

    Returns:
      A response confirming the trainer worker was configured.
    """
    # TODO(yangmu): Move pad_id and eos_id onto RLTrainerPayload (as static
    # fields, matching LogprobsScoringPayload) so configure() only carries
    # algorithm/loss configuration and payloads stay self-describing.
    if not isinstance(algo_config, algorithm_config.AlgorithmConfig):
      raise TypeError(
          "TrainerWorker.configure requires AlgorithmConfig, got"
          f" {type(algo_config).__name__}."
      )

    if role == datatypes.Role.CRITIC:
      if not isinstance(algo_config, algorithm_config.PPOConfig):
        raise ValueError(
            "Configuring a CRITIC trainer worker requires a PPOConfig"
            f" (with value_loss_fn), got {type(algo_config).__name__}."
        )
      effective_loss_fn = (
          algo_config.value_loss_fn if loss_fn is None else loss_fn
      )
      if isinstance(effective_loss_fn, str):
        resolved_fn = function_registry.get_value_loss_fn(effective_loss_fn)
      elif callable(effective_loss_fn):
        resolved_fn = effective_loss_fn
      else:
        raise TypeError(
            "CRITIC loss_fn must be a str or callable, got"
            f" {type(effective_loss_fn).__name__}."
        )
      gen_fn = algo_core.build_critic_model_input_fn(
          algo_config, pad_id=pad_id, eos_id=eos_id
      )
    elif role == datatypes.Role.ACTOR:
      effective_loss_fn = (
          algo_config.policy_loss_fn if loss_fn is None else loss_fn
      )
      if isinstance(effective_loss_fn, str):
        resolved_fn = function_registry.get_policy_loss_fn(effective_loss_fn)
      elif callable(effective_loss_fn):
        if isinstance(effective_loss_fn, algorithm_config.PolicyLossPlugin):
          effective_loss_fn.validate(algo_config)
        _validate_policy_loss_fn(effective_loss_fn, algo_config)
        resolved_fn = _wrap_policy_loss_fn(effective_loss_fn)
      else:
        raise TypeError(
            "ACTOR loss_fn must be a str or PolicyLossFn callable, got"
            f" {type(effective_loss_fn).__name__}."
        )
      gen_fn = algo_core.build_gen_model_input_fn(
          algo_config, pad_id=pad_id, eos_id=eos_id
      )
    else:
      raise ValueError(f"Unsupported role for configure: {role!r}")

    self._install_loss_fn(resolved_fn, has_aux=True, gen_model_input_fn=gen_fn)
    return self._response(configured=True)

  @abstract_worker.offload_to_thread
  def with_loss_fn(
      self, loss_fn: Callable[..., Any], has_aux: bool = False
  ) -> datatypes.Response:
    """Sets the loss function used by `fwd_bwd` (and evaluation).

    When the worker was built with a positive `logps_chunk_size`, it is bound
    into the loss as `compute_logps_chunk_size` (as the agentic GRPO learner
    does), so the training loss chunks the final-logits computation the same
    way `per_token_logps` does. A value supplied per call by
    `gen_model_input_fn` still takes precedence.

    Args:
      loss_fn: The loss function; must accept `compute_logps_chunk_size` as a
        keyword argument (or `**kwargs`) when chunking is enabled.
      has_aux: Whether `loss_fn` returns auxiliary outputs.

    Returns:
      A response confirming the loss function was configured.
    """
    self._install_loss_fn(loss_fn, has_aux=has_aux)
    return self._response(loss_fn_configured=True)

  @abstract_worker.offload_to_thread
  def with_gen_model_input_fn(
      self, gen_model_input_fn: Callable[[Any], dict[str, Any]]
  ) -> datatypes.Response:
    """Sets the last-mile adapter mapping a payload to the loss fn's kwargs."""
    if self._trainer is None:
      self._pending_gen_model_input_fn = gen_model_input_fn
    else:
      self._trainer.with_gen_model_input_fn(gen_model_input_fn)
    return self._response(gen_model_input_fn_configured=True)

  @abstract_worker.offload_to_thread
  def set_target_metadata(
      self, metadata: datatypes.WeightSyncTargetMetadata
  ) -> datatypes.Response:
    """Stores rollout target metadata for trainer-side weight conversion."""
    if not isinstance(metadata, datatypes.WeightSyncTargetMetadata):
      raise TypeError(
          "Expected metadata to be a WeightSyncTargetMetadata, got"
          f" {type(metadata).__name__}."
      )
    trainer = self._ensure_ready()
    # TODO(lancewang): Drop supports_hf_mapping once
    # MaxTextTrainingEngine.set_target_metadata rejects hf_manifest.
    if metadata.hf_manifest is not None and not getattr(
        trainer, "supports_hf_mapping", False
    ):
      raise NotImplementedError(
          f"{type(trainer).__name__} does not support HF-manifest weight"
          " conversion (supports_hf_mapping is not True)."
      )
    trainer.set_target_metadata(metadata)
    return self._response(target_metadata_configured=True)

  @abstract_worker.offload_to_thread
  def set_target_state(self, target_state: Any) -> datatypes.Response:
    """DEPRECATED: Migrate to `set_target_metadata`.

    Stores rollout target_state so trainer-side weight sync can convert.
    Planned for removal in the next release.
    TODO(lancewang): Remove `set_target_state` after migrating remaining
    callers to `set_target_metadata`.
    """
    self._ensure_ready().set_target_state(target_state)
    return self._response(target_state_configured=True)

  @abstract_worker.offload_to_thread
  def set_rollout_mesh_shapes(
      self,
      mesh_shapes: Mapping[str, Sequence[int]] | None,
      *,
      replicate_max_bytes: int | None = None,
  ) -> datatypes.Response:
    """Configures rollout weight mesh shapes for trainer-side ICI alignment."""
    if replicate_max_bytes is not None and (
        isinstance(replicate_max_bytes, bool)
        or not isinstance(replicate_max_bytes, int)
        or replicate_max_bytes < 0
    ):
      raise ValueError(
          "replicate_max_bytes must be a non-negative int or None, got"
          f" {replicate_max_bytes!r}."
      )
    trainer = self._ensure_ready()
    if not isinstance(trainer, _RolloutMeshShapeAlignable):
      return self._response(rollout_mesh_shapes_configured=False)
    with self._weight_sync_lock:
      if replicate_max_bytes is not None:
        trainer.set_rollout_mesh_shapes(
            mesh_shapes, replicate_max_bytes=replicate_max_bytes
        )
      else:
        trainer.set_rollout_mesh_shapes(mesh_shapes)
    return self._response(rollout_mesh_shapes_configured=True)

  @abstract_worker.offload_to_thread
  def fwd_bwd(self, request: datatypes.TrainRequest) -> datatypes.Response:
    """Executes one forward/backward pass."""
    token_counts = otel_metrics.extract_payload_tokens(request.payload)
    num_sequences = (
        otel_metrics.extract_payload_num_sequences(request.payload)
        if token_counts is not None
        else 1
    )
    req_metadata = dict(request.metadata) if request.metadata else {}
    lineage_ctx = lineage.extract_lineage(req_metadata)
    trainer = self._ensure_ready()
    try:
      # `self._otel.track_rpc(phase="fwd_bwd")` records host dispatch duration
      # under `phase="fwd_bwd"` and asynchronously records the `DeviceWindow`
      # duration (from `max(RPC entry, previous device completion)` to
      # readiness, including host dispatch/compile when the device was idle)
      # under `phase="fwd_bwd_device"` on `DeviceIdleTracker`'s FIFO observer
      # thread alongside `self._events.track_async`.
      with (
          self._events.track_async(
              "fwd_bwd",
              lineage_ctx=lineage_ctx,
              attributes=(
                  {"request_id": request.request_id}
                  if self._events.enabled
                  else None
              ),
          ) as track_device,
          self._otel.track_rpc(
              phase="fwd_bwd", token_counts=token_counts
          ) as set_device_wait,
      ):
        token = trainer.fwd_bwd(request.payload)
        if token is not None:
          track_device(set_device_wait, token.block_until_ready)
      if token_counts is not None:
        self._otel.record_batch_flops(
            valid_tokens=token_counts[0],
            num_sequences=num_sequences,
            op="fwd_bwd",
        )
      self._last_error = None
      resp = self._response(queued=True, **req_metadata)
      resp.request_id = request.request_id
      return resp
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise

  @abstract_worker.offload_to_thread
  def update(self) -> tuple[int, datatypes.MetricsBuffer]:
    """Applies the accumulated (mean) gradients and returns `(train_step, metrics)`."""
    trainer = self._ensure_ready()
    done_attrs: dict[str, Any] | None = {} if self._events.enabled else None
    try:
      with self._events.track("optimizer_step", done_attrs=done_attrs):
        with self._otel.track_rpc(phase="optimizer_step"):
          train_step = trainer.update()
          if done_attrs is not None:
            done_attrs["train_step"] = int(train_step)
          raw_metrics = trainer.get_metrics()
        # Keep `complete_step_and_flush_waits()` outside `track_rpc()` so RPC
        # metrics stay unpolluted, but inside `self._events.track()` so
        # `sync_window()` reuses this single observer flush barrier.
        data_waits = self._otel.complete_step_and_flush_waits()
      metrics = _as_metrics_buffer(
          raw_metrics, microbatch_data_waits=data_waits
      )
      self._last_error = None
      return train_step, metrics
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise

  @abstract_worker.offload_to_thread
  def eval_step(self, request: datatypes.TrainRequest) -> datatypes.Response:
    """Executes one evaluation micro-batch step on the given payload.

    `run_eval` is the canonical step-boundary evaluation RPC (draining
    `eval_context` before marking the device busy until now); standalone
    `eval_step`
    marks host dispatch completion.
    """
    trainer = self._ensure_ready()
    req_metadata = dict(request.metadata) if request.metadata else {}
    try:
      with self._otel.track_rpc(phase="eval_step"):
        trainer.eval_step(request.payload)
      self._last_error = None
      resp = self._response(evaluated=True, **req_metadata)
      resp.request_id = request.request_id
      return resp
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise

  @abstract_worker.offload_to_thread
  def run_eval(self, eval_ds: Any) -> datatypes.Response:
    """Runs an explicit evaluation phase over eval micro-batches."""
    trainer = self._ensure_ready()
    if eval_ds is None:
      return self._response(evaluated=True, eval_batches=0)
    try:
      run_eval = getattr(trainer, "run_eval", None)
      if callable(run_eval):
        with self._otel.track_rpc():
          run_eval(eval_ds)
        self._last_error = None
        return self._response(evaluated=True)

      eval_context = getattr(trainer, "eval_context", None)
      context = (
          cast(ContextManager[Any], eval_context())
          if callable(eval_context)
          else contextlib.nullcontext()
      )
      eval_batches = 0
      with context:
        for payload in eval_ds:
          with self._otel.track_rpc(phase="eval_step"):
            trainer.eval_step(payload)
          eval_batches += 1
      self._last_error = None
      return self._response(evaluated=True, eval_batches=eval_batches)
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise

  def _logps_event_attrs(
      self, items: datatypes.LogprobsRequest, batch_size: int
  ) -> dict[str, Any] | None:
    """Builds `per_token_logps` event attributes only when logging is active."""
    if not self._events.enabled:
      return None
    return {
        "request_id": items.request_id,
        "model_role": items.model_role,
        "batch_size": int(batch_size),
    }

  @abstract_worker.offload_to_thread
  def per_token_logps(
      self, items: datatypes.LogprobsRequest, **kwargs: Any
  ) -> datatypes.LogprobsResponse:
    """Scores per-token log-probs for a padded request under live weights.

    Read-only: unlike the frozen reference scorer this uses the trainer's
    current (actor) parameters, but it must not mutate trainer state. Accepts a
    ``LogprobsRequest`` composed by the orchestrator; the actor path sets
    ``pad_id``/``eos_id`` (and any packing fields) explicitly.

    Args:
      items: The log-probabilities request payload containing token sequences.
      **kwargs: Unused keyword arguments accepted for forwarding parity.

    Returns:
      A LogprobsResponse containing per-token log-probabilities and model
      version.
    """
    del kwargs  # Accepted for engine-forwarding parity; unused.
    trainer = self._ensure_ready()
    if items.pad_id is None or items.eos_id is None:
      raise ValueError(
          "TrainerWorker.per_token_logps requires pad_id and eos_id to be set "
          "on the LogprobsRequest; the actor scoring path must compose them."
      )
    lineage_ctx = lineage.extract_lineage(items.metadata)
    try:
      prompt = np.asarray(items.prompt_tokens, dtype=np.int32)
      completion = np.asarray(items.completion_tokens, dtype=np.int32)
      batch_size = prompt.shape[0]
      if batch_size == 0:
        raise ValueError("per_token_logps requires a non-empty batch.")
      temperature = (
          1.0 if items.temperature is None else float(items.temperature)
      )
      seg_ids = (
          None
          if items.segment_ids is None
          else np.asarray(items.segment_ids, dtype=np.int32)
      )
      seg_pos = (
          None
          if items.segment_positions is None
          else np.asarray(items.segment_positions, dtype=np.int32)
      )
      if items.routed_experts is None:
        routed = None
      else:
        routed_raw = np.asarray(items.routed_experts)
        routed_enc = packing.routed_experts_encoding(routed_raw, batched=True)
        routed = (
            routed_raw
            if routed_enc in ("uint8", "uint10")
            else np.asarray(routed_raw, dtype=np.int16)
        )
      if items.token_mask is None:
        token_mask = None
      else:
        if seg_ids is not None or seg_pos is not None:
          raise ValueError(
              "Use packed segment metadata or token_mask, not both."
          )
        token_mask = np.asarray(items.token_mask, dtype=np.bool_)
        expected_shape = (batch_size, prompt.shape[1] + completion.shape[1])
        if token_mask.shape != expected_shape:
          raise ValueError(
              f"token_mask shape {token_mask.shape} does not match expected"
              f" shape {expected_shape}."
          )
      with (
          self._events.track(
              "per_token_logps",
              lineage_ctx=lineage_ctx,
              attributes=self._logps_event_attrs(items, batch_size),
          ),
          self._otel.track_rpc(phase="per_token_logps"),
      ):
        micro_batch_size = self._logps_micro_batch_size or batch_size
        outs = []
        for start in range(0, batch_size, micro_batch_size):
          sl = slice(start, start + micro_batch_size)
          payload = datatypes.LogprobsScoringPayload(
              prompt_ids=prompt[sl],
              completion_ids=completion[sl],
              pad_id=int(items.pad_id),
              eos_id=int(items.eos_id),
              temperature=temperature,
              segment_ids=None if seg_ids is None else seg_ids[sl],
              segment_positions=None if seg_pos is None else seg_pos[sl],
              routed_experts=None if routed is None else routed[sl],
              token_mask=None if token_mask is None else token_mask[sl],
          )
          outs.append(trainer.fwd_only(payload))
        result = np.asarray(jnp.concatenate(outs, axis=0), dtype=np.float32)
      self._otel.record_logps_flops(
          prompt,
          completion,
          seg_ids,
          token_mask=token_mask,
          pad_id=int(items.pad_id),
      )
      self._last_error = None
      return datatypes.LogprobsResponse(
          request_id=items.request_id,
          per_token_logps=result,
          model_version=self._policy_version(),
      )
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise

  @staticmethod
  def _checkpoint_step_attrs(
      *,
      step: int | np.integer | None = None,
      metadata: Any = None,
  ) -> dict[str, int] | None:
    """Extracts a validated integer `step` event attribute, or None."""
    resolved_step = (
        metadata.get("step")
        if step is None and isinstance(metadata, Mapping)
        else step
    )
    if isinstance(resolved_step, (int, np.integer)) and not isinstance(
        resolved_step, bool
    ):
      return {"step": int(resolved_step)}
    return None

  @contextlib.contextmanager
  def _track_checkpoint(
      self,
      phase: str,
      *,
      step: int | None = None,
      metadata: Any = None,
  ) -> Iterator[Callable[[Any], Any]]:
    """Tracks checkpoint RPC latency and OTel events with step attributes."""
    done_attrs: dict[str, int] = {}

    def _record_restored(restored: Any) -> Any:
      if attrs := self._checkpoint_step_attrs(metadata=restored):
        done_attrs.update(attrs)
      return restored

    with (
        self._events.track(
            phase,
            attributes=self._checkpoint_step_attrs(
                step=step, metadata=metadata
            ),
            done_attrs=done_attrs,
        ),
        self._otel.track_rpc(phase=phase),
    ):
      yield _record_restored

  @abstract_worker.offload_to_thread
  def save_checkpoint(
      self,
      metadata: Any = None,
      *,
      step: int | None = None,
      force: bool = False,
  ) -> datatypes.Response:
    """Force the trainer to serialize its state (model + optimizer)."""
    trainer = self._ensure_ready()
    try:
      with self._track_checkpoint(
          "checkpoint_save", step=step, metadata=metadata
      ):
        trainer.save_checkpoint(metadata, step=step, force=force)
      self._last_error = None
      return self._response(checkpoint_saved=True)
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise

  @abstract_worker.offload_to_thread
  def restore_checkpoint(self, step: int | None = None) -> Any:
    """Restore state from a checkpoint and return the metadata pytree."""
    trainer = self._ensure_ready()
    # Flip to `warmup` before loading the checkpoint so restart restore work
    # matches Step-0 cold start (tradeoff: a failed restore still enters
    # `warmup` until the next completed step).
    self._otel.reset_idle(enter_warmup=True)
    with self._track_checkpoint("checkpoint_restore", step=step) as record:
      return record(trainer.restore_checkpoint(step=step))

  @abstract_worker.offload_to_thread
  def prepare_weight_sync(self, sync_request: Any = None) -> Any:
    """Stages weights for transfer and returns their metadata.

    The worker stays READY: staging is complete when this returns. Whether the
    trainer may take the next batch before the round ends is the caller's
    decision; it depends on the transport reading only the staged copy.
    """
    trainer = self._ensure_ready()
    try:
      with (
          self._weight_sync_lock,
          self._otel.track_rpc(weight_sync_direction="send"),
      ):
        metadata = trainer.prepare_weight_sync(sync_request=sync_request)
      # Staging occupied the trainer; `track_rpc` marks it busy on exit.
      # The release does not (`refresh_free_time=False`), so idle time while
      # the round is still open counts as data wait.
      self._last_error = None
      if metadata is not None:
        return metadata
      return self._response(weight_sync_ready=True)
    except Exception as exc:
      self._last_error = str(exc)
      self.state = WorkerState.ERROR
      raise

  async def release_weight_sync(self, sync_request: Any = None) -> Any:
    """Releases this round's staging.

    Runs on a thread of its own. On the event loop it would stall heartbeats
    for as long as the trainer takes to free its buffers; on the worker thread
    it would queue behind the trainer's `fwd_bwd` and hold the round open,
    which delays the rollouts' next version.
    """
    return await asyncio.to_thread(self._release_weight_sync, sync_request)

  def _release_weight_sync(self, sync_request: Any) -> Any:
    with self._weight_sync_lock:
      if self._trainer is None:
        return None
      # The trainer may be waiting for rollouts when the round closes; that
      # idle time must survive the release.
      with self._otel.track_rpc(
          weight_sync_direction="release", refresh_free_time=False
      ):
        return self._trainer.release_weight_sync(sync_request=sync_request)

  @abstract_worker.offload_to_thread
  def get_metrics(self) -> datatypes.MetricsBuffer:
    """Returns and clears the recently collected step metric records."""
    return _as_metrics_buffer(self._ensure_ready().get_metrics())
