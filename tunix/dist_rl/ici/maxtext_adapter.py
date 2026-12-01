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

"""MaxText trainer adapter for ICI weight synchronization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import time
from typing import Any, Protocol, runtime_checkable

from absl import logging
import jax
import jax.numpy as jnp
from tunix.dist_rl.ici import synchronizer as ici_synchronizer
from tunix.dist_rl.weight_sync import weight_sync
from tunix.utils import maxtext_utils


def _supports_legacy_maxtext_export(engine: Any) -> bool:
  """Returns whether `engine` is an upstream `MaxTextTrainingEngine`."""
  return (
      hasattr(engine, "train_step")
      and callable(getattr(engine, "restore_checkpoint", None))
      and callable(getattr(engine, "close", None))
      and callable(getattr(engine, "_get_trainable_params_state", None))
  )


def _export_rollout_weights_fallback(
    engine: Any, *, maxtext_config: Any = None
) -> Any:
  """Exports rollout-ready weights from upstream `MaxTextTrainingEngine`."""
  # TODO(tunix-dev): Upstream `export_rollout_weights()` and
  # `wait_for_pending_steps()` into MaxText so this fallback can be removed.
  # pylint: disable=protected-access
  params_state = engine._get_trainable_params_state()
  if getattr(engine, "_use_weight_converter", False):
    converter = engine._weight_converter
    if converter is None:
      raise RuntimeError(
          f"{type(engine).__name__} has _use_weight_converter=True but"
          " _weight_converter is None."
      )
    return converter.convert(params_state, target_state=engine._target_state)
  cfg = maxtext_config if maxtext_config is not None else engine._config
  # pylint: enable=protected-access
  rollout_dtype = jnp.dtype(
      getattr(cfg, "rollout_weight_dtype", None)
      or maxtext_utils.DEFAULT_ROLLOUT_WEIGHT_DTYPE
  )
  converted = jax.tree_util.tree_map(
      lambda x: (
          x.astype(rollout_dtype)
          if hasattr(x, "dtype")
          and jnp.issubdtype(x.dtype, jnp.floating)
          and x.dtype != rollout_dtype
          else x
      ),
      params_state,
  )
  if cfg.scan_layers:
    _, maxtext_engine, _ = maxtext_utils.maxtext_modules()
    converted = maxtext_engine.raiden_unscan.unscan_layers(
        converted,
        num_layers=cfg.num_decoder_layers,
        scan_axis=cfg.param_scan_axis,
        cycle_interval=cfg.inhomogeneous_layer_cycle_interval,
    )
  return converted


@runtime_checkable
class MaxTextIciEngine(Protocol):
  """Public MaxText engine contract required for ICI weight synchronization."""

  train_step: int

  def wait_for_pending_steps(self) -> None:
    """Blocks until all asynchronous training steps have completed."""

  def export_rollout_weights(self) -> Any:
    """Returns rollout-ready converted parameter arrays on device."""

  def restore_checkpoint(self, *args: Any, **kwargs: Any) -> Any:
    """Restores trainer state from a checkpoint."""

  def close(self) -> None:
    """Releases engine resources."""


class IciMaxTextTrainerAdapter:
  """Wraps a `MaxTextIciEngine` to serve weights over ICI.

  Delegates training, evaluation, checkpointing, and metric calls to the
  underlying engine via `__getattr__`, while providing `prepare_weight_sync`,
  `release_weight_sync`, `ici_check`, and `ici_transfer` so converted rollout
  weights stay on device and transfer via `IciSourceSynchronizer`.
  """

  def __init__(
      self,
      engine: MaxTextIciEngine,
      *,
      job_name: str,
      mesh: Any = None,
      maxtext_config: Any = None,
  ):
    """Initializes the adapter around `engine`.

    Args:
      engine: Underlying MaxText training engine implementing
        `MaxTextIciEngine`.
      job_name: Logical work-unit job name published to `IciHandler`.
      mesh: Optional explicit JAX mesh for the trainer engine.
      maxtext_config: Optional explicit MaxText config (retained for wiring
        symmetry with trainer factories).

    Raises:
      TypeError: If `engine` does not implement `MaxTextIciEngine` or has
        neither `with_fwd_only_fn` nor a callable `fwd_only`.
    """
    self._uses_protocol = isinstance(engine, MaxTextIciEngine)
    if not self._uses_protocol and not _supports_legacy_maxtext_export(engine):
      raise TypeError(
          f"{type(engine).__name__} must implement MaxTextIciEngine"
          " (wait_for_pending_steps, export_rollout_weights,"
          " restore_checkpoint, close)."
      )
    # TODO(tunix-dev): [legacy-maxtext-a2cf3bc8b] Remove once the TPU image's
    # MaxText provides with_fwd_only_fn.
    self._legacy_fwd_only = not hasattr(engine, "with_fwd_only_fn")
    has_fwd_only = callable(getattr(engine, "fwd_only", None))
    if self._legacy_fwd_only and not has_fwd_only:
      raise TypeError(
          f"{type(engine).__name__} has neither with_fwd_only_fn nor a"
          " callable fwd_only."
      )
    self._engine: Any = engine
    self._job_name = job_name
    self._mesh = mesh
    self._maxtext_config = maxtext_config
    self._ici_sync: ici_synchronizer.IciSourceSynchronizer | None = None
    self._last_staged_step: int | None = None
    self._staged_metadata: list[weight_sync.WorkUnitMetadata] | None = None

  def __getattr__(self, name: str) -> Any:
    return getattr(self._engine, name)

  def with_loss_fn(
      self, loss_fn: Any, /, has_aux: bool = False
  ) -> IciMaxTextTrainerAdapter:
    """Forwards `with_loss_fn` while keeping the adapter wrapper intact.

    Args:
      loss_fn: Loss callable registered on the wrapped engine.
      has_aux: Whether `loss_fn` returns auxiliary outputs.

    Returns:
      This adapter instance for fluent chaining.
    """
    self._engine.with_loss_fn(loss_fn, has_aux=has_aux)
    return self

  def with_gen_model_input_fn(
      self, gen_model_input_fn: Any, /
  ) -> IciMaxTextTrainerAdapter:
    """Forwards `with_gen_model_input_fn` while keeping the adapter intact.

    Args:
      gen_model_input_fn: Batch-preparation callable for the wrapped engine.

    Returns:
      This adapter instance for fluent chaining.
    """
    self._engine.with_gen_model_input_fn(gen_model_input_fn)
    return self

  def with_fwd_only_fn(self, fn: Any, /) -> IciMaxTextTrainerAdapter:
    """Forwards `with_fwd_only_fn` while keeping the adapter wrapper intact.

    Legacy MaxText engines without `with_fwd_only_fn` skip the registration;
    `fwd_only` then raises `NotImplementedError`.

    Args:
      fn: Forward-only callable registered on the wrapped engine.

    Returns:
      This adapter instance for fluent chaining.
    """
    if self._legacy_fwd_only:
      logging.warning(
          "%s predates with_fwd_only_fn; skipping registration. Per-token"
          " log-probs via fwd_only are unsupported on this MaxText.",
          type(self._engine).__name__,
      )
      return self
    self._engine.with_fwd_only_fn(fn)
    return self

  def fwd_only(self, payload: Any) -> Any:
    """Runs forward-only evaluation on the wrapped MaxText engine.

    Args:
      payload: Batch payload passed to the engine's `fwd_only`.

    Returns:
      Forward-only outputs from the wrapped engine.

    Raises:
      NotImplementedError: If the engine predates `with_fwd_only_fn`.
    """
    if self._legacy_fwd_only:
      raise NotImplementedError(
          f"{type(self._engine).__name__} predates with_fwd_only_fn, so it"
          " cannot compute trainer-side per-token log-probs. Use a MaxText"
          " image with with_fwd_only_fn (>= aee266d4), or a config that does"
          " not need them."
      )
    return self._engine.fwd_only(payload)

  def restore_checkpoint(self, *args: Any, **kwargs: Any) -> Any:
    """Restores a MaxText checkpoint and invalidates any staged ICI cache.

    Args:
      *args: Positional arguments forwarded to `engine.restore_checkpoint`.
      **kwargs: Keyword arguments forwarded to `engine.restore_checkpoint`.

    Returns:
      Return value from `engine.restore_checkpoint`.
    """
    self._invalidate_staged()
    return self._engine.restore_checkpoint(*args, **kwargs)

  def _invalidate_staged(
      self, *, sync_request: Any = None, collect_gc: bool = False
  ) -> None:
    self._last_staged_step = None
    self._staged_metadata = None
    if self._ici_sync is not None and self._ici_sync.bound:
      if sync_request is not None:
        logging.vlog(1, "ICI weight sync metrics: %s", self._ici_sync.metrics())
      self._ici_sync.release(sync_request)
      if collect_gc:
        gc.collect()

  def _ensure_sync(self) -> ici_synchronizer.IciSourceSynchronizer:
    if self._ici_sync is None:
      self._ici_sync = ici_synchronizer.IciSourceSynchronizer(
          job_name=self._job_name
      )
    return self._ici_sync

  def _can_reuse_staged(self, train_step: int) -> bool:
    return (
        self._ici_sync is not None
        and self._ici_sync.bound
        and self._staged_metadata is not None
        and self._last_staged_step == train_step
    )

  def _stage_params(
      self,
      sync: ici_synchronizer.IciSourceSynchronizer,
      *,
      train_step: int,
      started: float,
  ) -> list[weight_sync.WorkUnitMetadata]:
    """Waits for compute, exports rollout weights, binds `sync`, and logs."""
    t0 = time.monotonic()
    if self._uses_protocol:
      self._engine.wait_for_pending_steps()
    else:
      jax.block_until_ready(self._engine.state)
    wait_s = time.monotonic() - t0

    t1 = time.monotonic()
    if sync.bound:
      sync.release()
      gc.collect()
    purge_s = time.monotonic() - t1

    t2 = time.monotonic()
    if self._uses_protocol:
      converted_state = self._engine.export_rollout_weights()
    else:
      converted_state = _export_rollout_weights_fallback(
          self._engine, maxtext_config=self._maxtext_config
      )
    export_s = time.monotonic() - t2

    t3 = time.monotonic()
    sync.bind(converted_state)
    del converted_state
    bind_s = time.monotonic() - t3

    t4 = time.monotonic()
    try:
      metadata = [sync.work_unit_metadata()]
    except Exception:
      sync.release()
      raise
    metadata_s = time.monotonic() - t4
    if metadata[0].checksums is not None:
      summary = {
          k: metadata[0].checksums[k]
          for k in ("__tensor_count__", "__grand_total__")
          if k in metadata[0].checksums
      }
      logging.info("Source weights checksums: %s", summary)

    total_vars = sum(len(m.variables) for m in metadata)
    logging.info(
        "TRAINER_WEIGHT_SYNC_TIMING step=prepare_weight_sync train_step=%s"
        " transport=ici wait_s=%.3f purge_buffers_s=%.3f"
        " export_s=%.3f bind_s=%.3f metadata_s=%.3f"
        " total_s=%.3f work_units=%d variables=%d",
        train_step,
        wait_s,
        purge_s,
        export_s,
        bind_s,
        metadata_s,
        time.monotonic() - started,
        len(metadata),
        total_vars,
    )
    return metadata

  def prepare_weight_sync(
      self, *, sync_request: Any = None
  ) -> Sequence[weight_sync.WorkUnitMetadata]:
    """Exports rollout weights on device and binds them for ICI transfer.

    Args:
      sync_request: Unused coordinator sync request.

    Returns:
      Sequence of `WorkUnitMetadata` describing the staged weights.
    """
    del sync_request
    started = time.monotonic()
    train_step = self._engine.train_step
    staged = self._staged_metadata
    if self._can_reuse_staged(train_step) and staged is not None:
      total_vars = sum(len(m.variables) for m in staged)
      logging.info(
          "TRAINER_WEIGHT_SYNC_TIMING step=prepare_weight_sync train_step=%s"
          " transport=ici reused=True total_s=%.3f work_units=%d variables=%d",
          train_step,
          time.monotonic() - started,
          len(staged),
          total_vars,
      )
      return list(staged)

    with jax.profiler.TraceAnnotation("prepare_weight_sync_ici"):
      metadata = self._stage_params(
          self._ensure_sync(), train_step=train_step, started=started
      )

    self._last_staged_step = train_step
    self._staged_metadata = metadata
    return list(metadata)

  def ici_check(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validates this trainer's part of an ICI transfer plan.

    Args:
      request: Coordinator check payload containing `"plan"`.

    Returns:
      Process/world report dictionary from `IciSourceSynchronizer.check`.
    """
    # Phase 1 world discovery (`plan=None`) can arrive before
    # `prepare_weight_sync`, so create the synchronizer lazily here.
    return self._ensure_sync().check(request)

  def ici_transfer(self, request: Mapping[str, Any]) -> Mapping[str, float]:
    """Enters the ICI transfer collectives as a source or bystander.

    Args:
      request: Coordinator transfer payload containing `"plan"`.

    Returns:
      Timing and byte-count metrics from `IciSourceSynchronizer.transfer`.
    """
    return self._ensure_sync().transfer(request)

  def release_weight_sync(self, *, sync_request: Any = None) -> bool:
    """Drops converted weight references after the ICI transfer completes.

    Args:
      sync_request: Optional coordinator sync request.

    Returns:
      True once staged references have been released.
    """
    started = time.monotonic()
    self._invalidate_staged(sync_request=sync_request, collect_gc=True)
    logging.info(
        "TRAINER_WEIGHT_SYNC_TIMING step=release_weight_sync train_step=%s"
        " transport=ici total_s=%.3f",
        self._engine.train_step,
        time.monotonic() - started,
    )
    return True

  def close(self) -> None:
    """Releases ICI references and closes the wrapped MaxText engine."""
    self._last_staged_step = None
    self._staged_metadata = None
    try:
      if self._ici_sync is not None:
        self._ici_sync.close()
        self._ici_sync = None
    finally:
      self._engine.close()
