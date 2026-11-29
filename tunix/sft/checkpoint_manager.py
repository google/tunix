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

"""Checkpoint manager for PEFT."""

from collections.abc import Mapping, Sequence
import functools
import os
import time
from typing import Any

from absl import logging
from flax import nnx
from flax import traverse_util
import jax
import numpy as np
from orbax.checkpoint import pathways as ocp_pathways
from orbax.checkpoint import utils as ocp_utils
from orbax.checkpoint import v1 as ocp
from tunix.models import hf_mapping
from tunix.models import safetensors_saver
from tunix.sft import checkpoint_options
from tunix.utils import sharding_utils
from tunix.utils import subworld_checkpoint


def _mesh_devices(state: Any) -> list[jax.Device] | None:
  """Returns the devices of the first `NamedSharding` mesh in `state`."""
  for leaf in jax.tree_util.tree_leaves(state):
    sharding = getattr(leaf, 'sharding', None)
    if isinstance(sharding, jax.sharding.NamedSharding):
      return list(sharding.mesh.devices.flat)
  return None


def _convert_host_local_array(
    x: Any, *, mesh_devices: Sequence[jax.Device] | None = None
) -> Any:
  """Converts host-local arrays to global arrays replicated on `mesh_devices`.

  Args:
    x: PyTree leaf.
    mesh_devices: Target devices; all devices when None. Pass the model's
      devices so a shared multi-process JAX world never pulls in others.

  Returns:
    `x` as a replicated global array, or unchanged if already global.
  """
  devices = list(mesh_devices) if mesh_devices else jax.devices()
  if isinstance(x, jax.Array) and len(x.devices()) == 1 and len(devices) > 1:
    if x.shape and mesh_devices is None:
      try:
        return ocp_utils.fully_replicated_host_local_array_to_global_array(x)
      except ValueError:
        pass
    mesh = jax.sharding.Mesh(np.array(devices), axis_names=('x',))
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )
    # `np.asarray(x)` keeps the dtype (e.g. int32 step counts, bfloat16).
    return sharding_utils.place_array_on_target(
        np.asarray(x), replicated_sharding
    )
  return x


def _replicate_if_pspec_uses_unknown_mesh_axis(
    pspec: jax.sharding.PartitionSpec | None,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
) -> jax.sharding.PartitionSpec:
  if pspec is None:
    return jax.sharding.PartitionSpec()
  for axis_name in pspec:
    if axis_name is None:
      continue
    axis_names = axis_name if isinstance(axis_name, tuple) else (axis_name,)
    if any(name is not None and name not in mesh.shape for name in axis_names):
      return jax.sharding.PartitionSpec()
  return pspec


def _get_named_sharding(
    state: Any, mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh
) -> Any:
  partition_specs = nnx.get_partition_spec(state)
  return jax.tree_util.tree_map(
      lambda pspec: jax.sharding.NamedSharding(
          mesh, _replicate_if_pspec_uses_unknown_mesh_axis(pspec, mesh)
      ),
      partition_specs,
  )


def _fix_sharding(state: Any) -> Any:
  """Replicates scalar values in optimizer states that are SingleDeviceSharding.

  Scalar values in optimizer states like step and count is initialized as
  SingleDeviceSharding, which will fail if optimizer is sharded. To fix
  it, we will replicate the scalar values.

  Args:
    state: The optimizer state.

  Returns:
    The optimizer state with the scalar values replicated.
  """
  mesh = next(
      (
          x.sharding.mesh
          for x in jax.tree_util.tree_leaves(state)
          if getattr(x, 'sharding', None)
          and isinstance(x.sharding, jax.sharding.NamedSharding)
      ),
      None,
  )

  if mesh is None:
    logging.info(
        'Optimizer state contains no NamedSharding. Skipping sharding'
        ' replication.'
    )
    return state

  target_shardings = _get_named_sharding(state, mesh)
  return jax.tree_util.tree_map(
      lambda x, shd: jax.ShapeDtypeStruct(
          getattr(x, 'shape', ()),
          getattr(x, 'dtype', jax.numpy.asarray(x).dtype),
          sharding=shd,
      ),
      state,
      target_shardings,
  )


class CheckpointManager:
  """Checkpoint manager for PEFT."""

  def __init__(
      self,
      root_directory: str | None = None,
      options: checkpoint_options.CheckpointingOptions | None = None,
  ):
    """Initializes the checkpoint manager.

    Args:
      root_directory: The root directory for the checkpoint manager. If None,
        the checkpoint manager will be disabled.
      options: The options for the checkpoint manager.
    """
    self._root_directory: str | None = root_directory
    self._checkpointer: ocp.training.Checkpointer | None = None
    self._options = checkpoint_options.resolve_checkpointing_defaults(options)
    if root_directory:
      if subworld_checkpoint.is_subworld(self._options.active_processes):
        subworld_checkpoint.allow_subworld_root_directory_creation()
      self._checkpointer = ocp.training.Checkpointer(
          root_directory,
          context=self._context,
          save_decision_policy=self._options.save_decision_policy,  # pyrefly: ignore[bad-argument-type]
          preservation_policy=self._options.preservation_policy,  # pyrefly: ignore[bad-argument-type]
          step_name_format=self._options.step_name_format,
      )

  @functools.cached_property
  def _context(self) -> ocp.Context:
    """The orbax context applied to every checkpointer operation."""
    ctx = ocp.Context()
    if (
        self._options.async_options is not None
        and self._options.async_options.timeout_secs is not None
    ):
      ctx.asynchronous.timeout_secs = self._options.async_options.timeout_secs
    if self._options.device_host_concurrent_gb is not None:
      # Decimal GB (10**9 bytes): Orbax v0's `save_device_host_concurrent_gb`,
      # which MaxText's `checkpoint_storage_device_host_concurrent_gb` sets,
      # counts them the same way.
      ctx.memory.transfer_concurrent_bytes = (
          self._options.device_host_concurrent_gb * 10**9
      )

    # When using Pathways, the checkpoint manager only supports persistence
    # APIs now.
    # TODO: b/528053113 - Refactor the pathways check once internal pathways
    # properly enables persistence API.
    is_proxy_pathways = 'proxy' in os.getenv('JAX_PLATFORMS', '')
    # Pathways and Orbax take "1" or "0" (k8s.sh passes "0" when persistence
    # is off), so any other value, including "0", means no persistence.
    use_persistence = os.getenv('ENABLE_PATHWAYS_PERSISTENCE', '') == '1'

    if is_proxy_pathways and use_persistence:
      logging.info('Using persistence API for checkpointing with Pathways.')
    elif is_proxy_pathways:
      logging.warning(
          'Checkpointing without the persistence API, be aware of potential'
          ' OOM.'
      )

    ctx.pathways_options.checkpointing_impl = (
        ocp_pathways.CheckpointingImpl.from_options(
            use_persistence_array_handler=is_proxy_pathways and use_persistence
        )
    )
    if is_proxy_pathways:
      ctx.array.saving.use_ocdbt = False
      ctx.array.saving.use_zarr3 = False
    return subworld_checkpoint.configure_v1_context(
        ctx, self._options.active_processes
    )

  def _save_checkpointables(
      self,
      step: int,
      checkpointables: dict[str, Any],
      force: bool,
      custom_metadata: Mapping[str, Any] | None,
  ) -> bool:
    """Internal helper to dispatch and report whether a save happened."""
    if self._checkpointer is None:
      return False
    if self._options.enable_async_checkpointing:
      # `save_checkpointables_async` returns an `AsyncResponse` when a save is
      # initiated, or `None` when the save is skipped by the save policy.
      response = self._checkpointer.save_checkpointables_async(
          step,
          checkpointables,
          force=force,
          custom_metadata=custom_metadata,  # pyrefly: ignore[bad-argument-type]
      )
      return response is not None
    return self._checkpointer.save_checkpointables(
        step,
        checkpointables,
        force=force,
        custom_metadata=custom_metadata,  # pyrefly: ignore[bad-argument-type]
    )

  def latest_step(self) -> int | None:
    """Returns the latest step."""
    if self._checkpointer is None or self._checkpointer.latest is None:
      return None
    return self._checkpointer.latest.step

  def wait(self) -> None:
    """Blocks until pending saves are durable."""
    if self._checkpointer is not None:
      self._checkpointer.wait()

  def save(
      self,
      step: int,
      model: nnx.Module,
      optimizer: nnx.Optimizer | None = None,
      save_only_lora_params: bool = False,
      force: bool = False,
      custom_metadata: Mapping[str, Any] | None = None,
  ) -> bool:
    """Saves the params for the given step.

    Args:
      step: The step to save the params for.
      model: The model to save the params for.
      optimizer: The optimizer to save the params for. If None, the optimizer
        will not be saved.
      save_only_lora_params: Whether to save only the LoRA params.
      force: Whether to save the checkpoint regardless of the save decision
        policy.
      custom_metadata: Custom metadata to save with the checkpoint.

    Returns:
      Whether the checkpoint save operation was successful if synchronous,
      otherwise whether the save operation was initiated.
    """
    if self._checkpointer is None:
      return False
    if save_only_lora_params:
      params = nnx.state(model, nnx.LoRAParam)
    else:
      params = nnx.state(model)

    if optimizer is not None:
      optimizer_state = nnx.state(optimizer, nnx.optimizer.OptState)
      # Convert host-local arrays in state PyTree to global arrays. Only pass
      # explicit `mesh_devices` when checkpointing on a sub-world so full-world
      # SFT/RL/Pathways runs keep the fast Orbax `ocp_utils` conversion path.
      mesh_devices = None
      if subworld_checkpoint.is_subworld(self._options.active_processes):
        mesh_devices = _mesh_devices(params)
        if mesh_devices is None:
          active = self._options.active_processes
          assert active is not None
          mesh_devices = tuple(
              sorted(
                  (d for d in jax.devices() if d.process_index in active),
                  key=lambda d: (d.process_index, d.id),
              )
          )
      optimizer_state = jax.tree.map(
          functools.partial(
              _convert_host_local_array, mesh_devices=mesh_devices
          ),
          optimizer_state,
      )
      checkpointables = {
          'model_params': params,
          'optimizer_state': optimizer_state,
      }
    else:
      checkpointables = {
          'model_params': params,
      }

    return self._save_checkpointables(
        step, checkpointables, force, custom_metadata
    )

  def maybe_restore(
      self,
      model: nnx.Module,
      optimizer: nnx.Optimizer | None = None,
      step: int | None = None,
      restore_only_lora_params: bool = False,
  ) -> tuple[int, Any]:
    """Restores the params from the latest checkpoint if available and updates the model provided.

    Args:
      model: The model to restore the params for.
      optimizer: The optimizer to restore the params for. If None or if
        optimizer state is not found in the checkpoint, the optimizer will not
        be restored.
      step: The step to restore the params from. If None, the latest step will
        be used.
      restore_only_lora_params: Whether to restore only the LoRA params.

    Returns:
      A tuple (step, custom_metadata), where step is the step of the restored
      checkpoint or 0 if no checkpoint is available, and the custom_metadata.

    Raises:
      RuntimeError: If the checkpoint cannot be restored.
    """
    restore_start = time.time()
    if self._checkpointer is None:
      return 0, {}
    if step is None:
      step = self.latest_step()
      # If no checkpoint is available, return 0.
      if step is None:
        return 0, {}

    metadata = self._checkpointer.checkpointables_metadata(step)

    if restore_only_lora_params:
      model_params_state = nnx.state(model, nnx.LoRAParam)
      # Partial (LoRA) restore is the one path that overrides the persistent
      # context to enable partial loading.
      load_ctx = ocp.Context(self._context)
      load_ctx.pytree.loading.partial_load = True
    else:
      model_params_state = nnx.state(model)
      load_ctx = self._context
    abstract_checkpointables = {'model_params': model_params_state}

    if (
        optimizer is not None
        and metadata is not None
        and 'optimizer_state' in metadata.metadata
    ):
      optimizer_state = nnx.state(optimizer, nnx.optimizer.OptState)
      abstract_checkpointables['optimizer_state'] = _fix_sharding(
          optimizer_state
      )

    try:
      with load_ctx:
        restored_checkpointables = self._checkpointer.load_checkpointables(
            step,
            abstract_checkpointables,
        )
    except KeyError as e:
      if not restore_only_lora_params:
        raise ValueError(
            f'Failed to restore from step {step}. If this checkpoint only'
            ' contains LoRA parameters, please set'
            ' `restore_only_lora_params=True`.'
        ) from e
      raise e

    if optimizer is not None and 'optimizer_state' in restored_checkpointables:
      nnx.update(optimizer, restored_checkpointables['optimizer_state'])

    # Update the model state with params from the restored checkpoint.
    nnx.update(model, restored_checkpointables['model_params'])
    logging.info(
        'Restored params from step: %d in %.3f seconds',
        step,
        time.time() - restore_start,
    )
    custom_metadata = metadata.custom_metadata if metadata else {}
    return step, custom_metadata

  def close(self) -> None:
    """Closes the checkpoint manager."""
    if self._checkpointer is None:
      return
    self._checkpointer.close()

  def export_safetensors(
      self,
      step: int,
      model: nnx.Module,
      *,
      to_hf_manifest: hf_mapping.RuleSpec,
      output_dir: str | None = None,
  ) -> safetensors_saver.SafetensorsSaveResult:
    """Exports the model's full `nnx.Param` weights as safetensors.

    Collective: every process must call it. Export is independent of the
    Orbax checkpointer's async save and close lifecycle: it reads the current
    weights from `model` directly, never awaits or affects in-flight Orbax
    saves, and may be called after `close()` (e.g. after `train()` returns).

    Args:
      step: Training step naming the default output directory.
      model: Model whose `nnx.Param` state is exported; must hold no LoRA
        parameters (use `<family>.params.save_lora_merged_model_as_safetensors`
        to export merged LoRA weights).
      to_hf_manifest: `hf_mapping` manifest mapping dotted `nnx` parameter
        paths to canonical Hugging Face tensor names and layouts.
      output_dir: Destination directory; defaults to
        `<root_directory>/safetensors/<step>`, beside the Orbax step dirs.

    Returns:
      The committed safetensors paths (commit marker last) and checksums.

    Raises:
      ValueError: If `output_dir` is empty or missing while checkpointing is
        disabled, or if `model` holds LoRA parameters.
      NotImplementedError: If checkpointing runs on a sub-world of the JAX
        processes (`active_processes`).
    """
    if subworld_checkpoint.is_subworld(self._options.active_processes):
      # `save_safetensors` barriers and broadcasts over every process of the
      # world; the processes outside the sub-world never join, so all hang.
      raise NotImplementedError(
          'export_safetensors() runs collectives over all'
          f' {jax.process_count()} JAX processes, but checkpointing is scoped'
          ' to processes'
          f' {sorted(self._options.active_processes or ())}.'
      )
    if output_dir is None:
      if not self._root_directory:
        raise ValueError(
            'export_safetensors() needs output_dir when checkpointing is'
            ' disabled.'
        )
      output_dir = os.path.join(self._root_directory, 'safetensors', str(step))
    elif not output_dir:
      raise ValueError('export_safetensors() output_dir must not be empty.')
    if jax.tree.leaves(nnx.state(model, nnx.LoRAParam)):
      raise ValueError(
          'export_safetensors() would drop the LoRA deltas of a LoRA model; use'
          ' `<family>.params.save_lora_merged_model_as_safetensors` instead.'
      )
    flat_params = traverse_util.flatten_dict(
        nnx.to_pure_dict(nnx.state(model, nnx.Param))
    )
    return safetensors_saver.save_safetensors(
        {
            safetensors_saver.join_path(path): value
            for path, value in flat_params.items()
        },
        output_dir,
        to_hf_manifest=to_hf_manifest,
    )
