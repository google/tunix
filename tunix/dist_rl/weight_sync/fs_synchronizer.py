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

"""Safetensors/Orbax checkpoint-staged worker weight synchronizer."""

# TODO(b/583676207): Extract CheckpointFormat and StorageBackend hooks.

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent import futures
import dataclasses
import functools
import os
import time
from typing import Any, Protocol, runtime_checkable
import weakref

from absl import logging
from etils import epath
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np
from orbax import checkpoint as ocp
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.weight_sync import fs_handler
from tunix.dist_rl.weight_sync import weight_sync
from tunix.dist_rl.weight_sync import weight_utils
from tunix.models import hf_mapping
from tunix.models import safetensors_loader
from tunix.models import safetensors_saver
from tunix.utils import sharding_utils

_VALID_CHECKPOINT_FORMATS = ("safetensors", "orbax")
_ORBAX_MARKERS = fs_handler._ORBAX_MARKERS  # pylint: disable=protected-access
resolve_safetensors_files = fs_handler.resolve_safetensors_files
run_blocking = fs_handler.run_blocking
# Order matters: `FileNotFoundError` must precede its superclass `OSError`.
_BROADCAST_ERROR_TYPES: Mapping[str, type[Exception]] = {
    "FileNotFoundError": FileNotFoundError,
    "KeyError": KeyError,
    "ValueError": ValueError,
    "OSError": OSError,
    "RuntimeError": RuntimeError,
}


def _resolve_step_dir_name(
    sync_request: datatypes.WeightSyncRequest | None,
) -> str:
  """Resolves deterministic `step_<policy_version>_<req_id>` directory name."""
  if sync_request is None:
    raise ValueError("sync_request is required for FSSynchronizer.d2h().")
  version = sync_request.policy_version
  if isinstance(version, bool) or not isinstance(version, int):
    raise ValueError(
        "sync_request.policy_version must be an integer for"
        f" FSSynchronizer.d2h(), got {version!r}."
    )
  extra = sync_request.extra_config
  if "req_id" not in extra:
    raise ValueError(
        "sync_request.extra_config['req_id'] is required for"
        " FSSynchronizer.d2h()."
    )
  req_id = str(extra["req_id"]).strip()
  if (
      not req_id
      or "/" in req_id
      or "\\" in req_id
      or ".." in req_id
      or "\x00" in req_id
  ):
    raise ValueError(
        "Invalid sync_request.extra_config['req_id'] for checkpoint directory:"
        f" {req_id!r}."
    )
  return f"step_{version}_{req_id}"


def extract_source_artifact(
    sync_request: datatypes.WeightSyncRequest | None,
) -> tuple[str, dict[str, float | int] | None]:
  """Extracts the single canonical source `artifact_uri` and `checksums`."""
  if sync_request is None or not sync_request.source_metadata:
    raise ValueError(
        "sync_request with non-empty source_metadata is required to resolve"
        " source checkpoint artifact_uri."
    )
  raw = sync_request.source_metadata
  entries = (
      [raw]
      if isinstance(raw, (weight_sync.WorkUnitMetadata, dict))
      else list(raw)
  )
  artifact_uris: set[str] = set()
  checksums: dict[str, float | int] | None = None
  for entry in entries:
    meta = weight_sync.WorkUnitMetadata.from_dict(entry)
    if meta.artifact_uri is None or not meta.artifact_uri.strip():
      raise ValueError(
          f"Source unit {meta.unit} did not publish a non-empty artifact_uri."
      )
    artifact_uris.add(meta.artifact_uri)
    if meta.checksums is None:
      continue
    unit_sums = dict(meta.checksums)
    if checksums is not None and unit_sums != checksums:
      raise ValueError(
          "Source work units published conflicting checksums dictionaries."
      )
    checksums = unit_sums

  if len(artifact_uris) != 1:
    raise ValueError(
        "Source work units published conflicting artifact_uri values:"
        f" {sorted(artifact_uris)!r}"
    )
  return next(iter(artifact_uris)), checksums


def _build_restore_specs(
    names: Sequence[str],
    arrays: Sequence[Any],
) -> tuple[dict[str, jax.ShapeDtypeStruct], dict[str, ocp.RestoreArgs]]:
  """Builds target `ShapeDtypeStruct` and `RestoreArgs` trees by `param_key`."""
  item: dict[str, jax.ShapeDtypeStruct] = {}
  restore_args: dict[str, ocp.RestoreArgs] = {}
  for name, arr in zip(names, arrays, strict=True):
    key = weight_utils.param_key(name)
    shape = tuple(arr.shape)
    if isinstance(arr, jax.Array):
      item[key] = jax.ShapeDtypeStruct(
          shape=shape, dtype=arr.dtype, sharding=arr.sharding
      )
      restore_args[key] = ocp.ArrayRestoreArgs(
          restore_type=jax.Array,
          dtype=arr.dtype,
          sharding=arr.sharding,
          global_shape=shape,
          strict=True,
      )
    else:
      item[key] = jax.ShapeDtypeStruct(shape=shape, dtype=arr.dtype)
      restore_args[key] = ocp.RestoreArgs(
          restore_type=np.ndarray,
          dtype=arr.dtype,
      )
  return item, restore_args


def _broadcast_host0_status(
    fn: Callable[..., tuple[Any, Any]], /, *args: Any, **kwargs: Any
) -> tuple[Any, Any]:
  """Runs `fn(*args, **kwargs)` on host 0, broadcasting status/errors on multi-host JAX."""
  if jax.process_count() <= 1:
    return fn(*args, **kwargs)
  local_val: Any = None
  host0_exc: Exception | None = None
  status: dict[str, Any] = {"ok": True}
  if jax.process_index() == 0:
    try:
      local_val, payload = fn(*args, **kwargs)
      status["payload"] = payload
    except Exception as exc:  # pylint: disable=broad-exception-caught
      host0_exc = exc
      msg = (
          str(exc.args[0])
          if isinstance(exc, KeyError) and exc.args
          else str(exc)
      )
      err_type = next(
          (
              name
              for name, cls in _BROADCAST_ERROR_TYPES.items()
              if isinstance(exc, cls)
          ),
          "RuntimeError",
      )
      status = {"ok": False, "error_type": err_type, "error": msg}
  synced = sharding_utils.broadcast_host0_json(status)
  if not synced["ok"]:
    err_cls = _BROADCAST_ERROR_TYPES.get(
        synced.get("error_type", ""), RuntimeError
    )
    raise host0_exc or err_cls(synced["error"])
  return local_val, synced.get("payload")


def _load_safetensors_on_host(
    ckpt_path: epath.Path,
    keys: Sequence[str],
    expected_shapes: Sequence[tuple[int, ...]],
    from_hf_manifest: Mapping[str, Any] | None,
    *,
    checksum: bool,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
  """Probes format and loads/validates safetensors on the host."""
  files = resolve_safetensors_files(ckpt_path)
  if files is None:
    return None, {"is_safetensors": False, "wire_sums": None}
  needed_keys = frozenset(keys)
  if from_hf_manifest is not None:
    manifest_targets = {dst for _, dst in from_hf_manifest["tied_keys"]}
    for rule in from_hf_manifest["rules"]:
      manifest_targets.update(rule["target_keys"])
    tied_src = frozenset(src for src, _ in from_hf_manifest["tied_keys"])
    needed_keys = (
        ((needed_keys | tied_src) - manifest_targets)
        | hf_mapping.active_source_keys(from_hf_manifest)
    )
  host_tensors: dict[str, np.ndarray] = {}
  seen_keys: set[str] = set()
  for shard_file in files:
    skipped: list[str] = []
    # pylint: disable=protected-access
    host_tensors.update(
        safetensors_loader._load_file_tensors(
            shard_file, needed_keys, None, skipped, seen_keys
        )
    )
    # pylint: enable=protected-access
  if checksum:
    wire_sums = weight_utils.compute_checksums(
        list(host_tensors),
        list(host_tensors.values()),
        sample=None,
        canonical_keys=True,
    )
  else:
    wire_sums = None
  if from_hf_manifest is not None:
    host_tensors = hf_mapping.apply_host_manifest(
        from_hf_manifest, host_tensors, drop_tied_targets=False
    )
  missing = [k for k in keys if k not in host_tensors]
  if missing:
    raise KeyError(
        f"Missing {len(missing)} weight tensor(s) in {ckpt_path}:"
        f" {missing[:5]!r}"
    )
  for key, exp_shape in zip(keys, expected_shapes, strict=True):
    src_shape = host_tensors[key].shape
    if src_shape != exp_shape:
      raise ValueError(
          f"Shape mismatch for {key!r}: checkpoint {src_shape} vs bound"
          f" {exp_shape}."
      )
  return host_tensors, {"is_safetensors": True, "wire_sums": wire_sums}


def _broadcast_and_place(
    keys: Sequence[str],
    arrays: Sequence[Any],
    host_tensors: dict[str, np.ndarray] | None,
) -> dict[str, jax.Array]:
  """Broadcasts validated host-0 tensors across hosts and shards onto target."""
  is_host0 = jax.process_index() == 0
  multihost = jax.process_count() > 1
  local_dev0 = jax.local_devices()[0]
  restored: dict[str, jax.Array] = {}
  for key, arr in zip(keys, arrays, strict=True):
    exp_shape = tuple(int(d) for d in arr.shape)
    exp_dtype = np.dtype(arr.dtype)
    if is_host0:
      assert host_tensors is not None
      host_buf = np.asarray(host_tensors.pop(key), dtype=exp_dtype)
    else:
      host_buf = np.empty(exp_shape, dtype=exp_dtype)
    if multihost:
      host_buf = multihost_utils.broadcast_one_to_all(
          host_buf, is_source=is_host0
      )
    target = arr.sharding if isinstance(arr, jax.Array) else local_dev0
    restored[key] = sharding_utils.place_array_on_target(host_buf, target)
  return restored


@dataclasses.dataclass(frozen=True)
class FSSynchronizerConfig:
  """Configuration for Safetensors/Orbax checkpoint-staged weight sync.

  Attributes:
    staging_dir: Base directory or `gs://` URI where the source worker writes
      per-round `step_<policy_version>_<req_id>` checkpoints. Optional on
      read-only destinations.
    max_to_keep: Maximum number of staged source checkpoints retained after
      `release()`. Must be non-negative.
    checkpoint_format: Checkpoint wire format written by `d2h()`:
      `'safetensors'` (default) or `'orbax'`.
    max_shard_bytes: Soft upper bound in bytes per safetensors shard file. Must
      be positive.
    wire_dtype: Optional floating dtype (e.g. `'bfloat16'`) to cast floating
      tensors to on the wire. When `None`, input dtypes are preserved. Tensors
      whose manifest rule includes an explicit `cast` op and non-floating
      tensors are left untouched.
    use_ocdbt: Whether Orbax writes OCDBT key-value tables.
    use_zarr3: Whether Orbax writes Zarr v3 chunks.
    use_compression: Whether Orbax enables chunk compression.
    save_concurrent_gb: Max concurrent GB written per source host.
    restore_concurrent_gb: Max concurrent GB restored per destination host.
    cleanup_on_start: When True on a source worker with `staging_dir` set,
      removes pre-existing `step_*` subdirectories at construction time.
  """

  staging_dir: str | None = None
  max_to_keep: int = 1
  checkpoint_format: str = "safetensors"
  max_shard_bytes: int = safetensors_saver.DEFAULT_MAX_SHARD_BYTES
  wire_dtype: str | None = None
  use_ocdbt: bool = True
  use_zarr3: bool = False
  use_compression: bool = True
  save_concurrent_gb: int = 96
  restore_concurrent_gb: int = 96
  cleanup_on_start: bool = False

  def __post_init__(self) -> None:
    if self.staging_dir is not None and not self.staging_dir.strip():
      raise ValueError(
          "FSSynchronizerConfig.staging_dir must not be empty when set."
      )
    if isinstance(self.max_to_keep, bool) or self.max_to_keep < 0:
      raise ValueError(
          "FSSynchronizerConfig.max_to_keep must be a non-negative int, got"
          f" {self.max_to_keep!r}."
      )
    if self.checkpoint_format not in _VALID_CHECKPOINT_FORMATS:
      raise ValueError(
          "FSSynchronizerConfig.checkpoint_format must be 'safetensors' or"
          f" 'orbax', got {self.checkpoint_format!r}."
      )
    if self.wire_dtype is not None:
      if not isinstance(self.wire_dtype, str):
        raise TypeError(
            "FSSynchronizerConfig.wire_dtype must be a str or None, got"
            f" {self.wire_dtype!r}."
        )
      normalized = hf_mapping.normalize_float_dtype(self.wire_dtype)
      object.__setattr__(self, "wire_dtype", normalized)
    for field_name, value in (
        ("max_shard_bytes", self.max_shard_bytes),
        ("save_concurrent_gb", self.save_concurrent_gb),
        ("restore_concurrent_gb", self.restore_concurrent_gb),
    ):
      if isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"FSSynchronizerConfig.{field_name} must be a positive int, got"
            f" {value!r}."
        )
    if self.cleanup_on_start and self.staging_dir is None:
      raise ValueError(
          "FSSynchronizerConfig.cleanup_on_start=True requires staging_dir."
      )


class FSSynchronizer:
  """Worker-side weight synchronizer staging weights via Safetensors or Orbax.

  `verify_weights` checks transport integrity in the wire namespace: with a
  manifest, both peers checksum exactly the safetensors tensors written/read;
  manifest transform correctness is covered by the wire preflight and tests.
  """

  stages_native_weights: bool = True
  h2d_mutates_in_place: bool = False

  def __init__(
      self,
      job_name: str,
      config: FSSynchronizerConfig | None = None,
      *,
      worker_index: int | None = None,
      data_replica_idx: int = 0,
      verify_weights: bool | None = None,
      to_hf_manifest: hf_mapping.RuleSpec | None = None,
      from_hf_manifest: (
          hf_mapping.RuleSpec
          | Callable[[Mapping[str, tuple[int, ...]]], hf_mapping.RuleSpec]
          | None
      ) = None,
  ) -> None:
    if not job_name.strip():
      raise ValueError("FSSynchronizer job_name must not be empty.")
    if worker_index is not None and worker_index < 0:
      raise ValueError(
          "FSSynchronizer worker_index must be non-negative, got"
          f" {worker_index}."
      )
    self.job_name: str = job_name
    self._worker_index: int | None = worker_index
    self.data_replica_idx: int = data_replica_idx
    self.config: FSSynchronizerConfig = (
        config if config is not None else FSSynchronizerConfig()
    )
    env_verify = os.environ.get("VERIFY_WEIGHTS", "").strip().lower() == "true"
    self._verify_weights: bool = (
        env_verify if verify_weights is None else bool(verify_weights)
    )
    self._to_hf_manifest = (
        hf_mapping.parse_manifest(to_hf_manifest)
        if to_hf_manifest is not None
        else None
    )
    if callable(from_hf_manifest):
      self._from_hf_manifest_builder: (
          Callable[[Mapping[str, tuple[int, ...]]], hf_mapping.RuleSpec] | None
      ) = from_hf_manifest
      self._from_hf_manifest: dict[str, Any] | None = None
    else:
      self._from_hf_manifest_builder = None
      self._from_hf_manifest = (
          hf_mapping.parse_manifest(from_hf_manifest)
          if from_hf_manifest is not None
          else None
      )
    self.names: list[str] = []
    self.arrays: list[Any] = []
    self._bound: bool = False
    self._pending_h2d_arrays: list[Any] | None = None
    self._staged_checkpoints: list[str] = []
    self._current_artifact_uri: str | None = None
    self._current_checksums: dict[str, float | int] | None = None
    self._last_d2h_secs: float = 0.0
    self._last_h2d_secs: float = 0.0
    self._d2h_count: int = 0
    self._h2d_count: int = 0
    self._prune_executor: futures.ThreadPoolExecutor | None = None
    if not self.config.cleanup_on_start:
      return
    assert self.config.staging_dir is not None
    staging_root = epath.Path(self.config.staging_dir)

    def _cleanup() -> tuple[None, None]:
      if not staging_root.exists():
        return None, None
      for child in staging_root.glob("step_*"):
        safetensors_saver.remove_tree(child)
      return None, None

    _broadcast_host0_status(_cleanup)

  @property
  def worker_index(self) -> int:
    return (
        jax.process_index()
        if self._worker_index is None
        else self._worker_index
    )

  @worker_index.setter
  def worker_index(self, value: int) -> None:
    if value < 0:
      raise ValueError(
          f"FSSynchronizer worker_index must be non-negative, got {value}."
      )
    self._worker_index = value

  @property
  def bound(self) -> bool:
    return self._bound

  @property
  def active(self) -> bool:
    return self._bound

  @property
  def verify_weights(self) -> bool:
    return self._verify_weights

  def _checkpointer(self) -> ocp.Checkpointer:
    """Builds an Orbax checkpointer with barriers isolated to this synchronizer."""
    mp_options = ocp.options.MultiprocessingOptions(
        barrier_sync_key_prefix=f"fs_ws_{self.job_name}"
    )
    handler = ocp.PyTreeCheckpointHandler(
        save_concurrent_gb=self.config.save_concurrent_gb,
        restore_concurrent_gb=self.config.restore_concurrent_gb,
        use_ocdbt=self.config.use_ocdbt,
        use_zarr3=self.config.use_zarr3,
        use_compression=self.config.use_compression,
        multiprocessing_options=mp_options,
    )
    return ocp.Checkpointer(handler, multiprocessing_options=mp_options)

  def bind(self, state: Any) -> None:
    """Binds live model parameters for source saving or destination restore."""
    raw_names, raw_arrays = weight_utils.flatten_weights(state)
    keep_names, keep_arrays = weight_utils.filter_bindable(
        raw_names, raw_arrays, allow_proxy=True, label="fs"
    )
    if not keep_arrays:
      raise ValueError(
          f"{self.job_name}: no bindable weight arrays found in state."
      )
    dst_shapes: dict[str, tuple[int, ...]] = {}
    for name, arr in zip(keep_names, keep_arrays, strict=True):
      key = weight_utils.param_key(name)
      if not key or key in dst_shapes:
        raise ValueError(
            f"{self.job_name}: bound parameter names produced empty or"
            " colliding canonical keys."
        )
      dst_shapes[key] = tuple(int(d) for d in arr.shape)
    resolved_from_hf = (
        hf_mapping.parse_manifest(self._from_hf_manifest_builder(dst_shapes))
        if self._from_hf_manifest_builder is not None
        else self._from_hf_manifest
    )
    self.abort()
    self.names = keep_names
    self.arrays = keep_arrays
    self._from_hf_manifest = resolved_from_hf
    self._bound = True

  def d2h(
      self, sync_request: datatypes.WeightSyncRequest | None = None
  ) -> None:
    """Saves bound weights to `<staging_dir>/step_<policy_version>_<req_id>`."""
    if not self._bound:
      raise RuntimeError(f"{self.job_name}: bind() must run before d2h().")
    if self.config.staging_dir is None:
      raise ValueError(
          f"{self.job_name}: FSSynchronizerConfig.staging_dir is required for"
          " source d2h()."
      )
    step_name = _resolve_step_dir_name(sync_request)
    ckpt_path = epath.Path(self.config.staging_dir) / step_name
    ckpt_uri = str(ckpt_path)

    t0 = time.perf_counter()
    wire_checksums: dict[str, float | int] | None = None
    flat_tree = {
        weight_utils.param_key(name): arr
        for name, arr in zip(self.names, self.arrays, strict=True)
    }
    if self.config.checkpoint_format == "orbax":
      if self.config.wire_dtype is not None:
        wire_jnp_dtype = jnp.dtype(
            hf_mapping.normalize_float_dtype(self.config.wire_dtype)
        )
        flat_tree = {
            k: (
                arr.astype(wire_jnp_dtype)
                if jnp.issubdtype(arr.dtype, jnp.floating)
                else arr
            )
            for k, arr in flat_tree.items()
        }

      def _save_orbax() -> None:
        with self._checkpointer() as checkpointer:
          checkpointer.save(
              ckpt_path,
              args=ocp.args.PyTreeSave(item=flat_tree),
              force=True,
          )

      run_blocking(_save_orbax)
    else:
      checksum_fn = (
          lambda tensors: weight_utils.compute_checksums(
              list(tensors),
              list(tensors.values()),
              sample=None,
              canonical_keys=True,
          )
      )
      wire_manifest = hf_mapping.with_default_float_dtype(
          self._to_hf_manifest, self.config.wire_dtype
      )
      wire_checksums = run_blocking(
          safetensors_saver.save_safetensors,
          flat_tree,
          ckpt_path,
          to_hf_manifest=wire_manifest,
          max_shard_bytes=self.config.max_shard_bytes,
          checksum_fn=checksum_fn if self._verify_weights else None,
      ).checksums

    self._last_d2h_secs = time.perf_counter() - t0
    self._d2h_count += 1
    self._current_artifact_uri = ckpt_uri
    if ckpt_uri in self._staged_checkpoints:
      self._staged_checkpoints.remove(ckpt_uri)
    self._staged_checkpoints.append(ckpt_uri)
    if wire_checksums is not None:
      self._current_checksums = wire_checksums
    elif self._verify_weights:
      # Orbax mode: `flat_tree` holds the exact (possibly cast) saved arrays.
      self._current_checksums = weight_utils.compute_checksums(
          list(flat_tree),
          list(flat_tree.values()),
          sample=None,
          canonical_keys=True,
      )
    else:
      self._current_checksums = None
    logging.info(
        "%s staged %d weight tensors to %s in %.2fs.",
        self.job_name,
        len(self.arrays),
        ckpt_uri,
        self._last_d2h_secs,
    )

  def h2d(
      self,
      sync_request: datatypes.WeightSyncRequest | None = None,
      *,
      checkpoint_path: str | None = None,
      source_checksums: Mapping[str, float | int] | None = None,
  ) -> None:
    """Restores checkpoint into staged device buffers and verifies checksums."""
    if not self._bound:
      raise RuntimeError(f"{self.job_name}: bind() must run before h2d().")
    if checkpoint_path is not None and not checkpoint_path.strip():
      raise ValueError("checkpoint_path must not be empty when provided.")
    resolved_uri, extracted_checksums = (
        (checkpoint_path, None)
        if checkpoint_path is not None
        else extract_source_artifact(sync_request)
    )
    resolved_checksums = (
        source_checksums
        if source_checksums is not None
        else extracted_checksums
    )

    self.abort()
    ckpt_path = epath.Path(resolved_uri)
    verify = self._verify_weights and resolved_checksums is not None
    keys = [weight_utils.param_key(name) for name in self.names]
    expected_shapes = [tuple(int(d) for d in arr.shape) for arr in self.arrays]
    t0 = time.perf_counter()

    def _restore_orbax() -> dict[str, Any]:
      item, restore_args = _build_restore_specs(self.names, self.arrays)
      with self._checkpointer() as checkpointer:
        return checkpointer.restore(
            ckpt_path,
            args=ocp.args.PyTreeRestore(item=item, restore_args=restore_args),
        )

    host_tensors, meta = run_blocking(
        _broadcast_host0_status,
        _load_safetensors_on_host,
        ckpt_path,
        keys,
        expected_shapes,
        self._from_hf_manifest,
        checksum=verify and self._from_hf_manifest is not None,
    )
    if meta["is_safetensors"]:
      restored = _broadcast_and_place(keys, self.arrays, host_tensors)
      wire_checksums = meta["wire_sums"]
    else:
      restored = run_blocking(_restore_orbax)
      wire_checksums = None
    pending_arrays = [restored[key] for key in keys]
    jax.block_until_ready(pending_arrays)
    self._last_h2d_secs = time.perf_counter() - t0
    self._h2d_count += 1

    if verify:
      if wire_checksums is not None:
        dst_checksums = wire_checksums
      else:
        dst_checksums = weight_utils.compute_checksums(
            self.names, pending_arrays, sample=None, canonical_keys=True
        )
      try:
        weight_utils.verify_weight_checksums(resolved_checksums, dst_checksums)
      except Exception:
        weight_utils.delete_array_buffers(
            pending_arrays, keep_ids={id(a) for a in self.arrays}
        )
        raise

    self._pending_h2d_arrays = pending_arrays
    logging.info(
        "%s restored %d weight tensors from %s into staging in %.2fs.",
        self.job_name,
        len(pending_arrays),
        resolved_uri,
        self._last_h2d_secs,
    )

  def _commit_pending_arrays(
      self, install_fn: Callable[[Sequence[Any]], None]
  ) -> None:
    """Installs staged arrays into target state and frees superseded buffers."""
    staged = self._pending_h2d_arrays
    if staged is None:
      install_fn(self.arrays)
      return
    old_bound = self.arrays
    install_fn(staged)
    weight_utils.delete_array_buffers(
        old_bound, keep_ids={id(a) for a in staged}
    )
    self.arrays = staged
    self._pending_h2d_arrays = None

  def apply_to_runner(self, runner: Any) -> None:
    """Atomically installs staged H2D arrays into `runner` and frees old HBM."""
    if runner is None or (not self.arrays and self._pending_h2d_arrays is None):
      return
    self._commit_pending_arrays(
        lambda target_arrays: weight_utils.apply_to_runner(
            self.job_name,
            self.names,
            target_arrays,
            runner,
            delete_replaced_buffers=True,
        )
    )

  def apply_to_sampler(self, sampler: weight_utils.SyncedSamplerTarget) -> None:
    """Atomically installs staged H2D arrays into `sampler` and frees old HBM."""
    if not self.arrays and self._pending_h2d_arrays is None:
      return
    self._commit_pending_arrays(
        lambda target_arrays: weight_utils.apply_to_sampler(
            self.job_name,
            self.names,
            target_arrays,
            sampler,
            delete_replaced_buffers=True,
        )
    )

  def _wire_tensors(self) -> list[tuple[str, Any]]:
    """Projects the bound tensors onto the safetensors wire namespace.

    Peers are matched 1:1 on what crosses the wire, not on each engine's
    private state names. A writer projects through `to_hf_manifest`; a reader
    through the inverse of the first `from_hf_manifest` rule producing each wire
    tensor. Both sides go through `to_hf_impl`, so `tied_keys` targets are
    dropped exactly as `d2h()` drops them on write. Later fan-out rules
    re-derive targets from already-claimed wire tensors (e.g. a tied `lm_head`
    materialized from the embedding), so their targets are not on the wire
    either. Identity mode writes the bound names.

    Returns:
      `(wire_name, array_or_shape_dtype_struct)` pairs, one per wire tensor.
    """
    bound = {
        weight_utils.param_key(name): arr
        for name, arr in zip(self.names, self.arrays, strict=True)
    }
    fan_out_targets: set[str] = set()
    if self._to_hf_manifest is not None:
      wire_manifest = hf_mapping.with_default_float_dtype(
          self._to_hf_manifest, self.config.wire_dtype
      )
    elif self._from_hf_manifest is not None:
      dropped = set(self._from_hf_manifest["dropped_keys"])
      claimed: set[str] = set()
      producers: list[Mapping[str, Any]] = []
      for rule in self._from_hf_manifest["rules"]:
        if dropped.intersection((*rule["source_keys"], *rule["target_keys"])):
          continue
        if claimed.issuperset(rule["source_keys"]):
          fan_out_targets.update(rule["target_keys"])
        else:
          producers.append(rule)
          claimed.update(rule["source_keys"])
      wire_manifest = hf_mapping.with_default_float_dtype(
          hf_mapping.invert_manifest(
              {**self._from_hf_manifest, "rules": producers}
          ),
          self.config.wire_dtype,
      )
    else:
      wire_manifest = hf_mapping.with_default_float_dtype(
          None, self.config.wire_dtype
      )
      if wire_manifest is None:
        return list(bound.items())
    assert wire_manifest is not None
    abstract = {
        k: jax.ShapeDtypeStruct(arr.shape, arr.dtype)
        for k, arr in bound.items()
        if k not in fan_out_targets
    }
    wire = jax.eval_shape(
        functools.partial(hf_mapping.to_hf_impl, wire_manifest), abstract
    )
    return sorted(wire.items())

  def work_unit_metadata(self) -> weight_sync.WorkUnitMetadata:
    """Returns wire-safe `WorkUnitMetadata` with canonical tensor manifest."""
    if not self._bound:
      raise RuntimeError(
          f"{self.job_name}: bind() must run before work_unit_metadata()."
      )
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None
    for arr in self.arrays:
      if isinstance(arr, jax.Array) and isinstance(
          arr.sharding, jax.sharding.NamedSharding
      ):
        mesh = arr.sharding.mesh
        break
    if mesh is None:
      mesh_axes, mesh_shape = ("fsdp",), (1,)
    else:
      mesh_axes = tuple(mesh.axis_names)
      mesh_shape = tuple(int(mesh.shape[a]) for a in mesh.axis_names)
    variables = tuple(
        weight_utils.tensor_metadata(name, arr, layer_idx)
        for layer_idx, (name, arr) in enumerate(self._wire_tensors())
    )
    unit = weight_sync.WorkUnitId(
        job_name=self.job_name,
        job_replica_id=str(self.worker_index) if self.worker_index else "",
        data_replica_idx=self.data_replica_idx,
    )
    return weight_sync.WorkUnitMetadata(
        unit=unit,
        mesh_shape=mesh_shape,
        variables=variables,
        mesh_axes=mesh_axes,
        transport_mode=weight_sync.WeightSyncMode.FS.value,
        use_ffi=False,
        artifact_uri=self._current_artifact_uri,
        checksums=(
            dict(self._current_checksums)
            if self._current_checksums is not None
            else None
        ),
    )

  def work_unit_metadata_all(self) -> list[weight_sync.WorkUnitMetadata]:
    """Returns single-element metadata list for this host."""
    return [self.work_unit_metadata()]

  def checksums(self, sample: int | None = 3) -> dict[str, float | int]:
    """Computes L1 checksums over staged (if pending) or active bound arrays."""
    target = (
        self._pending_h2d_arrays
        if self._pending_h2d_arrays is not None
        else self.arrays
    )
    if not target:
      return weight_utils.compute_checksums([], [])
    return weight_utils.compute_checksums(
        self.names, target, sample=sample, canonical_keys=True
    )

  def metrics(self) -> dict[str, Any]:
    """Returns timing and staging counters for observability."""
    return {
        "transport_mode": weight_sync.WeightSyncMode.FS.value,
        "d2h_count": self._d2h_count,
        "h2d_count": self._h2d_count,
        "last_d2h_secs": self._last_d2h_secs,
        "last_h2d_secs": self._last_h2d_secs,
        "staged_checkpoints": len(self._staged_checkpoints),
    }

  def release(
      self, sync_request: datatypes.WeightSyncRequest | None = None
  ) -> None:
    """Prunes source-staged checkpoints exceeding `config.max_to_keep`."""
    del sync_request
    while len(self._staged_checkpoints) > self.config.max_to_keep:
      oldest = self._staged_checkpoints.pop(0)
      if oldest == self._current_artifact_uri:
        # Stop advertising a checkpoint that is about to be deleted.
        self._current_artifact_uri = None
        self._current_checksums = None
      if jax.process_index() != 0:
        continue
      if oldest.startswith("gs://"):
        if self._prune_executor is None:
          self._prune_executor = futures.ThreadPoolExecutor(max_workers=1)
        self._prune_executor.submit(_prune_checkpoint, oldest)
      else:
        _prune_checkpoint(oldest)

  def abort(
      self, sync_request: datatypes.WeightSyncRequest | None = None
  ) -> None:
    """Discards uncommitted destination H2D buffers without touching storage."""
    del sync_request
    if self._pending_h2d_arrays is not None:
      weight_utils.delete_array_buffers(
          self._pending_h2d_arrays, keep_ids={id(a) for a in self.arrays}
      )
      self._pending_h2d_arrays = None

  def unbind(self) -> None:
    """Drops bound weight references without clearing staged checkpoint history."""
    self.abort()
    self.names = []
    self.arrays = []
    self._bound = False

  def close(self) -> None:
    """Releases pending buffers, waits on background pruning, and unbinds."""
    self.abort()
    if self._prune_executor is not None:
      self._prune_executor.shutdown(wait=True)
      self._prune_executor = None
    self.names = []
    self.arrays = []
    self._bound = False
    self._current_artifact_uri = None
    self._current_checksums = None


def _prune_checkpoint(path_str: str) -> None:
  """Removes an expired staged checkpoint directory, logging storage errors."""
  try:
    safetensors_saver.remove_tree(epath.Path(path_str))
  except Exception as exc:  # pylint: disable=broad-exception-caught
    logging.warning(
        "Failed to prune old staged checkpoint %s: %s", path_str, exc
    )


@runtime_checkable
class FSVllmWorkerLike(Protocol):
  """Structural contract for a vLLM `TPUWorker` hosting `FSSynchronizer`."""

  rank: int
  model_runner: Any

  def get_weights_state(self) -> Any:
    ...

  def refresh_model_state_leaves(self) -> None:
    ...


_WORKER_SYNCHRONIZERS: weakref.WeakKeyDictionary[
    FSVllmWorkerLike, FSSynchronizer
] = weakref.WeakKeyDictionary()


def require_fs_worker_sync(
    worker: FSVllmWorkerLike, op: str
) -> FSSynchronizer:
  """Returns the bound `FSSynchronizer` on `worker`, or fails fast."""
  if worker not in _WORKER_SYNCHRONIZERS:
    raise RuntimeError(f"bind_fs_sync must run before {op}.")
  return _WORKER_SYNCHRONIZERS[worker]


def tpu_worker_bind_fs_sync(
    worker: FSVllmWorkerLike,
    worker_index: int = 0,
    parallelism: int = 4,
    job_name: str = "rollout",
    *,
    config: FSSynchronizerConfig | None = None,
) -> dict[str, Any]:
  """Binds `worker`'s live model weights to `FSSynchronizer`."""
  del parallelism
  state = worker.get_weights_state()
  if state is None:
    raise ValueError(
        "worker.get_weights_state() returned None; cannot bind FSSynchronizer."
    )
  resolved_idx = worker_index if worker_index != 0 else worker.rank
  if worker not in _WORKER_SYNCHRONIZERS:
    sync = FSSynchronizer(
        job_name=job_name,
        config=config,
        worker_index=resolved_idx,
    )
    _WORKER_SYNCHRONIZERS[worker] = sync
  else:
    sync = _WORKER_SYNCHRONIZERS[worker]
    sync.job_name = job_name
    sync.worker_index = resolved_idx
    if config is not None:
      sync.config = config
  sync.bind(state)
  return dataclasses.asdict(sync.work_unit_metadata())


def tpu_worker_get_fs_metadata(worker: FSVllmWorkerLike) -> dict[str, Any]:
  """Returns wire-safe registration metadata for `worker`'s bound weights."""
  return dataclasses.asdict(
      require_fs_worker_sync(worker, "get_fs_metadata").work_unit_metadata()
  )


def tpu_worker_fs_h2d(
    worker: FSVllmWorkerLike,
    checkpoint_path: str,
    source_checksums: Mapping[str, float | int] | None = None,
) -> dict[str, float | int]:
  """Stages restored weights on `worker` and verifies checksums pre-commit."""
  sync = require_fs_worker_sync(worker, "fs_h2d")
  sync.h2d(checkpoint_path=checkpoint_path, source_checksums=source_checksums)
  return sync.checksums() if sync.verify_weights else {}


def tpu_worker_fs_commit(worker: FSVllmWorkerLike) -> None:
  """Atomically commits staged weights into `worker.model_runner`."""
  sync = require_fs_worker_sync(worker, "fs_commit")
  sync.apply_to_runner(worker.model_runner)
  worker.refresh_model_state_leaves()


def tpu_worker_fs_abort(worker: FSVllmWorkerLike) -> None:
  """Discards uncommitted staged weights on `worker` before KV reallocation."""
  if worker in _WORKER_SYNCHRONIZERS:
    _WORKER_SYNCHRONIZERS[worker].abort()


def tpu_worker_fs_metrics(worker: FSVllmWorkerLike) -> dict[str, Any]:
  """Returns `FSSynchronizer` transfer metrics for `worker`."""
  return require_fs_worker_sync(worker, "fs_metrics").metrics()
