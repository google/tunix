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

"""Coordinator-side `WeightSyncHandler` validating staged checkpoints."""

# TODO(b/583676207): Extract CheckpointFormat and StorageBackend hooks.

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from concurrent import futures
import json
import os
import threading
from typing import Any, TypeVar

from etils import epath
from tunix.dist_rl.weight_sync import weight_sync

_T = TypeVar("_T")
_ORBAX_MARKERS = (
    "_CHECKPOINT_METADATA",
    "_METADATA",
    "manifest.ocdbt",
    "default",
)


def run_blocking(fn: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
  """Runs blocking checkpoint I/O off any active thread-local event loop."""
  try:
    asyncio.get_running_loop()
    has_running_loop = True
  except RuntimeError:
    has_running_loop = False
  if not has_running_loop:
    return fn(*args, **kwargs)
  with futures.ThreadPoolExecutor(max_workers=1) as executor:
    return executor.submit(fn, *args, **kwargs).result()


def resolve_safetensors_files(ckpt_path: epath.Path) -> list[epath.Path] | None:
  """Returns validated safetensors shards, None for Orbax, or raises."""
  if any(tag in ckpt_path.name for tag in (".tmp", ".orbax-checkpoint-tmp")):
    raise FileNotFoundError(
        f"Checkpoint directory is not finalized: {ckpt_path}."
    )
  index_path = ckpt_path / "model.safetensors.index.json"
  if not index_path.exists():
    single_path = ckpt_path / "model.safetensors"
    if single_path.exists():
      return [single_path]
    if any((ckpt_path / marker).exists() for marker in _ORBAX_MARKERS):
      return None
    raise FileNotFoundError(
        f"No finalized safetensors or Orbax checkpoint found in {ckpt_path}."
    )
  raw_index = json.loads(index_path.read_text())
  if not isinstance(raw_index, Mapping) or not isinstance(
      raw_index.get("weight_map"), Mapping
  ):
    raise ValueError(
        f"Safetensors index {index_path} must contain a 'weight_map' mapping."
    )
  shard_names = list(dict.fromkeys(raw_index["weight_map"].values()))
  if not shard_names:
    raise FileNotFoundError(f"No safetensors shards listed in {index_path}.")
  invalid = [
      name
      for name in shard_names
      if not isinstance(name, str)
      or os.path.basename(name) != name
      or "\\" in name
      or name in ("", ".", "..")
  ]
  if invalid:
    raise ValueError(
        f"Invalid shard filename {invalid[0]!r} in {index_path}; must be a"
        " single relative filename within the checkpoint directory."
    )
  return [ckpt_path / name for name in shard_names]


def _resolve_registered_artifact(
    units: Mapping[weight_sync.WorkUnitId, weight_sync.WorkUnitMetadata],
    fresh_sources: set[weight_sync.WorkUnitId],
    src_units: Sequence[weight_sync.WorkUnitId],
    dst_units: Sequence[weight_sync.WorkUnitId],
) -> tuple[str | None, str]:
  """Validates registered units and returns `(artifact_uri, error_message)`."""
  if not src_units:
    return None, "FSHandler.transfer requires at least one source work unit."
  if not dst_units:
    return (
        None,
        "FSHandler.transfer requires at least one destination work unit.",
    )
  missing_dst = [unit for unit in dst_units if unit not in units]
  if missing_dst:
    return None, f"Unregistered destination work unit(s): {missing_dst!r}"
  missing_src = [unit for unit in src_units if unit not in units]
  if missing_src:
    return None, f"Unregistered source work unit(s): {missing_src!r}"
  stale_src = [unit for unit in src_units if unit not in fresh_sources]
  if stale_src:
    return (
        None,
        f"Source work unit(s) did not register a fresh artifact_uri for this"
        f" round: {stale_src!r}",
    )

  artifact_uris: set[str] = {
      uri
      for unit in src_units
      if (uri := units[unit].artifact_uri) is not None
  }
  if len(artifact_uris) != 1:
    return (
        None,
        "Source work units published conflicting artifact_uri values:"
        f" {sorted(artifact_uris)!r}",
    )
  return next(iter(artifact_uris)), ""


def _probe_finalized_artifact(artifact_uri: str) -> tuple[bool, bool]:
  """Probes `(exists, is_finalized)` for Safetensors or Orbax step paths."""
  ckpt_path = epath.Path(artifact_uri)
  if not ckpt_path.exists():
    return False, False
  try:
    files = resolve_safetensors_files(ckpt_path)
  except FileNotFoundError:
    return True, False
  if files is not None:
    return True, True
  # Lazy import keeps `fs_handler` and `weight_sync_coordinator` Orbax/JAX-free
  # on the default safetensors path; becomes a pluggable `CheckpointFormat`
  # under b/583676207.
  from orbax import checkpoint as ocp  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return True, ocp.path.step.is_path_finalized(ckpt_path)


def _check_finalized_artifact(artifact_uri: str) -> tuple[bool, str]:
  """Verifies `artifact_uri` exists and passes Safetensors/Orbax finalization."""
  try:
    exists, is_finalized = run_blocking(
        _probe_finalized_artifact, artifact_uri
    )
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return (
        False,
        f"Failed checking checkpoint artifact finalization for"
        f" {artifact_uri}: {exc}",
    )
  if not exists:
    return False, f"Checkpoint artifact does not exist: {artifact_uri}"
  if not is_finalized:
    return False, f"Checkpoint artifact is not finalized: {artifact_uri}"
  return True, ""


class FSHandler(weight_sync.WeightSyncHandler):
  """Coordinator-side `WeightSyncHandler` gating H2D on finalized checkpoints."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._units: dict[weight_sync.WorkUnitId, weight_sync.WorkUnitMetadata] = {}
    self._fresh_sources: set[weight_sync.WorkUnitId] = set()

  @property
  def mode(self) -> weight_sync.WeightSyncMode:
    """Transport mode reported for coordinator telemetry."""
    return weight_sync.WeightSyncMode.FS

  def register_work_unit(self, metadata: weight_sync.WorkUnitMetadata) -> None:
    """Registers or replaces `metadata` for `metadata.unit`."""
    with self._lock:
      self._units[metadata.unit] = metadata
      if metadata.artifact_uri is not None:
        self._fresh_sources.add(metadata.unit)
      else:
        self._fresh_sources.discard(metadata.unit)

  def transfer(
      self,
      src_units: Sequence[weight_sync.WorkUnitId],
      dst_units: Sequence[weight_sync.WorkUnitId],
      req_id: str | None = None,
      generation: int | None = None,
  ) -> weight_sync.TransferResult:
    """Verifies the source round's staged checkpoint exists and is finalized."""
    del generation
    resolved_req_id = req_id or ""
    with self._lock:
      artifact_uri, err_msg = _resolve_registered_artifact(
          self._units, self._fresh_sources, src_units, dst_units
      )
      if artifact_uri is None:
        return weight_sync.TransferResult(
            req_id=resolved_req_id, success=False, message=err_msg
        )
      self._fresh_sources.difference_update(src_units)

    ok, finalize_msg = _check_finalized_artifact(artifact_uri)
    return weight_sync.TransferResult(
        req_id=resolved_req_id, success=ok, message=finalize_msg
    )

  def close(self) -> None:
    """Clears registered work-unit metadata."""
    with self._lock:
      self._units.clear()
      self._fresh_sources.clear()
