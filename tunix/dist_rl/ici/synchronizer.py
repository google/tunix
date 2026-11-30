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

"""Trainer-side ICI weight synchronizer and shared endpoint helpers.

`IciSourceSynchronizer` is the trainer-side counterpart to
`ici_weight_sync_delegate.IciWeightSyncDelegate`, mirroring
`raiden_synchronizer.py` vs `raiden_weight_sync_delegate.py`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import threading
from typing import Any

from absl import logging
import jax
from tunix.dist_rl.common import env_utils
from tunix.dist_rl.ici import handler as ici_handler
from tunix.dist_rl.ici import transport as ici_transport
from tunix.dist_rl.weight_sync import weight_sync
from tunix.dist_rl.weight_sync import weight_utils


def named_arrays(state: Any, label: str) -> dict[str, Any]:
  """Returns `{canonical key: array}` for transferable weights of `state`."""
  names, arrays = weight_utils.filter_bindable(
      *weight_utils.flatten_weights(state), label=label, strict=True
  )
  keyed: dict[str, Any] = {}
  origin: dict[str, str] = {}
  for name, array in zip(names, arrays, strict=True):
    key = weight_utils.param_key(name)
    if not key:
      raise ValueError(f"{label}: leaf {name!r} has an empty canonical key")
    if key in keyed:
      raise ValueError(
          f"{label}: leaves {origin[key]!r} and {name!r} both canonicalise to"
          f" {key!r}"
      )
    keyed[key] = array
    origin[key] = name
  if not keyed:
    raise ValueError(f"{label}: state has no transferable weights")
  return keyed


def uniform_process_indices(
    arrays: Mapping[str, Any], label: str
) -> tuple[int, ...]:
  """Returns sorted process indices shared identically by every leaf."""
  expected: frozenset[int] | None = None
  expected_name = ""
  for name, array in arrays.items():
    sharding = getattr(array, "sharding", None)
    if not isinstance(sharding, jax.sharding.Sharding):
      raise ValueError(
          f"{label}: leaf {name!r} has no valid JAX sharding: {sharding!r}"
      )
    procs = frozenset(int(d.process_index) for d in sharding.device_set)
    if expected is None:
      expected = procs
      expected_name = name
    elif procs != expected:
      raise ValueError(
          f"{label}: leaf {name!r} spans processes {sorted(procs)}, which"
          f" differs from leaf {expected_name!r} on {sorted(expected)}"
      )
  if not expected:
    raise ValueError(f"{label}: no device processes found across weights")
  return tuple(sorted(expected))


def build_work_unit_metadata(
    unit: weight_sync.WorkUnitId,
    arrays: Mapping[str, Any],
    process_indices: Sequence[int],
    checksums: Mapping[str, float | int] | None = None,
) -> weight_sync.WorkUnitMetadata:
  """Builds wire-safe `WorkUnitMetadata` describing `arrays`."""
  variables = tuple(
      weight_sync.TensorMetadata(
          name=name,
          shape=tuple(array.shape),
          mesh_shape=(1,) * array.ndim,
          layout=tuple(reversed(range(array.ndim))),
          item_size=array.dtype.itemsize,
          layer_idx=index,
          dtype=str(array.dtype),
      )
      for index, (name, array) in enumerate(sorted(arrays.items()))
  )
  return weight_sync.WorkUnitMetadata(
      unit=unit,
      variables=variables,
      transport_mode=ici_handler.TRANSPORT_MODE,
      use_ffi=False,
      process_indices=tuple(process_indices),
      devices_per_process=len(ici_transport.local_devices()),
      checksums=dict(checksums) if checksums is not None else None,
  )


def full_checksums(arrays: Mapping[str, Any]) -> dict[str, float | int]:
  """Returns the checksums of every array in `arrays`, by canonical key."""
  names = sorted(arrays)
  return weight_utils.compute_checksums(
      names, [arrays[n] for n in names], sample=None, canonical_keys=True
  )


def process_report() -> dict[str, Any]:
  """Returns this worker's process index and JAX world view for `check`."""
  return {
      "process": int(jax.process_index()),
      "world": sorted({int(d.process_index) for d in jax.devices()}),
  }


class IciSourceSynchronizer:
  """Trainer-side ICI endpoint that publishes and sends converted weights."""

  def __init__(self, job_name: str):
    """Initializes the synchronizer for `job_name`.

    Args:
      job_name: Logical work-unit job name published to `IciHandler`.
    """
    self.job_name = job_name
    self._lock = threading.Lock()
    self._arrays: dict[str, Any] = {}
    self._metrics: dict[str, float] = {}

  @property
  def bound(self) -> bool:
    """Whether converted weight arrays are currently bound for a sync round."""
    with self._lock:
      return bool(self._arrays)

  def bind(self, state: Any) -> None:
    """Binds this round's weights, already converted to the rollout layout.

    Args:
      state: PyTree of converted rollout-layout weight arrays.

    Raises:
      ValueError: If `state` contains no transferable weights or duplicate
        canonical leaf keys.
    """
    arrays = named_arrays(state, f"ici[{self.job_name}]")
    with self._lock:
      self._arrays = arrays
    logging.info(
        "%s bound %d arrays for ICI weight sync",
        self.job_name,
        len(arrays),
    )

  def d2h(self, sync_request: Any = None) -> None:
    """No-op: ICI transfers keep weights on device without host staging.

    Args:
      sync_request: Unused coordinator sync request.
    """
    del sync_request

  def checksums(self, sample: int = 3) -> Mapping[str, float | int]:
    """Returns sample L1 checksums of the currently bound arrays.

    Args:
      sample: Maximum number of individual tensors to include in the summary.

    Returns:
      Mapping of checksum metric names to scalar values.
    """
    with self._lock:
      arrays = dict(self._arrays)
    names = sorted(arrays)
    return weight_utils.compute_checksums(
        names, [arrays[n] for n in names], sample=sample
    )

  def metrics(self) -> Mapping[str, float]:
    """Returns timing and byte-count metrics from the last ICI transfer.

    Returns:
      Copy of the metrics dictionary recorded by the most recent `transfer`.
    """
    with self._lock:
      return dict(self._metrics)

  def work_unit_metadata(self) -> weight_sync.WorkUnitMetadata:
    """Returns wire-safe metadata for the currently bound source weights.

    Returns:
      `WorkUnitMetadata` describing all bound leaves, process placement, and
      optional verification checksums when `VERIFY_WEIGHTS` is enabled.

    Raises:
      RuntimeError: If `bind()` has not been called or weights were released.
    """
    with self._lock:
      arrays = dict(self._arrays)
    if not arrays:
      raise RuntimeError(f"{self.job_name}: bind() must run before metadata")
    processes = uniform_process_indices(arrays, f"ici[{self.job_name}]")
    return build_work_unit_metadata(
        weight_sync.WorkUnitId(job_name=self.job_name),
        arrays,
        processes,
        # Destinations compare every tensor against these after the transfer.
        full_checksums(arrays)
        if env_utils.parse_env_bool("VERIFY_WEIGHTS")
        else None,
    )

  def check(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Reports this process and validates its part of `request["plan"]`.

    Args:
      request: Coordinator check payload containing `"plan"` (a `TransferPlan`
        or None for world discovery).

    Returns:
      Dictionary reporting this worker's `"process"` index and `"world"` view.
    """
    plan = request["plan"]
    if plan is not None:
      ici_transport.check_plan(plan, source=self._source_for(plan))
    return process_report()

  def transfer(self, request: Mapping[str, Any]) -> Mapping[str, float]:
    """Executes the ICI transfer collectives as a source or bystander.

    Args:
      request: Coordinator transfer payload containing `"plan"`.

    Returns:
      Mapping of wall-clock stage timings and bytes transferred.
    """
    plan = request["plan"]
    metrics = dict(ici_transport.execute(plan, source=self._source_for(plan)))
    with self._lock:
      self._metrics = metrics
    return dict(metrics)

  def _source_for(
      self, plan: ici_transport.TransferPlan
  ) -> Mapping[str, Any] | None:
    # A trainer process outside this round's source role joins as a bystander.
    if jax.process_index() in plan.source_processes:
      with self._lock:
        return dict(self._arrays)
    return None

  def release(self, sync_request: Any = None) -> None:
    """Drops this round's references so converted copies can be freed.

    Args:
      sync_request: Unused coordinator sync request.
    """
    del sync_request
    with self._lock:
      self._arrays = {}

  def abort(self, sync_request: Any = None) -> None:
    """Releases bound references on an aborted sync round.

    Args:
      sync_request: Unused coordinator sync request.
    """
    self.release(sync_request)

  def close(self) -> None:
    """Releases bound references on teardown."""
    self.release()
