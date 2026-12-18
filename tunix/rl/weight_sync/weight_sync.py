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

"""Transport-neutral contracts for orchestrated weight synchronization.

Workers, the coordinator, and public results exchange the concrete
`WorkUnitId` and `WorkUnitMetadata` types below. The coordinator depends only
on `WeightSyncHandler`, so a checkpoint, file, or network implementation does
not need to expose another transport's identifiers, protos, or planner options.

The TPU Raiden implementation lives in `raiden_handler.py`. Keeping it in a
separate module makes this contract importable without importing Raiden.
"""

from __future__ import annotations

import abc
import dataclasses
import itertools
import logging
import math
import numbers
from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable

from tunix.common import datatypes as common_datatypes

_logger = logging.getLogger(__name__)

WeightSyncMode = common_datatypes.WeightSyncMode
DEFAULT_WEIGHT_SYNC_MODE = common_datatypes.DEFAULT_WEIGHT_SYNC_MODE

# Suffix appended to a weight's canonical name to form its delta patch name.
PATCH_NAME_SUFFIX = "#delta_patch"

# Key in `WeightSyncRequest.extra_config` carrying the base generation to diff
# against, or None when the round must be FULL.
BASE_GENERATION_KEY = "delta_base_generation"
# Bytes per element of a delta patch variable: segments are arrays of 32-bit
# words.
PATCH_ITEM_SIZE = 4


@dataclasses.dataclass(frozen=True)
class WorkUnitId:
  """Transport-neutral identity for one participant's data work unit.

  The four fields are intentionally sufficient to map losslessly onto
  Raiden's identifier, but none of them requires Raiden.  In particular,
  `data_replica_idx` must not be dropped: two data-parallel replicas may own
  the same named tensor under the same job replica.
  """

  job_name: str
  job_replica_id: str = ""
  data_name: str = ""
  data_replica_idx: int = 0

  def __post_init__(self) -> None:
    if not self.job_name:
      raise ValueError("work-unit job_name must not be empty")
    if self.data_replica_idx < 0:
      raise ValueError("work-unit data_replica_idx must be non-negative")


def _is_positive_int(value: Any) -> bool:
  """Returns True when `value` is a positive `int` (excluding `bool`)."""
  return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_patch_capacity(name: str, patch_capacity: Optional[int]) -> None:
  """Raises ValueError if `patch_capacity` is invalid or set on a weight."""
  if patch_capacity is None:
    return
  if not name.endswith(PATCH_NAME_SUFFIX):
    raise ValueError(
        f"variable {name!r}: patch_capacity may only be set on"
        f" {PATCH_NAME_SUFFIX!r} variables, got {patch_capacity!r}"
    )
  if not _is_positive_int(patch_capacity):
    raise ValueError(
        f"variable {name!r}: patch_capacity must be a positive int when set,"
        f" got {patch_capacity!r}"
    )


@dataclasses.dataclass(frozen=True)
class TensorMetadata:
  """Describes a single weight tensor inside a work unit.

  A work unit may carry several variables. `layer_idx` is a stable batching
  ordinal that transports may use when planning groups; transports that do
  not need it may ignore it.

  Attributes:
    name: Variable name.
    shape: Shape of the tensor.
    mesh_shape: Mesh shape for this tensor.
    layout: Layout mapping.
    item_size: Bytes per element.
    layer_idx: Stable batching ordinal.
    sharding_spec: The mesh axis name sharding each TENSOR dimension, empty
      string where that dimension is replicated. This is the subset of JAX
      `PartitionSpec` used by the Tunix/JAX adapters: `P(None, "y")` is `("",
      "y")`. A dimension sharded over the product of several axes -- JAX
      `P(("x", "y"))`, as MoE weights get when tensor and attention-data
      parallelism are combined -- is the axes joined by commas, major first:
      `("x,y",)`. Together with the work unit's physical `mesh_axes`, it maps
      device coordinates onto the variable's logical mesh. A concrete transport
      must reject forms its wire representation cannot encode.  TODO(tunix-dev):
      replace the comma-joined string with a structured per-dimension tuple,
      e.g. `((), ("tp",), ("attention_dp", "tp"))`. The string form makes every
      consumer re-parse it and reserves the comma. Needs the Raiden handler and
      the MaxText adapter migrated together.
    global_shard_indices: Global shard index of each shard this variable is
      published from, in shard order. Lets a transport pair source and
      destination shards explicitly instead of inferring them from mesh
      geometry, which expert parallelism breaks. Empty means unreported.
    patch_capacity: Optional per-shard changed-element capacity advertised by a
      source delta-patch variable. `None` for regular weight variables and
      destination patch variables.
  """

  name: str
  shape: tuple[int, ...]
  mesh_shape: tuple[int, ...]
  layout: tuple[int, ...]
  item_size: int
  layer_idx: int = 0
  sharding_spec: tuple[str, ...] = ()
  global_shard_indices: tuple[int, ...] = ()
  patch_capacity: Optional[int] = None

  def __post_init__(self) -> None:
    rank = len(self.shape)
    if not self.name:
      raise ValueError("variable name must not be empty")
    if not self.shape or any(not _is_positive_int(dim) for dim in self.shape):
      raise ValueError(f"variable {self.name!r} has invalid shape {self.shape}")
    if len(self.mesh_shape) != rank or any(
        dim <= 0 for dim in self.mesh_shape
    ):
      raise ValueError(
          f"variable {self.name!r}: mesh_shape {self.mesh_shape} must have"
          f" rank {rank} and positive dimensions"
      )
    # Tunix/JAX adapters use both full minor-to-major permutations such as
    # (1, 0) and partial layouts such as (-1, 0), where -1 denotes a
    # replicated tensor dimension. The neutral contract therefore validates
    # only the common rank requirement; each concrete handler validates the
    # layout forms its transport can encode.
    if len(self.layout) != rank:
      raise ValueError(
          f"variable {self.name!r}: layout {self.layout} must have rank"
          f" {rank}"
      )
    if not _is_positive_int(self.item_size):
      raise ValueError(
          f"variable {self.name!r}: item_size must be positive, got"
          f" {self.item_size}"
      )
    if self.layer_idx < 0:
      raise ValueError(
          f"variable {self.name!r}: layer_idx must be non-negative"
      )
    if self.sharding_spec and len(self.sharding_spec) != rank:
      raise ValueError(
          f"variable {self.name!r}: sharding_spec {self.sharding_spec} must"
          f" have rank {rank}"
      )
    named_axes = [
        a for axis in self.sharding_spec for a in axis.split(",") if a
    ]
    if len(named_axes) != len(set(named_axes)):
      raise ValueError(
          f"variable {self.name!r}: a mesh axis may not shard two tensor"
          f" dimensions: {self.sharding_spec}"
      )
    _validate_patch_capacity(self.name, self.patch_capacity)


def patch_tensor_metadata(
    weight: TensorMetadata,
    *,
    segment_words: int,
    layer_idx: int,
    source_mesh_shape: Optional[tuple[int, ...]] = None,
    patch_capacity: Optional[int] = None,
) -> TensorMetadata:
  """Builds the `#delta_patch` variable metadata paired with `weight`.

  Source manifests omit `source_mesh_shape` (defaulting to
  `weight.mesh_shape`) and set `patch_capacity`. Destination manifests pass the
  trainer's `source_mesh_shape` so the patch tensor's leading dimensions match
  the source shard grid while `mesh_shape` keeps the destination's placement,
  and leave `patch_capacity` as `None`.

  Args:
    weight: Weight variable metadata this patch variable pairs with.
    segment_words: Number of 32-bit words per delta segment.
    layer_idx: Batching ordinal for the patch variable.
    source_mesh_shape: Leading shard-grid dimensions of the patch tensor;
      defaults to `weight.mesh_shape` for source manifests.
    patch_capacity: Optional per-shard changed-element capacity advertised on
      source patch variables (`None` for destination patch variables).

  Returns:
    `TensorMetadata` describing the paired `#delta_patch` variable.

  Raises:
    ValueError: If `source_mesh_shape` rank differs from `weight.shape` or if
      any resulting `TensorMetadata` field is invalid.
  """
  leading_shape = (
      weight.mesh_shape if source_mesh_shape is None else source_mesh_shape
  )
  if len(leading_shape) != len(weight.shape):
    raise ValueError(
        f"variable {weight.name!r}: source_mesh_shape {leading_shape} must"
        f" have rank {len(weight.shape)}"
    )
  rank = len(weight.shape) + 1
  return TensorMetadata(
      name=weight.name + PATCH_NAME_SUFFIX,
      shape=(*leading_shape, segment_words),
      mesh_shape=(*weight.mesh_shape, 1),
      layout=tuple(reversed(range(rank))),
      item_size=PATCH_ITEM_SIZE,
      layer_idx=layer_idx,
      sharding_spec=(*weight.sharding_spec, "") if weight.sharding_spec else (),
      global_shard_indices=weight.global_shard_indices,
      patch_capacity=patch_capacity,
  )


def _parse_tensor_metadata(variables_raw: Any) -> tuple[TensorMetadata, ...]:
  """Normalizes raw manifest entries into `TensorMetadata` tuples."""
  variables: list[TensorMetadata] = []
  for v in variables_raw:
    if isinstance(v, TensorMetadata):
      variables.append(v)
    elif isinstance(v, dict):
      variables.append(
          TensorMetadata(
              name=v["name"],
              shape=tuple(v["shape"]),
              mesh_shape=tuple(v["mesh_shape"]),
              layout=tuple(v["layout"]),
              item_size=v["item_size"],
              layer_idx=int(v.get("layer_idx", 0)),
              sharding_spec=tuple(v.get("sharding_spec", ())),
              global_shard_indices=tuple(v.get("global_shard_indices", ())),
              patch_capacity=v.get("patch_capacity"),
          )
      )
    elif hasattr(v, "name"):
      variables.append(
          TensorMetadata(
              name=v.name,
              shape=tuple(v.shape),
              mesh_shape=tuple(v.mesh_shape),
              layout=tuple(v.layout),
              item_size=v.item_size,
              layer_idx=int(getattr(v, "layer_idx", 0)),
              sharding_spec=tuple(getattr(v, "sharding_spec", ())),
              global_shard_indices=tuple(
                  getattr(v, "global_shard_indices", ())
              ),
              patch_capacity=getattr(v, "patch_capacity", None),
          )
      )
  return tuple(variables)


def _parse_delta_device_statuses(raw: Any) -> tuple[str, ...]:
  """Normalizes raw `delta_device_statuses` into a tuple of strings."""
  if raw is None:
    return ()
  if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
    raise TypeError(
        "WorkUnitMetadata.delta_device_statuses must be a sequence of"
        f" strings or None, got {raw!r}"
    )
  return tuple(raw)


def _sanitize_d2h_s(value: Any) -> Optional[float]:
  """Sanitizes `WorkUnitMetadata.d2h_s`, dropping invalid values with warning."""
  if value is None:
    return None
  is_numpy_bool = (
      type(value).__module__ == "numpy"
      and type(value).__name__ in ("bool", "bool_")
  )
  if (
      isinstance(value, bool)
      or is_numpy_bool
      or not isinstance(value, numbers.Real)
  ):
    _logger.warning(
        "Ignoring invalid WorkUnitMetadata.d2h_s (expected non-negative finite"
        " real number, got %r).",
        value,
    )
    return None
  try:
    fval = float(value)
  except (OverflowError, TypeError, ValueError):
    _logger.warning(
        "Ignoring out-of-range WorkUnitMetadata.d2h_s (expected non-negative"
        " finite real number, got %r).",
        value,
    )
    return None
  if not math.isfinite(fval) or fval < 0.0:
    _logger.warning(
        "Ignoring out-of-range WorkUnitMetadata.d2h_s (expected non-negative"
        " finite real number, got %r).",
        value,
    )
    return None
  return 0.0 if fval == 0.0 else fval


@dataclasses.dataclass(frozen=True)
class HostDescriptor:
  """One physical host's endpoints within a multi-host SPMD work unit.

  When multiple hosts hold disjoint shards of one logical SPMD work unit, the
  coordinator merges their per-host `WorkUnitMetadata` into one logical unit
  and records each contributing host here so network transports can attach
  each host's control endpoint and owned shard addresses explicitly.

  Attributes:
    job_replica_id: Stable per-host identifier within the work unit (e.g. `"0"`,
      `"1"`), unique across `WorkUnitMetadata.host_descriptors`.
    control_plane_rpc_address: Optional control-plane RPC listener address for
      this host.
    shards: Data-plane addresses served by this host, in shard order.
  """

  job_replica_id: str
  control_plane_rpc_address: str
  shards: tuple[str, ...]

  def __post_init__(self) -> None:
    if not isinstance(self.job_replica_id, str):
      raise TypeError(
          "HostDescriptor.job_replica_id must be a str, got"
          f" {self.job_replica_id!r}"
      )
    if not self.job_replica_id.strip():
      raise ValueError(
          "HostDescriptor.job_replica_id must be non-empty, got"
          f" {self.job_replica_id!r}"
      )
    if not isinstance(self.control_plane_rpc_address, str):
      raise TypeError(
          "HostDescriptor.control_plane_rpc_address must be a str, got"
          f" {self.control_plane_rpc_address!r}"
      )
    if not isinstance(self.shards, tuple) or any(
        not isinstance(s, str) for s in self.shards
    ):
      raise TypeError(
          "HostDescriptor.shards must be a tuple of strings, got"
          f" {self.shards!r}"
      )
    if not self.shards or any(not s.strip() for s in self.shards):
      raise ValueError(
          "HostDescriptor.shards must be a non-empty tuple of non-empty"
          f" strings, got {self.shards!r}"
      )


def _parse_host_descriptors(raw: Any) -> tuple[HostDescriptor, ...]:
  """Normalizes raw `host_descriptors` into a tuple of `HostDescriptor`."""
  if raw is None:
    return ()
  if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
    raise TypeError(
        "WorkUnitMetadata.host_descriptors must be a sequence of"
        f" HostDescriptor or mapping, got {raw!r}"
    )
  descriptors: list[HostDescriptor] = []
  for entry in raw:
    if isinstance(entry, HostDescriptor):
      descriptors.append(entry)
    elif isinstance(entry, Mapping):
      shards_raw = entry["shards"]
      if isinstance(shards_raw, (str, bytes, bytearray)) or not isinstance(
          shards_raw, Sequence
      ):
        raise TypeError(
            "HostDescriptor.shards must be a sequence of strings, got"
            f" {shards_raw!r}"
        )
      descriptors.append(
          HostDescriptor(
              job_replica_id=entry["job_replica_id"],
              control_plane_rpc_address=entry["control_plane_rpc_address"],
              shards=tuple(shards_raw),
          )
      )
    else:
      raise TypeError(
          "WorkUnitMetadata.host_descriptors entries must be HostDescriptor"
          f" or mapping, got {entry!r}"
      )
  return tuple(descriptors)


def replica_sort_key(replica_id: str) -> tuple[int, int | str]:
  """Orders numeric host replica IDs (treating ``""`` as 0) before strings."""
  if not replica_id:
    return (0, 0)
  try:
    return (0, int(replica_id))
  except ValueError:
    return (1, replica_id)


def validate_disjoint_host_endpoints(
    hosts: Sequence[tuple[str, str, Sequence[str]]],
    *,
    owner_label: str,
    require_control_address: bool = False,
) -> None:
  """Validates unique non-overlapping control endpoints and data shards.

  Args:
    hosts: Sequence of ``(host_label, control_plane_rpc_address, shards)``.
    owner_label: Prefix used in error messages (e.g., ``"work unit ..."``).
    require_control_address: Whether every host must supply at least one
      non-empty control-plane endpoint.

  Raises:
    ValueError: If control addresses or data shards overlap across hosts, or
      if ``require_control_address`` is true and a host lacks one.
  """
  seen_ctrl: set[str] = set()
  seen_shards: set[str] = set()
  for host_label, control_address, shards in hosts:
    host_eps = [ep.strip() for ep in control_address.split(",") if ep.strip()]
    if require_control_address and not host_eps:
      raise ValueError(
          f"{owner_label}: host {host_label!r} requires a non-empty"
          " control_plane_rpc_address"
      )
    dup_eps = seen_ctrl.intersection(host_eps)
    if dup_eps:
      raise ValueError(
          f"{owner_label}: duplicate control_plane_rpc_address"
          f" {sorted(dup_eps)!r} across hosts"
      )
    host_shards = set(shards)
    dup_shards = seen_shards.intersection(host_shards)
    if dup_shards:
      raise ValueError(
          f"{owner_label}: overlapping data-plane shards"
          f" {sorted(dup_shards)!r} across hosts"
      )
    seen_ctrl.update(host_eps)
    seen_shards.update(host_shards)


def _validate_host_descriptors(
    host_descriptors: tuple[HostDescriptor, ...],
    shards: tuple[str, ...],
) -> None:
  """Validates `WorkUnitMetadata.host_descriptors` against `shards`."""
  if not isinstance(host_descriptors, tuple) or any(
      not isinstance(host, HostDescriptor) for host in host_descriptors
  ):
    raise TypeError(
        "WorkUnitMetadata.host_descriptors must be a tuple of HostDescriptor,"
        f" got {host_descriptors!r}"
    )
  if not host_descriptors:
    return
  replica_ids = [host.job_replica_id for host in host_descriptors]
  if len(set(replica_ids)) != len(replica_ids):
    raise ValueError(
        "WorkUnitMetadata.host_descriptors must have unique job_replica_id"
        f" values, got {replica_ids!r}"
    )
  descriptor_shards = tuple(
      itertools.chain.from_iterable(host.shards for host in host_descriptors)
  )
  if descriptor_shards != shards:
    raise ValueError(
        "WorkUnitMetadata.host_descriptors shards must match"
        f" WorkUnitMetadata.shards in order: got {descriptor_shards!r} vs"
        f" {shards!r}"
    )


@dataclasses.dataclass(frozen=True)
class WorkUnitMetadata:
  """Wire-safe metadata describing one source or destination work unit.

  This is the concrete, transport-neutral contract between workers and the
  coordinator.  Network transports use the endpoint fields; checkpoint/file
  handlers may leave them empty and consume only the identity and tensor
  placement metadata.  A concrete handler is responsible for validating the
  subset it needs and translating it into its own wire representation.

  One instance describes one independently addressable work unit. A
  multi-host participant therefore normally returns one per physical host.

  Wire safety: instances cross process boundaries via cloudpickle when workers
  are remote. Every field must stay plain Python data. No `jax.Array`, no
  device buffers.

  Attributes:
    unit: Stable identity, e.g. WorkUnitId(job_name="trainer").
    shards: Data-plane addresses, one "ip:port" per participating shard. Repeats
      are expected: a process serving several local devices shares one transfer
      port, so the list may carry repeated addresses while preserving the shard
      count.
    control_plane_rpc_address: Optional listener address used by transports that
      send commands back to workers.
    global_shape: Global shape of the tensor, when the unit carries exactly one.
    mesh_shape: Physical JAX mesh shape for this work unit. For a variable's
      logical per-tensor mesh, see `TensorMetadata.mesh_shape`.
    layout: minor_to_major layout mapping.
    item_size: Bytes per element.
    variables: Multi-variable manifest. When a unit carries several tensors this
      is populated instead of the single-tensor fields above.
    mesh_axes: Names of the mesh axes, in mesh order, e.g. ("fsdp", "tp") or the
      ("x", "y") a jax.sharding.Mesh was built with. The counterpart to a
      variable's `sharding_spec`: the spec names axes, this says which physical
      mesh dimension each name is. Both sides are needed before the a transport
      can map device coordinates without guessing axes from equal dimension
      sizes.
    transport_mode: Transport this unit is bound on, e.g. "ffi", "tcp", or "fs".
      None means unreported, not a default. Source and destination need not
      match.
    use_ffi: `transport_mode == "ffi"` as a bool, for consumers that would
      otherwise compare strings. None when unreported.
    artifact_uri: Optional URI or directory path of a prepared checkpoint
      artifact staged by a file/object-store source for this round.
    checksums: Optional wire-safe per-tensor/aggregate L1 checksum dictionary
      computed by the source when weight verification is enabled.
    auto_h2d: Whether a destination work unit's transport streams received
      chunks directly into device HBM during `transfer()` (`True`) or stages
      them into host memory for an explicit deferred H2D (`False`). `None` when
      unreported.
    delta_device_statuses: Set only by a source that delta-encodes its weights:
      what each of this unit's devices reported after encoding this round's
      patches, as `delta_round_policy.SenderStatus` values ("ok", "overflow",
      "no_base"). Empty for every other unit.
    d2h_s: Optional source-side device-to-host staging time in seconds for this
      round, reported by the source work unit (e.g. trainer D2H transfer into
      host staging). Excluded from equality and hashing because per-round timing
      varies across rounds. `None` when unreported.
    host_descriptors: Optional per-host endpoint descriptors populated when
      multiple SPMD hosts are stitched into one logical work unit. Empty for
      single-host units.
  """

  unit: WorkUnitId
  shards: tuple[str, ...] = ()
  control_plane_rpc_address: str = ""
  global_shape: Optional[tuple[int, ...]] = None
  mesh_shape: Optional[tuple[int, ...]] = None
  layout: Optional[tuple[int, ...]] = None
  item_size: Optional[int] = None
  variables: tuple[TensorMetadata, ...] = ()
  mesh_axes: Optional[tuple[str, ...]] = None
  transport_mode: Optional[str] = None
  use_ffi: Optional[bool] = None
  artifact_uri: Optional[str] = None
  # Excluded from `__hash__`: a dict is unhashable, and every other field is a
  # tuple/scalar precisely so the frozen metadata stays hashable. Still part of
  # `__eq__`, which is consistent because equal objects keep equal hashes.
  checksums: Optional[dict[str, float | int]] = dataclasses.field(
      default=None, hash=False
  )
  auto_h2d: Optional[bool] = None
  delta_device_statuses: tuple[str, ...] = ()
  # Excluded from `__eq__` and `__hash__`: per-round D2H timing varies every
  # round and must not affect metadata equality, hashability, or cache keys.
  d2h_s: Optional[float] = dataclasses.field(
      default=None, compare=False, hash=False
  )
  host_descriptors: tuple[HostDescriptor, ...] = ()

  def __post_init__(self) -> None:
    if self.global_shape is not None and (
        not isinstance(self.global_shape, tuple)
        or not self.global_shape
        or any(not _is_positive_int(dim) for dim in self.global_shape)
    ):
      raise ValueError(
          "WorkUnitMetadata.global_shape must be a non-empty tuple of positive"
          f" ints when set, got {self.global_shape!r}"
      )
    if self.item_size is not None and not _is_positive_int(self.item_size):
      raise ValueError(
          "WorkUnitMetadata.item_size must be a positive int when set, got"
          f" {self.item_size!r}"
      )
    if self.artifact_uri is not None and not self.artifact_uri.strip():
      raise ValueError(
          "WorkUnitMetadata.artifact_uri must not be empty when set"
      )
    if self.auto_h2d is not None and not isinstance(self.auto_h2d, bool):
      raise TypeError(
          "WorkUnitMetadata.auto_h2d must be a bool or None, got"
          f" {self.auto_h2d!r}"
      )
    if not isinstance(self.delta_device_statuses, tuple) or any(
        not isinstance(status, str) for status in self.delta_device_statuses
    ):
      raise TypeError(
          "WorkUnitMetadata.delta_device_statuses must be a tuple of strings,"
          f" got {self.delta_device_statuses!r}"
      )
    if any(not status.strip() for status in self.delta_device_statuses):
      raise ValueError(
          "WorkUnitMetadata.delta_device_statuses entries must be non-empty,"
          f" got {self.delta_device_statuses!r}"
      )
    if self.d2h_s is not None:
      object.__setattr__(self, "d2h_s", _sanitize_d2h_s(self.d2h_s))
    _validate_host_descriptors(self.host_descriptors, self.shards)

  @classmethod
  def from_dict(cls, d: Any) -> WorkUnitMetadata:
    """Reconstructs WorkUnitMetadata from a dictionary or returns metadata directly."""
    if isinstance(d, cls):
      return d
    if not isinstance(d, dict):
      raise TypeError(f"Expected WorkUnitMetadata or dict, got {type(d)}")

    unit_raw = d.get("unit")
    if isinstance(unit_raw, dict):
      unit = WorkUnitId(**unit_raw)
    elif isinstance(unit_raw, WorkUnitId):
      unit = unit_raw
    else:
      unit = WorkUnitId(job_name=str(unit_raw or "destination"))

    return cls(
        unit=unit,
        shards=tuple(d.get("shards", ())),
        control_plane_rpc_address=str(d.get("control_plane_rpc_address", "")),
        global_shape=(
            tuple(d["global_shape"])
            if d.get("global_shape") is not None
            else None
        ),
        mesh_shape=(
            tuple(d["mesh_shape"]) if d.get("mesh_shape") is not None else None
        ),
        layout=tuple(d["layout"]) if d.get("layout") is not None else None,
        item_size=d.get("item_size"),
        variables=_parse_tensor_metadata(d.get("variables", ())),
        mesh_axes=(
            tuple(d["mesh_axes"]) if d.get("mesh_axes") is not None else None
        ),
        transport_mode=d.get("transport_mode"),
        use_ffi=d.get("use_ffi"),
        artifact_uri=(
            str(d["artifact_uri"])
            if d.get("artifact_uri") is not None
            else None
        ),
        checksums=(
            dict(d["checksums"]) if d.get("checksums") is not None else None
        ),
        auto_h2d=d.get("auto_h2d"),
        delta_device_statuses=_parse_delta_device_statuses(
            d.get("delta_device_statuses")
        ),
        d2h_s=d.get("d2h_s"),
        host_descriptors=_parse_host_descriptors(d.get("host_descriptors")),
    )


def dict_to_metadata(d: Any) -> WorkUnitMetadata:
  """Reconstructs WorkUnitMetadata from a dictionary (delegates to WorkUnitMetadata.from_dict)."""
  return WorkUnitMetadata.from_dict(d)


@dataclasses.dataclass(frozen=True)
class TransferResult:
  """Outcome of one weight transfer."""

  req_id: str
  success: bool
  message: str = ""


class TransferOutcomeUnknownError(RuntimeError):
  """The transfer RPC's outcome is unknown, NOT known-failed.

  Raised after a controller future has been created when driving that future,
  waiting for another driver, or reading its final status fails, or when the
  controller reports `STATUS_FAILED` or a non-terminal status. `STATUS_FAILED`
  does not guarantee that dispatched worker pushes have drained, and
  `auto_h2d=True` destinations stream directly into live device memory, so
  workers may still be writing into shared staging buffers or live device
  weights may have been partially overwritten. Callers must treat this like a
  transfer deadline -- no rollback, no source release -- never like a failed
  transfer.
  """


class WeightSyncHandler(abc.ABC):
  """The transport interface the coordinator drives.

  The coordinator sees only this. It does not know how bytes move, only that
  units are registered and transfers run.
  """

  @abc.abstractmethod
  def register_work_unit(self, metadata: WorkUnitMetadata) -> None:
    """Registers one source or destination work unit with the transport.

    Registration is keyed by the unit id, so re-registering the same unit
    replaces its entry rather than adding one. Destination units register on
    the first round, whenever their registration metadata or worker incarnation
    changes, and after any uncommitted round; source units register each round
    and transports whose registrations persist across transfers (such as
    `RaidenHandler`) may deduplicate unchanged registrations internally.
    Handlers must not rely on per-round `register_work_unit` side effects for
    unchanged destination incarnations.

    There is deliberately no per-round `unregister`: registration is a
    replace-by-id operation, and handler lifetime cleanup belongs in `close`.
    """

  @abc.abstractmethod
  def transfer(
      self,
      src_units: Sequence[WorkUnitId],
      dst_units: Sequence[WorkUnitId],
      req_id: Optional[str] = None,
      generation: Optional[int] = None,
  ) -> TransferResult:
    """Moves weights from the source units to the destination units.

    This is a blocking call and returns once a terminal outcome is known.
    Callers running an event loop wrap it in an executor.
    """

  @property
  @abc.abstractmethod
  def mode(self) -> WeightSyncMode:
    """Transport mode reported for coordinator telemetry."""

  @property
  def transfers_from_staged_copy(self) -> bool:
    """Whether `transfer` reads only what `prepare_weight_sync` staged.

    True by default. A handler whose `transfer` reads the source's live
    weights must override this to return False: a source may train again as
    soon as it has staged its weights, and the coordinator refuses a round
    given `source_prepared` for such a handler.
    """
    return True

  @property
  def accepts_destination_superset(self) -> bool:
    """Whether destinations may stay registered with their full variable set.

    True when the transport schedules transfers strictly from the registered
    source variables and ignores unmatched destination variables (for example
    `RaidenHandler`). Keeping destinations registered on their full superset
    avoids re-registering every destination on FULL <-> DELTA switches while
    preserving the transport's plan cache.
    """
    return False

  @property
  def releases_source_after_transfer(self) -> bool:
    """Whether source staging is unused once `transfer` returns success.

    False by default so pull-on-H2D transports (such as checkpoint-backed
    `FSHandler`, where destinations read the staged artifact during
    `weight_sync`) keep source staging alive until the round finishes.
    Push-to-destination transports whose `transfer` copies bytes into
    destination memory before returning (such as `RaidenHandler` and
    `BasicWeightSyncHandler`) override this to True so the coordinator can
    overlap `release_weight_sync` with destination H2D and publish.
    """
    return False

  def close(self) -> None:
    """Releases any transport resources. Optional for implementations."""


@runtime_checkable
class WeightSyncSource(Protocol):
  """The trainer side of a round.

  This is a structural protocol: a trainer worker satisfies it by implementing
  the methods below and does not inherit from the orchestrator layer. Keeping
  that direction avoids coupling the worker abstraction to its coordinator.

  Metadata is the return value of the per-round prepare call rather than a
  separately polled property. The same objects are registered and carried in
  the round's request, so a handler always sees the identity and placement
  information for exactly the version that was prepared. Because the default
  Raiden handler transfers with `skip_d2h=True`, a Raiden source must stage
  host bytes (D2H) before `prepare_weight_sync` returns; a file handler may
  instead write a checkpoint and return metadata naming that prepared
  artifact.
  """

  async def prepare_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Sequence[WorkUnitMetadata]:
    """Stages this round's weights and returns their transport metadata.

    Returns one entry per independently addressable work unit. A network
    transport commonly uses one unit per physical host/listener, so a
    multi-host source returns several. Wire-safe values only; no device
    arrays.

    Args:
      sync_request: Optional request context for the sync round.
      **kwargs: Additional transport-specific options.
    """
    ...

  async def release_weight_sync(
      self, sync_request: Any = None, **kwargs: Any
  ) -> Any:
    """Releases this round's staging.

    Called on every exit path except an UNKNOWN_TRANSFER_STATE round (a
    possibly-live transfer may still be reading the staging). Idempotent, and
    must be safe to call while a timed-out prepare for the same round is still
    running remotely.

    Args:
      sync_request: Optional request context for the sync round.
      **kwargs: Additional transport-specific options.
    """
    ...


@runtime_checkable
class WeightSyncDestination(Protocol):
  """The sampler side of a round.

  `pre_weight_sync` / `weight_sync` / `post_weight_sync` are `RolloutWorker`'s
  existing method names used with their documented meanings. What this
  protocol adds on top of the names is the contract that makes rollback
  possible (see module docstring): real admission gating in pre, staging-only
  H2D in weight_sync, atomic idempotent publish in post, an abort path, and
  `WorkerRoundTracker` semantics behind every phase.
  """

  async def bind_weight_sync(self) -> None:
    """Binds this worker's destination-side transport resources.

    Idempotent; called for uncached destinations (first round, new or restarted
    incarnations, `delta_layers` changes, or after any uncommitted round), while
    steady-state live incarnations reuse cached bind/metadata after pre-quiesce
    `get_weight_sync_status` verification. A network transport normally keeps
    its listener endpoints stable across calls; a restarted worker binds fresh
    resources here and the round's replacement registration picks them up.

    Deliberately a separate step from `pre_weight_sync`: the metadata is
    essentially the endpoints, which exist only after bind, and bind,
    metadata collection and registration all run while the worker is STILL
    SERVING. Folding bind into pre would move all three inside the downtime
    window. The failure classes also differ: a bind failure needs no
    rollback because nothing is quiesced yet, while a pre failure already
    requires the abort path.

    Deliberately not named `initialize`: `Worker.initialize` is an abstract
    method on the base class, driven by `LifecycleDriver.bring_up`, and this
    is a distinct later step that needs the model arrays to exist.
    """
    ...

  async def get_weight_sync_metadata(
      self,
  ) -> Sequence[WorkUnitMetadata]:
    """Transport metadata for this worker, one entry per physical host.

    Called while the worker is still serving; collection and registration cost
    no downtime. Wire-safe values only; no device arrays.
    """
    ...

  async def pre_weight_sync(self, sync_request: Any, **kwargs: Any) -> Any:
    """Quiesces the worker so the arriving weights have somewhere to land.

    Must actually gate admission: stop accepting new requests, drain or cancel
    in-flight ones, drop the prefix cache, free the KV cache. The worker is
    not serving from the moment this returns until post or abort. Merely
    setting a pause flag does not satisfy this.

    Args:
      sync_request: Request context for the sync round.
      **kwargs: Additional transport-specific options.
    """
    ...

  async def weight_sync(self, sync_request: Any, **kwargs: Any) -> Any:
    """Materializes the received weights into the staging copy.

    Called only after the transport reported success. A Raiden/JAX worker
    performs H2D from host staging here; a file-backed worker may load its
    prepared checkpoint. It must not touch the serving copy and records the
    pending policy version for post to publish.

    Args:
      sync_request: Request context for the sync round.
      **kwargs: Additional transport-specific options.
    """
    ...

  async def post_weight_sync(self, sync_request: Any, **kwargs: Any) -> Any:
    """Publishes the pending weights atomically, rebuilds caches, resumes.

    Must be idempotent for the round key: a retry after a lost reply, or
    after a crash between publishing and recording, must converge to the
    same committed state rather than fail or double-apply.

    Args:
      sync_request: Request context for the sync round.
      **kwargs: Additional transport-specific options.
    """
    ...

  async def abort_weight_sync(self, sync_request: Any, **kwargs: Any) -> Any:
    """Rolls back to serving the previous weights.

    Invalidates this round's staging -- physically or logically: a
    destination whose synchronizer stays bound to the staging buffers cannot
    free them, and instead must guarantee nothing publishes them (the
    tracker's refusal to commit an aborted round is that guarantee).
    Rebuilds the KV cache, resumes admission on the old weights. Never
    touches the serving copy. Idempotent, and safe to call at any phase of a
    round including before pre completed.

    There is deliberately no weight copy-back: `weight_sync` writes the
    staging copy only, so serving still holds the previous weights. Making
    the round unpublishable plus restoring admission and KV therefore IS the
    entire rollback. This is the coordinator's internal failure path
    (partial pre, failed transfer, failed H2D, cancellation), not a
    user-facing API; serving the previous version is the normal state
    between any two syncs, and the alternative on every such failure would
    be a fleet restart that lands on the same old version far more
    expensively.

    Args:
      sync_request: Request context for the sync round.
      **kwargs: Additional transport-specific options.
    """
    ...

  async def get_weight_sync_status(self) -> Mapping[str, Any]:
    """The worker's view of its current round: `WorkerRoundTracker.report()`.

    Consulted by the coordinator both before quiescing cached destinations on
    steady-state rounds (to verify liveness and detect silent in-place restarts)
    and whenever a phase RPC fails (to distinguish a lost reply from unfinished
    work).
    """
    ...
