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

"""Layer 2A: Universal Batch Assembly (batch_assembly.py) following Orchestrator V2.

Generic tensor packing utility for unbatched `RLTrainerPayload` objects (or
custom objects with token arrays). Supports:
- 1D Sequence Packing (`SequencePackedBatchAssembler`) for Flash/FlexAttention
(>90% MXU).
- Simple 2D Rectangular Padding (`PaddedBatchAssembler`).

# TODO: Align SequencePackedBatchAssembler with the rest of the ecosystem and
potentially move to a common library.
"""

import collections
from collections.abc import Iterator, Mapping, Sequence, Set as AbstractSet
import dataclasses
import functools
import itertools
from typing import Any, Generic, NamedTuple, Protocol, TypeVar
from absl import logging
import numpy as np
from tunix.common import configs as common_configs
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.common import lineage
from tunix.dist_rl.worker import otel_metrics
from tunix.rl import packing

T = TypeVar("T")

_BATCH_ID_PREFIX: str = "batch"


@dataclasses.dataclass(frozen=True, kw_only=True)
class PaddingStats:
  """Per-row token occupancy of one assembled microbatch.

  Attributes:
    row_valid_tokens: `[B]` number of real (non-padding) tokens in each row.
    row_num_sequences: `[B]` number of trajectories placed in each row. Rows
      with 0 sequences are fully padded filler rows.
    row_capacity: Static token capacity of every row (`max_packed_len` for
      sequence packing, `max_prompt_length + max_response_length` for padding).
  """

  row_valid_tokens: np.ndarray
  row_num_sequences: np.ndarray
  row_capacity: int

  def __post_init__(self):
    if self.row_valid_tokens.ndim != 1:
      raise ValueError(
          "row_valid_tokens must be 1D, got shape"
          f" {self.row_valid_tokens.shape}."
      )
    if self.row_num_sequences.shape != self.row_valid_tokens.shape:
      raise ValueError(
          "row_num_sequences shape"
          f" {self.row_num_sequences.shape} does not match row_valid_tokens"
          f" shape {self.row_valid_tokens.shape}."
      )
    if self.row_valid_tokens.size == 0:
      raise ValueError("PaddingStats requires at least one row.")
    if self.row_capacity <= 0:
      raise ValueError(
          f"row_capacity must be positive, got {self.row_capacity}."
      )
    if np.any(self.row_valid_tokens < 0) or np.any(
        self.row_valid_tokens > self.row_capacity
    ):
      raise ValueError(
          f"row_valid_tokens must lie in [0, {self.row_capacity}], got"
          f" {self.row_valid_tokens.tolist()}."
      )
    if np.any(self.row_num_sequences < 0):
      raise ValueError(
          "row_num_sequences must be non-negative, got"
          f" {self.row_num_sequences.tolist()}."
      )
    if self.valid_tokens == 0:
      raise ValueError("PaddingStats requires at least one valid token.")

  @property
  def num_rows(self) -> int:
    return int(self.row_valid_tokens.size)

  @property
  def valid_tokens(self) -> int:
    return int(self.row_valid_tokens.sum())

  @property
  def capacity_tokens(self) -> int:
    return self.num_rows * self.row_capacity

  @property
  def padding_ratio(self) -> float:
    """Fraction of the `[B, row_capacity]` microbatch that is padding."""
    return 1.0 - self.valid_tokens / self.capacity_tokens

  @property
  def row_fill(self) -> np.ndarray:
    """`[B]` fraction of each row occupied by real tokens."""
    return self.row_valid_tokens / self.row_capacity

  @property
  def row_imbalance(self) -> float:
    """Max-over-mean of per-row valid tokens; 1.0 means perfectly balanced."""
    return float(self.row_valid_tokens.max() / self.row_valid_tokens.mean())

  def telemetry_metadata(self) -> dict[str, int | float]:
    """Returns token counts and readiness timestamp for TrainerWorker OTel."""
    return {
        otel_metrics.VALID_TOKENS_METADATA_KEY: self.valid_tokens,
        otel_metrics.CAPACITY_TOKENS_METADATA_KEY: self.capacity_tokens,
        otel_metrics.MB_READY_TIME_S_METADATA_KEY: otel_metrics.now_s(),
    }


def summarize_padding_stats(
    stats: Sequence[PaddingStats],
) -> dict[str, float]:
  """Aggregates per-microbatch padding stats of one optimizer step.

  Args:
    stats: Padding stats of every microbatch sent to the trainer in the step.

  Returns:
    Mapping of metric name to value:
      ratio: token-weighted padding fraction over the whole step.
      microbatch_ratio_{mean,max,min}: padding fraction across microbatches.
      microbatch_imbalance: max-over-mean of valid tokens across microbatches.
      row_imbalance_{mean,max}: per-microbatch row max-over-mean, aggregated.
      row_fill_{min,max}: per-row occupancy extremes over all rows.
      empty_rows: number of fully padded rows holding no sequence.
      sequences_per_row_{mean,max}: trajectories per row over all rows.
      valid_tokens / capacity_tokens: step totals.
  """
  if not stats:
    raise ValueError("summarize_padding_stats requires at least one entry.")
  valid = np.array([s.valid_tokens for s in stats], dtype=np.float64)
  capacity = np.array([s.capacity_tokens for s in stats], dtype=np.float64)
  mb_ratio = np.array([s.padding_ratio for s in stats])
  row_imbalance = np.array([s.row_imbalance for s in stats])
  row_fill = np.concatenate([s.row_fill for s in stats])
  row_num_sequences = np.concatenate([s.row_num_sequences for s in stats])
  return {
      "ratio": float(1.0 - valid.sum() / capacity.sum()),
      "microbatch_ratio_mean": float(mb_ratio.mean()),
      "microbatch_ratio_max": float(mb_ratio.max()),
      "microbatch_ratio_min": float(mb_ratio.min()),
      "microbatch_imbalance": float(valid.max() / valid.mean()),
      "row_imbalance_mean": float(row_imbalance.mean()),
      "row_imbalance_max": float(row_imbalance.max()),
      "row_fill_min": float(row_fill.min()),
      "row_fill_max": float(row_fill.max()),
      "empty_rows": float(np.sum(row_num_sequences == 0)),
      "sequences_per_row_mean": float(row_num_sequences.mean()),
      "sequences_per_row_max": float(row_num_sequences.max()),
      "valid_tokens": float(valid.sum()),
      "capacity_tokens": float(capacity.sum()),
  }


class AssembledBatch(NamedTuple):
  """Microbatch payload paired with optimizer-update completion status."""

  payload: datatypes.RLTrainerPayload
  is_final_batch: bool
  padding_stats: PaddingStats
  trajectory_ids: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class RoutedExpertsSpec:
  """Static MoE routing shape and wire encoding expected on assembled batches.

  Attributes:
    num_layers: Number of routed MoE layers (`L`).
    top_k: Number of selected experts per token (`K`).
    encoding: Wire encoding (`"int16"`, `"uint8"`, or `"uint10"`).
  """

  num_layers: int
  top_k: int
  encoding: packing.RoutedExpertsWireEncoding

  def __post_init__(self) -> None:
    if (
        isinstance(self.num_layers, bool)
        or not isinstance(self.num_layers, int)
        or self.num_layers <= 0
    ):
      raise ValueError(
          f"num_layers must be a positive int, got {self.num_layers!r}."
      )
    if (
        isinstance(self.top_k, bool)
        or not isinstance(self.top_k, int)
        or self.top_k <= 0
    ):
      raise ValueError(f"top_k must be a positive int, got {self.top_k!r}.")
    if self.encoding not in ("int16", "uint8", "uint10"):
      raise ValueError(
          "encoding must be one of ('int16', 'uint8', 'uint10'), got"
          f" {self.encoding!r}."
      )


@dataclasses.dataclass(kw_only=True)
class _SequencePackedPlanState:
  """Opaque placement state for one planned sequence-packed chunk."""

  bin_entries: tuple[
      tuple[tuple[packing.PackItem, str, datatypes.RLTrainerPayload], ...], ...
  ]
  carried: tuple[str, ...]
  max_segments: int
  owner: object
  reset_epoch: int
  consumed: bool = False


@dataclasses.dataclass(kw_only=True)
class _PaddedPlanState:
  """Opaque placement state for one planned PaddedBatchAssembler chunk."""

  chunk: tuple[datatypes.RLTrainerPayload, ...]
  owner: object
  reset_epoch: int
  consumed: bool = False


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class BatchPlan:
  """Planned microbatch placement emitted before fetching staged routing.

  Each `BatchPlan` owns a unique popped chunk of trajectories and uses
  object-identity equality (`eq=False`). It must be materialized at most once
  via `pack_planned_batch` on the same assembler instance before `reset()`.

  Attributes:
    refs: Unique `RoutedExpertsRef`s required to materialize this microbatch, in
      deterministic placement order.
    is_final_batch: Whether this microbatch completes an optimizer update.
    placement_state: Opaque assembler-internal placement state for this chunk.
  """

  refs: tuple[datatypes.RoutedExpertsRef, ...]
  is_final_batch: bool
  placement_state: _SequencePackedPlanState | _PaddedPlanState = (
      dataclasses.field(repr=False)
  )


def _validate_routed_experts_spec(
    spec: RoutedExpertsSpec,
) -> RoutedExpertsSpec:
  """Validates a non-None `RoutedExpertsSpec` argument."""
  if not isinstance(spec, RoutedExpertsSpec):
    raise TypeError(f"Expected RoutedExpertsSpec, got {type(spec).__name__}.")
  return spec


def _unique_routed_experts_refs(
    items: Sequence[datatypes.RLTrainerPayload],
) -> tuple[datatypes.RoutedExpertsRef, ...]:
  """Returns unique non-None `routed_experts_ref`s in placement order."""
  return tuple(
      dict.fromkeys(
          it.routed_experts_ref
          for it in items
          if it.routed_experts_ref is not None
      )
  )


def _reject_unresolved_refs(
    items: Sequence[datatypes.RLTrainerPayload], caller: str
) -> None:
  """Raises `ValueError` if any item has an unresolved `routed_experts_ref`."""
  if any(it.routed_experts_ref is not None for it in items):
    raise ValueError(
        f"{caller} cannot pack unresolved routed_experts_ref; use ingest() +"
        " plan_next_batch() + pack_planned_batch()."
    )


def _validate_plan_state(
    state: _SequencePackedPlanState | _PaddedPlanState,
    *,
    owner: object,
    reset_epoch: int,
) -> None:
  """Validates single-assembler, current-epoch, single-use `BatchPlan` state."""
  if state.owner is not owner:
    raise RuntimeError(
        "BatchPlan belongs to a different BatchAssembler instance."
    )
  if state.reset_epoch != reset_epoch:
    raise RuntimeError("Cannot pack a stale BatchPlan created before reset().")
  if state.consumed:
    raise RuntimeError(
        "BatchPlan has already been consumed by pack_planned_batch()."
    )


def _or_fallback_routed_experts(
    routed: np.ndarray | None,
    batch_size: int,
    seq_len: int,
    spec: RoutedExpertsSpec | None,
) -> np.ndarray | None:
  """Allocates an all-unset `routed_experts` buffer when `routed` is None."""
  if routed is not None or spec is None:
    return routed
  return packing.alloc_batched_routed_experts(
      batch_size, seq_len, (spec.num_layers, spec.top_k), spec.encoding
  )


def _fill_one_chunk_entries(
    entries: Sequence[tuple[packing.PackItem, str, datatypes.RLTrainerPayload]],
    *,
    pack_size: int,
    budget: int,
    max_segments: int,
    segment_alignment_boundary: int,
    max_images_per_row: int | None = None,
    max_visual_tokens_per_row: int | None = None,
    max_audios_per_row: int | None = None,
) -> tuple[
    tuple[
        tuple[tuple[packing.PackItem, str, datatypes.RLTrainerPayload], ...],
        ...,
    ],
    list[tuple[packing.PackItem, str, datatypes.RLTrainerPayload]],
]:
  """Selects one FFD chunk over `(PackItem, trajectory_id, payload)` entries."""
  if (
      max_images_per_row is not None
      or max_visual_tokens_per_row is not None
      or max_audios_per_row is not None
  ):
    if max_images_per_row is not None and max_images_per_row <= 0:
      raise ValueError(
          f"max_images_per_row must be positive, got {max_images_per_row}."
      )
    if (
        max_visual_tokens_per_row is not None
        and max_visual_tokens_per_row <= 0
    ):
      raise ValueError(
          "max_visual_tokens_per_row must be positive, got"
          f" {max_visual_tokens_per_row}."
      )
    if max_audios_per_row is not None and max_audios_per_row <= 0:
      raise ValueError(
          f"max_audios_per_row must be positive, got {max_audios_per_row}."
      )
    order = sorted(
        range(len(entries)),
        key=lambda idx: entries[idx][0].num_tokens,
        reverse=True,
    )
    bins: list[list[tuple[packing.PackItem, str, datatypes.RLTrainerPayload]]] = (
        []
    )
    bin_tokens: list[int] = []
    bin_images: list[int] = []
    bin_vis_tokens: list[int] = []
    bin_audios: list[int] = []
    leftover_indices: list[int] = []
    align = max(1, int(segment_alignment_boundary))
    for idx in order:
      entry = entries[idx]
      n_tok = entry[0].num_tokens
      n_img = (
          0
          if entry[2].images is None
          else int(np.asarray(entry[2].images).shape[0])
      )
      n_vis = (
          0
          if entry[2].visual_embeds is None
          else int(np.asarray(entry[2].visual_embeds).shape[0])
      )
      n_aud = (
          0
          if entry[2].audios is None
          else int(np.asarray(entry[2].audios).shape[0])
      )
      if n_tok > budget:
        raise ValueError(
            f"Sequence length {n_tok} exceeds packing budget {budget}."
        )
      if max_images_per_row is not None and n_img > max_images_per_row:
        raise ValueError(
            f"Trajectory carries {n_img} images, exceeding packed row image"
            f" budget {max_images_per_row}."
        )
      if (
          max_visual_tokens_per_row is not None
          and n_vis > max_visual_tokens_per_row
      ):
        raise ValueError(
            f"Trajectory carries {n_vis} visual tokens, exceeding packed row"
            f" visual token budget {max_visual_tokens_per_row}."
        )
      if max_audios_per_row is not None and n_aud > max_audios_per_row:
        raise ValueError(
            f"Trajectory carries {n_aud} audio clips, exceeding packed row"
            f" audio clip budget {max_audios_per_row}."
        )
      placed = False
      for b_idx, cur_bin in enumerate(bins):
        if len(cur_bin) >= max_segments:
          continue
        if (
            max_images_per_row is not None
            and bin_images[b_idx] + n_img > max_images_per_row
        ):
          continue
        if (
            max_visual_tokens_per_row is not None
            and bin_vis_tokens[b_idx] + n_vis > max_visual_tokens_per_row
        ):
          continue
        if (
            max_audios_per_row is not None
            and bin_audios[b_idx] + n_aud > max_audios_per_row
        ):
          continue
        used = bin_tokens[b_idx]
        start = ((used + align - 1) // align) * align if used > 0 else 0
        if start + n_tok <= budget:
          cur_bin.append(entry)
          bin_tokens[b_idx] = start + n_tok
          bin_images[b_idx] += n_img
          bin_vis_tokens[b_idx] += n_vis
          bin_audios[b_idx] += n_aud
          placed = True
          break
      if not placed:
        if len(bins) < pack_size:
          bins.append([entry])
          bin_tokens.append(n_tok)
          bin_images.append(n_img)
          bin_vis_tokens.append(n_vis)
          bin_audios.append(n_aud)
        else:
          leftover_indices.append(idx)
    leftover_indices.sort()
    return (
        tuple(tuple(b) for b in bins),
        [entries[i] for i in leftover_indices],
    )
  ext = packing._packing_ext  # pylint: disable=protected-access
  if ext is not None and entries and pack_size > 0 and max_segments > 0:
    bin_indices, leftover_indices = ext.fill_one_chunk_fast(
        [entry[0].num_tokens for entry in entries],
        budget,
        pack_size,
        max_segments,
        segment_alignment_boundary,
    )
    return (
        tuple(tuple(entries[i] for i in b_idxs) for b_idxs in bin_indices),
        [entries[i] for i in leftover_indices],
    )
  pack_items = [entry[0] for entry in entries]
  id_to_entry = {id(item): entry for entry, item in zip(entries, pack_items)}
  bins, leftover = packing.fill_one_chunk(
      pack_items,
      pack_size=pack_size,
      budget=budget,
      max_segments=max_segments,
      segment_alignment_boundary=segment_alignment_boundary,
  )
  return (
      tuple(tuple(id_to_entry[id(it)] for it in b) for b in bins),
      [id_to_entry[id(it)] for it in leftover],
  )


def _resolve_fetched_routed_experts(
    ref: datatypes.RoutedExpertsRef,
    fetched: Mapping[datatypes.RoutedExpertsRef, np.ndarray],
    *,
    seq_len: int,
    spec: RoutedExpertsSpec,
) -> np.ndarray:
  """Validates and slices a fetched `routed_experts` array to `seq_len`."""
  if ref not in fetched:
    raise KeyError(f"Missing fetched routed_experts for {ref!r}.")
  raw = fetched[ref]
  if not isinstance(raw, np.ndarray):
    raise TypeError(
        f"Fetched routed_experts for {ref!r} must be a numpy array, got"
        f" {type(raw).__name__}."
    )
  try:
    enc = packing.routed_experts_encoding(raw, batched=False)
    logical = packing.routed_experts_logical_shape(raw, batched=False)
  except ValueError as exc:
    raise ValueError(
        f"Invalid fetched routed_experts for {ref!r}: {exc}"
    ) from exc
  if enc == "int16" and raw.dtype != np.int16:
    raise ValueError(
        f"Fetched int16 routed_experts for {ref!r} must have dtype int16, got"
        f" {raw.dtype}."
    )
  min_len = max(seq_len - 1, 0)
  if logical[0] < min_len:
    raise ValueError(
        f"Fetched routed_experts for {ref!r} length must be >= {min_len}"
        f" (seq_len - 1 for seq_len={seq_len}); got logical shape {logical}."
    )
  if (logical[1], logical[2]) != (spec.num_layers, spec.top_k):
    raise ValueError(
        f"Fetched routed_experts for {ref!r} (num_layers, top_k)"
        f" {(logical[1], logical[2])} does not match RoutedExpertsSpec"
        f" {(spec.num_layers, spec.top_k)}."
    )
  if enc != spec.encoding:
    raise ValueError(
        f"Fetched routed_experts for {ref!r} encoding {enc!r} does not match"
        f" RoutedExpertsSpec encoding {spec.encoding!r}."
    )
  return raw[:seq_len]


def _zeros_or_none(
    enabled: bool, shape: tuple[int, ...]
) -> np.ndarray | None:
  return np.zeros(shape, dtype=np.float32) if enabled else None


def _dummy_routed_experts_and_metadata(
    with_routed_experts: bool,
    batch_size: int,
    seq_len: int,
    routed_experts_encode_mode: packing.RoutedExpertsEncodeMode,
) -> tuple[np.ndarray | None, dict[str, Any]]:
  if not with_routed_experts:
    return None, {}
  packing.validate_routed_experts_encode_config(
      routed_experts_encode_mode, None
  )
  return (
      np.empty((batch_size, seq_len, 0, 0), dtype=np.int16),
      {
          "routed_experts_encode_fn": functools.partial(
              packing.encode_routed_experts,
              mode=routed_experts_encode_mode,
              batched=True,
          )
      },
  )


@dataclasses.dataclass
class BatchConfig:
  """Configuration for batch assembly.

  Attributes:
    pad_id: Token ID used for padding prompts and completions.
    eos_id: End-of-sequence token ID handed to the trainer loss and to actor
      re-scoring requests. When None, `StandardRLProgram` uses `pad_id`.
    mini_batch_size: Number of prompt groups per optimizer step.
    train_micro_batch_size: Number of sequences per trainer forward pass.
    max_prompt_length: Maximum prompt length for padding or budget validation.
    max_response_length: Maximum response length for padding or budget
      validation.
    max_seq_tokens_per_device: Maximum packed sequence tokens per accelerator
      device. When configured, SequencePackedBatchAssembler is used instead of
      PaddedBatchAssembler.
    max_seq_token_per_tpu: Deprecated alias for `max_seq_tokens_per_device`.
    max_segments_per_packed_row: Maximum segments per packed row when sequence
      packing is enabled.
    segment_alignment_boundary: Enforces that every packed sequence starts at an
      index that is a multiple of this value, padding any gaps. By default (1),
      sequences are packed tightly back-to-back. Use larger values to align with
      chunk boundaries for models with chunked processing (e.g., 64 for Qwen3.5
      GatedDeltaNet).
    num_data_shards: Total number of data-parallel shards on the trainer across
      all batch-sharded mesh axes (e.g., `fsdp * dp * fsdp_transpose * expert`
      in MaxText). Used as `pack_size` when sequence packing is enabled so the
      packed row count is evenly divisible by the trainer's batch sharding.
    image_batch_shape: Optional fixed [max_images, H, W, 3] visual media
      shape for padded GRPO.
  """

  pad_id: int = 0
  eos_id: int | None = None
  mini_batch_size: int = 4
  train_micro_batch_size: int = 1
  max_prompt_length: int | None = None
  max_response_length: int | None = None
  max_seq_tokens_per_device: int | None = None
  # TODO(b/583675740): Deprecate max_seq_token_per_tpu in favor of
  # max_seq_tokens_per_device.
  max_seq_token_per_tpu: int | None = None
  max_segments_per_packed_row: int | None = None
  segment_alignment_boundary: int = packing.DEFAULT_SEGMENT_ALIGNMENT_BOUNDARY
  num_data_shards: int | None = None
  image_batch_shape: tuple[int, int, int, int] | None = None
  audio_batch_shape: tuple[int, int] | None = None
  visual_embed_shape: tuple[int, int] | None = None
  deepstack_num_layers: int = 0
  use_mrope: bool = False

  def __post_init__(self) -> None:
    resolved = common_configs.resolve_seq_tokens_budget(
        self.max_seq_tokens_per_device,
        self.max_seq_token_per_tpu,
    )
    self.max_seq_tokens_per_device = resolved
    self.max_seq_token_per_tpu = resolved
    if (
        self.image_batch_shape is not None
        or self.audio_batch_shape is not None
        or self.visual_embed_shape is not None
    ) and (
        resolved is None
        and (
            self.max_prompt_length is None
            or self.max_response_length is None
        )
    ):
      raise ValueError(
          "image_batch_shape / audio_batch_shape / visual_embed_shape requires"
          " either fixed padded token lengths or max_seq_tokens_per_device"
          " sequence packing."
      )
    if self.deepstack_num_layers < 0:
      raise ValueError(
          "deepstack_num_layers must be non-negative, got"
          f" {self.deepstack_num_layers}."
      )


def _extract_trajectory_id(item: Any) -> str:
  """Extracts the standardized trajectory id from payload metadata."""
  metadata = getattr(item, "metadata", None) or {}
  return str(metadata.get("traj_id", ""))


class BatchAssembler(Generic[T], Protocol):
  """Universal batch assembly protocol for microbatch packing.

  Attributes:
    num_generations: Number of rollout trajectories / generations generated per
      prompt group (G). Must be a positive integer.
    mini_batch_size: Number of prompt groups per optimizer update.
    pad_id: Token ID the assembler pads with. The trainer loss derives attention
      masks and positions from it, so it must match the `BatchConfig.pad_id` the
      program hands to the trainer.
  """

  num_generations: int
  mini_batch_size: int
  pad_id: int

  @property
  def rollouts_per_optimizer_update(self) -> int:
    """Total number of rollouts expected per optimizer update."""
    return self.mini_batch_size * self.num_generations

  def set_routed_experts_spec(self, spec: RoutedExpertsSpec) -> None:
    """Configures static MoE routing shape and wire encoding for Relay batches.

    Both validates staged `routed_experts` arrays passed to `pack_planned_batch`
    and allocates an all-`UNSET_ROUTED_EXPERT` buffer when an assembled chunk
    contains zero routed trajectories, preserving static trainer pytree shape.

    Args:
      spec: Static `(num_layers, top_k, encoding)` routing specification.

    Raises:
      TypeError: If `spec` is not a `RoutedExpertsSpec` instance.
    """
    ...

  def ingest(
      self,
      items: Sequence[T],
  ) -> bool:
    """Buffers unbatched payloads and advances the optimizer-update counter.

    Args:
      items: Unbatched trajectory payloads (typically one prompt group of `G`
        generations) to validate and append to the internal rollout buffer.

    Returns:
      `True` when cumulative ingested rollouts reach or cross
      `rollouts_per_optimizer_update` (wrapping the internal counter modulo
      `rollouts_per_optimizer_update`), or `False` otherwise.

    Raises:
      ValueError: If the assembler validates items at ingest time (such as
        `SequencePackedBatchAssembler`) and an item is malformed or exceeds
        the row token budget (`PaddedBatchAssembler` defers item validation
        to packing time).
    """
    ...

  def plan_next_batch(
      self,
      *,
      drain_all: bool,
  ) -> BatchPlan | None:
    """Selects and pops the next ready microbatch placement from the buffer.

    Popped items become exclusively owned by the returned single-use
    `BatchPlan`; dropping a plan or failing to materialize it discards those
    items rather than returning them to the buffer.

    Args:
      drain_all: When `False`, emits a chunk only if buffered capacity can fill
        a complete microbatch (`>= batch_size * max_packed_len` tokens for
        sequence packing, or `>= batch_size` items for padding), holding back
        streaming tails for subsequent `ingest` calls. When `True`, drains even
        partial buffered tails and marks the final remaining chunk with
        `is_final_batch=True`.

    Returns:
      A single-use `BatchPlan` tied to this assembler instance, or `None` when
      insufficient buffered items exist to form a batch under `drain_all`.

    Raises:
      ValueError: If buffered items disagree on carried per-token fields.
    """
    ...

  def pack_planned_batch(
      self,
      plan: BatchPlan,
      fetched: Mapping[datatypes.RoutedExpertsRef, np.ndarray],
      *,
      failed_refs: AbstractSet[datatypes.RoutedExpertsRef] = frozenset(),
  ) -> AssembledBatch:
    """Materializes a single-use `BatchPlan` with `fetched` routing arrays.

    Args:
      plan: Unconsumed `BatchPlan` previously emitted by `plan_next_batch` on
        this same assembler instance during the current `reset()` epoch.
      fetched: Mapping containing every healthy `RoutedExpertsRef` in `plan.refs
        - failed_refs`. Each array must match the configured `RoutedExpertsSpec`
        `(num_layers, top_k)` and wire encoding (`dtype=int16` for `"int16"`,
        `uint8` for `"uint8"`/`"uint10"`) with logical token length `>= seq_len
        - 1`, and is sliced to `[:seq_len]`. Extra keys are ignored.
      failed_refs: Optional set of unrecoverable `RoutedExpertsRef`s whose
        owning trajectories are masked in place (`completion_mask = 0`,
        `advantages = 0`, `routed_experts = None` filled with
        `UNSET_ROUTED_EXPERT`).

    Returns:
      Packed `AssembledBatch` with `routed_experts_ref` cleared on the output
      batched payload.

    Raises:
      TypeError: If `plan` was created for a different assembler class or any
        value in `fetched` for `plan.refs` is not a `np.ndarray`.
      RuntimeError: If `plan` came from a different assembler instance, predates
        `reset()`, was already consumed, or requires `plan.refs` before
        `set_routed_experts_spec` was called.
      KeyError: If any `ref` in `plan.refs` is missing from `fetched`.
      ValueError: If any fetched array violates shape, length, dtype, or wire
        encoding requirements.
    """
    ...

  def feed(
      self,
      items: Sequence[T],
  ) -> Iterator[AssembledBatch]:
    """Synchronously ingests inline-routed items and yields ready microbatches.

    Equivalent to `ingest(items)` followed by lazy `plan_next_batch` +
    `pack_planned_batch(plan, {})`. Rejects unresolved `routed_experts_ref`.

    Args:
      items: Unbatched payloads without `routed_experts_ref`.

    Returns:
      Iterator of ready `AssembledBatch` microbatches, draining tail items at
      update boundaries.

    Raises:
      ValueError: If any item carries an unresolved `routed_experts_ref` or
        violates payload validation.
    """
    ...

  def flush(
      self,
  ) -> Iterator[AssembledBatch]:
    """Drains remaining buffered inline-routed items into padded microbatches.

    Resets the partial optimizer-update rollout counter and drains all buffered
    items with `drain_all=True`, marking the final emitted microbatch with
    `is_final_batch=True`.

    Returns:
      Iterator of remaining buffered `AssembledBatch` microbatches.

    Raises:
      ValueError: If any buffered item carries an unresolved
        `routed_experts_ref`.
    """
    ...

  def build_dummy_payload(
      self,
      *,
      with_old_per_token_logps: bool,
      with_ref_per_token_logps: bool,
      with_sampler_is_weights: bool = False,
      sampler_agreement_applied: bool = False,
      with_routed_experts: bool = False,
      routed_experts_encode_mode: packing.RoutedExpertsEncodeMode = "auto",
  ) -> datatypes.RLTrainerPayload:
    """Builds a synthetic microbatch with the exact static layout `feed()` emits.

    The trainer compiles one executable per payload pytree structure (field
    presence, shapes, dtypes), so a payload built here lets the trainer compile
    ahead of time and serve the first real microbatch from its JIT cache. Must
    not touch buffered rollouts or lineage counters.

    Args:
      with_old_per_token_logps: Whether real payloads carry behavior-policy
        logps (`old_per_token_logps`), i.e. the algorithm uses rollout logps.
      with_ref_per_token_logps: Whether real payloads carry reference-model
        logps (`ref_per_token_logps`), i.e. the algorithm needs a KL term.
      with_sampler_is_weights: Whether real payloads carry pre-computed
        importance/rejection-sampling weights (`sampler_is_weights`) from the
        non-fused sampler-trainer agreement path.
      sampler_agreement_applied: Value of the static `sampler_agreement_applied`
        pytree metadata flag on the payload.
      with_routed_experts: Whether real payloads carry MoE router indices
        (`routed_experts`) for router replay. When True, populates a 4D `[B, S,
        0, 0]` `int16` placeholder and a `routed_experts_encode_fn` entry in
        `metadata` so the trainer can expand and compact-encode the placeholder
        using its model config during `compile()`.
      routed_experts_encode_mode: Compact wire encoding mode (`"auto"`,
        `"uint8"`, `"uint10"`, or `"int16"`) bound into
        `metadata["routed_experts_encode_fn"]` when `with_routed_experts=True`.

    Returns:
      A batched payload whose `jax.tree.structure`, shapes and dtypes match
      what `feed()` / `flush()` yield under the same configuration.
    """
    ...

  # TODO (tunix-dev): we should not allow `start_batch_index` to be None once failure recovery logic is implemented.
  def reset(self, *, start_batch_index: int | None = None) -> None:
    """Resets internal state and discards optimizer-update progress.

    Unlike `flush()`, which emits remaining items as padded microbatches,
    `reset()` unconditionally drops any partially accumulated items or bins
    without packing or emitting them, and resets the optimizer-update rollout
    counter back to zero.

    This is typically invoked during pipeline aborts or error recovery (e.g.,
    when an RL program stage encounters an exception and incomplete rollouts
    must be purged to prevent state leakage into subsequent steps) or when
    restarting the orchestrator.

    Args:
      start_batch_index: Optional batch index to reset the microbatch lineage
        tracking counter (e.g., when resuming from a checkpoint). If None, the
        existing batch counter is preserved to maintain monotonic lineage
        tracking IDs.
    """
    ...


def _iter_sync_batches(
    assembler: BatchAssembler[datatypes.RLTrainerPayload],
    *,
    drain_all: bool,
) -> Iterator[AssembledBatch]:
  """Lazily yields assembled microbatches one chunk at a time."""
  while (plan := assembler.plan_next_batch(drain_all=drain_all)) is not None:
    # Clear `plan` and the yielded `AssembledBatch` from this generator frame
    # before suspending at `yield` so neither stays pinned across checkpointing
    # or weight-sync before the caller's next `next()` call.
    ready = [assembler.pack_planned_batch(plan, {})]
    del plan
    yield ready.pop()


def _left_pad(
    values: np.ndarray,
    length: int,
    *,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray]:
  arr = np.asarray(values, dtype=np.int32).reshape(-1)[-length:]
  out = np.full(length, pad_id, dtype=np.int32)
  mask = np.zeros(length, dtype=np.float32)
  if arr.size:
    out[-arr.size :] = arr
    mask[-arr.size :] = 1.0
  return out, mask


def _routed_experts_aligned(
    routed: np.ndarray,
    prompt_len: int,
    completion_len: int,
    max_prompt_length: int,
    max_response_length: int,
    *,
    out: np.ndarray,
) -> np.ndarray:
  """Lays one row of routing out over the padded `[prompt | completion]`.

  Mirrors how the token ids themselves are padded -- prompts right-aligned in
  the prompt window (keeping the tail, as `_left_pad` does) and completions
  left-aligned in the response window -- so replayed routing stays attached to
  the token it was captured for. Everything else is left unset.

  Args:
    routed: `[prompt_len + completion_len - 1 or prompt_len + completion_len,
      num_layers, top_k]` routing for one generation (`int16` or `uint8`, or 4D
      `uint10`). Only axis 0 (the per-token axis) is ever sliced below; the
      trailing axes are carried through untouched.
    prompt_len: Unpadded prompt length, i.e. where the completion starts.
    completion_len: Unpadded completion length.
    max_prompt_length: Padded prompt width.
    max_response_length: Padded completion width.
    out: Pre-initialized `[max_prompt_length + max_response_length, ...]` buffer
      (filled with `UNSET_ROUTED_EXPERT` for `int16` or `0` for
      `uint8`/`uint10`) to populate in-place.

  Returns:
    `[max_prompt_length + max_response_length, ...]`.
  """
  raw = np.asarray(routed)
  enc = packing.routed_experts_encoding(raw, batched=False)
  routed = (
      raw if enc in ("uint8", "uint10") else np.asarray(raw, dtype=np.int16)
  )
  min_len = max(prompt_len + completion_len - 1, 0)
  if routed.shape[0] < min_len:
    raise ValueError(
        f"routed_experts length must be >= {min_len} (prompt_len +"
        f" completion_len - 1 for prompt_len={prompt_len},"
        f" completion_len={completion_len}); got shape {routed.shape}"
    )
  # Prompts are left-padded, so an over-long one keeps its tail; completions are
  # right-padded, so an over-long one keeps its head.
  kept_prompt_start = max(prompt_len - max_prompt_length, 0)
  kept_prompt_len = prompt_len - kept_prompt_start
  kept_completion_end = prompt_len + min(completion_len, max_response_length)
  prompt_part = routed[kept_prompt_start:prompt_len]
  completion_part = routed[prompt_len:kept_completion_end]

  prompt_start_in_out = max_prompt_length - kept_prompt_len
  out[prompt_start_in_out : prompt_start_in_out + len(prompt_part)] = (
      prompt_part
  )
  out[max_prompt_length : max_prompt_length + len(completion_part)] = (
      completion_part
  )
  return out


def _right_pad(
    values: np.ndarray,
    length: int,
    *,
    pad_value: float | int = 0,
    dtype: Any = np.int32,
) -> tuple[np.ndarray, np.ndarray]:
  arr = np.asarray(values, dtype=dtype).reshape(-1)[:length]
  out = np.full(length, pad_value, dtype=dtype)
  mask = np.zeros(length, dtype=np.float32)
  if arr.size:
    out[: arr.size] = arr
    mask[: arr.size] = 1.0
  return out, mask


def _completion_aligned(
    values: Any | None,
    completion_len: int,
    max_response_length: int,
    *,
    fill_value: float = 0.0,
    prompt_len: int | None = None,
    full_completion_len: int | None = None,
) -> np.ndarray:
  if values is None:
    arr = np.full(completion_len, fill_value, dtype=np.float32)
  else:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 1:
      arr = np.full(completion_len, float(arr[0]), dtype=np.float32)
    elif prompt_len is not None and arr.size in (
        prompt_len + (full_completion_len or 0),
        prompt_len + completion_len,
    ):
      # Sequence-aligned `[P + C]` source: slice out the completion span.
      arr = arr[prompt_len:]
    if arr.size >= completion_len:
      arr = arr[:completion_len]
    else:
      arr = np.pad(arr, (0, completion_len - arr.size), constant_values=0.0)
  out, _ = _right_pad(
      arr,
      max_response_length,
      pad_value=0.0,
      dtype=np.float32,
  )
  return out


def with_ref_per_token_logps(
    batch: datatypes.RLTrainerPayload,
    ref_logps: datatypes.LogprobsResponse | np.ndarray,
) -> datatypes.RLTrainerPayload:
  """Returns a trainer batch carrying ref logps aligned to completion_ids."""
  if not isinstance(batch, datatypes.RLTrainerPayload):
    raise TypeError(
        "with_ref_per_token_logps expects a padded RLTrainerPayload from "
        f"BatchAssembler; got {type(batch).__name__}."
    )
  if isinstance(ref_logps, datatypes.LogprobsResponse):
    if ref_logps.error is not None:
      raise RuntimeError(ref_logps.error.message)
    ref_logps = ref_logps.per_token_logps
  ref_logps_arr = np.asarray(ref_logps, dtype=np.float32)
  completion_shape = np.asarray(batch.completion_ids).shape
  if ref_logps_arr.shape != completion_shape:
    raise ValueError(
        "Reference logps shape must match padded completion_ids shape: "
        f"got {ref_logps_arr.shape}, expected {completion_shape}."
    )
  return dataclasses.replace(batch, ref_per_token_logps=ref_logps_arr)


def _as_1d(values: Any, dtype: Any) -> np.ndarray:
  return np.asarray(values, dtype=dtype).reshape(-1)


def _require_unbatched(item: datatypes.RLTrainerPayload) -> None:
  """Requires that the given RLTrainerPayload is unbatched."""
  if item.completion_ids is None:
    raise ValueError(
        "RLTrainerPayload.completion_ids is required for sequence packing."
    )
  for name in (
      "prompt_ids",
      "prompt_mask",
      "completion_ids",
      "completion_mask",
  ):
    value = getattr(item, name)
    if value is None:
      continue
    rank = np.asarray(value).ndim
    if rank != 1:
      raise ValueError(
          f"RLTrainerPayload.{name} has rank {rank}; sequence packing takes"
          " UNBATCHED payloads -- pass the unbatched payloads that produced it."
      )


def to_pack_item(item: datatypes.RLTrainerPayload) -> packing.PackItem:
  """Converts an RLTrainerPayload to a packing.PackItem."""
  if (
      item.action_support_ids is not None
      or item.reference_support_logps is not None
      or item.reference_kl_weights is not None
  ):
    raise ValueError("Binary action supports require padded batch assembly.")
  ext = packing._packing_ext  # pylint: disable=protected-access
  if ext is not None:
    return ext.to_pack_item_fast(item, packing.PackItem)
  _require_unbatched(item)
  prompt = (
      np.zeros(0, dtype=np.int32)
      if item.prompt_ids is None
      else _as_1d(item.prompt_ids, np.int32)
  )
  completion = _as_1d(item.completion_ids, np.int32)
  p_len = prompt.shape[0]
  c_len = completion.shape[0]

  def resolve(values: Any, *, fill: float, name: str) -> np.ndarray:
    if values is None:
      return np.full(c_len, fill, dtype=np.float32)
    arr = _as_1d(values, np.float32)
    if arr.size == 1:
      return np.full(c_len, float(arr[0]), dtype=np.float32)
    if arr.size == p_len + c_len:
      arr = arr[p_len:]
    if arr.size == c_len:
      return arr
    raise ValueError(
        f"RLTrainerPayload.{name} has unexpected size {arr.size} which doesn't"
        f" match either completion length {c_len}; or whole sequence length"
        f" {p_len + c_len}."
    )

  completion_mask = resolve(
      item.completion_mask, fill=1.0, name="completion_mask"
  )

  per_token = {
      name: resolve(getattr(item, name), fill=0.0, name=name)
      for name in packing.PER_TOKEN_FIELDS
      if getattr(item, name) is not None
  }

  routed = None
  if item.routed_experts is not None:
    # `payload_builder._routed_experts_for` aligns routing to the
    # `[prompt | completion]` sequence; `PackItem` re-validates the
    # `(p + c - 1 or p + c, num_layers, top_k)` shape.
    raw_routed = np.asarray(item.routed_experts)
    if raw_routed.dtype == np.uint8:
      # Validate compact uint8/uint10 shape; raises ValueError on invalid 4D.
      packing.routed_experts_encoding(raw_routed, batched=False)
      routed = raw_routed
    else:
      routed = np.asarray(raw_routed, dtype=np.int16)

  return packing.PackItem(
      prompt_ids=prompt,
      completion_ids=completion,
      completion_mask=completion_mask,
      advantages=resolve(item.advantages, fill=0.0, name="advantages"),
      per_token=per_token,
      routed_experts=routed,
  )


def to_rl_trainer_payload(
    chunk: packing.PackedChunk,
    *,
    max_segments: int,
    trajectory_ids: tuple[str, ...] = (),
    lineage_context: lineage.LineageContext | None = None,
    padding_stats: PaddingStats | None = None,
    images: np.ndarray | None = None,
    audios: np.ndarray | None = None,
    audio_lengths: np.ndarray | None = None,
    visual_embeds: np.ndarray | None = None,
    deepstack_embeds: np.ndarray | None = None,
    mrope_positions: np.ndarray | None = None,
) -> datatypes.RLTrainerPayload:
  """Converts a packing.PackedChunk to an RLTrainerPayload."""
  n_rows = chunk.ids.shape[0]
  metadata: dict[str, Any] = {"trajectory_ids": trajectory_ids}
  if lineage_context is not None:
    metadata["lineage"] = lineage_context
  if padding_stats is not None:
    metadata.update(padding_stats.telemetry_metadata())
  return datatypes.RLTrainerPayload(
      prompt_ids=np.zeros((n_rows, 0), dtype=np.int32),
      prompt_mask=np.zeros((n_rows, 0), dtype=np.float32),
      completion_ids=chunk.ids,
      completion_mask=chunk.completion_mask,
      advantages=chunk.advantages,
      images=images,
      audios=audios,
      audio_lengths=audio_lengths,
      visual_embeds=visual_embeds,
      deepstack_embeds=deepstack_embeds,
      mrope_positions=mrope_positions,
      segment_ids=chunk.segment_ids,
      segment_positions=chunk.segment_positions,
      num_segments=max_segments + 1,
      # `packing.pack_chunk` pre-allocates one `[B, T, L, K]` buffer for the
      # whole chunk, or none if no item carries routing.
      routed_experts=chunk.routed_experts,
      metadata=metadata,
      **chunk.per_token,  # pyrefly: ignore[bad-argument-type]
  )


def _merge_batch_lineage(
    items: Sequence[Any],
    *,
    batch_id: str,
    attributes: Mapping[str, Any] | None = None,
) -> lineage.LineageContext | None:
  """Extracts and merges lineage contexts from a sequence of batch items.

  Args:
    items: Sequence of items that may carry lineage context in their metadata.
    batch_id: Tracking ID to assign to the merged batch context.
    attributes: Optional key-value metadata attached to the merge event.

  Returns:
    The merged LineageContext, or None if no upstream lineage contexts exist.
  """
  lineages = [
      it.metadata["lineage"]
      for it in items
      if isinstance(getattr(it, "metadata", None), Mapping)
      and it.metadata.get("lineage") is not None
  ]
  if not lineages:
    return None

  return lineage.LineageContext.merge(
      batch_id=batch_id,
      contexts=lineages,
      component="orchestrator.assembler",
      operation="pack",
      attributes=dict(attributes) if attributes else None,
  )


def _mask_failed_payload(
    payload: datatypes.RLTrainerPayload,
) -> datatypes.RLTrainerPayload:
  """Zeros completion_mask and advantages and clears routing on `payload`."""
  mask_src = (
      payload.completion_mask
      if payload.completion_mask is not None
      else payload.completion_ids
  )
  adv_src = (
      payload.advantages
      if payload.advantages is not None
      else payload.completion_ids
  )
  return dataclasses.replace(
      payload,
      completion_mask=np.zeros_like(np.asarray(mask_src, dtype=np.float32)),
      advantages=np.zeros_like(np.asarray(adv_src, dtype=np.float32)),
      routed_experts=None,
      routed_experts_ref=None,
  )


class SequencePackedBatchAssembler:
  """Sequence Packing: Concatenates items into dense `[B, max_packed_len]` buffers."""

  def __init__(
      self,
      *,
      batch_size: int,
      num_generations: int,
      mini_batch_size: int,
      max_packed_len: int = 8192,
      pad_id: int = 0,
      max_segments_per_packed_row: int | None = None,
      segment_alignment_boundary: int = (
          packing.DEFAULT_SEGMENT_ALIGNMENT_BOUNDARY
      ),
      start_batch_index: int = 0,
      image_batch_shape: tuple[int, int, int, int] | None = None,
      audio_batch_shape: tuple[int, int] | None = None,
      visual_embed_shape: tuple[int, int] | None = None,
      deepstack_num_layers: int = 0,
      use_mrope: bool = False,
  ):
    """Initializes SequencePackedBatchAssembler.

    Args:
      batch_size: Target batch dim for packed sequences.
      num_generations: Number of rollout generations per prompt group (G).
      mini_batch_size: Number of prompt groups per model update.
      max_packed_len: Maximum packed sequence length per row.
      pad_id: Token ID used for padding.
      max_segments_per_packed_row: Upper bound on the number of real segments
        that may be packed into a single row.
      segment_alignment_boundary: Enforces that every packed sequence starts at
        an index that is a multiple of this value, padding any gaps. By default
        (1), sequences are packed tightly back-to-back. Use larger values to
        align with chunk boundaries for models with chunked processing (e.g., 64
        for Qwen3.5 GatedDeltaNet).
      start_batch_index: Initial microbatch index offset for tracking IDs.
    """
    if batch_size <= 0:
      raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if num_generations <= 0:
      raise ValueError(
          f"num_generations must be positive, got {num_generations}."
      )
    if mini_batch_size <= 0:
      raise ValueError(
          f"mini_batch_size must be positive, got {mini_batch_size}."
      )
    if max_packed_len <= 0:
      raise ValueError(f"max_packed_len must be positive, got {max_packed_len}")
    if (
        max_segments_per_packed_row is not None
        and max_segments_per_packed_row <= 0
    ):
      raise ValueError(
          "max_segments_per_packed_row must be positive or None, got"
          f" {max_segments_per_packed_row}."
      )
    if segment_alignment_boundary <= 0:
      raise ValueError(
          "segment_alignment_boundary must be positive, got"
          f" {segment_alignment_boundary}."
      )
    self.batch_size = batch_size
    self.max_packed_len = max_packed_len
    self.pad_id = pad_id
    self.num_generations = num_generations
    self.mini_batch_size = mini_batch_size
    self.max_segments_per_packed_row = max_segments_per_packed_row
    self.segment_alignment_boundary = segment_alignment_boundary
    self._batch_counter = start_batch_index
    if image_batch_shape is not None and (
        len(image_batch_shape) != 4
        or image_batch_shape[-1] != 3
        or any(size < 1 for size in image_batch_shape)
    ):
      raise ValueError("image_batch_shape must be [max_images, H, W, 3].")
    self.image_batch_shape = image_batch_shape
    if audio_batch_shape is not None and (
        len(audio_batch_shape) != 2
        or any(size < 1 for size in audio_batch_shape)
    ):
      raise ValueError(
          "audio_batch_shape must be [max_audio_clips, max_audio_length]."
      )
    self.audio_batch_shape = audio_batch_shape
    if visual_embed_shape is not None and (
        len(visual_embed_shape) != 2
        or any(size < 1 for size in visual_embed_shape)
    ):
      raise ValueError(
          "visual_embed_shape must be [max_visual_tokens, embed_dim]."
      )
    self.visual_embed_shape = visual_embed_shape
    self.deepstack_num_layers = int(deepstack_num_layers)
    self.use_mrope = bool(use_mrope)

    # Each entry is `(PackItem, trajectory_id, raw_payload)` converted once.
    self._buffer: list[
        tuple[packing.PackItem, str, datatypes.RLTrainerPayload]
    ] = []
    self._buffered_tokens: int = 0
    self._carried_dirty: bool = False
    self._carried_cache: tuple[str, ...] = ()
    self._rollouts_since_update: int = 0
    self._routed_experts_spec: RoutedExpertsSpec | None = None
    self._plan_owner: object = object()
    self._reset_epoch: int = 0

  @property
  def rollouts_per_optimizer_update(self) -> int:
    """Total number of rollouts expected per optimizer update."""
    return self.mini_batch_size * self.num_generations

  def set_routed_experts_spec(self, spec: RoutedExpertsSpec) -> None:
    """Configures static MoE routing shape/encoding; see `BatchAssembler`."""
    self._routed_experts_spec = _validate_routed_experts_spec(spec)

  def _build_assembled_batch(
      self,
      chunk: packing.PackedChunk,
      *,
      placed: Sequence[packing.PackItem],
      traj_ids: tuple[str, ...],
      placed_items: Sequence[datatypes.RLTrainerPayload],
      row_valid_tokens: np.ndarray,
      row_num_sequences: np.ndarray,
      max_segments: int,
      is_final_batch: bool,
      images: np.ndarray | None = None,
      audios: np.ndarray | None = None,
      audio_lengths: np.ndarray | None = None,
      visual_embeds: np.ndarray | None = None,
      deepstack_embeds: np.ndarray | None = None,
      mrope_positions: np.ndarray | None = None,
  ) -> AssembledBatch:
    """Wraps a PackedChunk and its placement metadata into an AssembledBatch."""
    if any(item.routed_experts is not None for item in placed):
      num_unrouted = sum(
          item.routed_experts is None
          and bool(np.any(item.completion_mask != 0))
          for item in placed
      )
      if num_unrouted > 0:
        logging.warning(
            "Router replay: %d of %d packed trajectories carry no"
            " routed_experts; their tokens use the trainer's own gate.",
            num_unrouted,
            len(placed),
        )
    batch_tracking_id = f"{_BATCH_ID_PREFIX}_{self._batch_counter}"
    merged_lineage = _merge_batch_lineage(
        placed_items,
        batch_id=batch_tracking_id,
        attributes={
            "packing_type": "sequence_packed",
            "num_items": len(placed_items),
            "packed_len": self.max_packed_len,
        },
    )
    self._batch_counter += 1
    padding_stats = PaddingStats(
        row_valid_tokens=row_valid_tokens,
        row_num_sequences=row_num_sequences,
        row_capacity=self.max_packed_len,
    )
    payload = to_rl_trainer_payload(
        chunk,
        max_segments=max_segments,
        trajectory_ids=traj_ids,
        lineage_context=merged_lineage,
        padding_stats=padding_stats,
        images=images,
        audios=audios,
        audio_lengths=audio_lengths,
        visual_embeds=visual_embeds,
        deepstack_embeds=deepstack_embeds,
        mrope_positions=mrope_positions,
    )
    return AssembledBatch(
        payload=payload,
        is_final_batch=is_final_batch,
        padding_stats=padding_stats,
        trajectory_ids=traj_ids,
    )

  def ingest(
      self,
      items: Sequence[datatypes.RLTrainerPayload],
  ) -> bool:
    """Buffers unbatched payloads; see `BatchAssembler.ingest`."""
    new_entries: list[
        tuple[packing.PackItem, str, datatypes.RLTrainerPayload]
    ] = []
    ext = packing._packing_ext  # pylint: disable=protected-access
    if any(
        item.action_support_ids is not None
        or item.reference_support_logps is not None
        or item.reference_kl_weights is not None
        for item in items
    ):
      raise ValueError("Binary action supports require padded batch assembly.")
    for item in items:
      if item.images is not None:
        pixels = np.asarray(item.images)
        if (
            pixels.ndim != 4
            or pixels.shape[-1] != 3
            or not all(pixels.shape)
            or pixels.dtype != np.float32
            or not np.isfinite(pixels).all()
        ):
          raise ValueError("Computed images must be finite [N, H, W, 3] float32.")
        if self.image_batch_shape is not None:
          if (
              pixels.shape[0] > self.image_batch_shape[0]
              or pixels.shape[1:] != self.image_batch_shape[1:]
          ):
            raise ValueError(
                "Prepared pixels exceed packed image_batch_shape or disagree on HWC."
            )
      if item.visual_embeds is not None:
        vemb = np.asarray(item.visual_embeds)
        if vemb.ndim != 2 or not np.isfinite(vemb).all():
          raise ValueError("visual_embeds must be finite [V, D].")
        if self.visual_embed_shape is not None:
          if (
              vemb.shape[0] > self.visual_embed_shape[0]
              or vemb.shape[1] != self.visual_embed_shape[1]
          ):
            raise ValueError(
                f"visual_embeds shape {vemb.shape} exceeds visual_embed_shape"
                f" {self.visual_embed_shape}."
            )
      if item.deepstack_embeds is not None:
        ds = np.asarray(item.deepstack_embeds)
        if ds.ndim != 3 or not np.isfinite(ds).all():
          raise ValueError("deepstack_embeds must be finite [K, V, D].")
      if item.mrope_positions is not None:
        mr = np.asarray(item.mrope_positions)
        if mr.ndim != 2 or mr.shape[0] != 3:
          raise ValueError(
              f"Unbatched mrope_positions must be [3, L], got {mr.shape}."
          )
      if item.audios is not None:
        aud = np.asarray(item.audios)
        if aud.ndim != 2 or not all(aud.shape) or not np.isfinite(aud).all():
          raise ValueError("audios must be finite [N, L] float32 waveforms.")
        if item.audio_lengths is not None:
          alens = np.asarray(item.audio_lengths)
          if alens.ndim != 1 or alens.shape[0] != aud.shape[0]:
            raise ValueError(
                f"audio_lengths shape {alens.shape} does not match audios"
                f" {aud.shape}."
            )
        if self.audio_batch_shape is not None and (
            aud.shape[0] > self.audio_batch_shape[0]
            or aud.shape[1] > self.audio_batch_shape[1]
        ):
          raise ValueError(
              f"audios shape {aud.shape} exceeds audio_batch_shape"
              f" {self.audio_batch_shape}."
          )
    if ext is not None:
      ext.ingest_payloads_fast(
          items, self.max_packed_len, packing.PackItem, new_entries
      )
    else:
      for item in items:
        pack_item = to_pack_item(item)
        packing.validate_items([pack_item], self.max_packed_len)
        new_entries.append((pack_item, _extract_trajectory_id(item), item))
    if new_entries:
      self._buffer.extend(new_entries)
      self._buffered_tokens += sum(entry[0].num_tokens for entry in new_entries)
      self._carried_dirty = True
    self._rollouts_since_update += len(items)
    is_update_done = (
        self._rollouts_since_update >= self.rollouts_per_optimizer_update
    )
    if is_update_done:
      self._rollouts_since_update %= self.rollouts_per_optimizer_update
    return is_update_done

  def plan_next_batch(
      self,
      *,
      drain_all: bool,
  ) -> BatchPlan | None:
    """Plans and pops the next FFD-packed chunk; see `BatchAssembler`."""
    if not self._buffer:
      return None
    if not drain_all and (
        self._buffered_tokens < self.batch_size * self.max_packed_len
    ):
      return None
    if self._carried_dirty:
      self._carried_cache = packing.carried_per_token_fields(
          [entry[0] for entry in self._buffer]
      )
      self._carried_dirty = False
    carried = self._carried_cache
    max_segments = packing.effective_max_segments(
        self.max_packed_len, self.max_segments_per_packed_row
    )
    has_visual = self.image_batch_shape is not None or any(
        entry[2].images is not None for entry in self._buffer
    )
    max_images_per_row: int | None = None
    if self.image_batch_shape is not None:
      max_images_per_row = int(self.image_batch_shape[0])
    elif has_visual:
      max_images_per_row = max(
          int(np.asarray(entry[2].images).shape[0])
          for entry in self._buffer
          if entry[2].images is not None
      )
    max_visual_tokens_per_row: int | None = None
    if self.visual_embed_shape is not None:
      max_visual_tokens_per_row = int(self.visual_embed_shape[0])
    elif any(entry[2].visual_embeds is not None for entry in self._buffer):
      max_visual_tokens_per_row = max(
          int(np.asarray(entry[2].visual_embeds).shape[0])
          for entry in self._buffer
          if entry[2].visual_embeds is not None
      )
    max_audios_per_row: int | None = None
    if self.audio_batch_shape is not None:
      max_audios_per_row = int(self.audio_batch_shape[0])
    elif any(entry[2].audios is not None for entry in self._buffer):
      max_audios_per_row = max(
          int(np.asarray(entry[2].audios).shape[0])
          for entry in self._buffer
          if entry[2].audios is not None
      )
    bin_entries, leftover = _fill_one_chunk_entries(
        self._buffer,
        pack_size=self.batch_size,
        budget=self.max_packed_len,
        max_segments=max_segments,
        segment_alignment_boundary=self.segment_alignment_boundary,
        max_images_per_row=max_images_per_row,
        max_visual_tokens_per_row=max_visual_tokens_per_row,
        max_audios_per_row=max_audios_per_row,
    )
    self._buffer = leftover
    placed_entries = list(itertools.chain.from_iterable(bin_entries))
    self._buffered_tokens -= sum(e[0].num_tokens for e in placed_entries)
    if not self._buffer:
      self._carried_cache = ()
    refs = _unique_routed_experts_refs([entry[2] for entry in placed_entries])
    return BatchPlan(
        refs=refs,
        is_final_batch=drain_all and not self._buffer,
        placement_state=_SequencePackedPlanState(
            bin_entries=bin_entries,
            carried=carried,
            max_segments=max_segments,
            owner=self._plan_owner,
            reset_epoch=self._reset_epoch,
        ),
    )

  def pack_planned_batch(
      self,
      plan: BatchPlan,
      fetched: Mapping[datatypes.RoutedExpertsRef, np.ndarray],
      *,
      failed_refs: AbstractSet[datatypes.RoutedExpertsRef] = frozenset(),
  ) -> AssembledBatch:
    """Materializes a planned chunk; see `BatchAssembler.pack_planned_batch`."""
    state = plan.placement_state
    if not isinstance(state, _SequencePackedPlanState):
      raise TypeError(
          "SequencePackedBatchAssembler.pack_planned_batch expected a plan from"
          f" SequencePackedBatchAssembler, got {type(state).__name__}."
      )
    _validate_plan_state(
        state, owner=self._plan_owner, reset_epoch=self._reset_epoch
    )
    spec = self._routed_experts_spec
    if plan.refs and spec is None:
      raise RuntimeError(
          "pack_planned_batch requires set_routed_experts_spec(...) before"
          " materializing staged routed_experts_ref entries."
      )
    bins: list[list[packing.PackItem]] = []
    placed: list[packing.PackItem] = []
    traj_ids: list[str] = []
    placed_items: list[datatypes.RLTrainerPayload] = []
    for bin_entries in state.bin_entries:
      row_items: list[packing.PackItem] = []
      for pack_item, traj_id, payload in bin_entries:
        ref = payload.routed_experts_ref
        if ref is not None:
          assert spec is not None
          if ref in failed_refs:
            pack_item = dataclasses.replace(
                pack_item,
                completion_mask=np.zeros_like(pack_item.completion_mask),
                advantages=np.zeros_like(pack_item.advantages),
                routed_experts=None,
            )
            payload = _mask_failed_payload(payload)
          else:
            sliced = _resolve_fetched_routed_experts(
                ref, fetched, seq_len=pack_item.num_tokens, spec=spec
            )
            pack_item = dataclasses.replace(pack_item, routed_experts=sliced)
        row_items.append(pack_item)
        placed.append(pack_item)
        traj_ids.append(traj_id)
        placed_items.append(payload)
      bins.append(row_items)
    state.consumed = True
    chunk = packing.pack_chunk(
        bins,
        budget=self.max_packed_len,
        pad_id=self.pad_id,
        carried=state.carried,
        segment_alignment_boundary=self.segment_alignment_boundary,
    )
    routed_fallback = _or_fallback_routed_experts(
        chunk.routed_experts, chunk.ids.shape[0], self.max_packed_len, spec
    )
    if routed_fallback is not chunk.routed_experts:
      chunk = dataclasses.replace(chunk, routed_experts=routed_fallback)
    packed_images = self._pack_bin_images(state.bin_entries, chunk.ids.shape[0])
    packed_audios, packed_audio_lengths = self._pack_bin_audios(
        state.bin_entries, chunk.ids.shape[0]
    )
    packed_visual, packed_deepstack = self._pack_bin_visual_embeds(
        state.bin_entries, chunk.ids.shape[0]
    )
    packed_mrope = self._pack_bin_mrope_positions(
        state.bin_entries, chunk.ids.shape[0]
    )
    return self._build_assembled_batch(
        chunk,
        placed=placed,
        traj_ids=tuple(traj_ids),
        placed_items=placed_items,
        row_valid_tokens=np.array(
            [sum(item.num_tokens for item in b) for b in bins], dtype=np.int64
        ),
        row_num_sequences=np.array([len(b) for b in bins], dtype=np.int64),
        max_segments=state.max_segments,
        is_final_batch=plan.is_final_batch,
        images=packed_images,
        audios=packed_audios,
        audio_lengths=packed_audio_lengths,
        visual_embeds=packed_visual,
        deepstack_embeds=packed_deepstack,
        mrope_positions=packed_mrope,
    )

  def _pack_bin_audios(
      self,
      bin_entries: Sequence[
          Sequence[tuple[packing.PackItem, str, datatypes.RLTrainerPayload]]
      ],
      num_rows: int,
  ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Concatenates per-segment audio clips in segment order for packed rows."""
    sample_audios = [
        payload.audios
        for row in bin_entries
        for _, _, payload in row
        if payload.audios is not None
    ]
    shape = self.audio_batch_shape
    if shape is None:
      if not sample_audios:
        return None, None
      row_counts = [
          sum(
              0
              if payload.audios is None
              else int(np.asarray(payload.audios).shape[0])
              for _, _, payload in row
          )
          for row in bin_entries
      ]
      max_len = max(int(np.asarray(a).shape[1]) for a in sample_audios)
      shape = (max(max(row_counts, default=0), 1), max_len)
    audios = np.zeros((num_rows, shape[0], shape[1]), dtype=np.float32)
    audio_lengths = np.zeros((num_rows, shape[0]), dtype=np.int32)
    for row_idx, row in enumerate(bin_entries):
      cursor = 0
      for _, _, payload in row:
        if payload.audios is None:
          continue
        a_arr = np.asarray(payload.audios, dtype=np.float32)
        count, length = int(a_arr.shape[0]), int(a_arr.shape[1])
        if cursor + count > shape[0] or length > shape[1]:
          raise ValueError("Packed audio clips exceed audio_batch_shape.")
        audios[row_idx, cursor : cursor + count, :length] = a_arr
        if payload.audio_lengths is not None:
          lens = np.asarray(payload.audio_lengths, dtype=np.int32).reshape(-1)
          audio_lengths[row_idx, cursor : cursor + count] = lens[:count]
        else:
          audio_lengths[row_idx, cursor : cursor + count] = length
        cursor += count
    return audios, audio_lengths

  def _pack_bin_visual_embeds(
      self,
      bin_entries: Sequence[
          Sequence[tuple[packing.PackItem, str, datatypes.RLTrainerPayload]]
      ],
      num_rows: int,
  ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Concatenates per-segment visual & DeepStack embeddings in segment order."""
    sample_vis = [
        payload.visual_embeds
        for row in bin_entries
        for _, _, payload in row
        if payload.visual_embeds is not None
    ]
    shape = self.visual_embed_shape
    if shape is None:
      if not sample_vis:
        return None, None
      row_counts = [
          sum(
              0
              if payload.visual_embeds is None
              else int(np.asarray(payload.visual_embeds).shape[0])
              for _, _, payload in row
          )
          for row in bin_entries
      ]
      dim = int(np.asarray(sample_vis[0]).shape[1])
      shape = (max(max(row_counts, default=0), 1), dim)

    vis = np.zeros((num_rows, shape[0], shape[1]), dtype=np.float32)
    sample_ds = [
        payload.deepstack_embeds
        for row in bin_entries
        for _, _, payload in row
        if payload.deepstack_embeds is not None
    ]
    num_ds = self.deepstack_num_layers
    if num_ds == 0 and sample_ds:
      num_ds = int(np.asarray(sample_ds[0]).shape[0])
    ds_out = (
        np.zeros((num_rows, num_ds, shape[0], shape[1]), dtype=np.float32)
        if num_ds > 0
        else None
    )

    for row_idx, row in enumerate(bin_entries):
      cursor = 0
      for _, _, payload in row:
        if payload.visual_embeds is None:
          continue
        v_arr = np.asarray(payload.visual_embeds, dtype=np.float32)
        count = int(v_arr.shape[0])
        if cursor + count > shape[0] or int(v_arr.shape[1]) != shape[1]:
          raise ValueError(
              "Packed visual_embeds exceed visual_embed_shape or disagree on dim."
          )
        vis[row_idx, cursor : cursor + count] = v_arr
        if ds_out is not None and payload.deepstack_embeds is not None:
          d_arr = np.asarray(payload.deepstack_embeds, dtype=np.float32)
          if d_arr.shape != (num_ds, count, shape[1]):
            raise ValueError(
                f"deepstack_embeds shape {d_arr.shape} does not match"
                f" {(num_ds, count, shape[1])}."
            )
          ds_out[row_idx, :, cursor : cursor + count] = d_arr
        cursor += count
    return vis, ds_out

  def _pack_bin_mrope_positions(
      self,
      bin_entries: Sequence[
          Sequence[tuple[packing.PackItem, str, datatypes.RLTrainerPayload]]
      ],
      num_rows: int,
  ) -> np.ndarray | None:
    """Packs per-segment `[3, L_i]` 3D mRoPE positions matching `pack_chunk` layout."""
    has_mrope = self.use_mrope or any(
        payload.mrope_positions is not None
        for row in bin_entries
        for _, _, payload in row
    )
    if not has_mrope:
      return None
    packed = np.zeros((num_rows, 3, self.max_packed_len), dtype=np.int32)
    align = max(1, int(self.segment_alignment_boundary))
    for row_idx, row in enumerate(bin_entries):
      used = 0
      for pack_item, _, payload in row:
        n_tok = pack_item.num_tokens
        start = ((used + align - 1) // align) * align if used > 0 else 0
        if payload.mrope_positions is not None:
          mr = np.asarray(payload.mrope_positions, dtype=np.int32)
          if mr.shape != (3, n_tok):
            raise ValueError(
                f"mrope_positions shape {mr.shape} does not match (3, {n_tok})."
            )
          packed[row_idx, :, start : start + n_tok] = mr
        else:
          seq_pos = np.arange(n_tok, dtype=np.int32)
          packed[row_idx, :, start : start + n_tok] = seq_pos[None, :]
        used = start + n_tok
    return packed

  def _pack_bin_images(
      self,
      bin_entries: Sequence[
          Sequence[tuple[packing.PackItem, str, datatypes.RLTrainerPayload]]
      ],
      num_rows: int,
  ) -> np.ndarray | None:
    """Concatenates per-item image pixels in segment order for each packed row."""
    sample_images = [
        payload.images
        for row in bin_entries
        for _, _, payload in row
        if payload.images is not None
    ]
    shape = self.image_batch_shape
    if shape is None:
      if not sample_images:
        return None
      row_counts = [
          sum(
              0
              if payload.images is None
              else int(np.asarray(payload.images).shape[0])
              for _, _, payload in row
          )
          for row in bin_entries
      ]
      hwc = np.asarray(sample_images[0]).shape[1:]
      shape = (max(max(row_counts, default=0), 1), *hwc)
    images = np.zeros((num_rows, *shape), dtype=np.float32)
    for row_idx, row in enumerate(bin_entries):
      cursor = 0
      for _, _, payload in row:
        if payload.images is None:
          continue
        pixels = np.asarray(payload.images, dtype=np.float32)
        count = pixels.shape[0]
        if cursor + count > shape[0] or pixels.shape[1:] != shape[1:]:
          raise ValueError(
              "Packed visual row exceeds image_batch_shape or disagrees on HWC."
          )
        images[row_idx, cursor : cursor + count] = pixels
        cursor += count
    return images

  def feed(
      self,
      items: Sequence[datatypes.RLTrainerPayload],
  ) -> Iterator[AssembledBatch]:
    """Ingests inline items and yields microbatches; see `BatchAssembler`."""
    _reject_unresolved_refs(items, "SequencePackedBatchAssembler.feed()")
    return _iter_sync_batches(self, drain_all=self.ingest(items))

  def flush(
      self,
  ) -> Iterator[AssembledBatch]:
    """Flushes remaining buffered inline-routed items; see `BatchAssembler`."""
    _reject_unresolved_refs(
        [entry[2] for entry in self._buffer],
        "SequencePackedBatchAssembler.flush()",
    )
    self._rollouts_since_update = 0
    return _iter_sync_batches(self, drain_all=True)

  def build_dummy_payload(
      self,
      *,
      with_old_per_token_logps: bool,
      with_ref_per_token_logps: bool,
      with_sampler_is_weights: bool = False,
      sampler_agreement_applied: bool = False,
      with_routed_experts: bool = False,
      routed_experts_encode_mode: packing.RoutedExpertsEncodeMode = "auto",
  ) -> datatypes.RLTrainerPayload:
    """Builds a zero-filled `[batch_size, max_packed_len]` dummy payload."""
    shape = (self.batch_size, self.max_packed_len)
    max_segments = packing.effective_max_segments(
        self.max_packed_len, self.max_segments_per_packed_row
    )
    routed_experts, metadata = _dummy_routed_experts_and_metadata(
        with_routed_experts,
        self.batch_size,
        self.max_packed_len,
        routed_experts_encode_mode,
    )
    return datatypes.RLTrainerPayload(
        prompt_ids=np.zeros((self.batch_size, 0), dtype=np.int32),
        prompt_mask=np.zeros((self.batch_size, 0), dtype=np.float32),
        completion_ids=np.zeros(shape, dtype=np.int32),
        completion_mask=np.zeros(shape, dtype=np.float32),
        advantages=np.zeros(shape, dtype=np.float32),
        images=(
            None
            if self.image_batch_shape is None
            else np.zeros(
                (self.batch_size, *self.image_batch_shape), dtype=np.float32
            )
        ),
        audios=(
            None
            if self.audio_batch_shape is None
            else np.zeros(
                (self.batch_size, *self.audio_batch_shape), dtype=np.float32
            )
        ),
        audio_lengths=(
            None
            if self.audio_batch_shape is None
            else np.zeros(
                (self.batch_size, self.audio_batch_shape[0]), dtype=np.int32
            )
        ),
        visual_embeds=(
            None
            if self.visual_embed_shape is None
            else np.zeros(
                (self.batch_size, *self.visual_embed_shape), dtype=np.float32
            )
        ),
        deepstack_embeds=(
            None
            if self.visual_embed_shape is None or self.deepstack_num_layers <= 0
            else np.zeros(
                (
                    self.batch_size,
                    self.deepstack_num_layers,
                    *self.visual_embed_shape,
                ),
                dtype=np.float32,
            )
        ),
        mrope_positions=(
            np.zeros((self.batch_size, 3, self.max_packed_len), dtype=np.int32)
            if self.use_mrope
            else None
        ),
        segment_ids=np.zeros(shape, dtype=np.int32),
        segment_positions=np.zeros(shape, dtype=np.int32),
        num_segments=max_segments + 1,
        old_per_token_logps=_zeros_or_none(with_old_per_token_logps, shape),
        ref_per_token_logps=_zeros_or_none(with_ref_per_token_logps, shape),
        sampler_is_weights=_zeros_or_none(with_sampler_is_weights, shape),
        sampler_agreement_applied=sampler_agreement_applied,
        routed_experts=routed_experts,
        metadata=metadata,
    )

  def reset(self, *, start_batch_index: int | None = None) -> None:
    """Resets the internal buffer and optimizer-update rollout counter.

    Unlike `flush()`, which emits remaining items as padded microbatches,
    `reset()` unconditionally drops any partially accumulated items or bins
    without packing or emitting them, and resets the optimizer-update rollout
    counter back to zero.

    This is typically invoked during pipeline aborts or error recovery (e.g.,
    in `RLProgram` when a stage encounters an exception and in-flight
    rollouts must be dropped to avoid cross-update contamination) or when
    restarting the assembler.

    Args:
      start_batch_index: Optional batch index to reset the microbatch lineage
        tracking counter (e.g., when resuming from a checkpoint). If None, the
        existing `_batch_counter` is preserved to maintain monotonic lineage
        tracking IDs across step boundaries.
    """
    self._buffer.clear()
    self._buffered_tokens = 0
    self._carried_dirty = False
    self._carried_cache = ()
    self._rollouts_since_update = 0
    self._reset_epoch += 1
    if start_batch_index is not None:
      self._batch_counter = start_batch_index


class PaddedBatchAssembler:
  """Simple 2D rectangular batching into fixed `[B, P + C]` trainer payloads."""

  def __init__(
      self,
      *,
      batch_size: int,
      max_prompt_length: int,
      max_response_length: int,
      pad_id: int,
      num_generations: int,
      mini_batch_size: int,
      start_batch_index: int = 0,
      image_batch_shape: tuple[int, int, int, int] | None = None,
      audio_batch_shape: tuple[int, int] | None = None,
      visual_embed_shape: tuple[int, int] | None = None,
      deepstack_num_layers: int = 0,
      use_mrope: bool = False,
  ):
    """Initializes PaddedBatchAssembler.

    Args:
      batch_size: Hardware train microbatch size (number of sequences per
        batch).
      max_prompt_length: Maximum padded prompt sequence length.
      max_response_length: Maximum padded response sequence length.
      pad_id: Token ID used for padding prompts and completions.
      num_generations: Number of rollout generations per prompt group (G).
      mini_batch_size: Number of prompt groups per optimizer update.
      start_batch_index: Initial microbatch index offset for tracking IDs.
      image_batch_shape: Optional fixed [max_images, H, W, 3] shape for
        visual rollout batches, including dummy payloads used for precompile.
    """
    if batch_size <= 0:
      raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if max_prompt_length <= 0:
      raise ValueError(
          f"max_prompt_length must be positive, got {max_prompt_length}."
      )
    if max_response_length <= 0:
      raise ValueError(
          f"max_response_length must be positive, got {max_response_length}."
      )
    if num_generations <= 0:
      raise ValueError(
          f"num_generations must be positive, got {num_generations}."
      )
    if mini_batch_size <= 0:
      raise ValueError(
          f"mini_batch_size must be positive, got {mini_batch_size}."
      )
    self.batch_size = batch_size
    self.max_prompt_length = max_prompt_length
    self.max_response_length = max_response_length
    self.pad_id = pad_id
    self.num_generations = num_generations
    self.mini_batch_size = mini_batch_size
    self._batch_counter = start_batch_index
    if image_batch_shape is not None and (
        len(image_batch_shape) != 4
        or image_batch_shape[-1] != 3
        or any(size < 1 for size in image_batch_shape)
    ):
      raise ValueError("image_batch_shape must be [max_images, H, W, 3].")
    self.image_batch_shape = image_batch_shape
    if audio_batch_shape is not None and (
        len(audio_batch_shape) != 2
        or any(size < 1 for size in audio_batch_shape)
    ):
      raise ValueError(
          "audio_batch_shape must be [max_audio_clips, max_audio_length]."
      )
    self.audio_batch_shape = audio_batch_shape
    if visual_embed_shape is not None and (
        len(visual_embed_shape) != 2
        or any(size < 1 for size in visual_embed_shape)
    ):
      raise ValueError(
          "visual_embed_shape must be [max_visual_tokens, embed_dim]."
      )
    self.visual_embed_shape = visual_embed_shape
    self.deepstack_num_layers = int(deepstack_num_layers)
    self.use_mrope = bool(use_mrope)

    self._buffer: collections.deque[datatypes.RLTrainerPayload] = (
        collections.deque()
    )
    self._rollouts_since_update: int = 0
    self._routed_experts_spec: RoutedExpertsSpec | None = None
    self._plan_owner: object = object()
    self._reset_epoch: int = 0

  @property
  def rollouts_per_optimizer_update(self) -> int:
    """Total number of rollouts expected per optimizer update."""
    return self.mini_batch_size * self.num_generations

  @property
  def max_seq_len(self) -> int:
    return self.max_prompt_length + self.max_response_length

  def set_routed_experts_spec(self, spec: RoutedExpertsSpec) -> None:
    """Configures static MoE routing shape/encoding; see `BatchAssembler`."""
    self._routed_experts_spec = _validate_routed_experts_spec(spec)

  def ingest(
      self,
      items: Sequence[datatypes.RLTrainerPayload],
  ) -> bool:
    """Buffers unbatched payloads; see `BatchAssembler.ingest`."""
    self._buffer.extend(items)
    self._rollouts_since_update += len(items)
    is_update_done = (
        self._rollouts_since_update >= self.rollouts_per_optimizer_update
    )
    if is_update_done:
      self._rollouts_since_update %= self.rollouts_per_optimizer_update
    return is_update_done

  def plan_next_batch(
      self,
      *,
      drain_all: bool,
  ) -> BatchPlan | None:
    """Pops up to `batch_size` buffered items; see `BatchAssembler`."""
    if len(self._buffer) < self.batch_size and not (drain_all and self._buffer):
      return None
    chunk = tuple(
        self._buffer.popleft()
        for _ in range(min(self.batch_size, len(self._buffer)))
    )
    refs = _unique_routed_experts_refs(chunk)
    return BatchPlan(
        refs=refs,
        is_final_batch=drain_all and not self._buffer,
        placement_state=_PaddedPlanState(
            chunk=chunk,
            owner=self._plan_owner,
            reset_epoch=self._reset_epoch,
        ),
    )

  def pack_planned_batch(
      self,
      plan: BatchPlan,
      fetched: Mapping[datatypes.RoutedExpertsRef, np.ndarray],
      *,
      failed_refs: AbstractSet[datatypes.RoutedExpertsRef] = frozenset(),
  ) -> AssembledBatch:
    """Pads a planned chunk; see `BatchAssembler.pack_planned_batch`."""
    state = plan.placement_state
    if not isinstance(state, _PaddedPlanState):
      raise TypeError(
          "PaddedBatchAssembler.pack_planned_batch expected a plan from"
          f" PaddedBatchAssembler, got {type(state).__name__}."
      )
    _validate_plan_state(
        state, owner=self._plan_owner, reset_epoch=self._reset_epoch
    )
    spec = self._routed_experts_spec
    if plan.refs and spec is None:
      raise RuntimeError(
          "pack_planned_batch requires set_routed_experts_spec(...) before"
          " materializing staged routed_experts_ref entries."
      )
    chunk: list[datatypes.RLTrainerPayload] = []
    for item in state.chunk:
      ref = item.routed_experts_ref
      if ref is not None:
        assert spec is not None
        if ref in failed_refs:
          item = _mask_failed_payload(item)
        else:
          seq_len = len(item.prompt_ids) + len(item.completion_ids)
          sliced = _resolve_fetched_routed_experts(
              ref, fetched, seq_len=seq_len, spec=spec
          )
          item = dataclasses.replace(
              item, routed_experts=sliced, routed_experts_ref=None
          )
      chunk.append(item)
    state.consumed = True
    payload, padding_stats = self._pack_chunk(chunk)
    return AssembledBatch(
        payload=payload,
        is_final_batch=plan.is_final_batch,
        padding_stats=padding_stats,
        trajectory_ids=tuple(_extract_trajectory_id(it) for it in chunk),
    )

  def feed(
      self,
      items: Sequence[datatypes.RLTrainerPayload],
  ) -> Iterator[AssembledBatch]:
    """Ingests inline items and yields microbatches; see `BatchAssembler`."""
    _reject_unresolved_refs(items, "PaddedBatchAssembler.feed()")
    return _iter_sync_batches(self, drain_all=self.ingest(items))

  def flush(
      self,
  ) -> Iterator[AssembledBatch]:
    """Flushes remaining buffered inline-routed items; see `BatchAssembler`."""
    _reject_unresolved_refs(self._buffer, "PaddedBatchAssembler.flush()")
    self._rollouts_since_update = 0
    return _iter_sync_batches(self, drain_all=True)

  def build_dummy_payload(
      self,
      *,
      with_old_per_token_logps: bool,
      with_ref_per_token_logps: bool,
      with_sampler_is_weights: bool = False,
      sampler_agreement_applied: bool = False,
      with_routed_experts: bool = False,
      routed_experts_encode_mode: packing.RoutedExpertsEncodeMode = "auto",
  ) -> datatypes.RLTrainerPayload:
    """Builds a zero-filled `[batch_size, P]` / `[batch_size, C]` dummy payload."""
    prompt_shape = (self.batch_size, self.max_prompt_length)
    completion_shape = (self.batch_size, self.max_response_length)
    routed_experts, metadata = _dummy_routed_experts_and_metadata(
        with_routed_experts,
        self.batch_size,
        self.max_seq_len,
        routed_experts_encode_mode,
    )
    return datatypes.RLTrainerPayload(
        prompt_ids=np.zeros(prompt_shape, dtype=np.int32),
        prompt_mask=np.zeros(prompt_shape, dtype=np.float32),
        completion_ids=np.zeros(completion_shape, dtype=np.int32),
        completion_mask=np.zeros(completion_shape, dtype=np.float32),
        completion_attention_mask=_zeros_or_none(
            self.image_batch_shape is not None
            or self.audio_batch_shape is not None
            or self.visual_embed_shape is not None,
            completion_shape,
        ),
        images=(
            None
            if self.image_batch_shape is None
            else np.zeros(
                (self.batch_size, *self.image_batch_shape), dtype=np.float32
            )
        ),
        audios=(
            None
            if self.audio_batch_shape is None
            else np.zeros(
                (self.batch_size, *self.audio_batch_shape), dtype=np.float32
            )
        ),
        audio_lengths=(
            None
            if self.audio_batch_shape is None
            else np.zeros(
                (self.batch_size, self.audio_batch_shape[0]), dtype=np.int32
            )
        ),
        visual_embeds=(
            None
            if self.visual_embed_shape is None
            else np.zeros(
                (self.batch_size, *self.visual_embed_shape), dtype=np.float32
            )
        ),
        deepstack_embeds=(
            None
            if self.visual_embed_shape is None or self.deepstack_num_layers <= 0
            else np.zeros(
                (
                    self.batch_size,
                    self.deepstack_num_layers,
                    *self.visual_embed_shape,
                ),
                dtype=np.float32,
            )
        ),
        mrope_positions=(
            np.zeros((self.batch_size, 3, self.max_seq_len), dtype=np.int32)
            if self.use_mrope
            else None
        ),
        advantages=np.zeros(completion_shape, dtype=np.float32),
        old_per_token_logps=_zeros_or_none(
            with_old_per_token_logps, completion_shape
        ),
        ref_per_token_logps=_zeros_or_none(
            with_ref_per_token_logps, completion_shape
        ),
        sampler_is_weights=_zeros_or_none(
            with_sampler_is_weights, completion_shape
        ),
        sampler_agreement_applied=sampler_agreement_applied,
        routed_experts=routed_experts,
        metadata=metadata,
    )

  def reset(self, *, start_batch_index: int | None = None) -> None:
    """Resets internal buffering state, discarding all pending rollouts.

    Unlike `flush()`, which packs and emits buffered items as a padded batch,
    `reset()` unconditionally clears the internal rollout buffer without
    emitting any batches. It also resets the optimizer-update rollout counter
    (`_rollouts_since_update`) back to zero.

    This is typically invoked during pipeline aborts or error recovery (e.g.,
    in `RLProgram` when a stage encounters an exception and in-flight
    rollouts must be dropped to avoid cross-update contamination) or when
    restarting the assembler.

    Args:
      start_batch_index: Optional batch index to reset the microbatch lineage
        tracking counter (e.g., when resuming from a checkpoint). If None, the
        existing `_batch_counter` is preserved to maintain monotonic lineage
        tracking IDs across step boundaries.
    """
    self._buffer.clear()
    self._rollouts_since_update = 0
    self._reset_epoch += 1
    if start_batch_index is not None:
      self._batch_counter = start_batch_index

  def pack(
      self,
      items: Sequence[datatypes.RLTrainerPayload],
  ) -> list[datatypes.RLTrainerPayload]:
    """Pads items into rectangular 2D batches `[B, P + C]`."""
    item_list = list(items)
    if not item_list:
      return []
    _reject_unresolved_refs(item_list, "PaddedBatchAssembler.pack()")

    payloads: list[datatypes.RLTrainerPayload] = []
    for i in range(0, len(item_list), self.batch_size):
      chunk = item_list[i : i + self.batch_size]
      payload, _ = self._pack_chunk(chunk)
      payloads.append(payload)
    return payloads

  def _pack_chunk(
      self, chunk: Sequence[datatypes.RLTrainerPayload]
  ) -> tuple[datatypes.RLTrainerPayload, PaddingStats]:
    """Pads a single `<= batch_size` chunk into one rectangular payload.

    Args:
      chunk: At most `batch_size` unbatched payloads.

    Returns:
      The padded `[batch_size, ...]` payload and its per-row padding stats,
      recorded from the same truncated lengths used to fill the rows. Filler
      rows past `len(chunk)` count as empty.
    """
    if len(chunk) > self.batch_size:
      raise ValueError(
          f"Chunk of {len(chunk)} items exceeds batch_size {self.batch_size}."
      )
    self._validate_image_rows(chunk)
    images = self._batch_images(chunk)
    audios, audio_lengths = self._batch_audios(chunk)
    visual_embeds, deepstack_embeds = self._batch_visual_embeds(chunk)
    mrope_positions = self._batch_mrope_positions(chunk)
    # Optional per-token fields are emitted for the whole batch only when all
    # rows carry them.
    optional_fields = (
        "completion_attention_mask",
        "ref_per_token_logps",
        "old_per_token_logps",
        "returns",
        "old_values",
        "sampler_is_weights",
        "reference_kl_weights",
    )
    present_fields = []
    partially_present_fields = []
    for name in optional_fields:
      num_present = sum(getattr(it, name) is not None for it in chunk)
      if num_present == len(chunk):
        present_fields.append(name)
      elif num_present > 0:
        partially_present_fields.append(name)

    if partially_present_fields:
      logging.warning(
          "Partially present optional fields: %s",
          partially_present_fields,
      )

    # Rows without routing (e.g. masked invalid trajectories) stay filled with
    # UNSET_ROUTED_EXPERT so healthy rows keep router replay and static pytree
    # structure is preserved.
    replay_routing = bool(chunk) and any(
        it.routed_experts is not None for it in chunk
    )
    ext = packing._packing_ext  # pylint: disable=protected-access
    if ext is not None:
      (
          batched_prompt_ids,
          batched_prompt_mask,
          batched_completion_ids,
          batched_completion_mask,
          batched_advantages,
          stacked_optional,
          batched_routed_experts,
          row_valid_tokens,
          row_num_sequences,
          truncated_prompts,
          truncated_completions,
      ) = ext.assemble_padded_chunk_fast(
          chunk,
          present_fields,
          self.batch_size,
          self.max_prompt_length,
          self.max_response_length,
          self.pad_id,
          replay_routing,
      )
    else:
      batched_prompt_ids = np.full(
          (self.batch_size, self.max_prompt_length), self.pad_id, dtype=np.int32
      )
      batched_prompt_mask = np.zeros(
          (self.batch_size, self.max_prompt_length), dtype=np.float32
      )
      batched_completion_ids = np.full(
          (self.batch_size, self.max_response_length),
          self.pad_id,
          dtype=np.int32,
      )
      batched_completion_mask = np.zeros(
          (self.batch_size, self.max_response_length), dtype=np.float32
      )
      batched_advantages = np.zeros(
          (self.batch_size, self.max_response_length), dtype=np.float32
      )
      stacked_optional: dict[str, np.ndarray] = {
          name: np.zeros(
              (self.batch_size, self.max_response_length), dtype=np.float32
          )
          for name in present_fields
      }
      batched_routed_experts: np.ndarray | None = None
      routed_mode = "int16"
      if replay_routing:
        routed_shape: tuple[int, int] | None = None
        encs: set[packing.RoutedExpertsWireEncoding] = set()
        for item in chunk:
          if item.routed_experts is None:
            continue
          r = np.asarray(item.routed_experts)
          r_logical = packing.routed_experts_logical_shape(r, batched=False)
          r_shape = (r_logical[1], r_logical[2])
          if routed_shape is None:
            routed_shape = r_shape
          elif r_shape != routed_shape:
            raise ValueError(
                "All trajectories in a PaddedBatchAssembler chunk must agree on"
                f" routed_experts (num_layers, top_k); got {r_shape} vs"
                f" {routed_shape}."
            )
          encs.add(packing.routed_experts_encoding(r, batched=False))
        if routed_shape is not None:
          total_seq_len = self.max_prompt_length + self.max_response_length
          routed_mode = packing.widest_routed_encoding(encs)
          batched_routed_experts = packing.alloc_batched_routed_experts(
              self.batch_size, total_seq_len, routed_shape, routed_mode
          )
      truncated_prompts = truncated_completions = 0
      row_valid_tokens = np.zeros(self.batch_size, dtype=np.int64)
      row_num_sequences = np.zeros(self.batch_size, dtype=np.int64)

      for row_idx, item in enumerate(chunk):
        p_full = np.asarray(item.prompt_ids, dtype=np.int32).reshape(-1)
        c_full = np.asarray(item.completion_ids, dtype=np.int32).reshape(-1)
        truncated_prompts += p_full.size > self.max_prompt_length
        truncated_completions += c_full.size > self.max_response_length
        c = c_full[: self.max_response_length]
        row_valid_tokens[row_idx] = (
            min(p_full.size, self.max_prompt_length) + c.size
        )
        row_num_sequences[row_idx] = 1

        p_ids, p_default_mask = _left_pad(
            p_full, self.max_prompt_length, pad_id=self.pad_id
        )
        c_ids, c_valid = _right_pad(
            c, self.max_response_length, pad_value=self.pad_id, dtype=np.int32
        )
        batched_prompt_ids[row_idx] = p_ids
        batched_completion_ids[row_idx] = c_ids

        # A caller-supplied prompt mask is prompt-aligned, so it must be
        # left-padded exactly like the prompt ids to stay in register. If its
        # length disagrees with the prompt the alignment is undefined, so fall
        # back to the validity mask derived from the ids themselves.
        p_mask = p_default_mask
        if item.prompt_mask is not None:
          src = np.asarray(item.prompt_mask, dtype=np.float32).reshape(-1)
          if src.size == p_full.size:
            src = src[-self.max_prompt_length :]
            p_mask = np.zeros(self.max_prompt_length, dtype=np.float32)
            if src.size:
              p_mask[-src.size :] = src
        batched_prompt_mask[row_idx] = p_mask

        action_source = item.completion_mask
        if action_source is None:
          c_mask = c_valid
        else:
          c_mask = _completion_aligned(
              action_source,
              c.size,
              self.max_response_length,
              prompt_len=p_full.size,
              full_completion_len=c_full.size,
          )
        batched_completion_mask[row_idx] = c_mask

        batched_advantages[row_idx] = _completion_aligned(
            item.advantages,
            c.size,
            self.max_response_length,
            fill_value=0.0,
            prompt_len=p_full.size,
            full_completion_len=c_full.size,
        )

        for name, batch_arr in stacked_optional.items():
          batch_arr[row_idx] = _completion_aligned(
              getattr(item, name),
              c.size,
              self.max_response_length,
              fill_value=0.0,
              prompt_len=p_full.size,
              full_completion_len=c_full.size,
          )

        # Rows without routing keep their pre-filled UNSET_ROUTED_EXPERT slots.
        routed = item.routed_experts
        if (
            replay_routing
            and routed is not None
            and batched_routed_experts is not None
        ):
          raw_routed = np.asarray(routed)
          raw_enc = packing.routed_experts_encoding(raw_routed, batched=False)
          if routed_mode == "uint8":
            routed_arr = raw_routed
          elif routed_mode == "uint10":
            if raw_enc == "uint10":
              routed_arr = raw_routed
            else:
              dec_i16 = packing.decode_routed_experts(raw_routed, batched=False)
              assert dec_i16 is not None
              enc_u10 = packing.encode_routed_experts(
                  dec_i16, mode="uint10", batched=False
              )
              assert enc_u10 is not None
              routed_arr = enc_u10
          else:
            dec_i16 = packing.decode_routed_experts(raw_routed, batched=False)
            assert dec_i16 is not None
            routed_arr = dec_i16
          _routed_experts_aligned(
              routed_arr,
              p_full.size,
              c.size,
              self.max_prompt_length,
              self.max_response_length,
              out=batched_routed_experts[row_idx],
          )

    batched_routed_experts = _or_fallback_routed_experts(
        batched_routed_experts,
        self.batch_size,
        self.max_seq_len,
        self._routed_experts_spec,
    )

    if truncated_prompts or truncated_completions:
      logging.warning(
          "PaddedBatchAssembler truncated %d prompt(s) to %d tokens and %d "
          "completion(s) to %d tokens; raise max_prompt_length / "
          "max_response_length to avoid dropping training signal.",
          truncated_prompts,
          self.max_prompt_length,
          truncated_completions,
          self.max_response_length,
      )

    batch_tracking_id = f"{_BATCH_ID_PREFIX}_{self._batch_counter}"
    merged_lineage = _merge_batch_lineage(
        chunk,
        batch_id=batch_tracking_id,
        attributes={
            "packing_type": "padded",
            "num_items": len(chunk),
            "batch_size": self.batch_size,
        },
    )
    self._batch_counter += 1
    padding_stats = PaddingStats(
        row_valid_tokens=row_valid_tokens,
        row_num_sequences=row_num_sequences,
        row_capacity=self.max_seq_len,
    )
    payload_metadata: dict[str, Any] = {
        "trajectory_ids": tuple(_extract_trajectory_id(it) for it in chunk),
        **padding_stats.telemetry_metadata(),
    }
    if merged_lineage:
      payload_metadata["lineage"] = merged_lineage

    support_ids = reference_support = None
    if any(it.action_support_ids is not None for it in chunk):
      support_ids = np.full((self.batch_size, 2), -1, np.int32)
      if any(it.reference_support_logps is not None for it in chunk):
        reference_support = np.zeros((self.batch_size, 2), np.float32)
      for row_index, item in enumerate(chunk):
        if item.action_support_ids is None:
          if item.reference_support_logps is not None:
            raise ValueError("Reference support requires action support IDs.")
          continue
        pair = np.asarray(item.action_support_ids).reshape(-1)
        completion = np.asarray(item.completion_ids).reshape(-1)
        if (
            pair.shape != (2,)
            or not np.issubdtype(pair.dtype, np.integer)
            or np.any(pair < 0)
            or pair[0] == pair[1]
            or completion.size != 1
            or completion[0] not in pair
        ):
          raise ValueError("Invalid binary action support or sampled token.")
        support_ids[row_index] = pair
        if reference_support is not None:
          values = np.asarray(item.reference_support_logps)
          if (
              values.size != 2
              or not np.isfinite(values).all()
              or not np.isclose(np.exp(values).sum(), 1, atol=1e-5)
          ):
            raise ValueError(
                "Binary reference probabilities must normalize over support."
            )
          reference_support[row_index] = values.reshape(2)
    elif any(it.reference_support_logps is not None for it in chunk):
      raise ValueError("Reference support requires action support IDs.")

    payload = datatypes.RLTrainerPayload(
        advantages=batched_advantages,
        action_support_ids=support_ids,
        reference_support_logps=reference_support,
        reference_kl_weights=stacked_optional.get("reference_kl_weights"),
        prompt_ids=batched_prompt_ids,
        prompt_mask=batched_prompt_mask,
        completion_ids=batched_completion_ids,
        completion_mask=batched_completion_mask,
        completion_attention_mask=(
            self._image_completion_attention_mask(chunk)
            if (
                images is not None
                or audios is not None
                or visual_embeds is not None
            )
            else stacked_optional.get("completion_attention_mask")
        ),
        images=images,
        audios=audios,
        audio_lengths=audio_lengths,
        visual_embeds=visual_embeds,
        deepstack_embeds=deepstack_embeds,
        mrope_positions=mrope_positions,
        ref_per_token_logps=(
            stacked_optional["ref_per_token_logps"]
            if "ref_per_token_logps" in stacked_optional
            else None
        ),
        old_per_token_logps=(
            stacked_optional["old_per_token_logps"]
            if "old_per_token_logps" in stacked_optional
            else None
        ),
        returns=(
            stacked_optional["returns"]
            if "returns" in stacked_optional
            else None
        ),
        old_values=(
            stacked_optional["old_values"]
            if "old_values" in stacked_optional
            else None
        ),
        sampler_is_weights=(
            stacked_optional["sampler_is_weights"]
            if "sampler_is_weights" in stacked_optional
            else None
        ),
        routed_experts=batched_routed_experts,
        metadata=payload_metadata,
    )
    return payload, padding_stats

  def _validate_image_rows(
      self, chunk: Sequence[datatypes.RLTrainerPayload]
  ) -> None:
    for item in chunk:
      if (
          item.images is not None
          or item.audios is not None
          or item.visual_embeds is not None
          or item.mrope_positions is not None
      ):
        if (
            np.asarray(item.prompt_ids).size > self.max_prompt_length
            or np.asarray(item.completion_ids).size > self.max_response_length
        ):
          raise ValueError(
              "Cannot truncate tokens from a multimodal trajectory."
          )
      if item.audios is not None:
        aud = np.asarray(item.audios)
        if aud.ndim != 2 or not all(aud.shape) or not np.isfinite(aud).all():
          raise ValueError("audios must be finite [N, L] float32 waveforms.")
        if item.audio_lengths is not None:
          alens = np.asarray(item.audio_lengths)
          if alens.ndim != 1 or alens.shape[0] != aud.shape[0]:
            raise ValueError(
                f"audio_lengths shape {alens.shape} does not match audios"
                f" {aud.shape}."
            )
      if item.images is not None:
        pixels = np.asarray(item.images)
        if (
            pixels.ndim != 4
            or pixels.shape[-1] != 3
            or not all(pixels.shape)
            or pixels.dtype != np.float32
            or not np.isfinite(pixels).all()
        ):
          raise ValueError("Computed images must be finite [N, H, W, 3] float32.")
      if item.visual_embeds is not None:
        vemb = np.asarray(item.visual_embeds)
        if vemb.ndim != 2 or not np.isfinite(vemb).all():
          raise ValueError("visual_embeds must be finite [V, D].")
      if item.deepstack_embeds is not None:
        ds = np.asarray(item.deepstack_embeds)
        if ds.ndim != 3 or not np.isfinite(ds).all():
          raise ValueError("deepstack_embeds must be finite [K, V, D].")
      if item.mrope_positions is not None:
        mr = np.asarray(item.mrope_positions)
        if mr.ndim != 2 or mr.shape[0] != 3:
          raise ValueError(
              f"Unbatched mrope_positions must be [3, L], got {mr.shape}."
          )

  def _batch_visual_embeds(
      self, chunk: Sequence[datatypes.RLTrainerPayload]
  ) -> tuple[np.ndarray | None, np.ndarray | None]:
    sample_vis = [
        item.visual_embeds for item in chunk if item.visual_embeds is not None
    ]
    shape = self.visual_embed_shape
    if shape is None:
      if not sample_vis:
        return None, None
      shape = (
          max(int(np.asarray(v).shape[0]) for v in sample_vis),
          int(np.asarray(sample_vis[0]).shape[1]),
      )
    vis = np.zeros((self.batch_size, shape[0], shape[1]), dtype=np.float32)
    sample_ds = [
        item.deepstack_embeds
        for item in chunk
        if item.deepstack_embeds is not None
    ]
    num_ds = self.deepstack_num_layers
    if num_ds == 0 and sample_ds:
      num_ds = int(np.asarray(sample_ds[0]).shape[0])
    ds_out = (
        np.zeros((self.batch_size, num_ds, shape[0], shape[1]), dtype=np.float32)
        if num_ds > 0
        else None
    )
    for idx, item in enumerate(chunk):
      if item.visual_embeds is None:
        continue
      v_arr = np.asarray(item.visual_embeds, dtype=np.float32)
      count = int(v_arr.shape[0])
      if count > shape[0] or int(v_arr.shape[1]) != shape[1]:
        raise ValueError(
            "Prepared visual_embeds exceed batch visual_embed_shape or disagree"
            " on dim."
        )
      vis[idx, :count] = v_arr
      if ds_out is not None and item.deepstack_embeds is not None:
        d_arr = np.asarray(item.deepstack_embeds, dtype=np.float32)
        if d_arr.shape != (num_ds, count, shape[1]):
          raise ValueError(
              f"deepstack_embeds shape {d_arr.shape} does not match"
              f" {(num_ds, count, shape[1])}."
          )
        ds_out[idx, :, :count] = d_arr
    return vis, ds_out

  def _batch_mrope_positions(
      self, chunk: Sequence[datatypes.RLTrainerPayload]
  ) -> np.ndarray | None:
    has_mrope = self.use_mrope or any(
        item.mrope_positions is not None for item in chunk
    )
    if not has_mrope:
      return None
    batched = np.zeros((self.batch_size, 3, self.max_seq_len), dtype=np.int32)
    for idx, item in enumerate(chunk):
      p_len = int(np.asarray(item.prompt_ids).size)
      c_len = int(np.asarray(item.completion_ids).size)
      if item.mrope_positions is not None:
        mr = np.asarray(item.mrope_positions, dtype=np.int32)
        if mr.shape != (3, p_len + c_len):
          raise ValueError(
              f"mrope_positions shape {mr.shape} does not match"
              f" (3, {p_len + c_len})."
          )
        if p_len > 0:
          batched[idx, :, self.max_prompt_length - p_len : self.max_prompt_length] = (
              mr[:, :p_len]
          )
        if c_len > 0:
          batched[idx, :, self.max_prompt_length : self.max_prompt_length + c_len] = (
              mr[:, p_len : p_len + c_len]
          )
      else:
        pos = np.arange(p_len + c_len, dtype=np.int32)
        if p_len > 0:
          batched[idx, :, self.max_prompt_length - p_len : self.max_prompt_length] = (
              pos[:p_len][None, :]
          )
        if c_len > 0:
          batched[idx, :, self.max_prompt_length : self.max_prompt_length + c_len] = (
              pos[p_len:][None, :]
          )
    return batched

  def _batch_audios(
      self, chunk: Sequence[datatypes.RLTrainerPayload]
  ) -> tuple[np.ndarray | None, np.ndarray | None]:
    sample_audios = [item.audios for item in chunk if item.audios is not None]
    shape = self.audio_batch_shape
    if shape is None:
      if not sample_audios:
        return None, None
      shape = (
          max(int(np.asarray(a).shape[0]) for a in sample_audios),
          max(int(np.asarray(a).shape[1]) for a in sample_audios),
      )
    audios = np.zeros((self.batch_size, shape[0], shape[1]), dtype=np.float32)
    audio_lengths = np.zeros((self.batch_size, shape[0]), dtype=np.int32)
    for idx, item in enumerate(chunk):
      if item.audios is None:
        continue
      a_arr = np.asarray(item.audios, dtype=np.float32)
      count, length = int(a_arr.shape[0]), int(a_arr.shape[1])
      if count > shape[0] or length > shape[1]:
        raise ValueError(
            f"Prepared audios {a_arr.shape} exceed audio_batch_shape {shape}."
        )
      audios[idx, :count, :length] = a_arr
      if item.audio_lengths is not None:
        lens = np.asarray(item.audio_lengths, dtype=np.int32).reshape(-1)
        audio_lengths[idx, :count] = lens[:count]
      else:
        audio_lengths[idx, :count] = length
    return audios, audio_lengths

  def _batch_images(
      self, chunk: Sequence[datatypes.RLTrainerPayload]
  ) -> np.ndarray | None:
    sample_images = [item.images for item in chunk if item.images is not None]
    shape = self.image_batch_shape
    if shape is None:
      if not sample_images:
        return None
      shape = (
          max(pixels.shape[0] for pixels in sample_images),
          *sample_images[0].shape[1:],
      )
    images = np.zeros((self.batch_size, *shape), dtype=np.float32)
    for idx, item in enumerate(chunk):
      pixels = item.images
      if pixels is None:
        continue
      count = pixels.shape[0]
      if count > shape[0] or pixels.shape[1:] != shape[1:]:
        raise ValueError(
            "Prepared pixels exceed the batch image count or disagree on HWC."
        )
      images[idx, :count] = pixels
    return images

  def _image_completion_attention_mask(
      self, chunk: Sequence[datatypes.RLTrainerPayload]
  ) -> np.ndarray:
    mask = np.zeros(
        (self.batch_size, self.max_response_length), dtype=np.float32
    )
    for idx, item in enumerate(chunk):
      count = min(item.completion_ids.size, self.max_response_length)
      validity = item.completion_attention_mask
      if validity is None:
        mask[idx, :count] = 1
      else:
        mask[idx, :count] = validity[:count]
    return mask


def create_batch_assembler(
    *,
    num_generations: int,
    batch_config: BatchConfig,
) -> BatchAssembler:
  """Builds the batch assembler based on sequence packing or padding parameters.

  If `batch_config.max_seq_tokens_per_device` is positive (`> 0`), a
  `SequencePackedBatchAssembler` is used. The packing `batch_size` (pack_size)
  is set to `batch_config.num_data_shards` (or defaults to
  `batch_config.train_micro_batch_size` with a warning if not set).
  The packing budget is validated against `batch_config.max_prompt_length` and
  `max_response_length`.

  If `batch_config.max_seq_tokens_per_device` is `None` or `0` and
  `batch_config.max_prompt_length` is specified, a `PaddedBatchAssembler` is
  used.

  Otherwise, falls back to `SequencePackedBatchAssembler`.

  Args:
    num_generations: Number of rollout generations per prompt group (G).
    batch_config: BatchConfig containing packing, padding, batching, and data
      shard settings.

  Returns:
    A BatchAssembler instance.
  """
  mini_batch_size = batch_config.mini_batch_size
  train_micro_batch_size = batch_config.train_micro_batch_size

  if batch_config.max_seq_tokens_per_device:
    if batch_config.num_data_shards is None:
      logging.warning(
          "num_data_shards is not set, defaulting pack_size to "
          "train_micro_batch_size=%d.",
          train_micro_batch_size,
      )
      pack_size = train_micro_batch_size
    else:
      pack_size = batch_config.num_data_shards

    if (
        batch_config.max_prompt_length is not None
        and batch_config.max_response_length is not None
    ):
      packing.validate_packing_budget(
          batch_config.max_seq_tokens_per_device,
          batch_config.max_prompt_length,
          batch_config.max_response_length,
      )

    logging.info(
        "Using SequencePackedBatchAssembler with max_seq_tokens_per_device: %d,"
        " max_segments_per_packed_row: %s, segment_alignment_boundary: %d,"
        " pack_size: %d",
        batch_config.max_seq_tokens_per_device,
        batch_config.max_segments_per_packed_row,
        batch_config.segment_alignment_boundary,
        pack_size,
    )
    return SequencePackedBatchAssembler(
        batch_size=pack_size,
        num_generations=num_generations,
        mini_batch_size=mini_batch_size,
        max_packed_len=batch_config.max_seq_tokens_per_device,
        pad_id=batch_config.pad_id,
        max_segments_per_packed_row=batch_config.max_segments_per_packed_row,
        segment_alignment_boundary=batch_config.segment_alignment_boundary,
        image_batch_shape=batch_config.image_batch_shape,
        audio_batch_shape=batch_config.audio_batch_shape,
        visual_embed_shape=batch_config.visual_embed_shape,
        deepstack_num_layers=batch_config.deepstack_num_layers,
        use_mrope=batch_config.use_mrope,
    )

  if batch_config.max_prompt_length is not None:
    if batch_config.max_response_length is None:
      raise ValueError(
          "max_response_length must be specified in batch_config when"
          " max_prompt_length is set for PaddedBatchAssembler."
      )
    return PaddedBatchAssembler(
        batch_size=train_micro_batch_size,
        max_prompt_length=batch_config.max_prompt_length,
        max_response_length=batch_config.max_response_length,
        pad_id=batch_config.pad_id,
        num_generations=num_generations,
        mini_batch_size=mini_batch_size,
        image_batch_shape=batch_config.image_batch_shape,
        audio_batch_shape=batch_config.audio_batch_shape,
        visual_embed_shape=batch_config.visual_embed_shape,
        deepstack_num_layers=batch_config.deepstack_num_layers,
        use_mrope=batch_config.use_mrope,
    )

  return SequencePackedBatchAssembler(
      batch_size=train_micro_batch_size,
      num_generations=num_generations,
      mini_batch_size=mini_batch_size,
      pad_id=batch_config.pad_id,
      max_segments_per_packed_row=batch_config.max_segments_per_packed_row,
      segment_alignment_boundary=batch_config.segment_alignment_boundary,
      image_batch_shape=batch_config.image_batch_shape,
      visual_embed_shape=batch_config.visual_embed_shape,
      deepstack_num_layers=batch_config.deepstack_num_layers,
      use_mrope=batch_config.use_mrope,
  )
