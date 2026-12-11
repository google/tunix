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

"""Decides whether a weight-sync round sends full weights or a delta.

In a DELTA round the trainer sends only the bytes that changed since the
previous round, and each rollout replica patches its retained copy. This is
valid only when the trainer's previous copy and every replica's copy are the
same confirmed generation; otherwise the policy falls back to a FULL round.

Each round executes three calls in order:
  1. `begin_round` forgets the current base and returns the base generation for
     senders, or None when the round must be FULL.
  2. `choose_round_kind` takes per-device sender statuses and picks FULL or
     DELTA for the whole round.
  3. `finish_round` closes the round and promotes its generation to the next
     base if and only if every replica of the round confirmed it.

This module has no transport or JAX dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import enum

from tunix.rl.weight_sync import weight_sync

# Transfer generations are positive signed 64-bit integers `[1, 2**63)`,
# matching the `int64 uuid` wire field in Raiden control-plane protos and
# `RaidenController`.
_MAX_GENERATION = (1 << 63) - 1


def _require_int_in_range(
    value: int,
    name: str,
    *,
    min_value: int,
    max_value: int | None = None,
) -> None:
  """Raises ValueError unless `value` is a non-bool `int` within bounds."""
  if (
      isinstance(value, bool)
      or not isinstance(value, int)
      or value < min_value
      or (max_value is not None and value > max_value)
  ):
    bound = (
        f"[{min_value}, {max_value}]"
        if max_value is not None
        else f">= {min_value}"
    )
    raise ValueError(f"{name} must be an int {bound}, got {value!r}")


class RoundKind(enum.Enum):
  """What a weight-sync round sends."""

  FULL = "full"
  DELTA = "delta"


class SenderStatus(enum.Enum):
  """Per-device encoding outcome reported by a delta sender."""

  OK = "ok"
  OVERFLOW = "overflow"
  NO_BASE = "no_base"


class FullReason(enum.Enum):
  """Why a weight-sync round falls back to FULL."""

  NO_CONFIRMED_BASE = "no_confirmed_base"
  SENDER_CHANGED = "sender_changed"
  REPLICA_NOT_ON_BASE = "replica_not_on_base"
  PERIODIC = "periodic"
  SENDER_OVERFLOW = "sender_overflow"
  SENDER_NO_BASE = "sender_no_base"


@dataclasses.dataclass(frozen=True)
class Participant:
  """One sender host or rollout replica in a round.

  Attributes:
    worker_id: Stable non-empty worker name.
    incarnation: Non-empty opaque token that changes whenever the worker process
      restarts and loses its staged weights.
  """

  worker_id: str
  incarnation: str

  def __post_init__(self) -> None:
    if not isinstance(self.worker_id, str) or not self.worker_id.strip():
      raise ValueError(
          f"worker_id must be a non-empty string, got {self.worker_id!r}"
      )
    if not isinstance(self.incarnation, str) or not self.incarnation.strip():
      raise ValueError(
          f"incarnation must be a non-empty string, got {self.incarnation!r}"
      )


def _format_participant(participant: Participant) -> str:
  return f"{participant.worker_id}@{participant.incarnation}"


def _parse_participants(
    participants: Iterable[Participant],
    name: str,
    *,
    allow_empty: bool = False,
) -> frozenset[Participant]:
  """Validates `participants` as unique-worker `Participant` instances."""
  if isinstance(participants, (str, bytes, bytearray)) or not isinstance(
      participants, Iterable
  ):
    raise TypeError(
        f"{name} must be an iterable of Participant, got {participants!r}"
    )
  seen_incarnation: dict[str, str] = {}
  parsed: set[Participant] = set()
  for item in participants:
    if not isinstance(item, Participant):
      raise TypeError(
          f"{name} elements must be Participant instances, got {item!r}"
      )
    prev = seen_incarnation.get(item.worker_id)
    if prev is not None and prev != item.incarnation:
      raise ValueError(
          f"{name} has conflicting incarnations for {item.worker_id!r}:"
          f" {prev!r} vs {item.incarnation!r}"
      )
    seen_incarnation[item.worker_id] = item.incarnation
    parsed.add(item)
  if not allow_empty and not parsed:
    raise ValueError(f"a round needs at least one {name}")
  return frozenset(parsed)


def _collect_sender_statuses(
    sender_statuses: Mapping[Participant, Iterable[SenderStatus]],
    generation: int,
) -> frozenset[SenderStatus]:
  """Materializes and validates per-sender device statuses in one pass."""
  silent: list[str] = []
  all_statuses: set[SenderStatus] = set()
  for sender, raw_statuses in sender_statuses.items():
    if isinstance(raw_statuses, (str, bytes, bytearray)) or not isinstance(
        raw_statuses, Iterable
    ):
      raise TypeError(
          f"round {generation}: expected an iterable of SenderStatus for"
          f" {_format_participant(sender)}, got {raw_statuses!r}"
      )
    materialized = tuple(raw_statuses)
    if not materialized:
      silent.append(_format_participant(sender))
    else:
      invalid = [s for s in materialized if not isinstance(s, SenderStatus)]
      if invalid:
        raise TypeError(
            f"round {generation}: expected SenderStatus values, got {invalid!r}"
        )
      all_statuses.update(materialized)
  if silent:
    raise ValueError(
        f"round {generation}: senders {sorted(silent)} reported no device"
        " status"
    )
  return frozenset(all_statuses)


@dataclasses.dataclass(frozen=True)
class RoundStart:
  """Result of `DeltaRoundPolicy.begin_round`.

  Attributes:
    generation: Generation of the weights sent by this round.
    base_generation: Confirmed generation to diff against, or None if the round
      must be FULL.
    full_reason: Reason `base_generation` is None; None otherwise.
  """

  generation: int
  base_generation: int | None
  full_reason: FullReason | None


@dataclasses.dataclass(frozen=True)
class RoundDecision:
  """Result of `DeltaRoundPolicy.choose_round_kind`.

  Attributes:
    kind: Whether the round sends FULL weights or DELTA patches.
    full_reason: Why the round is FULL; None for DELTA rounds.
  """

  kind: RoundKind
  full_reason: FullReason | None


@dataclasses.dataclass(frozen=True)
class _ConfirmedBase:
  """Last round confirmed by every one of its replicas."""

  generation: int
  senders: frozenset[Participant]
  replicas: frozenset[Participant]
  delta_rounds: int


@dataclasses.dataclass
class _OpenRound:
  """In-flight round between `begin_round` and `finish_round`."""

  start: RoundStart
  senders: frozenset[Participant]
  replicas: frozenset[Participant]
  base_delta_rounds: int
  decision: RoundDecision | None = None


class DeltaRoundPolicy:
  """Tracks the confirmed base generation and picks FULL or DELTA per round.

  Not thread-safe. Rounds must not overlap.
  """

  def __init__(self, full_round_interval: int):
    """Initializes the policy with no confirmed base.

    Args:
      full_round_interval: Forces a FULL round at least once every this many
        rounds as a drift backstop (`>= 1`; `1` forces every round FULL).
    """
    _require_int_in_range(
        full_round_interval, "full_round_interval", min_value=1
    )
    self._full_round_interval = full_round_interval
    self._base: _ConfirmedBase | None = None
    self._open: _OpenRound | None = None
    self._last_generation: int | None = None

  @property
  def confirmed_generation(self) -> int | None:
    """Generation the next round may diff against, or None if unavailable."""
    return None if self._base is None else self._base.generation

  @property
  def round_open(self) -> bool:
    """Whether a round is currently open."""
    return self._open is not None

  def begin_round(
      self,
      generation: int,
      senders: Iterable[Participant],
      replicas: Iterable[Participant],
  ) -> RoundStart:
    """Opens a round and forgets the confirmed base.

    Args:
      generation: Strictly increasing positive signed 64-bit generation in `[1,
        2**63)`.
      senders: Participating sender hosts.
      replicas: Participating rollout replicas.

    Returns:
      The base generation to diff against, or None with the fallback reason.

    Raises:
      RuntimeError: If a previous round is still open.
      TypeError: If `senders` or `replicas` is not an iterable of `Participant`.
      ValueError: If `generation` is out of range or does not strictly increase,
        a participant collection is empty, or a `worker_id` appears with
        conflicting incarnations.
    """
    if self._open is not None:
      raise RuntimeError(
          f"round {self._open.start.generation} is still open; call"
          " finish_round before beginning another"
      )
    _require_int_in_range(
        generation, "generation", min_value=1, max_value=_MAX_GENERATION
    )
    if (
        self._last_generation is not None
        and generation <= self._last_generation
    ):
      raise ValueError(
          f"generation {generation} does not increase past"
          f" {self._last_generation}"
      )
    sender_set = _parse_participants(senders, "sender")
    replica_set = _parse_participants(replicas, "replica")

    base = self._base
    full_reason = self._reason_base_is_unusable(base, sender_set, replica_set)
    usable = base is not None and full_reason is None
    start = RoundStart(
        generation=generation,
        base_generation=base.generation if usable else None,
        full_reason=full_reason,
    )
    self._open = _OpenRound(
        start=start,
        senders=sender_set,
        replicas=replica_set,
        base_delta_rounds=base.delta_rounds if usable else 0,
    )
    # Senders overwrite their previous copy as soon as the round begins.
    self._base = None
    self._last_generation = generation
    return start

  def _reason_base_is_unusable(
      self,
      base: _ConfirmedBase | None,
      senders: frozenset[Participant],
      replicas: frozenset[Participant],
  ) -> FullReason | None:
    """Returns why `base` cannot be used for this round, or None if usable."""
    if base is None:
      return FullReason.NO_CONFIRMED_BASE
    if senders != base.senders:
      return FullReason.SENDER_CHANGED
    # A replica leaving is safe because every remaining replica holds `base`.
    if not replicas <= base.replicas:
      return FullReason.REPLICA_NOT_ON_BASE
    if base.delta_rounds + 1 >= self._full_round_interval:
      return FullReason.PERIODIC
    return None

  def choose_round_kind(
      self, sender_statuses: Mapping[Participant, Iterable[SenderStatus]]
  ) -> RoundDecision:
    """Picks FULL or DELTA for the open round from per-device sender statuses.

    Args:
      sender_statuses: Non-empty iterable of `SenderStatus` values per sender
        passed to `begin_round`.

    Returns:
      The chosen `RoundDecision`.

    Raises:
      RuntimeError: If no round is open or the round kind was already chosen.
      TypeError: If `sender_statuses` is not a `Mapping`, any key is not a
        `Participant`, or any status value is not an iterable of `SenderStatus`.
      ValueError: If reported senders do not match `begin_round`, keys contain
        conflicting incarnations, or any sender reported no device status.
    """
    open_round = self._require_open("choose_round_kind")
    generation = open_round.start.generation
    if open_round.decision is not None:
      raise RuntimeError(
          f"round {generation} already chose {open_round.decision.kind.value}"
      )
    if not isinstance(sender_statuses, Mapping):
      raise TypeError(
          f"round {generation}: sender_statuses must be a Mapping, got"
          f" {sender_statuses!r}"
      )
    reported = _parse_participants(sender_statuses, "sender", allow_empty=True)
    if reported != open_round.senders:
      missing = sorted(
          _format_participant(s) for s in open_round.senders - reported
      )
      unknown = sorted(
          _format_participant(s) for s in reported - open_round.senders
      )
      raise ValueError(
          f"round {generation}: sender statuses do not match the round's"
          f" senders; missing {missing}, not in the round {unknown}"
      )
    statuses = _collect_sender_statuses(sender_statuses, generation)
    if open_round.start.base_generation is None:
      decision = RoundDecision(RoundKind.FULL, open_round.start.full_reason)
    elif SenderStatus.NO_BASE in statuses:
      decision = RoundDecision(RoundKind.FULL, FullReason.SENDER_NO_BASE)
    elif SenderStatus.OVERFLOW in statuses:
      decision = RoundDecision(RoundKind.FULL, FullReason.SENDER_OVERFLOW)
    else:
      decision = RoundDecision(RoundKind.DELTA, None)
    open_round.decision = decision
    return decision

  def finish_round(
      self, confirmed_replicas: Iterable[Participant]
  ) -> int | None:
    """Closes the open round and promotes its generation if fully confirmed.

    Call this for every round that began, passing an empty collection on
    failure.

    Args:
      confirmed_replicas: Replicas confirmed to hold this round's generation
        under the incarnation that entered the round.

    Returns:
      The round's generation if every replica confirmed it, otherwise None.

    Raises:
      RuntimeError: If no round is open or replicas were confirmed before
        `choose_round_kind`.
      TypeError: If `confirmed_replicas` is not an iterable of `Participant`.
      ValueError: If `confirmed_replicas` contains conflicting incarnations for
        the same `worker_id`.
    """
    open_round = self._require_open("finish_round")
    confirmed = _parse_participants(
        confirmed_replicas, "confirmed_replica", allow_empty=True
    )
    if open_round.decision is None:
      if confirmed:
        raise RuntimeError(
            f"round {open_round.start.generation} has confirmed replicas but"
            " never chose a kind"
        )
      self._open = None
      return None
    self._open = None
    if not open_round.replicas <= confirmed:
      return None
    delta_rounds = (
        0
        if open_round.decision.kind is RoundKind.FULL
        else open_round.base_delta_rounds + 1
    )
    self._base = _ConfirmedBase(
        generation=open_round.start.generation,
        senders=open_round.senders,
        replicas=open_round.replicas,
        delta_rounds=delta_rounds,
    )
    return self._base.generation

  def _require_open(self, method: str) -> _OpenRound:
    if self._open is None:
      raise RuntimeError(f"{method} called with no round open")
    return self._open


def sender_statuses_from_metadata(
    metadata: Sequence[weight_sync.WorkUnitMetadata],
) -> tuple[SenderStatus, ...]:
  """Returns the device statuses reported across one source worker's units.

  Args:
    metadata: Work-unit metadata emitted by one source worker.

  Returns:
    Every device's `SenderStatus`, in unit and device order, or `()` when no
    unit reported delta statuses.

  Raises:
    ValueError: If some units report statuses while sibling units report none,
      or if any status string is not a valid `SenderStatus` value.
  """
  statuses: list[SenderStatus] = []
  silent_units: list[weight_sync.WorkUnitId] = []
  for unit in metadata:
    if not unit.delta_device_statuses:
      silent_units.append(unit.unit)
      continue
    for status in unit.delta_device_statuses:
      statuses.append(SenderStatus(status))
  if statuses and silent_units:
    raise ValueError(
        "inconsistent delta_device_statuses across source units; silent"
        f" units: {silent_units}"
    )
  return tuple(statuses)


def validate_round_variables(
    metadata: weight_sync.WorkUnitMetadata,
) -> frozenset[str]:
  """Validates superset variable invariants and returns patched weight names.

  Args:
    metadata: Work-unit metadata publishing the full variable superset.

  Returns:
    The names of weight variables that have a paired `#delta_patch` variable.

  Raises:
    ValueError: If variable names duplicate, layer indices are not contiguous
      `0..n-1`, or any patch variable patches another patch or lacks its weight.
  """
  variables = metadata.variables
  suffix = weight_sync.PATCH_NAME_SUFFIX
  names: set[str] = set()
  indices: set[int] = set()
  for v in variables:
    if v.name in names:
      raise ValueError(
          f"unit {metadata.unit}: duplicate variable name {v.name!r}"
      )
    names.add(v.name)
    indices.add(v.layer_idx)
  if indices != set(range(len(variables))):
    raise ValueError(
        f"unit {metadata.unit}: variable layer_idx values must be contiguous"
        f" 0..{len(variables) - 1}"
    )
  patched_weights: set[str] = set()
  for v in variables:
    if not v.name.endswith(suffix):
      continue
    weight_name = v.name[: -len(suffix)]
    if weight_name.endswith(suffix):
      raise ValueError(
          f"unit {metadata.unit}: patch variable {v.name!r} patches another"
          " patch variable"
      )
    if weight_name not in names:
      raise ValueError(
          f"unit {metadata.unit}: patch variable {v.name!r} has no weight"
          f" variable {weight_name!r}"
      )
    patched_weights.add(weight_name)
  return frozenset(patched_weights)


def for_round(
    metadata: weight_sync.WorkUnitMetadata,
    kind: RoundKind,
) -> weight_sync.WorkUnitMetadata:
  """Returns `metadata` filtered to the variables sent in a round of `kind`.

  Retained variables keep their original `layer_idx`. A FULL round publishes
  every weight variable; a DELTA round publishes every patch variable plus
  every unpatched weight variable.

  Args:
    metadata: Work-unit metadata publishing the full variable superset.
    kind: Round kind (`RoundKind.FULL` or `RoundKind.DELTA`).

  Returns:
    A copy of `metadata` containing only the variables published for `kind`.

  Raises:
    TypeError: If `kind` is not a `RoundKind`.
    ValueError: If variable names duplicate, layer indices are not contiguous
      `0..n-1`, or any patch variable patches another patch or lacks its weight.
  """
  if not isinstance(kind, RoundKind):
    raise TypeError(f"expected RoundKind, got {kind!r}")
  patched_weights = validate_round_variables(metadata)
  suffix = weight_sync.PATCH_NAME_SUFFIX
  if kind is RoundKind.FULL:
    kept = tuple(v for v in metadata.variables if not v.name.endswith(suffix))
  else:
    kept = tuple(v for v in metadata.variables if v.name not in patched_weights)
  return dataclasses.replace(metadata, variables=kept)
