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

"""Pure, wire-safe planning types and schedules for ICI weight transport.

This module contains only data types and deterministic planning logic
(`LeafSpec`, `TransferPlan`, `plan_chunks`, `plan_rounds`, `build_plan`). It
can be imported by orchestrators and handlers without triggering JAX JIT or
pmap compilation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent import futures
import dataclasses
import threading
from typing import Any

import jax.numpy as jnp
import numpy as np

# Upper bound on global weight bytes moved per collective. Peak scratch HBM on
# each participant is up to 2-3x `chunk_bytes` during staging/installation on
# non-canonical meshes (for example, 2D snake-ordered TPU meshes).
DEFAULT_CHUNK_BYTES = 2 << 30


def call_in_daemon_thread(
    fn: Callable[..., Any], *args: Any
) -> futures.Future[Any]:
  """Runs `fn(*args)` on a new daemon thread and returns its `Future`.

  A daemon thread is strictly required for shared-world JAX collective RPCs:
  if one participant fails or times out, surviving peers can remain blocked
  indefinitely inside `ppermute` so their RPC never returns. Standard
  `ThreadPoolExecutor` workers are non-daemon and are joined by Python's
  `atexit` handler, which would hang interpreter shutdown even after
  `FatalWeightSyncError` terminates the run.

  Args:
    fn: Blocking callable to run.
    *args: Positional arguments forwarded to `fn`.

  Returns:
    A `Future` resolved with `fn(*args)`'s return value or exception.
  """
  future: futures.Future[Any] = futures.Future()

  def _run() -> None:
    if not future.set_running_or_notify_cancel():
      return
    try:
      future.set_result(fn(*args))
    except BaseException as e:  # pylint: disable=broad-except
      future.set_exception(e)

  threading.Thread(
      target=_run, name=f"daemon_{getattr(fn, '__name__', 'call')}", daemon=True
  ).start()
  return future


@dataclasses.dataclass(frozen=True)
class LeafSpec:
  """One logical tensor, as both sides agree to call and shape it.

  Attributes:
    name: Canonical weight name agreed upon by source and destination.
    shape: Global tensor shape (all dimensions non-negative).
    dtype: Canonical NumPy/JAX dtype string (for example, `"bfloat16"`).
  """

  name: str
  shape: tuple[int, ...]
  dtype: str

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("LeafSpec.name must not be empty")
    if any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
        for dim in self.shape
    ):
      raise ValueError(
          f"LeafSpec {self.name!r} has invalid shape {self.shape}; dimensions"
          " must be non-negative ints"
      )
    try:
      canonical_dtype = str(jnp.dtype(self.dtype))
    except (TypeError, ValueError) as exc:
      raise ValueError(
          f"LeafSpec {self.name!r} has invalid dtype {self.dtype!r}"
      ) from exc
    object.__setattr__(self, "dtype", canonical_dtype)

  @property
  def nbytes(self) -> int:
    """Global size of this leaf in bytes."""
    return (
        int(np.prod(self.shape, dtype=np.int64))
        * jnp.dtype(self.dtype).itemsize
    )


@dataclasses.dataclass(frozen=True)
class TransferPlan:
  """Everything a participant needs to run its part of a transfer.

  Plain data: it crosses process boundaries inside an RPC.

  Attributes:
    leaves: The tensors to move, in canonical order.
    chunks: Leaf indices grouped per collective.
    rounds: Relay schedule. `rounds[r]` is the `(sender, receiver)` process
      pairs of round r; a receiver holds the chunk from the next round on.
    source_processes: Every process of the source role.
    participants: Every process that enters the collectives, sorted: the whole
      JAX world, bystanders included.
    width: Local device count each participant must own.
  """

  leaves: tuple[LeafSpec, ...]
  chunks: tuple[tuple[int, ...], ...]
  rounds: tuple[tuple[tuple[int, int], ...], ...]
  source_processes: tuple[int, ...]
  participants: tuple[int, ...]
  width: int

  @property
  def destination_processes(self) -> tuple[int, ...]:
    """Destination process indices in delivery order across all rounds."""
    return tuple(dst for pairs in self.rounds for _, dst in pairs)


def plan_chunks(
    leaves: Sequence[LeafSpec], chunk_bytes: int = DEFAULT_CHUNK_BYTES
) -> tuple[tuple[int, ...], ...]:
  """Groups leaf indices so each group's global bytes stay under a limit.

  Greedy and order-preserving, hence deterministic: equal inputs give equal
  chunks, which lets compiled collectives be reused across syncs. A leaf
  larger than the limit gets a chunk of its own.

  Args:
    leaves: Ordered leaves to partition into chunks.
    chunk_bytes: Upper bound on global bytes per chunk.

  Returns:
    Tuple of chunks, where each chunk is a tuple of indices into `leaves`.

  Raises:
    ValueError: If `chunk_bytes` is not positive.
  """
  if chunk_bytes <= 0:
    raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
  chunks: list[list[int]] = [[]]
  size = 0
  for index, leaf in enumerate(leaves):
    if chunks[-1] and size + leaf.nbytes > chunk_bytes:
      chunks.append([])
      size = 0
    chunks[-1].append(index)
    size += leaf.nbytes
  return tuple(tuple(chunk) for chunk in chunks if chunk)


def plan_rounds(
    source_processes: Sequence[int], destination_processes: Sequence[int]
) -> tuple[tuple[tuple[int, int], ...], ...]:
  """Builds a log2 relay schedule from sources to destinations.

  Every holder feeds one waiting destination per round. A process sends at
  most once and receives at most once per round, so each round is a valid
  partial permutation and holders double every round.

  Args:
    source_processes: Process indices that initially hold the weights.
    destination_processes: Process indices that need to receive the weights.

  Returns:
    Tuple of rounds, each containing `(sender, receiver)` process index pairs.
  """
  holders = list(source_processes)
  waiting = list(destination_processes)
  rounds: list[tuple[tuple[int, int], ...]] = []
  while waiting:
    # Deliberately truncates to min(len(holders), len(waiting)).
    pairs = tuple(zip(holders, waiting))
    waiting = waiting[len(pairs) :]
    holders.extend(dst for _, dst in pairs)
    rounds.append(pairs)
  return tuple(rounds)


def _validate_plan_inputs(
    leaves: Sequence[LeafSpec],
    sources: tuple[int, ...],
    destinations: tuple[int, ...],
    world: tuple[int, ...],
    width: int,
) -> None:
  """Validates `build_plan` arguments before constructing a `TransferPlan`."""
  if len(set(world)) != len(world):
    raise ValueError(f"duplicate process in world_processes {world}")
  outside = sorted({*sources, *destinations} - set(world))
  if outside:
    raise ValueError(
        f"processes {outside} are not part of the JAX world {list(world)}"
    )
  if not sources or not destinations:
    raise ValueError("an ICI transfer needs a source and a destination")
  if len(set(sources)) != len(sources) or len(set(destinations)) != len(
      destinations
  ):
    raise ValueError(
        f"duplicate process in sources {sources} or destinations {destinations}"
    )
  overlap = sorted(set(sources) & set(destinations))
  if overlap:
    raise ValueError(
        f"processes {overlap} are both source and destination; trainer and"
        " rollout must be separate JAX processes"
    )
  if width <= 0:
    raise ValueError(f"width must be positive, got {width}")
  names = [leaf.name for leaf in leaves]
  if len(set(names)) != len(names):
    raise ValueError("duplicate leaf names in an ICI transfer plan")
  if not leaves:
    raise ValueError("an ICI transfer plan needs at least one leaf")


def build_plan(
    leaves: Sequence[LeafSpec],
    *,
    source_processes: Sequence[int],
    destination_processes: Sequence[int],
    width: int,
    world_processes: Sequence[int] | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> TransferPlan:
  """Builds the transfer plan executed concurrently by every participant.

  Args:
    leaves: The tensors to move, in the order both sides agreed on.
    source_processes: JAX process indices of the source role.
    destination_processes: One JAX process index per destination.
    width: Local device count of every participant.
    world_processes: Every process index of the JAX world. When None, defaults
      to the sorted union of `source_processes` and `destination_processes`.
    chunk_bytes: Upper bound on the global bytes moved per collective.

  Returns:
    A deterministic `TransferPlan` shared across all participants.

  Raises:
    ValueError: If roles overlap, contain duplicates, reference processes
      outside `world_processes`, have non-positive `width`, or contain empty or
      duplicate leaf names.
  """
  sources = tuple(int(p) for p in source_processes)
  destinations = tuple(int(p) for p in destination_processes)
  world = (
      tuple(sorted({*sources, *destinations}))
      if world_processes is None
      else tuple(sorted(int(p) for p in world_processes))
  )
  _validate_plan_inputs(leaves, sources, destinations, world, width)
  return TransferPlan(
      leaves=tuple(leaves),
      chunks=plan_chunks(leaves, chunk_bytes),
      rounds=plan_rounds(sources, destinations),
      source_processes=sources,
      participants=world,
      width=int(width),
  )
