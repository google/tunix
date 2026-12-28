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

"""Orchestrator Relay coordinator for two-phase MoE `routed_experts` staging."""

import asyncio
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
import contextlib
import dataclasses
import itertools
import math
import threading
import time
from typing import Any, TypeVar, cast

from absl import logging
import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import rl_engine_interface


_T = TypeVar("_T")


def _call_locked(
    lock: threading.Lock, fn: Callable[..., _T], *args: Any, **kwargs: Any
) -> _T:
  """Invokes `fn(*args, **kwargs)` while holding `lock`."""
  with lock:
    return fn(*args, **kwargs)


async def _cancel_task_suppress(task: asyncio.Task[Any] | None) -> None:
  """Cancels `task` if incomplete and awaits it suppressing errors."""
  if task is None:
    return
  if not task.done():
    task.cancel()
  with contextlib.suppress(asyncio.CancelledError, Exception):
    await task


@dataclasses.dataclass(frozen=True, slots=True)
class PrefetchedMicrobatch:
  """Single assembled microbatch emitted by relay or serial step streams."""

  batch: batch_assembly.AssembledBatch
  pack_dt: float
  fetch_dt: float
  exposed_fetch_dt: float
  rollout_ready_mono: float | None
  is_step_boundary: bool


def validate_batch_config(batch_config: batch_assembly.BatchConfig) -> None:
  """Validates explicit prompt and response budgets for Orchestrator Relay.

  Args:
    batch_config: Orchestrator batch configuration.

  Raises:
    ValueError: If `max_response_length` or `max_prompt_length` is missing or
      non-positive.
  """
  if (
      batch_config.max_response_length is None
      or batch_config.max_response_length <= 0
  ):
    raise ValueError(
        "BatchConfig.max_response_length must be positive when"
        " return_routed_experts=True."
    )
  if (
      batch_config.max_prompt_length is None
      or batch_config.max_prompt_length <= 0
  ):
    raise ValueError(
        "BatchConfig.max_prompt_length must be positive when"
        " return_routed_experts=True."
    )


def min_retained_policy_version(
    next_policy_version: int,
    *,
    max_staleness: int,
    max_version_span: int | None,
) -> int:
  """Computes the tight `2 * S + span + 2` retention bound for zombie scans.

  With max staleness `S = max_staleness` and cross-item version span
  `span = max_version_span or 0`:
  - When `sync_weights` publishes `V_new = next_policy_version`, the previous
    active trainer step was `V_new - 1`, so any rollout still admitted to the
    queue or assembler can have version down to `(V_new - 1) - S`.
  - A multi-turn / cross-item group spanning `span` versions, or an in-flight
    straggler started at `V_new - 1 - S` that finishes after up to `S + 1`
    additional sync rounds (dispatch + weight-sync overlap), can hold staged
    entries down to `V_new - (2 * S + span + 2)`.
  - Entries strictly below `V_new - (2 * S + span + 2)` can no longer be
    admitted or materialized by any live batch and are safe to evict.

  Args:
    next_policy_version: Policy version being published by `sync_weights`.
    max_staleness: Maximum allowed off-policy staleness (`S`).
    max_version_span: Optional cross-turn/cross-item policy version span limit.

  Returns:
    Minimum `staged_policy_version` to retain on rollout workers; entries
    strictly below this version are guaranteed unreferenced zombies.
  """
  return next_policy_version - (2 * max_staleness + (max_version_span or 0) + 2)


class RelayCoordinator:
  """Manages staged `RoutedExpertsRef` fetch, masking, packing, and release."""

  def __init__(self, *, staging_overcommit_factor: float = 1.0) -> None:
    if (
        isinstance(staging_overcommit_factor, bool)
        or not isinstance(staging_overcommit_factor, (int, float))
        or not math.isfinite(staging_overcommit_factor)
        or staging_overcommit_factor < 1.0
    ):
      raise ValueError(
          "staging_overcommit_factor must be a finite float >= 1.0, got"
          f" {staging_overcommit_factor!r}."
      )
    self._engine: rl_engine_interface.AbstractRLEngine | None = None
    self._staging_overcommit_factor = float(staging_overcommit_factor)
    self._pending_releases: set[asyncio.Task[None]] = set()
    self._masked_trajectories_total = 0

  @property
  def masked_trajectories_total(self) -> int:
    """Returns cumulative staged trajectories masked in place after worker faults."""
    return self._masked_trajectories_total

  def bind_engine(
      self,
      engine: rl_engine_interface.AbstractRLEngine,
      *,
      assembler: batch_assembly.BatchAssembler[datatypes.RLTrainerPayload],
      encode_mode: datatypes.RoutedExpertsEncodeMode,
      num_experts: int | None,
      batch_config: batch_assembly.BatchConfig,
      max_staleness: int,
      full_batch_size: int,
      num_generations: int,
  ) -> None:
    """Binds `engine`, validates pool staging liveness, and sets routing spec.

    Args:
      engine: Active `AbstractRLEngine` backing rollout and trainer workers.
      assembler: Two-phase `BatchAssembler` to configure with the resolved spec.
      encode_mode: Requested MoE routing wire encoding mode (`"auto"`,
        `"int16"`, `"uint8"`, or `"uint10"`).
      num_experts: Total routed experts per MoE layer when `encode_mode="auto"`.
      batch_config: Validated prompt/response token budgets.
      max_staleness: Maximum off-policy staleness (`S`).
      full_batch_size: Number of prompt groups per optimizer step.
      num_generations: Rollouts generated per prompt (`G`).
    """
    validate_batch_config(batch_config)
    assert batch_config.max_prompt_length is not None
    assert batch_config.max_response_length is not None
    required_slots = (max_staleness + 2) * full_batch_size * num_generations
    spec = engine.routed_experts_spec(
        encode_mode=encode_mode,
        num_experts=num_experts,
    )
    bytes_per_token = datatypes.routed_experts_bytes_per_token(
        spec.num_layers, spec.top_k, spec.encoding
    )
    worst_case_bytes = (
        batch_config.max_prompt_length + batch_config.max_response_length
    ) * bytes_per_token
    engine.configure_staging_liveness(
        worst_case_bytes=worst_case_bytes,
        required_slots=required_slots,
        overcommit_factor=self._staging_overcommit_factor,
    )
    assembler.set_routed_experts_spec(spec)
    self._engine = engine

  def _on_release_done(self, done_task: asyncio.Task[None]) -> None:
    """Discards cleanly finished release tasks while keeping failed ones."""
    if not done_task.cancelled() and done_task.exception() is None:
      self._pending_releases.discard(done_task)

  def enqueue_release(self, refs: Sequence[datatypes.RoutedExpertsRef]) -> None:
    """Schedules asynchronous release of `refs` on the bound engine."""
    if not refs or self._engine is None:
      return
    task = asyncio.create_task(self._engine.release_routed_experts(tuple(refs)))
    self._pending_releases.add(task)
    task.add_done_callback(self._on_release_done)

  async def flush_releases(self) -> None:
    """Awaits in-flight release RPCs and raises the first failure, if any."""
    if not self._pending_releases:
      return
    tasks = tuple(self._pending_releases)
    self._pending_releases.clear()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    first_err: BaseException | None = None
    for res in results:
      if isinstance(res, BaseException) and not isinstance(
          res, asyncio.CancelledError
      ):
        if first_err is None:
          first_err = res
        else:
          logging.warning("Additional release_routed_experts failure: %s", res)
    if first_err is not None:
      raise first_err

  def release_dropped_refs(
      self,
      items: Sequence[datatypes.RLTrainerPayload | datatypes.TrajectoryItem],
  ) -> None:
    """Releases staged refs owned by dropped or filtered items."""
    self.enqueue_release([
        it.routed_experts_ref
        for it in items
        if it.routed_experts_ref is not None
    ])

  def release_unreferenced_critique_refs(
      self,
      group: Sequence[datatypes.TrajectoryItem],
      payloads: Sequence[datatypes.RLTrainerPayload],
  ) -> None:
    """Releases refs cleared by critique (degenerate or invalid rows)."""
    self.enqueue_release([
        src.routed_experts_ref
        for src, p in zip(group, payloads, strict=True)
        if src.routed_experts_ref is not None and p.routed_experts_ref is None
    ])

  async def _fetch_refs(
      self, refs: tuple[datatypes.RoutedExpertsRef, ...]
  ) -> tuple[rl_engine_interface.RoutedExpertsFetchResult, float]:
    """Fetches staged routed experts for `refs` and returns `(result, dt)`."""
    assert self._engine is not None
    fetch_start = time.monotonic()
    fetch_result = await self._engine.fetch_routed_experts(refs)
    return fetch_result, time.monotonic() - fetch_start

  def _extract_fetched_and_mask_faults(
      self, fetch_result: rl_engine_interface.RoutedExpertsFetchResult
  ) -> tuple[
      dict[datatypes.RoutedExpertsRef, np.ndarray],
      frozenset[datatypes.RoutedExpertsRef],
  ]:
    """Extracts fetched arrays and records/logs any evicted worker refs."""
    failed_refs = fetch_result.failed_refs
    if failed_refs:
      self._masked_trajectories_total += len(failed_refs)
      failed_wids = sorted({r.worker_id for r in failed_refs})
      logging.warning(
          "Masking %d staged routed_experts ref(s) from evicted or"
          " restarted rollout worker(s) %s"
          " (masked_trajectories_total=%d).",
          len(failed_refs),
          failed_wids,
          self._masked_trajectories_total,
      )
    return dict(fetch_result.fetched), failed_refs

  async def plan_group(
      self,
      *,
      assembler: batch_assembly.BatchAssembler[datatypes.RLTrainerPayload],
      lock: threading.Lock,
      payloads: list[datatypes.RLTrainerPayload] | None,
  ) -> tuple[list[tuple[batch_assembly.BatchPlan, float]], bool]:
    """Ingests `payloads` (or starts tail flush) and plans microbatches.

    Does not call `assembler.reset()` on tail flush; the caller must reset
    `assembler` under `lock` only after all returned plans have finished
    `pack_fetched_plan(...)`.

    Args:
      assembler: Two-phase `BatchAssembler` configured with `RoutedExpertsSpec`.
      lock: Mutex serializing `assembler` access across background threads.
      payloads: One group's payloads (or `None` to flush buffered tails).

    Returns:
      `(plans_with_dt, need_reset)` where `need_reset` is True iff
      `payloads is None` (tail flush).
    """
    is_tail_flush = payloads is None
    if is_tail_flush:
      drain_all = True
    else:
      drain_all = await asyncio.to_thread(
          _call_locked, lock, assembler.ingest, payloads
      )
    del payloads

    plans: list[tuple[batch_assembly.BatchPlan, float]] = []
    try:
      while True:
        plan_start = time.perf_counter()
        plan = await asyncio.to_thread(
            _call_locked,
            lock,
            assembler.plan_next_batch,
            drain_all=drain_all,
        )
        plan_dt = time.perf_counter() - plan_start
        if plan is None:
          break
        plans.append((plan, plan_dt))
    except BaseException:
      self.enqueue_release(
          list(itertools.chain.from_iterable(p.refs for p, _ in plans))
      )
      raise
    return plans, is_tail_flush

  def start_fetch_task(
      self, refs: tuple[datatypes.RoutedExpertsRef, ...]
  ) -> (
      asyncio.Task[tuple[rl_engine_interface.RoutedExpertsFetchResult, float]]
      | None
  ):
    """Starts an asynchronous `fetch_routed_experts` task for `refs`."""
    if not refs:
      return None
    return asyncio.create_task(self._fetch_refs(refs))

  async def pack_fetched_plan(
      self,
      *,
      assembler: batch_assembly.BatchAssembler[datatypes.RLTrainerPayload],
      lock: threading.Lock,
      plan: batch_assembly.BatchPlan,
      fetch_task: (
          asyncio.Task[
              tuple[rl_engine_interface.RoutedExpertsFetchResult, float]
          ]
          | None
      ),
      plan_dt: float,
  ) -> tuple[batch_assembly.AssembledBatch, float, float, float]:
    """Awaits `fetch_task`, masks faults, packs `plan`, and enqueues release.

    Args:
      assembler: Two-phase `BatchAssembler` configured with `RoutedExpertsSpec`.
      lock: Mutex serializing `assembler` access across background threads.
      plan: Single-use `BatchPlan` emitted by `plan_group`.
      fetch_task: Optional prefetched `start_fetch_task` future for `plan.refs`.
      plan_dt: CPU planning duration in seconds for `plan`.

    Returns:
      `(mb, pack_dt, fetch_dt, exposed_fetch_dt)`.
    """
    fetched: dict[datatypes.RoutedExpertsRef, np.ndarray] = {}
    failed_refs: frozenset[datatypes.RoutedExpertsRef] = frozenset()
    fetch_dt = 0.0
    exposed_fetch_dt = 0.0
    try:
      if fetch_task is not None:
        wait_start = time.monotonic()
        fetch_result, fetch_dt = await fetch_task
        exposed_fetch_dt = time.monotonic() - wait_start
        fetched, failed_refs = self._extract_fetched_and_mask_faults(
            fetch_result
        )
      elif plan.refs:
        fetch_result, fetch_dt = await self._fetch_refs(plan.refs)
        exposed_fetch_dt = fetch_dt
        fetched, failed_refs = self._extract_fetched_and_mask_faults(
            fetch_result
        )
      pack_start = time.perf_counter()
      ready = [
          await asyncio.to_thread(
              _call_locked,
              lock,
              assembler.pack_planned_batch,
              plan,
              fetched,
              failed_refs=failed_refs,
          )
      ]
      pack_dt = plan_dt + (time.perf_counter() - pack_start)
      del fetched, failed_refs
    finally:
      self.enqueue_release(plan.refs)
    return ready.pop(), pack_dt, fetch_dt, exposed_fetch_dt

  async def iter_planned_microbatches(
      self,
      *,
      assembler: batch_assembly.BatchAssembler[datatypes.RLTrainerPayload],
      lock: threading.Lock,
      payloads: list[datatypes.RLTrainerPayload] | None,
  ) -> AsyncIterator[tuple[batch_assembly.AssembledBatch, float, float]]:
    """Runs two-phase `ingest -> plan -> fetch -> pack -> release` per chunk.

    Args:
      assembler: Two-phase `BatchAssembler` configured with `RoutedExpertsSpec`.
      lock: Mutex serializing `assembler` access across background threads.
      payloads: One group's payloads (or `None` to flush buffered tails).

    Yields:
      `(mb, pack_dt, fetch_dt)` where `mb` is the packed `AssembledBatch`,
      `pack_dt` is CPU planning + packing time in seconds, and `fetch_dt` is
      MoE routed-experts fetch time in seconds (`0.0` when `plan.refs` is
      empty).
    """
    assert self._engine is not None
    plans, need_reset = await self.plan_group(
        assembler=assembler, lock=lock, payloads=payloads
    )
    del payloads
    consumed = 0
    try:
      for plan, plan_dt in plans:
        consumed += 1
        mb, pack_dt, fetch_dt, _ = await self.pack_fetched_plan(
            assembler=assembler,
            lock=lock,
            plan=plan,
            fetch_task=None,
            plan_dt=plan_dt,
        )
        del plan
        yield mb, pack_dt, fetch_dt
      if need_reset:
        await asyncio.to_thread(_call_locked, lock, assembler.reset)
    finally:
      self.enqueue_release(
          list(
              itertools.chain.from_iterable(
                  rem_plan.refs for rem_plan, _ in plans[consumed:]
              )
          )
      )

  def log_local_metrics(
      self,
      log_step: int,
      log_fn: Callable[[str, float, int], None],
  ) -> None:
    """Logs orchestrator-local relay counters synchronously on commit."""
    if self._engine is None:
      return
    log_fn(
        "ft/relay/masked_trajectories_total",
        float(self._masked_trajectories_total),
        log_step,
    )

  async def flush_and_log_remote_metrics(
      self,
      log_step: int,
      log_fn: Callable[[str, float, int], None],
  ) -> None:
    """Flushes deferred releases and logs worker staging metrics."""
    await self.flush_releases()
    await self.log_staging_metrics(log_step, log_fn, include_local=False)

  async def log_staging_metrics(
      self,
      log_step: int,
      log_fn: Callable[[str, float, int], None],
      *,
      include_local: bool = True,
  ) -> None:
    """Queries RolloutWorkers and logs aggregated staging buffer watermarks."""
    if self._engine is None:
      return
    if include_local:
      self.log_local_metrics(log_step, log_fn)
    worker_metrics = await self._engine.get_metrics(role=datatypes.Role.ROLLOUT)
    if not worker_metrics:
      return
    dicts = cast(Sequence[Mapping[str, float]], worker_metrics)
    used_vals = [float(m.get("staging/used_bytes", 0.0)) for m in dicts]
    reserved_vals = [float(m.get("staging/reserved_bytes", 0.0)) for m in dicts]
    zombie_vals = [
        float(m.get("staging/zombie_evictions_total", 0.0)) for m in dicts
    ]
    for name, value in (
        ("rollout/staging_used_bytes", float(np.sum(used_vals))),
        ("rollout/staging_used_bytes_max", float(np.max(used_vals))),
        ("rollout/staging_reserved_bytes", float(np.sum(reserved_vals))),
        (
            "rollout/staging_zombie_evictions_total",
            float(np.sum(zombie_vals)),
        ),
    ):
      log_fn(name, value, log_step)

  async def teardown(
      self,
      *,
      suppress_errors: bool,
  ) -> None:
    """Flushes pending releases and clears staged routing on active workers."""
    if self._engine is None:
      return
    first_err: BaseException | None = None
    for label, step_fn in (
        ("release_routed_experts", self.flush_releases),
        (
            "clear_all_staged_routed_experts",
            self._engine.clear_all_staged_routed_experts,
        ),
    ):
      try:
        await step_fn()
      except Exception as exc:  # pylint: disable=broad-exception-caught
        if suppress_errors or first_err is not None:
          logging.warning(
              "Suppressing %s error during teardown: %s", label, exc
          )
        else:
          first_err = exc
    if first_err is not None:
      raise first_err


_FetchTask = asyncio.Task[
    tuple[rl_engine_interface.RoutedExpertsFetchResult, float]
]
_QueuedPlan = tuple[
    batch_assembly.BatchPlan,
    _FetchTask | None,
    float,
    float | None,
    bool,
]
_TaskWatcher = tuple[
    Callable[[], asyncio.Task[Any] | None],
    Callable[[], Awaitable[None]],
]


class RelayStepPrefetcher:
  """Overlaps relay routed-experts fetches with packing and trainer steps."""

  def __init__(
      self,
      *,
      relay: RelayCoordinator,
      assembler: batch_assembly.BatchAssembler[datatypes.RLTrainerPayload],
      lock: threading.Lock,
      next_group: Callable[
          [],
          Awaitable[
              tuple[list[datatypes.RLTrainerPayload] | None, float | None, bool]
          ],
      ],
      prefetch_depth: int,
  ) -> None:
    self._relay = relay
    self._assembler = assembler
    self._lock = lock
    self._next_group = next_group
    self._watchers: list[_TaskWatcher] = []
    self._plan_q: asyncio.Queue[_QueuedPlan | None] = asyncio.Queue()
    self._fetch_sem = asyncio.Semaphore(max(1, prefetch_depth))
    self._need_reset = False
    self._gen_wait_start: float | None = None
    self._consumer_wait_start: float | None = None
    self._gen_charged_until = 0.0
    self.exposed_gen_s = 0.0
    self.exposed_fetch_s = 0.0
    self.mb_wait_s = 0.0

  def watch(
      self,
      get_task: Callable[[], asyncio.Task[Any] | None],
      drain: Callable[[], Awaitable[None]],
  ) -> None:
    """Registers a sibling background task pair polled while waiting."""
    self._watchers.append((get_task, drain))

  def _charge_exposed_gen(self, now: float) -> None:
    if self._gen_wait_start is None or self._consumer_wait_start is None:
      return
    start = max(
        self._gen_wait_start,
        self._consumer_wait_start,
        self._gen_charged_until,
    )
    self.exposed_gen_s += max(0.0, now - start)
    self._gen_charged_until = max(self._gen_charged_until, now)

  async def _enqueue_plans(
      self,
      plans: list[tuple[batch_assembly.BatchPlan, float]],
      *,
      rollout_ready_mono: float | None,
      is_step_end: bool,
  ) -> None:
    """Acquires prefetch permits, launches fetch tasks, and queues plans."""
    num_plans = len(plans)
    enqueued = 0
    try:
      for plan_idx, (plan, plan_dt) in enumerate(plans):
        await self._fetch_sem.acquire()
        fetch_task: _FetchTask | None = None
        try:
          fetch_task = self._relay.start_fetch_task(plan.refs)
          is_boundary = is_step_end and (plan_idx == num_plans - 1)
          await self._plan_q.put((
              plan,
              fetch_task,
              plan_dt,
              rollout_ready_mono,
              is_boundary,
          ))
          enqueued = plan_idx + 1
        except BaseException:
          await _cancel_task_suppress(fetch_task)
          self._fetch_sem.release()
          raise
    except BaseException:
      self._relay.enqueue_release(
          list(
              itertools.chain.from_iterable(
                  rem_plan.refs for rem_plan, _ in plans[enqueued:]
              )
          )
      )
      raise

  async def _produce(self) -> None:
    """Plans incoming scored groups and launches bounded prefetch fetches."""
    while True:
      self._gen_wait_start = time.monotonic()
      payloads, rollout_ready_mono, is_step_end = await self._next_group()
      self._charge_exposed_gen(time.monotonic())
      self._gen_wait_start = None
      plans, need_reset = await self._relay.plan_group(
          assembler=self._assembler,
          lock=self._lock,
          payloads=payloads,
      )
      del payloads
      self._need_reset |= need_reset
      await self._enqueue_plans(
          plans,
          rollout_ready_mono=rollout_ready_mono,
          is_step_end=is_step_end,
      )
      if is_step_end:
        break
    await self._plan_q.put(None)

  async def _await_with_watchers(
      self,
      target_task: asyncio.Task[Any],
      producer_task: asyncio.Task[None],
  ) -> Any:
    """Awaits `target_task` while surfacing sibling/producer exceptions."""
    while True:
      if producer_task.done():
        await producer_task
      watched = [producer_task] if not producer_task.done() else []
      for get_fn, drain_fn in self._watchers:
        task = get_fn()
        if task is not None and task.done():
          await drain_fn()
        elif task is not None:
          watched.append(task)
      if target_task.done() or not watched:
        return await target_task
      await asyncio.wait(
          (target_task, *watched), return_when=asyncio.FIRST_COMPLETED
      )

  async def _next_plan(
      self, producer_task: asyncio.Task[None]
  ) -> _QueuedPlan | None:
    """Waits for the next planned microbatch while polling sibling tasks."""
    wait_t0 = time.monotonic()
    self._consumer_wait_start = wait_t0
    get_task = asyncio.ensure_future(self._plan_q.get())
    try:
      return await self._await_with_watchers(get_task, producer_task)
    except BaseException:
      if (
          get_task.done()
          and not get_task.cancelled()
          and get_task.exception() is None
      ):
        self._plan_q.put_nowait(get_task.result())
      else:
        get_task.cancel()
      raise
    finally:
      now = time.monotonic()
      self._charge_exposed_gen(now)
      self._consumer_wait_start = None
      self.mb_wait_s += now - wait_t0

  async def _pack_and_release(
      self,
      queued_plan: _QueuedPlan,
      producer_task: asyncio.Task[None],
  ) -> PrefetchedMicrobatch:
    """Completes fetch + pack for one plan and frees its prefetch slot."""
    plan, fetch_task, plan_dt, mb_ready_mono, is_boundary = queued_plan
    pre_wait_dt = 0.0
    try:
      if fetch_task is not None and not fetch_task.done():
        wait_t0 = time.monotonic()
        try:
          await self._await_with_watchers(fetch_task, producer_task)
        except BaseException:
          await _cancel_task_suppress(fetch_task)
          self._relay.enqueue_release(plan.refs)
          raise
        pre_wait_dt = time.monotonic() - wait_t0
      mb, pack_dt, fetch_dt, exposed_fetch_dt = (
          await self._relay.pack_fetched_plan(
              assembler=self._assembler,
              lock=self._lock,
              plan=plan,
              fetch_task=fetch_task,
              plan_dt=plan_dt,
          )
      )
    finally:
      self._fetch_sem.release()
    # Yield one tick right after releasing `_fetch_sem` so `_produce` can
    # launch the next fetch before consumer trainer prep begins.
    await asyncio.sleep(0)
    total_exposed_fetch_dt = pre_wait_dt + exposed_fetch_dt
    self.exposed_fetch_s += total_exposed_fetch_dt
    return PrefetchedMicrobatch(
        batch=mb,
        pack_dt=pack_dt,
        fetch_dt=fetch_dt,
        exposed_fetch_dt=total_exposed_fetch_dt,
        rollout_ready_mono=mb_ready_mono,
        is_step_boundary=is_boundary,
    )

  async def _cleanup(self, producer_task: asyncio.Task[None]) -> None:
    """Cancels producer/prefetch tasks and releases unconsumed staged refs."""
    await _cancel_task_suppress(producer_task)
    while not self._plan_q.empty():
      rem = self._plan_q.get_nowait()
      if rem is not None:
        rem_plan, rem_fetch, _, _, _ = rem
        await _cancel_task_suppress(rem_fetch)
        self._relay.enqueue_release(rem_plan.refs)

  async def iter_microbatches(
      self,
  ) -> AsyncGenerator[PrefetchedMicrobatch, None]:
    """Yields packed step microbatches while prefetching ahead on fetches."""
    producer_task = asyncio.create_task(self._produce())
    try:
      while True:
        queued_plan = await self._next_plan(producer_task)
        if queued_plan is None:
          break
        yield await self._pack_and_release(queued_plan, producer_task)
      await producer_task
      if self._need_reset:
        with self._lock:
          self._assembler.reset()
    finally:
      await self._cleanup(producer_task)
