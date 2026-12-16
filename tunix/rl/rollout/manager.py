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

"""Rollout Manager concurrency controller and Raiden KV migration orchestrator."""

import asyncio
from collections.abc import Mapping
import functools
import logging
import threading
import time
import types
from typing import Any, Callable, Dict, Optional, Sequence, TypedDict, Union
from tunix.rl.agentic.agents import base_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.common import otel_registry
from tunix.rl.common import timeouts as timeouts_lib
from tunix.rl.infra.worker import staging_buffer as staging_buffer_lib
from tunix.rl.infra.worker import traffic_controller as traffic_controller_lib
from tunix.rl.rollout import attempt_recovery
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import episode_runner as episode_runner_lib
from tunix.rl.rollout import sampler as sampler_lib
from tunix.trajectory import client as store
from tunix.trajectory import trajectory_types

TrajectoryOrError = Union[
    datatypes.TrajectoryItem,
    trajectory_types.TrajectoryError,
    datatypes.RolloutResponse,
]


class RolloutWeightSyncResult(TypedDict):
  """Structured `RolloutManager.weight_sync` reply carrying receiver metrics."""

  policy_version: int
  weight_sync_metrics: Mapping[str, float]


class RolloutManager:
  """Internal trajectory and concurrency control core of RolloutWorker.

  Manages active EpisodeRunner tasks, out-of-order completion streaming, and
  straggler KV-cache migration across SamplerServer slices.
  """

  def __init__(
      self,
      sampler: sampler_lib.Sampler,
      tokenizer: Any,
      chat_parser: Any,
      env_factory: Callable[..., base_environment.BaseTaskEnv],
      agent_factory: Callable[..., base_agent.ConversationAgentBase],
      config: base_rollout.RolloutConfig,
      env_config: Mapping[str, Any] = types.MappingProxyType({}),
      agent_config: Mapping[str, Any] = types.MappingProxyType({}),
      max_concurrency: int = 64,
      drain_timeout_s: float = timeouts_lib.DEFAULT_DRAIN_TIMEOUT_S,
      trajectory_store: store.TrajectoryStore[Any] | None = None,
      staging_buffer: Optional[staging_buffer_lib.RolloutStagingBuffer] = None,
      event_logger: otel_events.OtelEventLogger | None = None,
  ):
    """Initializes the RolloutManager.

    Args:
      sampler: Pre-constructed Sampler instance.
      tokenizer: Tokenizer for prompt/response encoding.
      chat_parser: Chat parser for conversation templating.
      env_factory: Factory callable producing environment instances.
      agent_factory: Factory callable producing agent instances.
      config: RolloutConfig configuration options.
      env_config: Default environment constructor kwargs. A request's
        `metadata["env_config"]` entries are shallow-merged on top of these.
      agent_config: Default agent constructor kwargs. A request's
        `metadata["agent_config"]` replaces these entirely when present.
      max_concurrency: Maximum number of concurrent episodes.
      drain_timeout_s: Soft drain window (seconds) in `pre_weight_sync` when
        `partial_rollout` is False. Waits up to `drain_timeout_s` for in-flight
        trajectories to finish naturally before `pause_all()` pauses remaining
        stragglers.
      trajectory_store: Optional TrajectoryWriter for persisting rollout steps
        and episode metadata.
      staging_buffer: Optional bounded staging buffer for MoE `routed_experts`.
      event_logger: Optional OtelEventLogger for emitting episode OTel logs.
    """
    self._drain_timeout_s = timeouts_lib.validate_positive_finite(
        drain_timeout_s, "drain_timeout_s"
    )
    self.config: base_rollout.RolloutConfig = config
    self._staging_buffer: staging_buffer_lib.RolloutStagingBuffer | None = (
        staging_buffer
    )
    self._staging_bytes_per_token: int | None = None
    self._policy_version: int = 0
    self._policy_version_synced: bool = False
    self._min_policy_version: int | None = None
    self._paused_for_sync: bool = False
    self.sampler = sampler
    self.env_factory = env_factory
    self.agent_factory = agent_factory
    self.env_config: Mapping[str, Any] = types.MappingProxyType(
        dict(env_config)
    )
    self.agent_config: Mapping[str, Any] = types.MappingProxyType(
        dict(agent_config)
    )
    self.max_concurrency = max_concurrency
    self.tokenizer = tokenizer
    self.chat_parser = chat_parser
    self.trajectory_store = trajectory_store
    self._events = event_logger or otel_events.OtelEventLogger("tunix.rollout")

    # All mutations to `_active_collectors` run on the event-loop thread;
    # holding `_collectors_lock` around every mutation and around cross-thread
    # snapshots (`inflight_phase_counts`) keeps background OpenTelemetry gauge
    # scrapes safe without locking same-thread read-only checks.
    self._collectors_lock = threading.Lock()
    self._active_collectors: Dict[str, episode_runner_lib.EpisodeRunner] = {}
    self._active_tasks: Dict[str, asyncio.Task[Any]] = {}
    self._traffic_inst = None

  @property
  def drain_timeout_s(self) -> float:
    return self._drain_timeout_s

  @property
  def partial_rollout(self) -> bool:
    return self.config.partial_rollout

  @property
  def active_tasks(self) -> tuple[asyncio.Task[Any], ...]:
    return tuple(self._active_tasks.values())

  def inflight_phase_counts(
      self,
  ) -> dict[otel_registry.RolloutInflightPhase, int]:
    """Returns active episode counts grouped by canonical inflight phase.

    Thread-safe for OpenTelemetry observable gauge callbacks invoked on
    background export threads while episodes start and finish on the event loop
    thread. While `partial_rollout` is enabled and the worker is in `SYNCING`,
    collectors suspended inside `sampler.sample()` are frozen in place and
    reported under `"paused"` rather than `"sampling"`.
    """
    counts: dict[otel_registry.RolloutInflightPhase, int] = {
        phase: 0 for phase in otel_registry.ROLLOUT_INFLIGHT_PHASES
    }
    # Read `_traffic_inst` directly: `_traffic` lazily constructs a
    # TrafficController (which requires a running event loop), whereas this runs
    # on OpenTelemetry's background export thread. `None` means no request or
    # weight sync has started yet, so the sampler is not frozen.
    traffic = self._traffic_inst
    sampler_frozen = (
        self.config.partial_rollout
        and traffic is not None
        and traffic.state == datatypes.WorkerState.SYNCING
    )
    with self._collectors_lock:
      collectors = tuple(self._active_collectors.values())
    for collector in collectors:
      phase = collector.inflight_phase
      if sampler_frozen and phase == "sampling":
        phase = "paused"
      counts[phase] += 1
    return counts

  @property
  def _traffic(self) -> traffic_controller_lib.TrafficController:
    if self._traffic_inst is None:
      self._traffic_inst = traffic_controller_lib.TrafficController()
    return self._traffic_inst

  def _release_item_ref(self, item: TrajectoryOrError) -> None:
    """Releases any staged `routed_experts_ref` held by an orphaned item."""
    if (
        self._staging_buffer is not None
        and isinstance(item, datatypes.TrajectoryItem)
        and item.routed_experts_ref is not None
    ):
      self._staging_buffer.release_staged([item.routed_experts_ref.ref_id])

  def _on_episode_task_done(
      self,
      slot_key: str,
      reservation: staging_buffer_lib.StagingReservation | None,
      future: asyncio.Future[TrajectoryOrError],
      done_task: asyncio.Task[Any],
  ) -> None:
    """Reclaims uncommitted staging quota and active tracking on task exit."""
    if reservation is not None:
      reservation.cancel()
    if self._active_tasks.get(slot_key) is done_task:
      self._active_tasks.pop(slot_key, None)
      with self._collectors_lock:
        self._active_collectors.pop(slot_key, None)
    if done_task.cancelled() and not future.done():
      future.cancel()

  async def _reserve_for_request(
      self, request: datatypes.RolloutRequest
  ) -> staging_buffer_lib.StagingReservation | None:
    """Reserves worst-case staging bytes when `request.stage_routed_experts` is set."""
    if not request.stage_routed_experts:
      return None
    if self._staging_buffer is None:
      raise RuntimeError(
          "RolloutRequest(stage_routed_experts=True) requires initialized MoE"
          " staging on RolloutManager."
      )
    if self._staging_bytes_per_token is None:
      shape = self.sampler.routed_experts_shape()
      if shape is None:
        raise RuntimeError(
            "RolloutRequest(stage_routed_experts=True) requires a sampler with"
            " MoE routed_experts capture enabled."
        )
      encoding = datatypes.resolve_routed_experts_wire_encoding(
          self.config.routed_experts_encode_mode,
          self.config.routed_experts_num_experts,
      )
      self._staging_bytes_per_token = datatypes.routed_experts_bytes_per_token(
          shape[0], shape[1], encoding
      )
    max_resp = request.max_response_length
    if (
        isinstance(max_resp, bool)
        or not isinstance(max_resp, int)
        or max_resp <= 0
    ):
      raise ValueError(
          "RolloutRequest(stage_routed_experts=True) requires positive"
          f" request.max_response_length, got {max_resp!r}."
      )
    if self.config.max_prompt_length <= 0:
      raise ValueError(
          "RolloutRequest(stage_routed_experts=True) requires positive"
          " RolloutConfig.max_prompt_length, got"
          f" {self.config.max_prompt_length!r}."
      )
    worst_case_bytes = (
        self.config.max_prompt_length + max_resp
    ) * self._staging_bytes_per_token
    return await self._staging_buffer.reserve(
        worst_case_bytes,
        is_paused_fn=lambda: not self._traffic.is_admission_open(),
    )

  def _stamp_target_policy_version(
      self, request: datatypes.RolloutRequest
  ) -> None:
    """Advances `request.target_policy_version` to the active worker version."""
    sampler_version = getattr(self.sampler, "policy_version", None)
    effective_version = self._policy_version
    if (
        isinstance(sampler_version, int)
        and not isinstance(sampler_version, bool)
        and sampler_version > effective_version
    ):
      effective_version = sampler_version
    if effective_version > int(request.target_policy_version or 0):
      request.target_policy_version = effective_version

  def _live_policy_version_bounds(
      self, req_pv: int
  ) -> tuple[int | None, int]:
    """Returns live `(min_policy_version, max_policy_version)` for `req_pv`."""
    max_pv = (
        min(req_pv, self._policy_version)
        if self._policy_version_synced
        else req_pv
    )
    return self._min_policy_version, max_pv

  def _build_collector(
      self,
      traj_id: str,
      request: datatypes.RolloutRequest,
      *,
      preflight: attempt_recovery.PreflightDecision | None = None,
  ) -> episode_runner_lib.EpisodeRunner:
    """Instantiates environment, agent, and `EpisodeRunner`."""
    env_config = attempt_recovery.build_env_config(
        self.env_config, self.env_factory, traj_id, request
    )
    env_client = self.env_factory(**env_config)
    agent = self.agent_factory(
        **request.metadata.get("agent_config", self.agent_config)
    )
    req_pv = int(request.target_policy_version)
    collector = episode_runner_lib.EpisodeRunner(
        traj_id=traj_id,
        request=request,
        sampler=self.sampler,
        env_client=env_client,
        agent=agent,
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
        config=self.config,
        policy_version_fn=lambda: self._policy_version,
        trajectory_store=self.trajectory_store,
        max_prompt_length=(
            self.config.max_prompt_length
            if request.stage_routed_experts
            else None
        ),
        event_logger=self._events,
        preflight=preflight,
        env_reset_factory=lambda: self.env_factory(**env_config),
        policy_version_bounds_fn=lambda: self._live_policy_version_bounds(
            req_pv
        ),
    )
    if self._paused_for_sync:
      collector.pause()
    return collector

  def _emit_episode_start(self, request: datatypes.RolloutRequest) -> None:
    """Emits the episode `start` OTel lineage event when enabled."""
    if not self._events.enabled:
      return
    lineage_ctx = lineage.extract_lineage(request.metadata)
    if lineage_ctx is not None:
      self._events.emit(
          episode_runner_lib.EPISODE_EVENT_COMPONENT,
          "start",
          lineage_ctx=lineage_ctx,
          attributes={"policy_version": int(request.target_policy_version)},
      )

  async def _run_resume_preflight(
      self, request: datatypes.RolloutRequest
  ) -> tuple[
      attempt_recovery.PreflightDecision,
      datatypes.TrajectoryItem | datatypes.RolloutResponse | None,
  ]:
    """Runs Stage 1/3a preflight and optional rehydration with error fallback."""
    if self.trajectory_store is None:
      return attempt_recovery.PreflightDecision(), None
    req_pv = int(request.target_policy_version)
    min_pv, max_pv = self._live_policy_version_bounds(req_pv)
    require_routed_experts = (
        self.config.store_routed_experts
        or request.stage_routed_experts
        or self.sampler.routed_experts_shape() is not None
    )
    try:
      preflight = await asyncio.to_thread(
          attempt_recovery.evaluate_resume_preflight,
          self.trajectory_store,
          request,
          overlong_filter=self.config.overlong_filter,
          require_logprobs=self.config.return_logprobs,
          require_routed_experts=require_routed_experts,
          require_topk=self.config.num_logprobs > 1,
          min_policy_version=min_pv,
          max_policy_version=max_pv,
      )
    except (ValueError, TypeError) as exc:
      logging.warning(
          "[RolloutManager] Resume preflight failed for %s (%s); falling back"
          " to clean reset.",
          request.traj_id,
          exc,
      )
      return attempt_recovery.PreflightDecision(), None
    if preflight.fenced is not None:
      return preflight, attempt_recovery.fenced_response(
          request, preflight.fenced
      )
    if preflight.rehydrated_token_dict is None:
      return preflight, None
    live_min_pv, live_max_pv = self._live_policy_version_bounds(req_pv)
    if not attempt_recovery.is_rehydrated_dict_fresh(
        preflight.rehydrated_token_dict,
        min_policy_version=live_min_pv,
        max_policy_version=live_max_pv,
    ):
      return attempt_recovery.PreflightDecision(), None
    try:
      item = episode_runner_lib.convert_token_dict(
          request,
          preflight.rehydrated_token_dict,
          return_logprobs=self.config.return_logprobs,
          eos_ids=frozenset(int(t) for t in self.config.eos_tokens or ()),
      )
    except (ValueError, TypeError) as exc:
      logging.warning(
          "[RolloutManager] Rehydrated token conversion failed for %s (%s);"
          " falling back to clean reset.",
          request.traj_id,
          exc,
      )
      return attempt_recovery.PreflightDecision(), None
    return preflight, item

  async def _generate_one(
      self,
      request: datatypes.RolloutRequest,
      on_complete: Optional[Callable[[TrajectoryOrError], None]] = None,
  ) -> TrajectoryOrError:
    """Spawns an async task running the multi-turn episode loop concurrently."""
    if self._traffic.state == datatypes.WorkerState.STOPPED:
      raise traffic_controller_lib.AdmissionClosedError(
          "rollout worker is stopped"
      )
    reservation = await self._reserve_for_request(request)
    owned_reservation: staging_buffer_lib.StagingReservation | None = None
    collector: episode_runner_lib.EpisodeRunner | None = None
    slot_key = ""
    try:
      await self._traffic.wait_for_admission()
      if self._traffic.state == datatypes.WorkerState.STOPPED:
        raise traffic_controller_lib.AdmissionClosedError(
            "rollout worker is stopped"
        )
      if reservation is not None and not reservation.attach_to_task():
        raise traffic_controller_lib.AdmissionClosedError(
            "rollout staging buffer is clearing or reservation was revoked"
        )
      self._stamp_target_policy_version(request)
      loop = asyncio.get_running_loop()
      future: asyncio.Future[TrajectoryOrError] = loop.create_future()

      def _resolve(result: TrajectoryOrError) -> None:
        if future.done():
          self._release_item_ref(result)
          return
        if on_complete:
          on_complete(result)
        future.set_result(result)

      owned_reservation, reservation = reservation, None
      traj_id = request.traj_id
      has_active = (
          traj_id in self._active_tasks or traj_id in self._active_collectors
      )
      slot_key = f"{traj_id}#{id(future):x}" if has_active else traj_id
      needs_preflight = request.resume and self.trajectory_store is not None
      collector = (
          None if needs_preflight else self._build_collector(traj_id, request)
      )
      if collector is not None:
        with self._collectors_lock:
          self._active_collectors[slot_key] = collector
      task = asyncio.create_task(
          self._run_and_enqueue(
              collector,
              request,
              owned_reservation,
              _resolve,
              slot_key=slot_key,
          )
      )
      task.add_done_callback(
          functools.partial(
              self._on_episode_task_done,
              slot_key,
              owned_reservation,
              future,
          )
      )
      self._active_tasks[slot_key] = task
      self._traffic.track(task)
    except BaseException:
      self._abort_spawn(slot_key, collector, reservation, owned_reservation)
      raise

    try:
      return await future
    except BaseException:
      self._cancel_active_slot(slot_key)
      task.cancel()
      try:
        await task
      except BaseException:  # pylint: disable=broad-exception-caught
        pass
      if owned_reservation is not None:
        owned_reservation.cancel()
      if (
          future.done()
          and not future.cancelled()
          and future.exception() is None
      ):
        self._release_item_ref(future.result())
      raise

  def _abort_spawn(
      self,
      slot_key: str,
      collector: episode_runner_lib.EpisodeRunner | None,
      reservation: staging_buffer_lib.StagingReservation | None,
      owned_reservation: staging_buffer_lib.StagingReservation | None,
  ) -> None:
    """Cleans up collector and staging reservations on spawn failure."""
    if collector is not None:
      with self._collectors_lock:
        if self._active_collectors.get(slot_key) is collector:
          self._active_collectors.pop(slot_key, None)
    if reservation is not None:
      reservation.cancel()
    if owned_reservation is not None:
      owned_reservation.cancel()

  def _cancel_active_slot(self, slot_key: str) -> None:
    """Cancels any active collector currently registered for `slot_key`."""
    with self._collectors_lock:
      active_collector = self._active_collectors.get(slot_key)
    if active_collector is not None:
      active_collector.cancel()

  async def generate(
      self,
      requests: datatypes.RolloutRequest | Sequence[datatypes.RolloutRequest],
      on_complete: Optional[Callable[[TrajectoryOrError], None]] = None,
  ) -> TrajectoryOrError | Sequence[TrajectoryOrError]:
    """Dispatches 1 or N requests concurrently to the internal EpisodeRunner pool."""
    if isinstance(requests, datatypes.RolloutRequest):
      return await self._generate_one(requests, on_complete=on_complete)
    tasks = [
        asyncio.create_task(self._generate_one(req, on_complete=on_complete))
        for req in requests
    ]
    try:
      return await asyncio.gather(*tasks)
    except BaseException:
      for t in tasks:
        if not t.done():
          t.cancel()
      results = await asyncio.gather(*tasks, return_exceptions=True)
      for res in results:
        if not isinstance(res, BaseException):
          self._release_item_ref(res)
      raise

  async def _run_and_enqueue(
      self,
      collector: episode_runner_lib.EpisodeRunner | None,
      request: datatypes.RolloutRequest,
      reservation: staging_buffer_lib.StagingReservation | None,
      resolve_cb: Callable[[TrajectoryOrError], None],
      *,
      slot_key: str,
  ) -> None:
    """Runs preflight + episode loop inside tracked task and resolves callbacks."""
    traj_id = request.traj_id
    trajectory: TrajectoryOrError
    try:
      early: datatypes.TrajectoryItem | datatypes.RolloutResponse | None = None
      if collector is None:
        preflight, early = await self._run_resume_preflight(request)
        if early is None:
          collector = self._build_collector(
              traj_id, request, preflight=preflight
          )
          with self._collectors_lock:
            self._active_collectors[slot_key] = collector
      if early is not None:
        item: TrajectoryOrError = early
      else:
        assert collector is not None
        self._emit_episode_start(request)
        run_start = asyncio.get_running_loop().time()
        item = await collector.run_episode()
        if isinstance(item, datatypes.TrajectoryItem) and isinstance(
            item.traj, dict
        ):
          item.traj["execution_time_s"] = (
              asyncio.get_running_loop().time() - run_start
          )
      if isinstance(item, datatypes.TrajectoryItem) and reservation is not None:
        assert self._staging_buffer is not None
        self._staging_buffer.stage_trajectory_item(
            reservation, item, traj_id=traj_id
        )
      trajectory = item
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.exception(
          "[RolloutManager] Episode failed for traj_id=%s prompt_id=%s"
          " group_index=%s",
          traj_id,
          request.prompt_id,
          request.group_index,
      )
      trajectory = attempt_recovery.build_trajectory_error(traj_id, request, e)
    finally:
      if reservation is not None:
        reservation.cancel()
      if collector is not None:
        with self._collectors_lock:
          if self._active_collectors.get(slot_key) is collector:
            self._active_collectors.pop(slot_key, None)
      if self._active_tasks.get(slot_key) is asyncio.current_task():
        self._active_tasks.pop(slot_key, None)

    resolve_cb(trajectory)

  async def migrate_straggler(
      self,
      trajectory_id: str,
      source_server_id: str,
      target_server_id: str,
  ) -> bool:
    """Migrates an active long-tail trajectory using Raiden P2P KV transfer."""
    collector = self._active_collectors.get(trajectory_id)
    if not collector or collector.is_done:
      return False
    if not collector.is_paused:
      raise RuntimeError(
          f"Collector [{trajectory_id}] must be paused before KV migration."
      )

    token_ids = collector.get_accumulated_token_ids()
    return await self.sampler.migrate_kv_cache(
        route_key=trajectory_id,
        source_server_id=source_server_id,
        target_server_id=target_server_id,
        token_ids=token_ids,
    )

  def pause_all(self) -> None:
    self._paused_for_sync = True
    for collector in self._active_collectors.values():
      collector.pause()

  def resume_all(self) -> None:
    self._paused_for_sync = False
    for collector in self._active_collectors.values():
      collector.resume()

  def cancel_all(self) -> None:
    for collector in self._active_collectors.values():
      collector.cancel()
    for task in self._active_tasks.values():
      task.cancel()

  async def pre_weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> Any:
    """Phase 3 Barrier 1: Closes admission and drains or pauses in-flight work."""
    t0 = time.monotonic()
    self._traffic.transition_to_syncing()
    in_flight_before = len(self._active_collectors)
    if not self.config.partial_rollout:
      await self._traffic.drain(self._drain_timeout_s)
    self.pause_all()
    res = await self.sampler.pre_weight_sync(sync_request, **kwargs)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    logging.info(
        "[RolloutManager] pre_weight_sync(partial_rollout=%s,"
        " in_flight_before=%d, in_flight_after=%d) completed in %.2f ms",
        self.config.partial_rollout,
        in_flight_before,
        len(self._active_collectors),
        elapsed_ms,
    )
    return res

  async def weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> int | RolloutWeightSyncResult:
    """Phase 3 Barrier 2: Installs the staged weights.

    `post_weight_sync` records the policy version once the weights go live.

    Args:
      sync_request: Weight-sync request carrying `policy_version` and round
        metadata.
      **kwargs: Additional transport keyword arguments forwarded to the sampler.

    Returns:
      The round's `policy_version`, or a `RolloutWeightSyncResult` carrying
      `policy_version` and `weight_sync_metrics` when the sampler reports
      per-round receiver latencies.
    """
    sampler_res = await self.sampler.weight_sync(sync_request, **kwargs)
    if isinstance(sampler_res, Mapping):
      weight_sync_metrics = sampler_res.get("weight_sync_metrics")
      if isinstance(weight_sync_metrics, Mapping) and weight_sync_metrics:
        return {
            "policy_version": sync_request.policy_version,
            "weight_sync_metrics": dict(weight_sync_metrics),
        }
    return sync_request.policy_version

  async def post_weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> Any:
    """Phase 3 Barrier 3: Finalizes policy weight update and resumes collectors."""
    self._policy_version = sync_request.policy_version
    self._policy_version_synced = True
    self._min_policy_version = sync_request.min_policy_version

    res = await self.sampler.post_weight_sync(sync_request, **kwargs)
    if self._staging_buffer is not None:
      self._staging_buffer.on_post_weight_sync(
          self._policy_version,
          min_retained_policy_version=sync_request.min_retained_policy_version,
      )

    self.resume_all()
    self._traffic.reopen()
    logging.info(
        "[RolloutManager] post_weight_sync(partial_rollout=%s,"
        " resumed_collectors=%d) completed",
        self.config.partial_rollout,
        len(self._active_collectors),
    )
    return res

  async def abort_weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> Any:
    """Discards the round, delegates to the sampler, and resumes serving."""
    res = await self.sampler.abort_weight_sync(sync_request, **kwargs)
    # TODO(tunix-dev): It might be better to fail hard if weight sync failed
    # right now instead of letting it proceed silently, otherwise it may mess
    # up with the policy version.
    self.resume_all()
    self.reopen_admission()
    return res

  def reopen_admission(self) -> bool:
    """Reopens rollout admission after an aborted round."""
    return self._traffic.reopen()

  async def bind_weight_sync(
      self,
      *,
      delta_layers: Mapping[str, Mapping[str, object]] | None = None,
      **kwargs: Any,
  ) -> Any:
    """Binds the sampler's destination-side transport for this round."""
    if delta_layers is not None:
      kwargs["delta_layers"] = delta_layers
    return await self.sampler.bind_weight_sync(**kwargs)

  async def get_weight_sync_metadata(self, **kwargs) -> Any:
    """Returns the sampler's transport metadata for weight sync registration."""
    return await self.sampler.get_weight_sync_metadata(**kwargs)

  def get_target_state(self) -> Any:
    """Returns the sampler target-state skeleton used for trainer conversion."""
    return self.sampler.get_target_state()

  async def get_target_metadata(self) -> datatypes.WeightSyncTargetMetadata:
    """Returns target metadata relayed to the trainer before weight sync."""
    return await self.sampler.get_target_metadata()

  async def get_weight_mesh_shapes(self) -> dict[str, list[int]] | None:
    """Returns rollout per-weight mesh shapes for trainer ICI alignment."""
    return await self.sampler.get_weight_mesh_shapes()
