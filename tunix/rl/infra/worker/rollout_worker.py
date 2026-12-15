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

"""Top-level RolloutWorker abstractions (Service vs Client Driver)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import inspect
import threading
import types
from typing import Any, List, Optional, TYPE_CHECKING, Union

from absl import logging
import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.common import gcs_cache
from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.common import registry
from tunix.rl.common import timeouts
from tunix.rl.infra.worker import abstract_worker
from tunix.rl.infra.worker import otel_metrics
from tunix.rl.infra.worker import staging_buffer as staging_buffer_lib
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import manager as manager_lib
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import sampler as sampler_lib
from tunix.trajectory import store as trajectory_store_lib
from tunix.trajectory import trajectory as trajectory_lib

if TYPE_CHECKING:
  # pylint: disable=g-bad-import-order,g-import-not-at-top
  from opentelemetry import _logs as otel_logs_types
  from opentelemetry import metrics as otel_api_types
  from tunix.rl.rollout import openai_server as openai_server_lib
  from tunix.rl.rollout import openai_types as openai_types_lib
  # pylint: enable=g-bad-import-order,g-import-not-at-top


@dataclasses.dataclass(kw_only=True)
class RolloutConfig(base_rollout.RolloutConfig):
  """Rollout configuration extending base RolloutConfig with worker options.

  Attributes:
    trajectory_store_config: Trajectory Store configuration for this worker
      process, or None to run without a store. See
      `store.TrajectoryStore.from_config`. The worker builds the store from this
      config and passes it to its RolloutManager, so rollout steps are written
      by this process. Must match what the orchestrator was given: for the file
      backend it is the shared root_dir and run_id that make these writes
      visible to the orchestrator's reads.
    drain_timeout_s: Soft drain window (seconds) in `pre_weight_sync` when
      `partial_rollout` is False before remaining stragglers are paused.
    staging_max_bytes: Optional upper bound on bytes held in the worker's
      `RolloutStagingBuffer`, or None for the buffer default.
    openai_server_config: Optional `OpenAIServerConfig` enabling the worker's
      in-process OpenAI HTTP/SSE server (`RL_SESSION` or `STATELESS_EVAL`). None
      or `OpenAIServerMode.DISABLED` keeps OpenAI/HTTP dependencies unloaded.
  """

  trajectory_store_config: Mapping[str, Any] | None = None
  drain_timeout_s: float = timeouts.DEFAULT_DRAIN_TIMEOUT_S
  staging_max_bytes: int | None = None
  openai_server_config: openai_wire.OpenAIServerConfig | None = None

  def __post_init__(self) -> None:
    super().__post_init__()
    self.drain_timeout_s = timeouts.validate_positive_finite(
        self.drain_timeout_s, "drain_timeout_s"
    )
    if self.staging_max_bytes is not None and (
        isinstance(self.staging_max_bytes, bool)
        or not isinstance(self.staging_max_bytes, int)
        or self.staging_max_bytes <= 0
    ):
      raise ValueError(
          "staging_max_bytes must be a positive int or None, got"
          f" {self.staging_max_bytes!r}."
      )
    if self.openai_server_config is not None and not isinstance(
        self.openai_server_config, openai_wire.OpenAIServerConfig
    ):
      raise TypeError(
          "openai_server_config must be an OpenAIServerConfig or None, got"
          f" {type(self.openai_server_config).__name__}."
      )


def _unwrap_chat_tokenizer(tokenizer: Any) -> Any:
  """Unwraps `TokenizerAdapter` layers without importing `tokenizer_adapter`."""
  unwrapped = tokenizer
  while any(
      cls.__name__ == "TokenizerAdapter"
      and cls.__module__.endswith(".tokenizer_adapter")
      for cls in type(unwrapped).__mro__
  ):
    unwrapped = unwrapped.tokenizer
  return unwrapped


def _resolve_openai_profile(
    openai_cfg: openai_wire.OpenAIServerConfig,
    config: RolloutConfig,
    raw_tokenizer: Any,
) -> openai_types_lib.OpenAIModelProfile:
  """Resolves the OpenAI model profile from explicit config or model ID."""
  from tunix.rl.rollout import openai_types  # pylint: disable=g-import-not-at-top

  if openai_cfg.model_profile is not None:
    return openai_types.resolve_model_profile(
        profile_name=openai_cfg.model_profile
    )
  candidates = [
      name
      for name in (
          config.rollout_vllm_model_version,
          getattr(raw_tokenizer, "name_or_path", None),
      )
      if isinstance(name, str) and name.strip()
  ]
  last_exc: ValueError | None = None
  for candidate in candidates:
    try:
      return openai_types.resolve_model_profile(candidate)
    except ValueError as exc:
      last_exc = exc
  if last_exc is not None:
    raise last_exc
  raise ValueError(
      "Could not infer OpenAIModelProfile: set"
      " openai_server_config.model_profile or"
      " RolloutConfig.rollout_vllm_model_version."
  )


TrajectoryOrError = Union[
    trajectory_lib.Trajectory, trajectory_lib.TrajectoryError
]

WorkerState = datatypes.WorkerState

class RolloutWorker(abstract_worker.Worker):
  """Worker wrapper for rollout collection.

  Encapsulates RolloutManager and executes concurrent episode loops
  locally on its remote CPU host.
  """

  def __init__(
      self,
      worker_id: str,
      sampler: sampler_lib.Sampler,
      tokenizer: Any,
      chat_parser: Any,
      env_name: str,
      agent_name: str,
      config: RolloutConfig,
      env_config: Mapping[str, Any] = types.MappingProxyType({}),
      agent_config: Mapping[str, Any] = types.MappingProxyType({}),
      max_concurrency: int = 64,
      jax_cache_config: Optional[gcs_cache.JaxCacheConfig] = None,
      otel_meter_provider: otel_api_types.MeterProvider | None = None,
      otel_logger_provider: otel_logs_types.LoggerProvider | None = None,
  ):
    """Initializes the RolloutWorker.

    Args:
      worker_id: Unique identifier for this worker process.
      sampler: Pre-constructed Sampler instance.
      tokenizer: Tokenizer for prompt/response encoding.
      chat_parser: Chat parser for conversation templating.
      env_name: Name of the registered environment in `ENV_REGISTRY` (ignored
        when `config.openai_server_config` is enabled).
      agent_name: Name of the registered agent in `AGENT_REGISTRY` (ignored when
        `config.openai_server_config` is enabled).
      config: RolloutConfig configuration options.
      env_config: Default environment constructor kwargs. A request's
        `metadata["env_config"]` entries are shallow-merged on top of these.
      agent_config: Default agent constructor kwargs (or `runner_factory` kwargs
        in `RL_SESSION` mode). A request's `metadata["agent_config"]` replaces
        these entirely when present.
      max_concurrency: Maximum number of concurrent episodes (enforced in OpenAI
        `RL_SESSION` mode when `driver_factory` is set; not applied on the
        default Gym path).
      jax_cache_config: Optional JAX compilation cache configuration.
      otel_meter_provider: Optional OpenTelemetry MeterProvider override for
        testing; defaults to the global MeterProvider when None.
      otel_logger_provider: Optional OpenTelemetry LoggerProvider override for
        testing; defaults to the global LoggerProvider when None.
    """
    super().__init__()
    self.worker_id = worker_id
    self.config: RolloutConfig = config
    self._policy_version = 0
    self._state = datatypes.WorkerState.PENDING
    # Set when `stop()` failed to clean up; later stops re-raise it.
    self._stop_error: str | None = None
    self._init_lock = threading.Lock()
    # TODO(linchai): make the sampler the single owner of weight-sync round
    # state, then drop `_sync_round` and `_record_round`.
    self._sync_round = {"req_id": None, "uuid": 0, "phase": "idle"}
    self._jax_cache_syncer = gcs_cache.JaxCacheSyncer(
        worker_id, jax_cache_config
    )
    self._staging_buffer = staging_buffer_lib.RolloutStagingBuffer(
        worker_id=worker_id,
        instance_id=self.instance_id,
        max_bytes=config.staging_max_bytes,
    )
    openai_cfg = config.openai_server_config
    self._openai_mode = (
        openai_cfg.mode
        if openai_cfg is not None
        else openai_wire.OpenAIServerMode.DISABLED
    )
    self._openai_server: openai_server_lib.OpenAIRolloutServer | None = None
    self._openai_server_started = False
    self._openai_start_lock = asyncio.Lock()
    driver_factory: manager_lib.EpisodeDriverFactory | None = None
    if self._openai_mode != openai_wire.OpenAIServerMode.DISABLED:
      assert openai_cfg is not None
      self._openai_server, driver_factory = self._init_openai_server(
          openai_cfg,
          sampler=sampler,
          tokenizer=tokenizer,
          agent_config=agent_config,
      )
      env_factory = None
      agent_factory = None
    else:
      env_factory = registry.ENV_REGISTRY.get(env_name)
      agent_factory = registry.AGENT_REGISTRY.get(agent_name)
    # Built at most once per process: this __init__ runs exactly once per
    # RolloutWorker instance, so there is no separate guard against
    # constructing the store twice. See store.TrajectoryStore.from_config.
    self._trajectory_store = (
        trajectory_store_lib.TunixTrajectoryStore.from_config(
            config.trajectory_store_config
        )
    )
    if self._trajectory_store is not None:
      # Several workers can share one log stream, and absl log lines carry no
      # process identity, so the worker_id is what attributes a reported
      # config to a process.
      logging.info(
          "[trajectory-store] worker %s built %s",
          worker_id,
          self._trajectory_store.to_redacted_config(),
      )
    drain_timeout_s = config.drain_timeout_s
    self._clear_staged_lock = asyncio.Lock()
    self._events = otel_events.OtelEventLogger(
        "tunix.rollout",
        logger_provider=otel_logger_provider,
        default_attributes={"worker_id": worker_id} if worker_id else None,
    )
    self.manager = manager_lib.RolloutManager(
        config=config,
        sampler=sampler,
        env_factory=env_factory,
        agent_factory=agent_factory,
        env_config=env_config,
        agent_config=agent_config,
        max_concurrency=max_concurrency,
        tokenizer=tokenizer,
        chat_parser=chat_parser,
        drain_timeout_s=drain_timeout_s,
        trajectory_store=self._trajectory_store,
        staging_buffer=self._staging_buffer,
        event_logger=self._events,
        driver_factory=driver_factory,
    )
    self._otel = otel_metrics.RolloutWorkerOtelMetrics(
        worker_id=worker_id,
        inflight_phase_counts_fn=self.manager.inflight_phase_counts,
        meter_provider=otel_meter_provider,
    )

  def _init_openai_server(
      self,
      openai_cfg: openai_wire.OpenAIServerConfig,
      *,
      sampler: sampler_lib.Sampler,
      tokenizer: Any,
      agent_config: Mapping[str, Any],
  ) -> tuple[
      openai_server_lib.OpenAIRolloutServer,
      manager_lib.EpisodeDriverFactory | None,
  ]:
    """Lazily builds `OpenAIRolloutServer` and optional `RL_SESSION` factory."""
    if (
        openai_cfg.mode == openai_wire.OpenAIServerMode.RL_SESSION
        and not self.config.partial_rollout
    ):
      raise ValueError(
          "OpenAIServerMode.RL_SESSION requires"
          " RolloutConfig.partial_rollout=True."
      )
    # pylint: disable=g-import-not-at-top
    from tunix.rl.rollout import openai_renderer
    from tunix.rl.rollout import openai_server
    # pylint: enable=g-import-not-at-top

    raw_tokenizer = _unwrap_chat_tokenizer(tokenizer)
    profile = _resolve_openai_profile(openai_cfg, self.config, raw_tokenizer)
    renderer = openai_renderer.HfJinjaChatRenderer(
        raw_tokenizer,
        profile=profile,
        eos_token_ids=self.config.eos_tokens or None,
        preserve_reasoning_on_stripping_template=(
            openai_cfg.preserve_reasoning_on_stripping_template
        ),
    )
    if openai_cfg.mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
      server = openai_server.OpenAIRolloutServer(
          openai_cfg,
          worker_id=self.worker_id,
          instance_id=self.instance_id,
          sampler=sampler,
          renderer=renderer,
          max_model_len=self.config.kv_cache_size,
          default_max_tokens=self.config.max_tokens_to_generate,
      )
      return server, None

    # pylint: disable=g-import-not-at-top
    from tunix.rl.rollout import openai_session_driver
    from tunix.rl.rollout import session_runner
    # pylint: enable=g-import-not-at-top

    runner_factory = session_runner.get_session_runner(openai_cfg.runner_name)
    server = openai_server.OpenAIRolloutServer(
        openai_cfg,
        worker_id=self.worker_id,
        instance_id=self.instance_id,
        renderer=renderer,
    )
    default_runner_kwargs = types.MappingProxyType(dict(agent_config))

    def _build_driver(
        *,
        traj_id: str,
        request: datatypes.RolloutRequest,
        on_generation_ended: Callable[[], None],
    ) -> session_runner.RolloutEpisodeDriver:
      runner_kwargs = request.metadata.get(
          "agent_config", default_runner_kwargs
      )
      return openai_session_driver.OpenAISessionDriver(
          traj_id=traj_id,
          request=request,
          sampler=sampler,
          renderer=renderer,
          server=server,
          runner=runner_factory(**runner_kwargs),
          rollout_config=self.config,
          policy_version_fn=lambda: self.manager.policy_version,
          trajectory_store=self._trajectory_store,
          on_generation_ended=on_generation_ended,
      )

    return server, _build_driver

  def _eval_server(self) -> openai_server_lib.OpenAIRolloutServer | None:
    if self._openai_mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
      return self._openai_server
    return None

  @property
  def openai_server(self) -> openai_server_lib.OpenAIRolloutServer | None:
    return self._openai_server

  @property
  def openai_base_url(self) -> str | None:
    if (
        self._openai_server is None
        or not self._openai_server_started
        or self._openai_server.is_stopped
    ):
      return None
    return self._openai_server.base_url

  async def start_openai_server(self) -> str | None:
    """Idempotently starts the OpenAI HTTP server when configured."""
    if self._openai_server is None:
      return None
    async with self._openai_start_lock:
      if self._openai_server.is_stopped:
        raise RuntimeError("Cannot start a stopped OpenAIRolloutServer.")
      if not self._openai_server_started:
        await self._openai_server.start()
        self._openai_server_started = True
      return self._openai_server.base_url

  async def stop_openai_server(self) -> None:
    """Gracefully stops the OpenAI HTTP server when configured."""
    if self._openai_server is not None:
      try:
        await self._openai_server.stop()
      finally:
        self._openai_server_started = False

  @property
  def trajectory_store(
      self,
  ) -> trajectory_store_lib.TunixTrajectoryStore | None:
    return self._trajectory_store

  @property
  def sampler(self) -> sampler_lib.Sampler:
    return self.manager.sampler

  def get_worker_id(self) -> str:
    """Returns the unique worker ID."""
    return self.worker_id

  def info(self) -> datatypes.WorkerInfo:
    resources: dict[str, Any] = {
        "sampler": type(self.sampler).__name__,
        "policy_version": self._policy_version,
        "trajectory_store_config": (
            self._trajectory_store.to_config()
            if self._trajectory_store is not None
            else None
        ),
        "drain_timeout_s": self.manager.drain_timeout_s,
        "partial_rollout": self.manager.partial_rollout,
        "routed_experts_shape": self.sampler.routed_experts_shape(),
        "staging_max_bytes": self._staging_buffer.max_bytes,
    }
    if self.openai_base_url is not None:
      resources["openai_base_url"] = self.openai_base_url
    return datatypes.WorkerInfo(
        worker_id=self.worker_id,
        instance_id=self.instance_id,
        roles=frozenset({"rollout"}),
        resources=resources,
    )

  def _response(self, **metadata: Any) -> datatypes.Response:
    return datatypes.Response(
        metadata={
            "worker_id": self.worker_id,
            "state": self.state.value,
            "policy_version": self._policy_version,
            **metadata,
        }
    )

  def _ensure_initialized(self) -> None:
    if self.state == WorkerState.PENDING:
      self.initialize()

  def initialize(self) -> datatypes.Response:
    with self._init_lock:
      trajectory_store_config = (
          self._trajectory_store.to_config()
          if self._trajectory_store is not None
          else None
      )
      if self.state == WorkerState.READY:
        return self._response(
            initialized=True,
            ready=True,
            trajectory_store_config=trajectory_store_config,
            drain_timeout_s=self.manager.drain_timeout_s,
            partial_rollout=self.manager.partial_rollout,
            routed_experts_shape=self.sampler.routed_experts_shape(),
            staging_max_bytes=self._staging_buffer.max_bytes,
        )
      self.state = WorkerState.INITIALIZING
      try:
        self.sampler.initialize()
        return self._response(
            trajectory_store_config=trajectory_store_config,
            drain_timeout_s=self.manager.drain_timeout_s,
            partial_rollout=self.manager.partial_rollout,
            routed_experts_shape=self.sampler.routed_experts_shape(),
            staging_max_bytes=self._staging_buffer.max_bytes,
        )
      except Exception:
        self.state = WorkerState.ERROR
        raise
      finally:
        if self.state == WorkerState.INITIALIZING:
          self.state = WorkerState.READY

  def compile(self, dummy_data: Any) -> datatypes.Response:
    self._ensure_initialized()
    self.state = WorkerState.COMPILING
    try:
      return datatypes.Response()
    finally:
      self.state = WorkerState.READY

  async def start(self) -> datatypes.Response:
    self._ensure_initialized()
    try:
      await self.sampler.start()
      self._jax_cache_syncer.sync(wait=False)
      await self.start_openai_server()
      return self._response(started=True)
    except Exception:
      self.state = WorkerState.ERROR
      raise

  def stop(self, *, abort: bool = False) -> datatypes.Response:
    """Stops the worker, cleaning up its resources at most once.

    If cleanup fails, the worker still ends up `STOPPED` so that teardown never
    re-runs a partially failed cleanup. The failure is kept instead of dropped:
    it is escalated to an abort for the `set_on_stop` callback and re-raised by
    every later `stop()` call, so local node teardown still exits non-zero.

    Args:
      abort: Whether the stop is part of an abnormal cluster teardown; see
        `Worker.stop`.

    Returns:
      A response with `stopped=True` and the requested `abort` flag, plus
      `already_stopped=True` if the worker was already stopped.

    Raises:
      RuntimeError: If an earlier `stop()` failed to clean up.
    """
    try:
      if self.state == WorkerState.STOPPED:
        if self._stop_error is not None:
          raise RuntimeError(
              f"RolloutWorker {self.worker_id!r} failed to stop cleanly"
              f" earlier: {self._stop_error}"
          )
        return self._response(
            stopped=True, already_stopped=True, abort=bool(abort)
        )
      self.state = WorkerState.STOPPED
      try:
        with contextlib.ExitStack() as stack:
          # Callbacks run in reverse order once `cancel_all` returns or raises,
          # so a failed stop still releases the store's background writer thread
          # and waits for the cache syncer instead of leaking them.
          stack.callback(self._otel.unregister_inflight)
          stack.callback(self._jax_cache_syncer.wait)
          stack.callback(self._staging_buffer.close)
          if self._trajectory_store is not None:
            stack.callback(self._trajectory_store.close)
          if self._openai_server is not None:
            self._openai_server_started = False
            stack.callback(self._openai_server.close_immediately)
            # Mark stopped before `cancel_all()` so in-flight HTTP turns and
            # immediate follow-ups see HTTP 503 (`server_stopped`) instead of
            # HTTP 410 (`session_gone`).
            self._openai_server.mark_stopped()
          self.manager.cancel_all()
      except Exception as exc:
        self._stop_error = str(exc)
        abort = True
        raise
      return self._response(stopped=True, abort=bool(abort))
    finally:
      self._notify_stopped(abort)

  def pause(self) -> datatypes.Response:
    self.manager.pause_all()
    return datatypes.Response()

  def resume(self) -> datatypes.Response:
    self.manager.resume_all()
    return datatypes.Response()

  def _infer_shapes(self) -> Any:
    return None

  def _compile_with_shapes(self, abstract_state: Any) -> None:
    pass

  def heartbeat(self) -> datatypes.HealthReport:
    return datatypes.HealthReport(
        state=self.state,
        policy_version=self._policy_version,
        inflight=len(self.manager._active_tasks),  # pylint: disable=protected-access
    )

  def get_target_state(self) -> Any:
    """Returns rollout-side target-state skeleton for trainer-side conversion."""
    self._ensure_initialized()
    return self.manager.get_target_state()

  async def get_weight_mesh_shapes(self) -> dict[str, list[int]] | None:
    """Returns rollout-side per-weight mesh shapes for trainer ICI alignment."""
    self._ensure_initialized()
    return await self.manager.get_weight_mesh_shapes()

  def _stamp_worker_lineage(
      self,
      metadata: dict[str, Any] | None,
      *,
      component: str = "worker.rollout",
      execution_time_s: float | None = None,
  ) -> None:
    """Appends worker generation telemetry to the lineage context if present."""
    lineage_ctx = lineage.extract_lineage(metadata)
    if lineage_ctx is None:
      return
    attributes: dict[str, Any] = {"worker_id": self.worker_id}
    if execution_time_s is not None:
      attributes["execution_time_s"] = float(execution_time_s)
    lineage_ctx.add_event(
        component=component,
        operation="generate",
        attributes=attributes,
    )

  def _to_rollout_response(
      self,
      item: manager_lib.TrajectoryOrError | datatypes.RolloutResponse,
      request_id: str = "",
      prompt_tokens: np.ndarray | None = None,
  ) -> datatypes.RolloutResponse:
    """Converts internal Trajectory or TrajectoryError to wire-safe RolloutResponse."""
    if isinstance(item, trajectory_lib.TrajectoryError):
      metadata = dict(item.metadata or {})
      metadata["prompt_id"] = item.prompt_id
      self._stamp_worker_lineage(metadata)
      self._otel.record_trajectory_error(metadata)
      return datatypes.RolloutResponse(
          request_id=request_id or item.trajectory_id or item.prompt_id,
          status="ERROR",
          error=datatypes.ErrorInfo(
              error_type="TrajectoryError",
              message=str(item.error_message),
          ),
          payload=None,
          metadata=metadata,
      )
    if isinstance(item, datatypes.RolloutResponse):
      return item
    if isinstance(item, datatypes.TrajectoryItem):
      traj, _ = otel_metrics.validate_trajectory_dict(item.traj)
      req_id = request_id or item.traj_id
      if (
          prompt_tokens is not None
          and traj.get("prompt_tokens") is None
          and item.metadata.get("prompt_tokens") is None
      ):
        item.metadata["prompt_tokens"] = prompt_tokens
      self._stamp_worker_lineage(
          item.metadata, execution_time_s=traj.get("execution_time_s")
      )
      self._otel.record_trajectory_item(item)
      return datatypes.RolloutResponse(
          request_id=req_id,
          status="COMPLETED",
          payload=item,
          metadata=item.metadata,
      )
    raise TypeError(
        f"Unsupported item type for RolloutResponse conversion: {type(item)}"
    )

  async def generate(
      self,
      requests: datatypes.RolloutRequest | Sequence[datatypes.RolloutRequest],
      on_complete: Optional[Callable[[datatypes.RolloutResponse], None]] = None,
  ) -> datatypes.RolloutResponse | List[datatypes.RolloutResponse]:
    """Coroutine method for single or batched generate requests."""
    if self._openai_mode == openai_wire.OpenAIServerMode.STATELESS_EVAL:
      raise RuntimeError(
          "RolloutWorker.generate() is not supported when"
          " openai_server_config.mode=STATELESS_EVAL; send requests to"
          " /v1/chat/completions instead."
      )
    self._ensure_initialized()
    req_list = (
        [requests]
        if isinstance(requests, datatypes.RolloutRequest)
        else requests
    )
    if (
        isinstance(req_list, (str, bytes))
        or not isinstance(req_list, Sequence)
        or not all(
            isinstance(req, datatypes.RolloutRequest) for req in req_list
        )
    ):
      raise TypeError(
          "generate requires `requests` to be a RolloutRequest or"
          " Sequence[RolloutRequest]."
      )
    for req in req_list:
      self._stamp_worker_lineage(req.metadata, component="worker.received")

    # Store `(item, response)` to pin `item` alive across a batched `generate()`
    # call: `TrajectoryError` sets `RolloutResponse.payload = None`, so without
    # pinning `item`, GC could reclaim it and reuse `id(item)` on a later item.
    converted: dict[
        int,
        tuple[
            manager_lib.TrajectoryOrError | datatypes.RolloutResponse,
            datatypes.RolloutResponse,
        ],
    ] = {}

    def _convert_once(
        item: manager_lib.TrajectoryOrError | datatypes.RolloutResponse,
    ) -> datatypes.RolloutResponse:
      item_key = id(item)
      if item_key not in converted:
        converted[item_key] = (item, self._to_rollout_response(item))
      return converted[item_key][1]

    cb = (
        (lambda item: on_complete(_convert_once(item)))
        if on_complete is not None
        else None
    )
    res = await self.manager.generate(requests, on_complete=cb)
    if isinstance(res, Sequence):
      responses = [_convert_once(r) for r in res]
      for resp in responses:
        self._jax_cache_syncer.sync_after_first_completed(resp.status)
      return responses
    resp = _convert_once(res)
    self._jax_cache_syncer.sync_after_first_completed(resp.status)
    return resp

  async def pre_weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> Any:
    """Quiesces the worker; it stays SYNCING until post or abort."""
    self._ensure_initialized()
    # TODO(b/577214994): Serialize weight-sync phases and make
    # RolloutManager.pre_weight_sync() drain() interruptible so a concurrent
    # abort_weight_sync() cannot reopen admission before a resuming pre pauses
    # collectors or the sampler.
    if await self._pre_already_handled(sync_request):
      return True
    self.state = WorkerState.SYNCING
    t0 = self._otel.record_pre_weight_sync_start()
    self._record_round(sync_request, "idle")
    eval_server = self._eval_server()
    try:
      if eval_server is not None:
        await eval_server.pause_for_weight_sync(
            drain_timeout_s=self.config.drain_timeout_s
        )
      result = await self.manager.pre_weight_sync(sync_request, **kwargs)
    except BaseException:
      if eval_server is not None:
        eval_server.resume_after_weight_sync()
      raise
    self._otel.record_weight_sync_phase("pre", t0)
    self._record_round(sync_request, "prepared")
    return result

  async def _pre_already_handled(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
  ) -> bool:
    """Checks a pre against the sampler's round tracker before quiescing.

    The tracker rejects a stale pre and ignores a duplicate one, but only once
    `RolloutManager.pre_weight_sync` reaches the sampler, after it has already
    closed admission and paused collectors. A late pre would then leave the
    worker SYNCING with admission closed until the next round's post.

    Args:
      sync_request: The pre's weight sync request.

    Returns:
      True if this round already passed pre, so the call is a no-op.

    Raises:
      RuntimeError: The pre belongs to an older round than the tracker's,
        reuses the tracker's uuid under a different req_id, or targets a round
        already aborted on this worker.
    """
    extra = sync_request.extra_config or {}
    req_id = extra.get("req_id")
    if req_id is None:
      return False
    report = await self._sampler_round_report()
    if report is None:
      return False
    uuid = int(extra.get("uuid", 0))
    if uuid < report["uuid"]:
      raise RuntimeError(
          f"stale pre_weight_sync for round (req_id={req_id!r}, uuid={uuid}):"
          f" this worker is on round (req_id={report['req_id']!r},"
          f" uuid={report['uuid']})"
      )
    if uuid == report["uuid"] and req_id != report["req_id"]:
      raise RuntimeError(
          f"pre_weight_sync reused uuid {uuid} under req_id={req_id!r}:"
          f" this worker's round {uuid} is req_id={report['req_id']!r}"
      )
    if uuid == report["uuid"] and report["phase"] == "aborted":
      raise RuntimeError(
          f"pre_weight_sync for already aborted round (req_id={req_id!r},"
          f" uuid={uuid})"
      )
    # Same-round "idle" means the tracker admitted pre before a crash or error
    # prior to complete(), so pre must still run.
    return uuid == report["uuid"] and report["phase"] != "idle"

  async def weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> Any:
    """Materializes the received weights; the worker stays SYNCING."""
    self._ensure_initialized()
    self.state = WorkerState.SYNCING
    t0 = otel_metrics.perf_counter_s()
    result = await self.manager.weight_sync(sync_request, **kwargs)
    self._otel.record_weight_sync_phase("h2d", t0)
    self._record_round(sync_request, "h2d_done")
    return result

  async def post_weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> Any:
    """Publishes the new weights and resumes serving."""
    t0 = otel_metrics.perf_counter_s()
    result = await self.manager.post_weight_sync(sync_request, **kwargs)
    if (eval_server := self._eval_server()) is not None:
      eval_server.resume_after_weight_sync()
    mgr_version = self.manager._policy_version  # pylint: disable=protected-access
    if mgr_version > 0 or self._policy_version == 0:
      self._policy_version = mgr_version
    self.state = WorkerState.READY
    self._otel.record_post_weight_sync(t0)
    self._record_round(sync_request, "committed")
    return result

  def fetch_staged(
      self,
      ref_ids: Sequence[int],
      *,
      expected_instance_id: str,
  ) -> dict[int, np.ndarray] | None:
    """Returns staged `routed_experts` arrays, or `None` on instance mismatch.

    Args:
      ref_ids: Staged reference IDs requested by the orchestrator.
      expected_instance_id: Expected `RolloutWorker.instance_id`. When
        mismatched, returns `None` without forcing initialization so same-port
        restarts fail over cleanly.
    """
    if expected_instance_id != self.instance_id:
      return None
    self._ensure_initialized()
    return self._staging_buffer.fetch_staged(ref_ids)

  def release_staged(self, ref_ids: Sequence[int]) -> int:
    """Idempotently releases staged `routed_experts` entries for `ref_ids`."""
    return self._staging_buffer.release_staged(ref_ids)

  async def clear_staged(self) -> int:
    """Cancels all active rollouts, drains reservations, and clears staged entries."""
    async with self._clear_staged_lock:
      self._staging_buffer.begin_clear()
      completed = False
      try:
        self.manager.cancel_all()
        active_tasks = list(self.manager.active_tasks)
        if active_tasks:
          await asyncio.gather(*active_tasks, return_exceptions=True)
        else:
          await asyncio.sleep(0)
        cleared = self._staging_buffer.finish_clear()
        completed = True
        return cleared
      finally:
        if not completed:
          self._staging_buffer.abort_clear()

  def get_metrics(self) -> dict[str, int | float]:
    """Returns current RolloutWorker staging telemetry metrics."""
    return self._staging_buffer.metrics()

  async def bind_weight_sync(
      self,
      *,
      delta_layers: Mapping[str, Mapping[str, object]] | None = None,
      **kwargs: Any,
  ) -> Any:
    """Binds the destination-side transport via the manager."""
    self._ensure_initialized()
    if delta_layers is not None:
      kwargs["delta_layers"] = delta_layers
    return await self.manager.bind_weight_sync(**kwargs)

  async def get_weight_sync_metadata(self, **kwargs) -> Any:
    """Returns the sampler's transport metadata via the manager."""
    self._ensure_initialized()
    return await self.manager.get_weight_sync_metadata(**kwargs)

  async def abort_weight_sync(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      **kwargs,
  ) -> Any:
    """Discards the round and resumes serving the previous weights."""
    res = await self.manager.abort_weight_sync(sync_request, **kwargs)
    if (eval_server := self._eval_server()) is not None:
      eval_server.resume_after_weight_sync()
    self.state = WorkerState.READY
    self._record_round(sync_request, "aborted")
    if self._sync_round["phase"] == "aborted":
      self._otel.record_abort_weight_sync()
    return res

  async def get_weight_sync_status(self, **kwargs) -> Any:
    """Returns this worker's view of the current weight sync round."""
    del kwargs
    # A sampler with an opened WorkerRoundTracker round is authoritative: it
    # knows when an abort was refused because the round had already committed.
    report = await self._sampler_round_report()
    if report is not None:
      return dict(report, policy_version=self._policy_version)
    return dict(self._sync_round, policy_version=self._policy_version)

  async def _sampler_round_report(self) -> Mapping[str, Any] | None:
    """Returns the sampler's round-tracker report once it has opened a round."""
    sampler = getattr(self.manager, "sampler", None)
    get_status = getattr(sampler, "get_weight_sync_status", None)
    if get_status is None:
      return None
    report = get_status()
    if inspect.isawaitable(report):
      report = await report
    if report and report.get("req_id") is not None:
      return report
    return None

  def _record_round(
      self,
      sync_request: sampler_lib.WeightSyncRequest,
      phase: str,
  ) -> None:
    extra = sync_request.extra_config or {}
    req_id = extra.get("req_id")
    key = (req_id, extra.get("uuid", 0)) if req_id is not None else None
    current = (self._sync_round["req_id"], self._sync_round["uuid"])
    if (
        phase == "aborted"
        and self._sync_round["phase"] == "committed"
        and (key is None or key == current or key[1] < current[1])
    ):
      # An abort for this or an older round does not roll back a commit.
      return
    if key is not None:
      self._sync_round["req_id"], self._sync_round["uuid"] = key
    self._sync_round["phase"] = phase
