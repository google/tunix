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

"""Runs one episode for `RolloutManager`.

Adapts `Sampler` + `RolloutRequest` + `RolloutConfig` to a
`TrajectoryCollectEngine` call and returns a `TrajectoryItem`.
"""

import asyncio
from collections.abc import Awaitable
import contextlib
import time
from typing import Any, Callable, Collection, List, Mapping, Optional, Sequence
from absl import logging
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.trajectory import rehydration
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.common import otel_registry
from tunix.rl.common import timeouts as timeouts_lib
from tunix.rl.rollout import attempt_recovery
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import sampler_turn
from tunix.rl.rollout import trajectory_collect_engine as rl_collect_engine
from tunix.trajectory import client as store
from tunix.trajectory import converter as converter_lib

EPISODE_EVENT_COMPONENT = "worker.rollout.episode"


def _build_prompt(chat_parser: Any, chat_completions: Any) -> Any:
  """Vanilla samplers take a string; parse chat messages when needed."""
  if chat_parser and not isinstance(chat_completions, str):
    return chat_parser.parse(
        chat_completions, add_generation_prompt=True, is_first_msg=True
    )
  return chat_completions


def response_budget_facts(
    response_tokens: Sequence[int] | np.ndarray,
    max_response_length: int,
    eos_ids: Collection[int],
) -> tuple[int, bool]:
  """Computes `(raw_length, clipped)` for a generated response token sequence.

  A response is considered truncated (`clipped = True`) when its token length
  reaches or exceeds `max_response_length` without stopping on a configured EOS
  token (`int(response_tokens[-1]) in eos_ids`).

  TODO(tunix-dev): Move to a shared module and unify with
  `GRPOLearner._process_results` in `tunix/rl/agentic/agentic_grpo_learner.py`
  once agentic GRPO plumbs configured stop sets (`RolloutConfig.eos_tokens`).

  Args:
    response_tokens: Sequence or 1D array of response token IDs (including
      environment/tool turns).
    max_response_length: Maximum allowed response tokens for this rollout.
    eos_ids: Set of valid stop token IDs configured for the sampler.

  Returns:
    A tuple `(raw_length, clipped)` where `raw_length` is clamped to
    `max_response_length`.
  """
  if max_response_length <= 0:
    raise ValueError(
        f"max_response_length must be positive, got {max_response_length}"
    )
  raw_length = len(response_tokens)
  stopped_on_eos = (
      0 < raw_length <= max_response_length
      and int(response_tokens[-1]) in eos_ids
  )
  clipped = raw_length >= max_response_length and not stopped_on_eos
  return min(raw_length, max_response_length), clipped


def convert_token_dict(
    request: datatypes.RolloutRequest,
    rl_traj: dict[str, Any],
    *,
    return_logprobs: bool,
    eos_ids: Collection[int] = (),
    sampler_time_s: float | None = None,
) -> agent_types.TrajectoryItem:
  """Converts a Token-mode dict into a `TrajectoryItem`."""
  if not isinstance(rl_traj, dict):
    raise TypeError(
        f"Expected rl_traj to be a dict, got {type(rl_traj).__name__}"
    )
  if sampler_time_s is not None:
    rl_traj["sampler_time_s"] = sampler_time_s
  # Without sampler logprobs the inner engine fills in zeros; drop them so
  # payload building rejects them when `use_rollout_logps` is set.
  if not return_logprobs:
    rl_traj["old_logprobs"] = None
  metadata = dict(request.metadata or {})
  metadata.pop("env_config", None)
  metadata["prompt_id"] = request.prompt_id
  metadata["group_index"] = request.group_index
  metadata["status"] = rl_traj.get("status", "")
  EpisodeRunner._annotate_response_budget_metadata(  # pylint: disable=protected-access
      request.traj_id,
      request.max_response_length,
      eos_ids,
      rl_traj,
      metadata,
  )
  return agent_types.TrajectoryItem(
      prompt_id=request.prompt_id,
      group_index=request.group_index,
      start_step=0,
      traj=rl_traj,
      metadata=metadata,
  )


class EpisodeRunner:
  """Runs one rollout episode by wrapping a `TrajectoryCollectEngine`.

  `TrajectoryCollectEngine` owns the agent-environment loop. This class builds
  one per episode, feeds it a `model_call` backed by the `Sampler`, adds the
  pause/resume/cancel controls and OTel events `RolloutManager` needs, and
  converts the Token-mode result into a `TrajectoryItem`.
  """

  def __init__(
      self,
      traj_id: str,
      request: datatypes.RolloutRequest,
      sampler: sampler_lib.Sampler,
      env_client: Any,
      agent: Any,
      tokenizer: Any,
      chat_parser: Any,
      config: base_rollout.RolloutConfig,
      policy_version_fn: Callable[[], int] | None = None,
      trajectory_store: Optional[store.TrajectoryStore[Any]] = None,
      max_prompt_length: int | None = None,
      event_logger: otel_events.OtelEventLogger | None = None,
      preflight: attempt_recovery.PreflightDecision | None = None,
      recover_timeout_s: float = 30.0,
      env_reset_factory: Callable[[], base_environment.BaseTaskEnv] | None = (
          None
      ),
      policy_version_bounds_fn: (
          Callable[[], tuple[int | None, int | None]] | None
      ) = None,
  ):
    if (
        sampler is None
        or env_client is None
        or agent is None
        or tokenizer is None
        or chat_parser is None
    ):
      raise ValueError(
          "EpisodeRunner requires valid sampler, env_client, agent,"
          " tokenizer, and chat_parser arguments (none can be None)."
      )
    self.traj_id = traj_id
    self.request = request
    self.sampler = sampler
    self.env = env_client
    self.agent = agent
    self.tokenizer = tokenizer
    self.chat_parser = chat_parser
    self.trajectory_store = trajectory_store
    self._preflight = preflight
    self._policy_version_bounds_fn = policy_version_bounds_fn
    self._recover_timeout_s = timeouts_lib.validate_positive_finite(
        recover_timeout_s, name="recover_timeout_s"
    )
    self._env_reset_factory = env_reset_factory
    self._own_attempt = store.encode_attempt(
        request.orch_epoch, request.rollout_attempt
    )
    self.config: base_rollout.RolloutConfig = config
    self.max_prompt_length: int | None = max_prompt_length
    self.is_cancelled: bool = False
    self.is_done: bool = False
    self._events = event_logger or otel_events.OtelEventLogger("tunix.rollout")
    self._on_turn_policy_version: Callable[[int], None] | None = None
    self._turn_executor = sampler_turn.SamplerTurnExecutor(
        traj_id=traj_id,
        sampler=sampler,
        target_policy_version=request.target_policy_version,
        policy_version_fn=policy_version_fn,
        partial_rollout=config.partial_rollout,
        # Scope route_key per runner instance (matching
        # RolloutManager.slot_key) so concurrent duplicate-traj_id episodes
        # never share or unpin each other.
        route_key=f"{traj_id}#{id(self):x}",
        on_policy_version=self._handle_turn_policy_version,
    )
    self._inner_engine: Optional[rl_collect_engine.TrajectoryCollectEngine] = (
        None
    )
    self.max_response_length = request.max_response_length
    # The stop set the sampler was configured with, which is what decides
    # whether a rollout ended on its own. Defined at the recipe level via
    # `RolloutConfig.eos_tokens` (e.g. `<|im_end|>` for Qwen chat models) rather
    # than forced from the base tokenizer.
    self.eos_ids = frozenset(
        int(token_id) for token_id in config.eos_tokens or ()
    )
    if max_prompt_length is not None and max_prompt_length <= 0:
      raise ValueError(
          f"max_prompt_length must be positive, got {max_prompt_length!r}."
      )
    self.metadata = None
    if self.trajectory_store is not None:
      try:
        self.metadata = converter_lib.create_trajectory_metadata(
            self.traj_id,
            self.request,
            self.agent,
            target_policy_versions=[self.request.target_policy_version],
            hyperparams={
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "max_tokens_to_generate": config.max_tokens_to_generate,
            },
            attempt=self._own_attempt,
        )
      except Exception:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Failed to create trajectory metadata for %s.",
            self.traj_id,
            exc_info=True,
        )

  @property
  def is_paused(self) -> bool:
    return self._turn_executor.is_paused

  @property
  def inflight_phase(self) -> otel_registry.RolloutInflightPhase:
    """Returns the runner-level phase; see `ROLLOUT_REQUESTS_INFLIGHT_SPEC`.

    `RolloutManager.inflight_phase_counts()` reclassifies `"sampling"` as
    `"paused"` while `partial_rollout` weight sync freezes the sampler in place.
    """
    return self._turn_executor.inflight_phase

  def _handle_turn_policy_version(self, policy_version: int) -> None:
    """Updates inner engine policy version and notifies active turn telemetry."""
    if self._inner_engine is not None:
      self._inner_engine.policy_version = policy_version
    if self._on_turn_policy_version is not None:
      self._on_turn_policy_version(policy_version)

  def _make_env_op_span(
      self,
      lineage_ctx: lineage.LineageContext | None,
  ) -> (
      Callable[[str, int | None], contextlib.AbstractContextManager[None]]
      | None
  ):
    """Builds a context manager emitting `{op}_start` and `{op}_done` events."""
    if lineage_ctx is None or not self._events.enabled:
      return None
    return lambda op, turn: self._events.span(
        EPISODE_EVENT_COMPONENT,
        op,
        lineage_ctx=lineage_ctx,
        attributes=None if turn is None else {"turn": int(turn)},
    )

  async def _sample_with_events(
      self,
      *,
      prompt: sampler_turn.SamplingPrompt,
      max_tokens: int,
      routed_experts_prompt_start: int,
      lineage_ctx: lineage.LineageContext | None,
      turn_idx: int,
  ) -> sampler_lib.SamplingResponse:
    """Executes one sampler turn and emits `sample_start`/`sample_done` events."""
    # NOMUTANTS(LCR): Fast-path skip avoids dict/round allocs; emit() no-ops.
    if lineage_ctx is None or not self._events.enabled:
      turn_result = await self._turn_executor.sample_turn(
          prompt=prompt,
          max_tokens=max_tokens,
          routed_experts_prompt_start=routed_experts_prompt_start,
      )
      return turn_result.response

    started_policy_version: int | None = None
    sample_start = 0.0

    def _on_start(policy_version: int) -> None:
      nonlocal started_policy_version, sample_start
      started_policy_version = policy_version
      self._events.emit(
          EPISODE_EVENT_COMPONENT,
          "sample_start",
          lineage_ctx=lineage_ctx,
          attributes={"turn": turn_idx, "policy_version": policy_version},
      )
      sample_start = time.perf_counter()

    self._on_turn_policy_version = _on_start
    turn_result: sampler_turn.SamplerTurnResult | None = None
    try:
      turn_result = await self._turn_executor.sample_turn(
          prompt=prompt,
          max_tokens=max_tokens,
          routed_experts_prompt_start=routed_experts_prompt_start,
      )
      return turn_result.response
    finally:
      self._on_turn_policy_version = None
      if started_policy_version is not None:
        sample_res = turn_result.response if turn_result is not None else None
        sample_dt = (
            turn_result.elapsed_s
            if turn_result is not None
            else time.perf_counter() - sample_start
        )
        done_attrs: dict[str, Any] = {
            "turn": turn_idx,
            "policy_version": started_policy_version,
            "duration_s": round(sample_dt, 6),
            "ok": (
                sample_res is not None
                and sampler_lib.sampling_response_error_message(sample_res)
                is None
                and self._extract_prompt_tokens(sample_res).size > 0
            ),
        }
        if sample_res is not None:
          done_attrs["completion_tokens"] = len(sample_res.token_ids)
        self._events.emit(
            EPISODE_EVENT_COMPONENT,
            "sample_done",
            lineage_ctx=lineage_ctx,
            attributes=done_attrs,
        )

  @staticmethod
  def _extract_prompt_tokens(res: sampler_lib.SamplingResponse) -> np.ndarray:
    if res.prompt_token_ids is None:
      return np.zeros(0, dtype=np.int32)
    return np.asarray(res.prompt_token_ids, dtype=np.int32).reshape(-1)

  def _build_turn_output(
      self,
      res: sampler_lib.SamplingResponse,
      *,
      turn_idx: int,
      is_turn0: bool,
  ) -> base_rollout.RolloutOutput:
    """Validates `SamplingResponse` and converts it to `RolloutOutput`."""
    err_msg = sampler_lib.sampling_response_error_message(res)
    if err_msg is not None:
      raise RuntimeError(f"{err_msg} for {self.traj_id} turn {turn_idx}.")
    prompt_tokens = self._extract_prompt_tokens(res)
    prompt_len = int(prompt_tokens.size)
    if prompt_len == 0:
      raise ValueError(
          f"Sampler response for {self.traj_id} turn {turn_idx} returned empty"
          " prompt_token_ids."
      )
    if (
        self.max_prompt_length is not None
        and is_turn0
        and prompt_len > self.max_prompt_length
    ):
      raise ValueError(
          f"Turn-0 prompt length ({prompt_len} tokens) for {self.traj_id}"
          f" exceeds configured max_prompt_length ({self.max_prompt_length})."
      )
    return base_rollout.RolloutOutput(
        text=[res.text],
        logits=None,
        tokens=[res.token_ids],
        left_padded_prompt_tokens=prompt_tokens.reshape(1, -1),
        prompt_lengths=np.asarray([prompt_len], dtype=np.int32),
        logprobs=[res.logprobs] if res.logprobs is not None else None,
        routed_experts=(
            [np.asarray(res.routed_experts)]
            if res.routed_experts is not None
            else None
        ),
        topk_token_ids=(
            [res.topk_token_ids] if res.topk_token_ids is not None else None
        ),
        topk_logprobs=(
            [res.topk_logprobs] if res.topk_logprobs is not None else None
        ),
    )

  async def _resolve_recover_result(
      self,
      preflight: attempt_recovery.PreflightDecision,
      *,
      deferred_envs: list[object],
  ) -> base_environment.RecoverResult:
    """Runs `env.recover()` with timeout isolation and deferred env cleanup."""
    old_env = self.env
    recover_fut, abandon_env = attempt_recovery.start_guarded_recover(
        asyncio.get_running_loop(), old_env, preflight, self._own_attempt
    )
    try:
      done, _ = await asyncio.wait(
          {recover_fut}, timeout=self._recover_timeout_s
      )
    except BaseException:
      if not recover_fut.done():
        abandon_env()
        deferred_envs.append(old_env)
      elif not recover_fut.cancelled():
        _ = recover_fut.exception()
      raise
    if not done:
      abandon_env()
      deferred_envs.append(old_env)
      logging.warning(
          "[EpisodeRunner] env.recover() timed out after %.1fs for %s"
          " (attempt=%d); discarding timed-out env.",
          self._recover_timeout_s,
          self.traj_id,
          self._own_attempt,
      )
      if self._env_reset_factory is None:
        raise TimeoutError(
            f"env.recover() timed out after {self._recover_timeout_s:.1f}s for"
            f" {self.traj_id} (attempt={self._own_attempt}) with no"
            " env_reset_factory."
        )
      self.env = self._env_reset_factory()
      return base_environment.RecoverResult(
          outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
          keep_steps=0,
          rung="recover_timeout_clean_reset",
      )
    return recover_fut.result()

  async def _replace_rejected_env(self, deferred_envs: list[object]) -> None:
    """Closes a dirty recovered env and replaces `self.env` before reset."""
    old_env = self.env
    deferred_envs.append(old_env)
    await asyncio.to_thread(old_env.close)
    if self._env_reset_factory is None:
      raise RuntimeError(
          f"Rejected recovered prefix for {self.traj_id} requires"
          " env_reset_factory to create a clean environment."
      )
    self.env = self._env_reset_factory()

  async def _prepare_resume_state(
      self,
  ) -> tuple[
      agent_types.Trajectory | None,
      tuple[Any, dict[str, Any], float] | None,
      datatypes.RolloutResponse | None,
  ]:
    """Runs Stage 3a `env.recover()` and Stage 3b durable commit + sweep."""
    if not self.request.resume or self.trajectory_store is None:
      return None, None, None
    preflight = self._preflight or attempt_recovery.PreflightDecision()
    deferred_envs: list[object] = []
    try:
      recover_res = await self._resolve_recover_result(
          preflight, deferred_envs=deferred_envs
      )
      if recover_res.outcome == base_environment.RecoveryOutcome.SUPERSEDED:
        await asyncio.to_thread(self.env.close)
        return (
            None,
            None,
            attempt_recovery.fenced_response(
                self.request, datatypes.RolloutStatus.SUPERSEDED
            ),
        )
      min_pv, max_pv = (
          self._policy_version_bounds_fn()
          if self._policy_version_bounds_fn is not None
          else (None, None)
      )
      resume_tunix_traj, parent_attempt, keep_steps, env_handle = (
          attempt_recovery.resolve_recover_prefix(
              recover_res,
              preflight,
              min_policy_version=min_pv,
              max_policy_version=max_pv,
          )
      )
      initial_reset = attempt_recovery.extract_clean_reset(
          recover_res, resume_tunix_traj
      )
      if initial_reset is None and resume_tunix_traj is None:
        if recover_res.outcome == base_environment.RecoveryOutcome.RECOVERED:
          await self._replace_rejected_env(deferred_envs)
        initial_reset, env_handle = await attempt_recovery.run_clean_reset_env(
            self.env,
            env_handle=env_handle,
            reset_timeout_s=rl_collect_engine.DEFAULT_RESET_TIMEOUT_SECONDS,
        )
      elif initial_reset is not None:
        env_handle = (
            rehydration.extract_env_handle(self.env, initial_reset[1])
            or env_handle
        )
      elif env_handle is None:
        # On RECOVERED, an explicit recover() handle wins; fall back to
        # env.env_handle only when recover() returned none.
        env_handle = rehydration.extract_env_handle(self.env, None)

      stage3b_fenced = await asyncio.to_thread(
          attempt_recovery.commit_stage3b_and_sweep,
          self.trajectory_store,
          self.env,
          self.metadata,
          own_attempt=self._own_attempt,
          parent_attempt=parent_attempt,
          keep_steps=keep_steps,
          env_handle=env_handle,
      )
      if stage3b_fenced is not None:
        return (
            None,
            None,
            attempt_recovery.fenced_response(self.request, stage3b_fenced),
        )
      return resume_tunix_traj, initial_reset, None
    except BaseException:
      if not any(e is self.env for e in deferred_envs):
        await asyncio.to_thread(self.env.close)
      raise

  async def run_episode(
      self,
  ) -> agent_types.TrajectoryItem | datatypes.RolloutResponse:
    """Executes multi-turn agentic rollout episode and returns TrajectoryItem."""
    if not self.agent or not self.env:
      raise RuntimeError(
          "EpisodeRunner requires valid registered agent and env instances"
          " to run an episode."
      )
    self._turn_executor.reset()
    resume_traj, initial_reset, early_response = (
        await self._prepare_resume_state()
    )
    if early_response is not None:
      self.is_done = True
      return early_response
    sample_turn = 0
    lineage_ctx = lineage.extract_lineage(self.request.metadata)

    # Note: model_call is an async coroutine callback invoked directly by
    # TrajectoryCollectEngine on the asyncio event loop without blocking
    # threads.
    async def model_call(
        chat_completions: list[dict[str, Any]] | None,
        env: Any = None,
        max_generation_steps: int | None = None,
        prompt_token_ids: Sequence[int] | np.ndarray | None = None,
        routed_experts_prompt_start: int = 0,
    ) -> base_rollout.RolloutOutput:
      del env
      nonlocal sample_turn
      turn_idx = sample_turn
      is_turn0 = turn_idx == 0 and resume_traj is None
      sample_turn += 1
      if (
          self.max_prompt_length is not None
          and turn_idx == 0
          and resume_traj is not None
          and resume_traj.prompt_length is not None
          and resume_traj.prompt_length > self.max_prompt_length
      ):
        raise ValueError(
            f"Turn-0 prompt length ({resume_traj.prompt_length} tokens) for"
            f" {self.traj_id} exceeds configured max_prompt_length"
            f" ({self.max_prompt_length})."
        )
      max_tokens = self.config.max_tokens_to_generate
      if max_generation_steps is not None:
        max_tokens = min(max_tokens, max_generation_steps)

      prompt_payload = (
          np.asarray(prompt_token_ids, dtype=np.int32)
          if prompt_token_ids is not None
          else _build_prompt(self.chat_parser, chat_completions)
      )
      res = await self._sample_with_events(
          prompt=prompt_payload,
          max_tokens=max_tokens,
          routed_experts_prompt_start=routed_experts_prompt_start,
          lineage_ctx=lineage_ctx,
          turn_idx=turn_idx,
      )
      # Check after `_sample_with_events` returns so its `finally:` block has
      # already emitted `sample_done(ok=False)` before failing the episode.
      return self._build_turn_output(res, turn_idx=turn_idx, is_turn0=is_turn0)

    return await self._execute_collect_loop(
        model_call=model_call,
        lineage_ctx=lineage_ctx,
        resume_traj=resume_traj,
        initial_reset=initial_reset,
    )

  async def _execute_collect_loop(
      self,
      *,
      model_call: Callable[..., Awaitable[base_rollout.RolloutOutput]],
      lineage_ctx: lineage.LineageContext | None,
      resume_traj: agent_types.Trajectory | None,
      initial_reset: tuple[Any, dict[str, Any], float] | None = None,
  ) -> agent_types.TrajectoryItem:
    """Runs `TrajectoryCollectEngine` and converts the Token-mode result."""
    inner_engine = rl_collect_engine.TrajectoryCollectEngine(
        agent=self.agent,
        env=self.env,
        model_call=model_call,
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
        max_response_length=self.max_response_length,
        timeout=self.config.episode_timeout,
        overlong_filter=self.config.overlong_filter,
        policy_version=self.request.target_policy_version,
        trajectory_store=self.trajectory_store,
        metadata=self.metadata,
        store_routed_experts=self.config.store_routed_experts,
        routed_experts_encode_mode=self.config.routed_experts_encode_mode,
        routed_experts_num_experts=self.config.routed_experts_num_experts,
        env_op_span=self._make_env_op_span(lineage_ctx),
        resume_trajectory=resume_traj,
        initial_reset=initial_reset,
    )
    self._inner_engine = inner_engine
    if self.is_paused:
      # Paused before the inner engine existed (e.g. admitted just before a
      # weight sync); carry the pause into its timeout budget.
      inner_engine.pause_budget()
    try:
      rl_traj = await inner_engine.collect(mode="Token")
    finally:
      self._turn_executor.release_route()
    self.is_done = True
    return self._convert_to_trajectory(
        rl_traj, sampler_time_s=self._turn_executor.sampler_time_s
    )

  @staticmethod
  def _annotate_response_budget_metadata(
      traj_id: str,
      max_response_length: int | None,
      eos_ids: Collection[int],
      rl_traj: Mapping[str, Any],
      metadata: dict[str, Any],
  ) -> None:
    """Records `clipped` and `raw_length` metadata (warning once on skip)."""
    skipped = "Not annotating clipped/raw_length for rollout %s: %s."
    if max_response_length is None:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          traj_id,
          "the request carries no max_response_length, so no budget was"
          " enforced",
      )
      return
    if max_response_length <= 0:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          traj_id,
          f"max_response_length is {max_response_length!r}, which is not a"
          " usable budget",
      )
      return
    if not eos_ids:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          traj_id,
          "no eos_tokens are configured in RolloutConfig, so termination"
          " cannot be detected",
      )
      return
    tokens = rl_traj.get("conversation_tokens")
    if tokens is None:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          traj_id,
          "the trajectory carries no conversation_tokens",
      )
      return
    raw_length, clipped = response_budget_facts(
        tokens, max_response_length, eos_ids
    )
    metadata["raw_length"] = raw_length
    metadata["clipped"] = clipped

  def _annotate_response_budget(
      self, rl_traj: dict[str, Any], metadata: dict[str, Any]
  ) -> None:
    """Records `raw_length` and `clipped` for this runner's request."""
    self._annotate_response_budget_metadata(
        self.traj_id,
        self.request.max_response_length,
        self.eos_ids,
        rl_traj,
        metadata,
    )

  def _convert_to_trajectory(
      self,
      rl_traj: dict[str, Any],
      *,
      sampler_time_s: float | None = None,
  ) -> agent_types.TrajectoryItem:
    """Converts internal Token-mode rollout trajectory to agent_types.TrajectoryItem."""
    return convert_token_dict(
        self.request,
        rl_traj,
        return_logprobs=self.config.return_logprobs,
        eos_ids=self.eos_ids,
        sampler_time_s=sampler_time_s,
    )

  def pause(self) -> None:
    """Pauses the episode and stops its `episode_timeout` clock.

    New turns wait at the turn-boundary gate until `resume()`. The paused time
    does not count against `episode_timeout`, so a weight sync does not push
    in-flight episodes into `TIMEOUT`.
    """
    self._turn_executor.pause()
    if self._inner_engine is not None and not self.is_done:
      self._inner_engine.pause_budget()

  def resume(self) -> None:
    """Reopens the turn-boundary gate and restarts the timeout clock."""
    self._turn_executor.resume()
    if self._inner_engine is not None and not self.is_done:
      self._inner_engine.resume_budget()

  def cancel(self) -> None:
    """Marks the episode as cancelled and persists CANCELLED metadata to the store."""
    if self.is_done:
      return
    self.is_cancelled = True
    self.is_done = True
    if self.agent is not None:
      self.agent.trajectory.status = agent_types.TrajectoryStatus.CANCELLED
    if self._inner_engine is not None:
      self._inner_engine.record_metadata()
      self._inner_engine.trajectory_store = None
    self.trajectory_store = None

  def get_accumulated_token_ids(self) -> List[int]:
    """Returns token IDs of historical turns for Raiden KV-cache transfer."""
    return []
