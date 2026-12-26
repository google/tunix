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

import contextlib
import time
from typing import Any, Callable, Collection, List, Mapping, Optional, Sequence
from absl import logging
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.common import datatypes
from tunix.rl.common import lineage
from tunix.rl.common import otel_events
from tunix.rl.common import otel_registry
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import sampler_turn
from tunix.rl.rollout import trajectory_collect_engine as rl_collect_engine
from tunix.trajectory import base_store as store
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
      trajectory_store: Optional[store.TrajectoryWriter] = None,
      max_prompt_length: int | None = None,
      event_logger: otel_events.OtelEventLogger | None = None,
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
        and turn_idx == 0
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

  async def run_episode(self) -> agent_types.TrajectoryItem:
    """Executes multi-turn agentic rollout episode and returns TrajectoryItem."""
    self._turn_executor.reset()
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
      sample_turn += 1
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
      return self._build_turn_output(res, turn_idx=turn_idx)

    if not self.agent or not self.env:
      raise RuntimeError(
          "EpisodeRunner requires valid registered agent and env instances"
          " to run an episode."
      )
    vllm_kwargs = getattr(self.config, "rollout_vllm_kwargs", None) or {}
    raw_max_ctx = vllm_kwargs.get(
        "max_model_len", getattr(self.config, "kv_cache_size", None)
    )
    max_context_length = (
        int(raw_max_ctx)
        if raw_max_ctx is not None and int(raw_max_ctx) > 0
        else None
    )
    inner_engine = rl_collect_engine.TrajectoryCollectEngine(
        agent=self.agent,
        env=self.env,
        model_call=model_call,  # pyrefly: ignore[bad-argument-type]
        tokenizer=self.tokenizer,
        chat_parser=self.chat_parser,
        max_response_length=self.max_response_length,
        max_context_length=max_context_length,
        timeout=self.config.episode_timeout,
        overlong_filter=self.config.overlong_filter,
        policy_version=self.request.target_policy_version,
        trajectory_store=self.trajectory_store,
        metadata=self.metadata,
        store_routed_experts=self.config.store_routed_experts,
        routed_experts_encode_mode=self.config.routed_experts_encode_mode,
        routed_experts_num_experts=self.config.routed_experts_num_experts,
        env_op_span=self._make_env_op_span(lineage_ctx),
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

  def _annotate_response_budget(
      self, rl_traj: Mapping[str, Any], metadata: dict[str, Any]
  ) -> None:
    """Records whether this rollout was truncated by the response budget.

    Written here rather than by the consumer because only the producer knows
    the budget actually enforced: `max_response_length` is read per request,
    and `DistributedRLEngine` lets a dataset item override the default.

    Sets two keys in `metadata`, both computed by `response_budget_facts`:
      * `clipped`: reached the budget without stopping on a configured EOS.
      * `raw_length`: response tokens including env/tool turns, clamped to the
        budget (the rLLM/VERL `response_length` convention).

    Both are left unset when no budget was enforced, no EOS id is known, or
    there is no token stream, so consumers can tell "not truncated" from
    "unknown". Each of those skips warns once, because an absent metric is
    otherwise indistinguishable from a zero one on a dashboard. An empty stream
    is annotated rather than skipped: it is a rollout that produced nothing,
    and keeps its place in the group denominator.

    TODO(tunix-dev): Prefer `TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED`, which
    already reaches the consumer via `traj["status"]`, over this last-token
    heuristic. Deferred because that status is not EOS-aware and is evaluated
    per turn, so adopting it would shift the reported metric. Note
    `finish_reason` exists only on the sampler responses here; agentic has
    never had such a field.

    Args:
      rl_traj: Token-mode trajectory mapping, read-only.
      metadata: TrajectoryItem metadata dictionary to annotate in place.
    """
    skipped = "Not annotating clipped/raw_length for rollout %s: %s."
    if self.max_response_length is None:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          self.traj_id,
          "the request carries no max_response_length, so no budget was"
          " enforced",
      )
      return
    if self.max_response_length <= 0:
      # A non-positive budget is a misconfiguration rather than "no budget":
      # every rollout would score as having reached it.
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          self.traj_id,
          f"max_response_length is {self.max_response_length!r}, which is"
          " not a usable budget",
      )
      return
    if not self.eos_ids:
      logging.log_first_n(
          logging.WARNING,
          skipped,
          1,
          self.traj_id,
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
          self.traj_id,
          "the trajectory carries no conversation_tokens",
      )
      return

    raw_length, clipped = response_budget_facts(
        tokens, self.max_response_length, self.eos_ids
    )
    metadata["raw_length"] = raw_length
    metadata["clipped"] = clipped

  def _convert_to_trajectory(
      self,
      rl_traj: dict[str, Any],
      *,
      sampler_time_s: float | None = None,
  ) -> agent_types.TrajectoryItem:
    """Converts internal Token-mode rollout trajectory to agent_types.TrajectoryItem."""
    if not isinstance(rl_traj, dict):
      raise TypeError(
          f"Expected rl_traj to be a dict, got {type(rl_traj).__name__}"
      )
    if sampler_time_s is not None:
      rl_traj["sampler_time_s"] = sampler_time_s
    # Without sampler logprobs the inner engine fills in zeros; drop them so
    # payload building rejects them when `use_rollout_logps` is set.
    if not self.config.return_logprobs:
      rl_traj["old_logprobs"] = None

    # Metadata carries only request-scoped context. Everything about the
    # episode itself stays on `traj`, which is the single source of truth and
    # matches how `agentic_grpo_learner` consumes rollouts. Mirroring episode
    # fields here previously let the copy drift from the original: the mirrored
    # reward was read instead of the real one, and the mirrored text held the
    # whole conversation rather than the model's answer.
    metadata = dict(self.request.metadata or {})
    metadata.pop("env_config", None)
    metadata["prompt_id"] = self.request.prompt_id
    metadata["group_index"] = self.request.group_index
    metadata["status"] = rl_traj.get("status", "")

    self._annotate_response_budget(rl_traj, metadata)

    return agent_types.TrajectoryItem(
        prompt_id=self.request.prompt_id,
        group_index=self.request.group_index,
        start_step=0,
        traj=rl_traj,
        metadata=metadata,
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
