# Copyright 2025 Google LLC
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

"""Engine for collecting trajectories from agent-environment interactions.

This module defines the `TrajectoryCollectEngine`, which facilitates the
asynchronous collection of rollouts by managing the interaction loop between
an LLM-based agent and an environment. It supports single and concurrent
multi-pair trajectory collection.
"""

import asyncio
from collections.abc import Sequence
import contextlib
import copy
import inspect
import json
import time
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
    TypeVar,
)

from absl import logging
import numpy as np
from tunix.perf.experimental import constants as perf_constants
from tunix.perf.experimental import tracer as perf_tracer_v2
from tunix.rl.agentic import utils
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.agents import base_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.trajectory import router_replay_assembler
from tunix.rl.agentic.trajectory import tito_stream
from tunix.rl.common import packing
from tunix.rl.rollout import base_rollout
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types

BaseTaskEnv = base_environment.BaseTaskEnv
ConversationAgentBase = base_agent.ConversationAgentBase

_SLOW_RESET_LOG_THRESHOLD_SECONDS = 30.0


def _noop_env_op_span(
    op: str, turn: Optional[int] = None
) -> contextlib.AbstractContextManager[None]:
  del op, turn
  return contextlib.nullcontext()


_T = TypeVar("_T")


def _first_item(items: Optional[Sequence[_T]]) -> Optional[_T]:
  """Returns `items[0]` when `items` is non-empty, or `None` otherwise."""
  if items is None or len(items) == 0:
    return None
  return items[0]


def finalize_terminal_step_routing(trajectory: agent_types.Trajectory) -> None:
  """Pads a terminal step's unrouted trailing tokens with unset routing.

  Autoregressive sampling only prefill-routes tokens that precede a subsequent
  turn. On episode termination, trailing assistant tokens (and any terminal
  environment tokens) were never prefilled; padding them with unset markers
  matches `RouterReplayAssembler.finalize_terminal_routing()`.

  Args:
    trajectory: Episode trajectory whose final step routing is padded in place.
  """
  if not trajectory.steps:
    return
  final_step = trajectory.steps[-1]
  asst_routed = final_step.assistant_routed_experts
  if asst_routed is None:
    return
  for attr, tokens in (
      ("assistant_routed_experts", final_step.assistant_tokens),
      ("env_routed_experts", final_step.env_tokens),
  ):
    if tokens is None:
      continue
    cur = getattr(final_step, attr)
    missing = len(tokens) - (0 if cur is None else len(cur))
    if missing <= 0:
      continue
    pad_shape = (missing,) + asst_routed.shape[1:]
    fill_val = (
        0 if asst_routed.dtype == np.uint8 else agent_types.UNSET_ROUTED_EXPERT
    )
    pad = np.full(pad_shape, fill_val, dtype=asst_routed.dtype)
    setattr(
        final_step, attr, pad if cur is None else np.concatenate([cur, pad])
    )


def _require_aligned(
    arr: Any, *, expected_len: int, step_idx: int, name: str, dtype: Any = None
) -> np.ndarray:
  """Converts `arr` to an ndarray and validates its leading dimension."""
  if arr is None:
    raise ValueError(f"Step {step_idx} missing {name}.")
  out = np.asarray(arr, dtype=dtype)
  if len(out) != expected_len:
    raise ValueError(
        f"Step {step_idx} {name} length {len(out)} != {expected_len}."
    )
  return out


def _append_rehydrated_segment(
    *,
    step_idx: int,
    label: str,
    tokens: Any,
    masks: Any,
    logprobs: Any,
    routed: Optional[np.ndarray],
    has_routed_experts: bool,
    parts: Dict[str, List[np.ndarray]],
) -> Optional[int]:
  """Validates and appends one assistant or env token segment."""
  if tokens is None:
    if logprobs is not None or routed is not None:
      raise ValueError(
          f"Step {step_idx} has {label}_tokens=None with non-None logprobs or"
          f" {label}_routed_experts."
      )
    return None
  tok_arr = np.asarray(tokens, dtype=np.int32)
  if tok_arr.size == 0:
    return 0
  mask_arr = _require_aligned(
      masks,
      expected_len=tok_arr.size,
      step_idx=step_idx,
      name=f"{label}_masks",
      dtype=np.int32,
  )
  parts["tokens"].append(tok_arr)
  parts["masks"].append(mask_arr)
  if logprobs is None:
    lp_arr = np.zeros(tok_arr.size, dtype=np.float32)
  else:
    lp_arr = _require_aligned(
        logprobs,
        expected_len=tok_arr.size,
        step_idx=step_idx,
        name="logprobs",
        dtype=np.float32,
    )
  parts["logprobs"].append(lp_arr)
  if has_routed_experts:
    parts["routed"].append(
        _require_aligned(
            routed,
            expected_len=tok_arr.size,
            step_idx=step_idx,
            name=f"{label}_routed_experts",
        )
    )
  return int(np.count_nonzero(mask_arr))


def synthesize_conversation_text(
    trajectory: agent_types.Trajectory,
) -> List[Dict[str, Any]]:
  """Reconstructs OpenAI-style chat messages from a stored `Trajectory`."""
  messages: List[Dict[str, Any]] = []
  task_step = converter_lib.create_task_step(trajectory.task)
  if task_step is not None and task_step.message:
    messages.append({"role": "user", "content": task_step.message})
  for step in trajectory.steps:
    if step.model_response:
      messages.append({"role": "assistant", "content": step.model_response})
    if step.observation is not None:
      messages.append({"role": "user", "content": str(step.observation)})
  return messages


def _collect_rehydrated_arrays(
    trajectory: agent_types.Trajectory,
) -> Tuple[Dict[str, List[np.ndarray]], List[int], List[int]]:
  """Collects token, mask, logprob, routing, turn lengths, and policy versions."""
  has_routed = trajectory.prompt_routed_experts is not None or any(
      s.assistant_routed_experts is not None or s.env_routed_experts is not None
      for s in trajectory.steps
  )
  parts: Dict[str, List[np.ndarray]] = {
      "tokens": [],
      "masks": [],
      "logprobs": [],
      "routed": [],
  }
  if trajectory.prompt_routed_experts is not None:
    parts["routed"].append(np.asarray(trajectory.prompt_routed_experts))

  assistant_turn_lengths: List[int] = []
  policy_versions: List[int] = []
  for idx, step in enumerate(trajectory.steps):
    if step.info and step.info.get("policy_version") is not None:
      policy_versions.append(step.info["policy_version"])
    asst_len = _append_rehydrated_segment(
        step_idx=idx,
        label="assistant",
        tokens=step.assistant_tokens,
        masks=step.assistant_masks,
        logprobs=step.logprobs,
        routed=step.assistant_routed_experts,
        has_routed_experts=has_routed,
        parts=parts,
    )
    if asst_len is not None:
      assistant_turn_lengths.append(asst_len)
    _append_rehydrated_segment(
        step_idx=idx,
        label="env",
        tokens=step.env_tokens,
        masks=step.env_masks,
        logprobs=None,
        routed=step.env_routed_experts,
        has_routed_experts=has_routed,
        parts=parts,
    )
  return parts, assistant_turn_lengths, policy_versions


def _assemble_token_dict(
    *,
    conversation_text: List[Dict[str, Any]],
    prompt_tokens: Any,
    prompt_length: Optional[int],
    conversation_tokens: np.ndarray,
    conversation_masks: np.ndarray,
    assistant_turn_lengths: List[int],
    status: agent_types.TrajectoryStatus,
    trajectory_reward: float,
    env_time: Dict[str, Any],
    reward_time: Dict[str, Any],
    old_logprobs: Optional[np.ndarray],
    old_topk_token_ids: Optional[np.ndarray],
    old_topk_logprobs: Optional[np.ndarray],
    routed_experts: Optional[np.ndarray],
    policy_versions: Optional[List[int]],
    original_input: Any,
    group_id: Any,
) -> Dict[str, Any]:
  """Assembles the canonical Token-mode training dictionary."""
  result: Dict[str, Any] = {
      "conversation_text": conversation_text,
      "prompt_tokens": prompt_tokens,
      "conversation_tokens": conversation_tokens,
      "conversation_masks": conversation_masks,
      "assistant_turn_lengths": assistant_turn_lengths,
      "status": status.name,
      "trajectory_reward": trajectory_reward,
      "env_time": env_time,
      "reward_time": reward_time,
      "old_logprobs": old_logprobs,
      "old_topk_token_ids": old_topk_token_ids,
      "old_topk_logprobs": old_topk_logprobs,
      "routed_experts": routed_experts,
      "policy_versions": policy_versions,
      "original_input": original_input,
      "group_id": group_id,
  }
  if prompt_length is not None:
    result["prompt_length"] = prompt_length
  return result


def trajectory_to_token_dict(
    trajectory: agent_types.Trajectory,
    *,
    overlong_filter: bool = False,
    filter_statuses: Optional[Set[agent_types.TrajectoryStatus]] = None,
    group_id: Any = None,
    conversation_text: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
  """Builds a Token-mode training dict from an `agent_types.Trajectory`.

  Produces the same dict schema as `TrajectoryCollectEngine.collect("Token")`,
  allowing completed trajectories loaded from `TrajectoryStore` to be
  rehydrated without constructing a live environment or engine.

  Args:
    trajectory: Rehydrated Tunix `agent_types.Trajectory` (with terminal step
      routing finalized via `finalize_terminal_step_routing`).
    overlong_filter: Whether to zero `conversation_masks` when `status` is in
      `filter_statuses` and `trajectory.masked_out` is `None`.
    filter_statuses: Statuses treated as overlong when `overlong_filter=True`.
    group_id: Optional group identifier forwarded to the output dict.
    conversation_text: Optional pre-built chat history; synthesized from
      `trajectory` when omitted.

  Returns:
    Token-mode dictionary suitable for `EpisodeRunner._convert_to_trajectory`.
  """
  effective_filters = filter_statuses or tito_stream.DEFAULT_FILTER_STATUSES
  masked_out = (
      bool(trajectory.masked_out)
      if trajectory.masked_out is not None
      else (overlong_filter and trajectory.status in effective_filters)
  )
  parts, assistant_turn_lengths, policy_versions = _collect_rehydrated_arrays(
      trajectory
  )
  empty_i32 = np.array([], dtype=np.int32)
  raw_masks = (
      np.concatenate(parts["masks"], axis=0) if parts["masks"] else empty_i32
  )
  return _assemble_token_dict(
      conversation_text=(
          synthesize_conversation_text(trajectory)
          if conversation_text is None
          else conversation_text
      ),
      prompt_tokens=trajectory.prompt_tokens,
      prompt_length=trajectory.prompt_length,
      conversation_tokens=(
          np.concatenate(parts["tokens"], axis=0)
          if parts["tokens"]
          else empty_i32
      ),
      conversation_masks=np.zeros_like(raw_masks) if masked_out else raw_masks,
      assistant_turn_lengths=assistant_turn_lengths,
      status=trajectory.status,
      trajectory_reward=trajectory.reward,
      env_time=trajectory.env_time or {},
      reward_time=trajectory.reward_time or {},
      old_logprobs=(
          np.concatenate(parts["logprobs"], axis=0)
          if parts["logprobs"]
          else None
      ),
      old_topk_token_ids=None,
      old_topk_logprobs=None,
      routed_experts=(
          np.concatenate(parts["routed"], axis=0) if parts["routed"] else None
      ),
      policy_versions=policy_versions or None,
      original_input=trajectory.task,
      group_id=group_id,
  )


def rehydrate_token_dict(
    stored: trajectory_types.TunixTrajectory | trajectory_lib.Trajectory,
    *,
    overlong_filter: bool = False,
    filter_statuses: Optional[Set[agent_types.TrajectoryStatus]] = None,
    group_id: Any = None,
) -> Dict[str, Any]:
  """Rehydrates a stored trajectory directly into a Token-mode training dict.

  Converts `stored` via `converter.to_tunix_trajectory` (restoring any
  `metadata.final_reward`), pads terminal routed-expert rows, and
  assembles the Token-mode dict.

  Args:
    stored: Persisted `TunixTrajectory` or base `Trajectory` loaded from store.
    overlong_filter: Whether to zero masks when `status` is in `filter_statuses`
      and `masked_out` is `None`.
    filter_statuses: Statuses treated as overlong when `overlong_filter=True`.
    group_id: Optional group identifier forwarded to the returned dict.

  Returns:
    Token-mode dictionary suitable for `EpisodeRunner._convert_to_trajectory`.
  """
  tunix_traj = converter_lib.to_tunix_trajectory(stored)
  finalize_terminal_step_routing(tunix_traj)
  return trajectory_to_token_dict(
      tunix_traj,
      overlong_filter=overlong_filter,
      filter_statuses=filter_statuses,
      group_id=group_id,
  )


class TrajectoryCollectEngine:
  """Asynchronous trajectory collection engine for agent-env interactions.

  This engine orchestrates complete rollout episodes by managing the interaction
  loop between LLM-based agents and environments. It handles model inference,
  environment stepping, reward computation, and trajectory storage with support
  for concurrent multi-pair execution and streaming results.

  The engine implements the standard RL rollout pattern: reset → step* → final
  reward computation → return calculation, while providing flexible callback
  integration for custom model calls and reward functions.

  Agentic learners drive this engine directly with their own `model_call`. The
  distributed rollout stack wraps it in `episode_runner.EpisodeRunner`, which
  adapts a `Sampler` to `model_call` and adds pause/resume/cancel controls.
  """

  def __init__(
      self,
      agent: ConversationAgentBase,
      env: BaseTaskEnv,
      *,
      model_call: Callable[..., base_rollout.RolloutOutput],
      model_call_kwargs: Optional[Dict[str, Any]] = None,
      gamma: float = 1.0,
      max_response_length: Optional[int] = None,
      timeout: float = 600.0,
      reset_timeout: Optional[float] = 3600.0,
      final_reward_timeout: Optional[float] = 3600.0,
      tokenizer=None,
      chat_parser=None,
      filter_statuses: Optional[Set[agent_types.TrajectoryStatus]] = None,
      overlong_filter: bool = False,
      perf_v2: Optional[perf_tracer_v2.Tracer] = None,
      policy_version: Optional[int] = None,
      trajectory_store: Optional[store_lib.TrajectoryWriter] = None,
      metadata: Optional[trajectory_lib.TrajectoryMetadata] = None,
      store_routed_experts: bool = False,
      routed_experts_encode_mode: packing.RoutedExpertsEncodeMode = "int16",
      routed_experts_num_experts: Optional[int] = None,
      env_op_span: Optional[
          Callable[[str, Optional[int]], contextlib.AbstractContextManager[Any]]
      ] = None,
  ):
    """Initialize the trajectory collection engine.

    Args:
        agent (ConversationAgentBase): The agent that will interact with the
          environment
        env (BaseTaskEnv): The environment providing tasks and feedback
        model_call (Callable): Sync or async callable handling LLM inference and
          returning a `RolloutOutput`. Invoked as `model_call(chat_completions,
          env, max_generation_steps=..., **kwargs)` on the first turn (and on
          all turns when token tracking is disabled). When both `tokenizer` and
          `chat_parser` are provided, turns after the first pass
          `chat_completions=None` and keyword argument `prompt_token_ids`
          containing the recorded token IDs from prior turns; every turn's
          `RolloutOutput` must provide 2-D `left_padded_prompt_tokens` and
          non-None `prompt_lengths` echoing the submitted prompt IDs.
        model_call_kwargs (Optional[Dict[str, Any]]): Optional kwargs to pass to
          model_call.
        gamma (float): Discount factor for MC reward calculation (1.0 = no
          discounting).
        max_response_length (Optional[int]): Maximum number of context tokens to
          use before forced termination.
        timeout (float): Maximum episode duration in seconds before timeout
          termination, counted from the end of `env.reset`. Every model call,
          including the first, is cut off, and no model call or env.step starts,
          once it is spent; a synchronous `model_call` may still run in its
          executor thread after its turn is cut off. If no turn was recorded
          yet, `collect()` raises `asyncio.TimeoutError` (like `reset_timeout`);
          otherwise it returns the trajectory as `TIMEOUT`. Time between
          `pause_budget()` and `resume_budget()` does not count.
        reset_timeout (Optional[float]): Deadline in seconds for `env.reset`; if
          it passes, `collect()` raises `asyncio.TimeoutError` and closes the
          env while `env.reset` may still run in its executor thread. Defaults
          to 3600.0; None means no deadline.
        final_reward_timeout (Optional[float]): Deadline in seconds for the
          env's `final_reward_fn`; if it passes, `collect()` raises
          `asyncio.TimeoutError` and closes the env while the grader may still
          run in its executor thread. Defaults to 3600.0; None means no
          deadline.
        tokenizer: Optional tokenizer for encoding environment observations.
          Providing both `tokenizer` and `chat_parser` enables token tracking
          with multi-turn token continuity (first turn tokenized by
          `model_call`, subsequent turns prompted via `prompt_token_ids`, and
          `agent` chat history restricted to append-only updates).
        chat_parser: Optional chat template parser used with `tokenizer` to
          tokenize environment observations and append assistant end-of-turn
          suffix tokens (`update_assistant_end_tokens` must only append tokens).
        filter_statuses (Set[TrajectoryStatus]): A set of statuses that are
          masked out for overlong filtering.
        overlong_filter: Whether to filter overlong trajectories.
        perf_v2 (Optional[perf_tracer_v2.Tracer]): Optional performance tracer
          to use for performance measurements. Defaults to a no-op tracer.
        policy_version: Optional policy version integer to pass down for
          trajectory and performance tracing.
        trajectory_store: Optional TrajectoryWriter to write trajectory steps
          to.
        metadata: Optional TrajectoryMetadata for the current episode.
        store_routed_experts: Whether to persist captured prefill MoE
          routed_experts to `trajectory_store` on each agent step.
        routed_experts_encode_mode: Wire encoding mode (`"auto"`, `"uint8"`,
          `"uint10"`, or `"int16"`) applied to each turn's captured MoE
          `routed_experts` before storing in trajectory steps and
          `trajectory_store`.
        routed_experts_num_experts: Optional total number of experts per MoE
          layer used to select a deterministic compact tier when
          `routed_experts_encode_mode == "auto"`.
        env_op_span: Optional factory `(op, turn) -> ContextManager` wrapping
          environment executor calls (`"env_reset"`, `"env_step"`,
          `"env_reward"`, `"env_close"`), where `turn` is the step index for
          `"env_step"` or `None` otherwise.
    """
    if not isinstance(store_routed_experts, bool):
      raise ValueError(
          f"store_routed_experts must be a bool, got {store_routed_experts!r}"
      )
    packing.validate_routed_experts_encode_config(
        routed_experts_encode_mode,
        routed_experts_num_experts,
    )
    self.agent = agent
    self.env = env
    self.model_call = model_call
    self._env_op_span = (
        env_op_span if env_op_span is not None else _noop_env_op_span
    )
    self.policy_version = policy_version
    self.trajectory_store = trajectory_store
    self.metadata = metadata
    self.store_routed_experts = store_routed_experts
    self.routed_experts_encode_mode: packing.RoutedExpertsEncodeMode = (
        routed_experts_encode_mode
    )
    self.routed_experts_num_experts: Optional[int] = routed_experts_num_experts
    self.model_call_kwargs = model_call_kwargs or {}
    self._recorded_chat_history: List[Dict[str, Any]] = []
    self.perf_v2 = (
        perf_v2 if perf_v2 is not None else perf_tracer_v2.NoopTracer()
    )
    self.max_steps = getattr(self.env, "max_steps", 1)
    self.gamma = gamma
    if max_response_length is not None and (
        isinstance(max_response_length, bool)
        or not isinstance(max_response_length, (int, np.integer))
    ):
      raise ValueError(
          "max_response_length must be an int or None, got"
          f" {max_response_length!r}."
      )
    self.max_response_length: Optional[int] = (
        int(max_response_length) if max_response_length is not None else None
    )
    # Tokens the chat parser appends after each sampled assistant turn; probed
    # lazily from the parser (see `_assistant_suffix_len`).
    self._assistant_suffix_len_cache: Optional[int] = None
    self.timeout = timeout
    self.reset_timeout = reset_timeout
    self.final_reward_timeout = final_reward_timeout

    # Tokenizer utilities for stepwise tokenization
    self.tokenizer = tokenizer
    self.chat_parser = chat_parser
    self._tracks_tokens: bool = (
        tokenizer is not None and chat_parser is not None
    )
    self._start_ts: float = 0.0
    # Pause accounting for the `timeout` budget; see `pause_budget()`.
    # `_paused_since` is the `perf_counter()` time the current pause began (or
    # None when not paused), and `_paused_total_s` sums finished pauses since
    # the budget started.
    self._paused_since: Optional[float] = None
    self._paused_total_s: float = 0.0
    # The model-call deadline currently enforcing the budget, rescheduled by
    # `pause_budget()` / `resume_budget()`.
    self._budget_deadline: Optional[asyncio.Timeout] = None
    self._logged_clip_reasons: Set[str] = set()
    self.filter_statuses: Set[agent_types.TrajectoryStatus] = (
        set(filter_statuses)
        if filter_statuses
        else set(tito_stream.DEFAULT_FILTER_STATUSES)
    )

    self.overlong_filter = overlong_filter
    self.perf_v2 = perf_v2 or perf_tracer_v2.NoopTracer()
    # This turn's raw prefill routing as (rows, prefill_start,
    # prefill_num_context), persisted as-is on the turn's agent step.
    self._current_prefill: Optional[Tuple[np.ndarray, int, int]] = None
    # Created lazily on `_reset()` so `__init__` never probes `chat_parser`.
    self._tito_stream: Optional[tito_stream.TitoTokenStream] = None
    self._routing_assembler: router_replay_assembler.RouterReplayAssembler = (
        self._create_routing_assembler()
    )
    self._untracked_assistant_turn_lengths: List[int] = []
    self._untracked_response_token_count: int = 0
    self._final_reward: Optional[float] = None
    self.env_time = {
        "reset_latency": 0.0,  # Wall-clock time (Total real-world time elapsed)
        "step_latency": [],  # List of per-step wall-clock times, ordered by step index
        "close_latency": 0.0,  # Wall-clock time (Total real-world time elapsed)
    }
    self.reward_time = {
        "reward_latency": (
            0.0
        ),  # Wall-clock time (Total real-world time elapsed)
    }

    if self.max_response_length is not None and not self._tracks_tokens:
      logging.warning(
          "max_response_length is set to %d, but no tokenizer or chat_parser is"
          " provided. response length limits will not be enforced.",
          self.max_response_length,
      )

  def _create_routing_assembler(
      self,
  ) -> router_replay_assembler.RouterReplayAssembler:
    """Creates a fresh orthogonal MoE R3 assembler for untracked episodes."""
    return router_replay_assembler.RouterReplayAssembler(
        encode_mode=self.routed_experts_encode_mode,
        num_experts=self.routed_experts_num_experts,
    )

  def _create_tito_stream(self) -> tito_stream.TitoTokenStream:
    """Creates a fresh TITO token stream for tracked episodes."""
    # Baseline `TrajectoryCollectEngine` tolerates `max_response_length <= 0`
    # by ending immediately with `MAX_CONTEXT_LIMIT_REACHED` in
    # `_check_and_set_context_limit_reached()`; keep `TitoTokenStream` strict
    # on positive bounds.
    stream_max_response_length: Optional[int] = (
        self.max_response_length
        if self.max_response_length is not None and self.max_response_length > 0
        else None
    )
    return tito_stream.TitoTokenStream(
        max_response_length=stream_max_response_length,
        max_close_tokens=self._assistant_suffix_len(),
        overlong_filter=self.overlong_filter,
        filter_statuses=frozenset(self.filter_statuses),
        routed_experts_encode_mode=self.routed_experts_encode_mode,
        routed_experts_num_experts=self.routed_experts_num_experts,
    )

  @property
  def _response_token_count(self) -> int:
    if self._tito_stream is not None:
      return self._tito_stream.response_token_count
    return self._untracked_response_token_count

  async def _run_with_timing(
      self, func: Callable[..., Any], *args, timeout: Optional[float] = None
  ) -> Tuple[Any, float]:
    """Runs a sync function in an executor and returns (result, wall_time).

    Args:
      func: Synchronous callable to run in the executor.
      *args: Positional arguments forwarded to func.
      timeout: Optional deadline in seconds. If provided and the executor future
        does not finish in time, asyncio.TimeoutError is re-raised to the
        caller.

    Returns:
      A tuple of (result, wall_time).

    Raises:
      asyncio.TimeoutError: When timeout is not None and is exceeded.
    """
    loop = asyncio.get_running_loop()
    wall_start = time.perf_counter()

    fut = loop.run_in_executor(None, func, *args)
    if timeout is not None:
      result = await asyncio.wait_for(fut, timeout=timeout)
    else:
      result = await fut

    wall_delta = time.perf_counter() - wall_start
    return result, wall_delta

  def _log_trajectory_clip(self, reason: str) -> None:
    """Logs the reason a trajectory was clipped."""
    if reason in self._logged_clip_reasons:
      return
    self._logged_clip_reasons.add(reason)
    logging.warning("%s trajectory clipped: %s", self._debug_prefix, reason)

  def _project_routing_to_trajectory(
      self,
      assembler: router_replay_assembler.RouterReplayAssembler,
      routing: router_replay_assembler.CommittedTurnRouting,
      cur_step: agent_types.Step,
  ) -> None:
    """Projects committed R3 slices (and any promotions) onto `Trajectory`."""
    steps = self.agent.trajectory.steps
    if routing.promoted:
      self.agent.trajectory.prompt_routed_experts = (
          assembler.prompt_routed_experts
      )
      for step_obj, (asst_r, env_r) in zip(
          steps[:-1], assembler.step_routings[:-1], strict=True
      ):
        step_obj.assistant_routed_experts = asst_r
        step_obj.env_routed_experts = env_r
    elif routing.prompt_routed_experts is not None:
      self.agent.trajectory.prompt_routed_experts = (
          routing.prompt_routed_experts
      )
    if len(steps) >= 2:
      prev_step = steps[-2]
      if routing.prev_assistant_routed_experts is not None:
        prev_step.assistant_routed_experts = (
            routing.prev_assistant_routed_experts
        )
      if routing.prev_env_routed_experts is not None:
        prev_step.env_routed_experts = routing.prev_env_routed_experts
    cur_step.assistant_routed_experts = routing.cur_assistant_routed_experts

  def _finalize_terminal_step_routing(self) -> None:
    """Pad the terminal step's unrouted trailing tokens with unset routing."""
    assembler = (
        self._tito_stream.routing
        if self._tito_stream is not None
        else self._routing_assembler
    )
    if assembler.finalize_terminal_routing() and self.agent.trajectory.steps:
      asst_r, env_r = assembler.step_routings[-1]
      last_step = self.agent.trajectory.steps[-1]
      last_step.assistant_routed_experts = asst_r
      if env_r is not None:
        last_step.env_routed_experts = env_r

  def _collect_policy_versions(self) -> Optional[List[int]]:
    """Returns ordered per-turn policy versions across trajectory steps."""
    step_versions = [
        step.info["policy_version"]
        for step in self.agent.trajectory.steps
        if step.info and step.info.get("policy_version") is not None
    ]
    return step_versions or None

  def _should_mask_out(self, status: agent_types.TrajectoryStatus) -> bool:
    if self._tito_stream is not None:
      return self._tito_stream.should_mask_out(status)
    return self.overlong_filter and status in self.filter_statuses

  def _build_token_mode_result(self) -> Dict[str, Any]:
    """Builds the Token-mode dict from `TitoTokenStream` or untracked state."""
    traj = self.agent.trajectory
    if self._tito_stream is not None:
      tensors = self._tito_stream.finalize(status=traj.status)
      traj.masked_out = tensors.masked_out
      return _assemble_token_dict(
          conversation_text=self.agent.chat_completions,
          prompt_tokens=(
              tensors.prompt_tokens
              if tensors.prompt_tokens is not None
              else traj.prompt_tokens
          ),
          prompt_length=tensors.prompt_length,
          conversation_tokens=tensors.conversation_tokens,
          conversation_masks=tensors.conversation_masks,
          assistant_turn_lengths=tensors.assistant_turn_lengths,
          status=traj.status,
          trajectory_reward=traj.reward,
          env_time=self.env_time,
          reward_time=self.reward_time,
          old_logprobs=tensors.old_logprobs,
          old_topk_token_ids=tensors.old_topk_token_ids,
          old_topk_logprobs=tensors.old_topk_logprobs,
          routed_experts=tensors.routed_experts,
          policy_versions=tensors.policy_versions,
          original_input=traj.task,
          group_id=self.env.extra_kwargs.get("group_id"),
      )

    traj.masked_out = self._should_mask_out(traj.status)
    empty_i32 = np.array([], dtype=np.int32)
    return _assemble_token_dict(
        conversation_text=self.agent.chat_completions,
        prompt_tokens=traj.prompt_tokens,
        prompt_length=traj.prompt_length,
        conversation_tokens=empty_i32,
        conversation_masks=empty_i32,
        assistant_turn_lengths=list(self._untracked_assistant_turn_lengths),
        status=traj.status,
        trajectory_reward=traj.reward,
        env_time=self.env_time,
        reward_time=self.reward_time,
        old_logprobs=None,
        old_topk_token_ids=None,
        old_topk_logprobs=None,
        routed_experts=self._routing_assembler.assemble(),
        policy_versions=self._collect_policy_versions(),
        original_input=traj.task,
        group_id=self.env.extra_kwargs.get("group_id"),
    )

  def _resolve_policy_version(self) -> Optional[int]:
    """Resolves policy version from `self.policy_version` or `env.task`.

    Returns:
      The resolved policy version integer, or None if neither source defines it.
    """
    if self.policy_version is not None:
      return self.policy_version
    task = getattr(self.env, "task", None)
    if isinstance(task, dict):
      return task.get("policy_version")
    return None

  def record_metadata(self) -> None:
    """Syncs terminal metadata fields and writes them once to trajectory_store."""
    if self.trajectory_store is None or self.metadata is None:
      return
    try:
      existing_pvs = (
          getattr(self.metadata, "target_policy_versions", None) or ()
      )
      merged_pvs = list(
          dict.fromkeys(
              (*existing_pvs, *(self._collect_policy_versions() or ()))
          )
      )
      converter_lib.update_trajectory_metadata(
          metadata=self.metadata,
          agent=self.agent,
          policy_version=None if merged_pvs else self._resolve_policy_version(),
          target_policy_versions=merged_pvs or None,
          gamma=self.gamma,
          env_time=self.env_time,
          reward_time=self.reward_time,
          final_reward=self._final_reward,
          final_metrics=converter_lib.compute_final_metrics(
              self.agent.trajectory
          ),
      )
      self.trajectory_store.update_metadata(self.metadata)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "%s Failed to update trajectory metadata in store.",
          self._debug_prefix,
          exc_info=True,
      )

  def _prompt_token_ids(self) -> Optional[np.ndarray]:
    """Returns the unpadded first-turn prompt token ids, or None if unknown."""
    prompt_tokens = self.agent.trajectory.prompt_tokens
    if prompt_tokens is None or len(prompt_tokens) == 0:
      return None
    prompt_length = self.agent.trajectory.prompt_length
    if prompt_length is None:
      return np.asarray(prompt_tokens)
    return packing.unpad_prompt(prompt_tokens, prompt_length)

  def _record_task_step(self) -> None:
    """Writes the initial task step (step 0) once to trajectory_store.

    When token tracking is enabled, called once after the first `model_call`
    when unpadded prompt token IDs are known, avoiding an upfront step-0 upsert.
    When token tracking is disabled, called once at episode start.
    """
    if self.trajectory_store is None or self.metadata is None:
      return
    try:
      task = self.agent.trajectory.task or getattr(self.env, "task", None)
      task_step = converter_lib.create_task_step(task)
      if task_step is None:
        user_msg = ""
        for msg in self.agent.chat_completions or []:
          if isinstance(msg, dict) and msg.get("role") == "user":
            user_msg = str(msg.get("content") or "")
            break
        if not user_msg and task is not None:
          user_msg = str(task)
        task_step = trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message=user_msg,
        )
      prompt_token_ids = self._prompt_token_ids()
      if prompt_token_ids is not None:
        task_step.env_tokens = prompt_token_ids
      self.trajectory_store.add_step(task_step, self.metadata)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "%s Failed to record task step in trajectory store.",
          self._debug_prefix,
          exc_info=True,
      )

  def _record_agent_step(
      self,
      step: Optional[agent_types.Step],
  ) -> None:
    """Writes an agent turn step (2*i + 1) live to trajectory_store."""
    if self.trajectory_store is None or self.metadata is None or step is None:
      return
    policy_version = self._resolve_policy_version()
    try:
      # Use `trajectory.step_idx` (incremented once per `_one_step()` entry)
      # rather than `len(trajectory.steps)` because `update_from_model()` has
      # already appended `step` to `trajectory.steps` mid-turn (making
      # `len(trajectory.steps)` equal to `step_idx + 1`).
      if self._current_prefill is not None and self.store_routed_experts:
        prefill_rows, prefill_start, prefill_num_context = self._current_prefill
      else:
        prefill_rows, prefill_start, prefill_num_context = None, None, None
      agent_step = converter_lib.create_agent_step(
          step,
          tunix_step_id=self.agent.trajectory.step_idx,
          policy_version=policy_version,
          prefill_routed_experts=prefill_rows,
          prefill_start=prefill_start,
          prefill_num_context=prefill_num_context,
      )
      if agent_step is not None:
        self.trajectory_store.add_step(agent_step, self.metadata)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "%s Failed to record agent step in trajectory store.",
          self._debug_prefix,
          exc_info=True,
      )

  def _record_env_step(
      self,
      step: Optional[agent_types.Step],
  ) -> None:
    """Writes an environment turn step (2*i + 2) live to trajectory_store."""
    if self.trajectory_store is None or self.metadata is None or step is None:
      return
    try:
      env_step = converter_lib.create_env_step(
          step, tunix_step_id=self.agent.trajectory.step_idx
      )
      if env_step is not None:
        self.trajectory_store.add_step(env_step, self.metadata)
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "%s Failed to record env step in trajectory store.",
          self._debug_prefix,
          exc_info=True,
      )

  async def collect(self, mode: str = "Conversation") -> Any:
    """Execute a complete rollout episode and return the resulting trajectory.

    Orchestrates the full interaction sequence: environment reset, iterative
    agent-environment steps, final reward computation, Monte Carlo return
    calculation, and resource cleanup.

    Args:
        mode (str): Output format. Options:
          - "Trajectory": return full Trajectory object.
          - "Token": return flattened tokenized dict for training.
          - "Steps": return stepwise tokenized data only.
          - "Conversation": return raw conversation messages (default).

    Returns:
        Trajectory | dict | list: Depending on mode.
    """  # fmt: skip
    try:
      await self._reset()

      self.agent.trajectory.status = agent_types.TrajectoryStatus.RUNNING
      self._logged_clip_reasons.clear()

      while True:
        if len(self.agent.trajectory.steps) >= self.max_steps:
          self.agent.trajectory.status = (
              agent_types.TrajectoryStatus.MAX_STEPS_REACHED
          )
          self._log_trajectory_clip("MAX_STEPS_REACHED")
          break

        done = await self._one_step()

        if done:
          if (
              self.agent.trajectory.status
              == agent_types.TrajectoryStatus.RUNNING
          ):
            self.agent.trajectory.status = (
                agent_types.TrajectoryStatus.SUCCEEDED
            )
          break

      await self._post_process_episode()
    except asyncio.TimeoutError:
      self.agent.trajectory.status = agent_types.TrajectoryStatus.TIMEOUT
      raise
    except asyncio.CancelledError:
      self.agent.trajectory.status = agent_types.TrajectoryStatus.CANCELLED
      raise
    except Exception:
      self.agent.trajectory.status = agent_types.TrajectoryStatus.FAILED
      raise
    finally:
      try:
        await self._close()
      finally:
        self.record_metadata()

    if mode not in ["Trajectory", "Steps", "Token", "Conversation"]:
      raise ValueError(
          f"Unsupported mode: {mode}, currently supported modes: "
          f" {['Trajectory', 'Steps', 'Token', 'Conversation']}",
      )

    if mode == "Trajectory":
      self.agent.trajectory.env_time = self.env_time  # pyrefly: ignore[bad-assignment]
      self.agent.trajectory.reward_time = self.reward_time
      return self.agent.trajectory
    elif mode == "Steps":
      return [
          {
              "assistant_text": getattr(step, "model_response", ""),
              "env_text": getattr(step, "observation", ""),
              "done": getattr(step, "done", False),
              "assistant_tokens": getattr(step, "assistant_tokens", []),
              "assistant_masks": getattr(step, "assistant_masks", []),
              "env_tokens": getattr(step, "env_tokens", []),
              "env_masks": getattr(step, "env_masks", []),
              "assistant_routed_experts": getattr(
                  step, "assistant_routed_experts", None
              ),
              "env_routed_experts": getattr(step, "env_routed_experts", None),
              "reward": step.reward,
              "mc_return": step.mc_return,
              "env_time": self.env_time,
              "reward_time": self.reward_time,
          }
          for step in self.agent.trajectory.steps
      ]
    elif mode == "Token":
      return self._build_token_mode_result()
    elif mode == "Conversation":
      # return raw conversation history
      return self.agent.chat_completions

  @staticmethod
  async def collect_multiple(
      pairs: List[Tuple[ConversationAgentBase, BaseTaskEnv]],
      *,
      model_call: Callable[..., base_rollout.RolloutOutput],
      gamma: float = 1.0,
      timeout: float = 30.0,
      max_response_length: Optional[int] = None,
      mode: str = "Trajectory",
      filter_statuses: Optional[Set[agent_types.TrajectoryStatus]] = None,
      overlong_filter: bool = True,
      perf_v2: Optional[perf_tracer_v2.Tracer] = None,
      routed_experts_encode_mode: packing.RoutedExpertsEncodeMode = "int16",
      routed_experts_num_experts: Optional[int] = None,
  ) -> AsyncGenerator[Tuple[int, Any], None]:
    """Execute multiple agent-environment pairs concurrently.

    Runs multiple rollouts in parallel and yields completed trajectories
    as they finish, enabling efficient batch processing with streaming
    results. Useful for distributed training or large-scale evaluation.

    Args:
        pairs (List[Tuple[ConversationAgentBase, BaseTaskEnv]]): List of (agent,
          environment) pairs
        model_call (Callable): Shared model inference function for all pairs
        gamma (float): Discount factor for return calculation
        timeout (float): Per-episode timeout in seconds
        max_response_length (Optional[int]): Maximum context limit per episode
        mode (str): Output format. See `collect` method for options.
        filter_statuses (Optional[Set[TrajectoryStatus]]): A set of statuses
          that are masked out for filtering.
        overlong_filter (bool): Whether to filter overlong trajectories.
        perf_v2 (Optional[perf_tracer_v2.Tracer]): Optional performance tracer
          to use for performance measurements.
        routed_experts_encode_mode: Wire encoding mode (`"auto"`, `"uint8"`,
          `"uint10"`, or `"int16"`) applied to each turn's captured MoE
          `routed_experts`.
        routed_experts_num_experts: Optional total number of experts per MoE
          layer used to select a deterministic compact tier when
          `routed_experts_encode_mode == "auto"`.

    Yields:
        Tuple[int, Any]: `(pair_index, result)`. The type of `result`
          depends on the `mode` argument. See the `collect` method for details.
    """

    async def _run_one(i: int, agent: ConversationAgentBase, env: BaseTaskEnv):
      """Execute a single agent-env pair with the given configuration."""
      engine = TrajectoryCollectEngine(
          agent,
          env,
          model_call=model_call,
          gamma=gamma,
          max_response_length=max_response_length,
          timeout=timeout,
          filter_statuses=filter_statuses,
          overlong_filter=overlong_filter,
          perf_v2=perf_v2,
          routed_experts_encode_mode=routed_experts_encode_mode,
          routed_experts_num_experts=routed_experts_num_experts,
      )
      traj = await engine.collect(mode=mode)
      return i, traj

    # Launch all pairs concurrently and yield results as they complete
    tasks = [_run_one(i, agent, env) for i, (agent, env) in enumerate(pairs)]
    for coro in asyncio.as_completed(tasks):
      yield await coro

  async def _reset(self):
    """Resets the environment and agent at the beginning of a new episode.

    Calls `env.reset`, initializes episode state on the agent, and snapshots the
    initial chat history when token tracking is active.
    """
    self.agent.reset()
    self.agent.trajectory.step_idx = -1
    self.agent.trajectory.reward = 0.0
    self.agent.trajectory.masked_out = None
    self.agent.trajectory.prompt_tokens = []
    self.agent.trajectory.prompt_length = None
    self.agent.trajectory.prompt_routed_experts = None
    self.agent.trajectory.env_time = {}
    self.agent.trajectory.reward_time = {}
    self._current_prefill = None
    self._untracked_assistant_turn_lengths = []
    self._untracked_response_token_count = 0
    self._final_reward = None
    if self._tracks_tokens:
      self._tito_stream = self._create_tito_stream()
    else:
      self._tito_stream = None
      self._routing_assembler = self._create_routing_assembler()
    self.env_time = {
        "reset_latency": 0.0,
        "step_latency": [],
        "close_latency": 0.0,
    }
    self.reward_time = {
        "reward_latency": 0.0,
    }

    logging.debug("%s env.reset starting", self._debug_prefix)
    with self._env_op_span("env_reset", None):
      (obs, info), wall_time = await self._run_with_timing(
          self.env.reset, timeout=self.reset_timeout
      )
    logging.debug(
        "%s env.reset done in %.1fs",
        self._debug_prefix,
        wall_time,
    )
    if wall_time >= _SLOW_RESET_LOG_THRESHOLD_SECONDS:
      logging.info(
          "%s [SLOW] env.reset: %.1fs (threshold=%.1fs)",
          self._debug_prefix,
          wall_time,
          _SLOW_RESET_LOG_THRESHOLD_SECONDS,
      )

    self.env_time["reset_latency"] += wall_time
    self._start_ts = time.perf_counter()
    # Only pause time after the budget starts counts against it: a pause that
    # began earlier is clipped to the start.
    self._paused_total_s = 0.0
    if self._paused_since is not None:
      self._paused_since = self._start_ts
    self.agent.update_from_env(
        observation=obs,
        reward=0.0,
        done=False,
        info=self._rollout_state_info(info),
    )

    if self._tracks_tokens:
      self._recorded_chat_history = [
          copy.deepcopy(msg) for msg in self.agent.chat_completions
      ]
    else:
      self._record_task_step()

  def _record_turn(self, cur_step: agent_types.Step, *, terminal: bool) -> None:
    """Closes the recorded turn and checks the agent only appended messages.

    Args:
      cur_step: Current trajectory step being finalized.
      terminal: Whether this turn terminates the episode.

    Raises:
      ValueError: the agent rewrote earlier chat history, which would silently
        desynchronize text from the recorded ids.
    """
    messages = self.agent.chat_completions
    previous = self._recorded_chat_history
    if messages[: len(previous)] != previous:
      raise ValueError("agent rewrote previously recorded chat history")
    if terminal:
      cur_step.done = True
    previous.extend(copy.deepcopy(msg) for msg in messages[len(previous) :])

  @property
  def _debug_prefix(self) -> str:
    """Returns a consistent log prefix with step_idx, pair_index, and group_id."""
    extra = getattr(self.env, "extra_kwargs", {}) or {}
    pair_index = extra.get("pair_index")
    group_id = extra.get("group_id")
    return (
        f"[step_idx={self.agent.trajectory.step_idx},"
        f" pair_index={pair_index}, group_id={group_id}]"
    )

  def _rollout_state_info(
      self, info: Optional[Dict[str, Any]] = None
  ) -> Dict[str, Any]:
    """Adds engine-managed rollout metadata for agents."""
    enriched_info = dict(info or {})
    enriched_info["max_steps"] = self.max_steps
    enriched_info["cur_tokens"] = self._response_token_count
    policy_version = self._resolve_policy_version()
    if policy_version is not None:
      enriched_info["policy_version"] = policy_version
    return enriched_info

  def _get_perf_tags(self) -> Dict[str, Any]:
    """Extracts performance tracing tags from the environment."""
    tags = {}
    if hasattr(self.env, "extra_kwargs"):
      group_id = self.env.extra_kwargs.get("group_id")
      if group_id is not None:
        tags[perf_constants.GROUP_ID] = group_id
      pair_index = self.env.extra_kwargs.get("pair_index")
      if pair_index is not None:
        tags[perf_constants.PAIR_INDEX] = pair_index
    policy_version = self._resolve_policy_version()
    if policy_version is not None:
      tags[perf_constants.STEP] = policy_version
    return tags

  def _assistant_suffix_len(self) -> int:
    """Returns how many tokens the parser appends to each assistant turn.

    Some chat templates end a turn with tokens the model does not sample (e.g.
    Gemma4 stops at `<turn|>` and the parser appends the template's "\n").
    Those tokens are part of the recorded completion, so the response budget
    must reserve room for them.
    """
    if not self._tracks_tokens:
      return 0
    if self._assistant_suffix_len_cache is None:
      assert self.chat_parser is not None
      _, n_append = self.chat_parser.update_assistant_end_tokens(
          np.zeros((0,), dtype=np.int32)
      )
      self._assistant_suffix_len_cache = int(n_append)
    return self._assistant_suffix_len_cache

  def _check_and_set_context_limit_reached(self) -> bool:
    """Returns True and updates trajectory status if response budget is exhausted."""
    if self.max_response_length is None:
      exhausted = False
    elif self.max_response_length <= 0:
      exhausted = True
    elif self._tito_stream is not None:
      remaining = self._tito_stream.remaining_generation_budget()
      exhausted = remaining is not None and remaining <= 0
    else:
      exhausted = (
          self._untracked_response_token_count >= self.max_response_length
      )
    if exhausted:
      self.agent.trajectory.status = (
          agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED
      )
      self._log_trajectory_clip("MAX_CONTEXT_LIMIT_REACHED")
      return True
    return False

  def _remaining_time(self) -> float:
    """Returns the seconds left of the episode's `timeout` budget."""
    now = time.perf_counter()
    paused_s = self._paused_total_s
    if self._paused_since is not None:
      paused_s += now - self._paused_since
    return self.timeout - (now - self._start_ts - paused_s)

  def pause_budget(self) -> None:
    """Stops the episode `timeout` clock until `resume_budget()`.

    For pauses imposed on the episode from outside, such as a rollout worker
    pausing generation for a weight sync. An in-flight model-call deadline is
    suspended and re-armed with the unspent budget on resume. Idempotent. Must
    be called on the event loop thread running `collect()`.
    """
    if self._paused_since is not None:
      return
    self._paused_since = time.perf_counter()
    deadline = self._budget_deadline
    if deadline is not None and not deadline.expired():
      deadline.reschedule(None)

  def resume_budget(self) -> None:
    """Restarts the episode `timeout` clock stopped by `pause_budget()`.

    Idempotent. Must be called on the event loop thread running `collect()`.
    """
    if self._paused_since is None:
      return
    self._paused_total_s += time.perf_counter() - self._paused_since
    self._paused_since = None
    deadline = self._budget_deadline
    if deadline is not None and not deadline.expired():
      deadline.reschedule(
          asyncio.get_running_loop().time() + max(0.0, self._remaining_time())
      )

  def _end_on_spent_budget(self) -> bool:
    """Ends the episode once the `timeout` budget is spent.

    Returns:
      True (the episode is done) once at least one turn is recorded; the
      trajectory keeps those turns and ends `TIMEOUT`.

    Raises:
      asyncio.TimeoutError: If no turn was recorded. Like a `reset_timeout`,
        an episode that produced nothing is a failure, not a trajectory.
    """
    if not self.agent.trajectory.steps:
      raise asyncio.TimeoutError(
          f"Episode timeout ({self.timeout}s) spent before the first model"
          " turn finished."
      )
    self.agent.trajectory.status = agent_types.TrajectoryStatus.TIMEOUT
    logging.warning(
        "%s Episode timed out after %.1fs.", self._debug_prefix, self.timeout
    )
    self._log_trajectory_clip("TIMEOUT")
    return True

  async def _one_step(self) -> bool:
    """Executes a single step and returns the Step object and Done status.

    This involves calling the model, updating the agent with the response,
    stepping the environment with the agent's action, and updating the agent
    with the environment's feedback.

    Returns:
        bool: True if the episode is done (either by environment or timeout),
          False otherwise.
    """
    if self._check_and_set_context_limit_reached():
      return True
    # Like env.step, every turn (including the first) only gets what is left of
    # the budget and is skipped once it is spent.
    remaining = self._remaining_time()
    if remaining <= 0:
      return self._end_on_spent_budget()
    # `step_idx` is bound to `_one_step()` (starts at -1 on reset; first turn is 0)
    # rather than `len(steps)` so it is available before `update_from_model()`.
    self.agent.trajectory.step_idx += 1
    # `_on_model_interact` commits no trajectory state across awaits (the
    # `to_thread` router encode is pure and only applied after the await
    # returns), so deadline expiry leaves prior steps untouched.
    deadline = asyncio.timeout(remaining)
    try:
      async with deadline:
        self._budget_deadline = deadline
        if self._paused_since is not None:
          deadline.reschedule(None)  # Re-armed by `resume_budget()`.
        try:
          action, cur_step = await self._on_model_interact()
        finally:
          self._budget_deadline = None
    except asyncio.TimeoutError:
      if not deadline.expired():
        raise  # Raised by model_call itself, not by the episode budget.
      # No step was recorded; as with MAX_STEPS_REACHED, the last recorded step
      # keeps done=False (its env tokens are already in the completion).
      self.agent.trajectory.step_idx -= 1
      return self._end_on_spent_budget()
    self._record_agent_step(cur_step)
    done = await self._on_env_interact(action, cur_step)
    self._record_env_step(cur_step)
    return done

  async def _invoke_model_call(
      self,
      chat_input: Any,
      *,
      max_generation_steps: Optional[int],
      call_kwargs: Dict[str, Any],
  ) -> base_rollout.RolloutOutput:
    """Invokes `self.model_call` directly (async) or via default executor."""
    model_call_fn = self.model_call
    is_async = inspect.iscoroutinefunction(model_call_fn) or (
        hasattr(model_call_fn, "__call__")
        and inspect.iscoroutinefunction(getattr(model_call_fn, "__call__"))
    )
    if is_async:
      try:
        return await model_call_fn(  # pyrefly: ignore[not-async]
            chat_input,
            self.env,
            max_generation_steps=max_generation_steps,
            **call_kwargs,
        )
      except Exception as e:
        logging.exception("Caught exception inside async model_call: %s", e)
        raise

    def _safe_model_call():
      try:
        return model_call_fn(
            chat_input,
            self.env,
            max_generation_steps=max_generation_steps,
            **call_kwargs,
        )
      except Exception as e:
        logging.exception("Caught exception inside model_call: %s", e)
        raise

    return await asyncio.get_running_loop().run_in_executor(
        None,
        _safe_model_call,
    )

  def _apply_agent_model_update(
      self, response_text: str
  ) -> Tuple[Any, agent_types.Step]:
    """Calls `agent.update_from_model` and checks exactly one Step was added."""
    action = self.agent.update_from_model(response_text).action
    # `step_idx` is tracked separately from `len(steps)`, so verify that
    # `update_from_model()` appended exactly one step, at `steps[step_idx]`.
    step_idx = self.agent.trajectory.step_idx
    num_steps = len(self.agent.trajectory.steps)
    if num_steps != step_idx + 1:
      raise ValueError(
          f"step_idx={step_idx} is inconsistent with"
          f" len(trajectory.steps)={num_steps} after update_from_model(); the"
          " agent must append exactly one Step per turn."
      )
    return action, self.agent.trajectory.steps[step_idx]

  async def _on_tracked_model_interact(
      self, call_kwargs: Dict[str, Any]
  ) -> Tuple[Any, agent_types.Step]:
    """Executes one TITO-tracked turn and commits atomically via `TitoTokenStream`."""
    assert self._tito_stream is not None
    stream = self._tito_stream
    plan = stream.plan_turn()
    chat_input = self.agent.chat_completions
    if plan.prompt_token_ids is not None:
      chat_input = None  # later turn: recorded ids, not re-encoded text
      call_kwargs["prompt_token_ids"] = plan.prompt_token_ids
    if plan.routed_experts_prompt_start > 0:
      call_kwargs["routed_experts_prompt_start"] = (
          plan.routed_experts_prompt_start
      )

    rollout_output = await self._invoke_model_call(
        chat_input,
        max_generation_steps=plan.max_generation_steps,
        call_kwargs=call_kwargs,
    )
    logging.debug("%s model_call done", self._debug_prefix)

    if rollout_output.prompt_lengths is None:
      raise ValueError(
          "model_call must return RolloutOutput.prompt_lengths when tokenizer"
          " and chat_parser are provided"
      )

    routed = _first_item(rollout_output.routed_experts)
    raw_tokens = _first_item(rollout_output.tokens)
    sampled_tokens = (
        packing.as_token_ids(raw_tokens)
        if raw_tokens is not None
        else np.zeros((0,), dtype=np.int32)
    )
    echoed_prompt_tokens = rollout_output.left_padded_prompt_tokens[0]
    echoed_prompt_length = int(rollout_output.prompt_lengths[0])
    routed_token_count: Optional[int] = None
    if routed is not None:
      if not routed.shape:
        raise ValueError(
            "routed_experts must have at least 1 dimension, got shape"
            f" {routed.shape}."
        )
      routed_token_count = int(routed.shape[0])
    # Validate echo, routing presence, and R3 row bounds before offloading R3
    # encoding or mutating agent/trajectory state via `update_from_model()`.
    stream.validate_turn_echo(
        plan=plan,
        echoed_prompt_tokens=echoed_prompt_tokens,
        echoed_prompt_length=echoed_prompt_length,
        has_routed_experts=routed is not None,
        routed_token_count=routed_token_count,
        sampled_token_count=(
            int(sampled_tokens.size) if routed is not None else None
        ),
    )

    encoded_routing: router_replay_assembler.EncodedTurnRouting | None = None
    if routed is not None:
      encoded_routing = await asyncio.to_thread(
          stream.routing.encode_pure, routed
      )

    # Compute assistant turn-closure suffix and validate/commit the turn
    # atomically before mutating agent chat history or trajectory steps.
    missing_close = np.zeros((0,), dtype=np.int32)
    if raw_tokens is not None:
      assert self.chat_parser is not None
      updated_tokens, n_append = self.chat_parser.update_assistant_end_tokens(
          raw_tokens
      )
      full_assistant = utils.assistant_with_suffix(
          raw_tokens, updated_tokens, n_append
      )
      missing_close = full_assistant[sampled_tokens.size :]

    committed = stream.commit_turn(
        plan=plan,
        echoed_prompt_tokens=echoed_prompt_tokens,
        echoed_prompt_length=echoed_prompt_length,
        sampled_token_ids=sampled_tokens,
        missing_close_token_ids=missing_close,
        sampled_logprobs=_first_item(rollout_output.logprobs),
        topk_token_ids=_first_item(rollout_output.topk_token_ids),
        topk_logprobs=_first_item(rollout_output.topk_logprobs),
        encoded_routing=encoded_routing,
        policy_version=self._resolve_policy_version(),
    )
    action, cur_step = self._apply_agent_model_update(rollout_output.text[0])
    if committed.prompt_tokens is not None:
      self.agent.trajectory.prompt_tokens = committed.prompt_tokens
      self.agent.trajectory.prompt_length = committed.prompt_length
    cur_step.assistant_tokens = committed.assistant_tokens
    cur_step.assistant_masks = committed.assistant_masks
    if committed.logprobs is not None:
      cur_step.logprobs = committed.logprobs
    if committed.topk_token_ids is not None:
      cur_step.topk_token_ids = committed.topk_token_ids
    if committed.topk_logprobs is not None:
      cur_step.topk_logprobs = committed.topk_logprobs
    if committed.policy_version is not None:
      cur_step.info["policy_version"] = committed.policy_version
    if committed.routing is not None:
      self._current_prefill = committed.routing.prefill_record
      self._project_routing_to_trajectory(
          stream.routing, committed.routing, cur_step
      )
    if plan.turn_idx == 0:
      # Emit step 0 once now that Turn-0 prompt token IDs are known.
      self._record_task_step()
    return action, cur_step

  async def _on_untracked_model_interact(
      self, call_kwargs: Dict[str, Any]
  ) -> Tuple[Any, agent_types.Step]:
    """Executes one non-token-tracked turn (no tokenizer or chat_parser)."""
    max_generation_steps = (
        self.max_response_length - self._untracked_response_token_count
        if self.max_response_length is not None
        else None
    )
    if self._routing_assembler.cumulative_routed_tokens > 0:
      call_kwargs["routed_experts_prompt_start"] = (
          self._routing_assembler.cumulative_routed_tokens
      )
    rollout_output = await self._invoke_model_call(
        self.agent.chat_completions,
        max_generation_steps=max_generation_steps,
        call_kwargs=call_kwargs,
    )
    logging.debug("%s model_call done", self._debug_prefix)

    routed = _first_item(rollout_output.routed_experts)
    self._routing_assembler.validate_presence(
        has_routed_experts=routed is not None
    )
    encoded_routing: router_replay_assembler.EncodedTurnRouting | None = None
    if routed is not None:
      encoded_routing = await asyncio.to_thread(
          self._routing_assembler.encode_pure, routed
      )

    raw_tokens = _first_item(rollout_output.tokens)
    action, cur_step = self._apply_agent_model_update(rollout_output.text[0])
    sampled_logprobs = _first_item(rollout_output.logprobs)
    topk_ids = _first_item(rollout_output.topk_token_ids)
    topk_lps = _first_item(rollout_output.topk_logprobs)
    policy_version = self._resolve_policy_version()
    if sampled_logprobs is not None:
      cur_step.logprobs = sampled_logprobs
    if topk_ids is not None:
      cur_step.topk_token_ids = topk_ids
    if topk_lps is not None:
      cur_step.topk_logprobs = topk_lps
    if policy_version is not None:
      cur_step.info["policy_version"] = policy_version

    committed_routing = self._routing_assembler.commit_untracked_turn(
        encoded_routing=encoded_routing,
        prompt_len=self.agent.trajectory.prompt_length or 0,
    )
    if committed_routing is not None:
      self._current_prefill = committed_routing.prefill_record
      self._project_routing_to_trajectory(
          self._routing_assembler, committed_routing, cur_step
      )
    n_sampled = len(raw_tokens) if raw_tokens is not None else 0
    self._untracked_assistant_turn_lengths.append(n_sampled)
    self._untracked_response_token_count += n_sampled
    return action, cur_step

  async def _on_model_interact(
      self,
  ) -> Tuple[Any, agent_types.Step]:
    """Executes model call, updates agent, and populates model-side step fields."""
    logging.debug("%s model_call starting", self._debug_prefix)
    call_kwargs = dict(self.model_call_kwargs)
    self._current_prefill = None

    if self._tracks_tokens:
      action, cur_step = await self._on_tracked_model_interact(call_kwargs)
    else:
      action, cur_step = await self._on_untracked_model_interact(call_kwargs)

    logging.debug(
        "%s Agent Action:\n%s",
        self._debug_prefix,
        json.dumps(action, default=str, indent=2),
    )
    if action is None:
      logging.warning(
          "Agent returned None action, using empty action list as fallback"
      )
      action = []
    return action, cur_step

  async def _on_env_interact(
      self, action: Any, cur_step: agent_types.Step
  ) -> bool:
    """Executes environment step and populates environment-side step fields."""
    remaining_time = self._remaining_time()
    tags = self._get_perf_tags()
    # If the budget ran out between the model call returning and now (e.g.
    # during agent or token post-processing), skip env.step and end as TIMEOUT
    # below rather than as a hung env.
    budget_spent = remaining_time <= 0
    truncated = False
    if not budget_spent and not self._check_and_set_context_limit_reached():
      try:
        with self.perf_v2.span(
            perf_constants.ENVIRONMENT,
            tags=tags,
        ):
          with self._env_op_span("env_step", self.agent.trajectory.step_idx):
            (obs, rew, done, info), wall_time = await self._run_with_timing(
                self.env.step, action, timeout=remaining_time
            )
      except asyncio.TimeoutError:
        self.agent.trajectory.status = agent_types.TrajectoryStatus.ENV_TIMEOUT
        self._log_trajectory_clip("ENV_TIMEOUT")
        if self.agent.trajectory.step_idx == 0:
          logging.error(
              "%s env.step hung at step 0 (first action) and was killed after"
              " %.1f s remaining timeout. This trajectory produced no usable"
              " data. Consider investigating the environment.",
              self._debug_prefix,
              remaining_time,
          )
        else:
          logging.error(
              "%s env.step hung at step %d and was killed after %.1f s"
              " remaining timeout.",
              self._debug_prefix,
              self.agent.trajectory.step_idx,
              remaining_time,
          )
        cur_step.done = True
        return True
      except (Exception, asyncio.CancelledError):
        # `asyncio.CancelledError` is a `BaseException`, not an `Exception`.
        cur_step.done = True
        raise

      self.env_time["step_latency"].append(wall_time)

      logging.debug(
          "%s Env Observation (Rew: %s, Done: %s):\n%s",
          self._debug_prefix,
          rew,
          done,
          json.dumps(obs, default=str, indent=2),
      )
      logging.debug(
          "%s Env Info:\n%s",
          self._debug_prefix,
          json.dumps(info, default=str, indent=2),
      )
      enriched_info = self._rollout_state_info(info)
      truncated = done and bool(enriched_info.get("truncated"))
      self.agent.update_from_env(obs, rew, done, enriched_info)
    else:
      done = True

    step_timed_out = budget_spent or self._remaining_time() < 0
    if self._tracks_tokens:
      assert self.tokenizer is not None and self.chat_parser is not None
      env_messages = utils.get_recent_env_messages(self.agent.chat_completions)
      # Terminal-step environment messages are not appended to the response
      # token stream when the step ends the trajectory.
      if env_messages and not done and not step_timed_out:
        assert self._tito_stream is not None
        e_tokens, e_masks = utils.tokenize_and_generate_masks(
            env_messages,
            tokenizer=self.tokenizer,
            parser=self.chat_parser,
            contains_first_msg=False,
            contains_generation_msg=True,
        )
        env_tokens_arr = np.asarray(e_tokens, dtype=np.int32)
        env_masks_arr = np.asarray(e_masks, dtype=np.int32)
        if self._tito_stream.commit_env_tokens(env_tokens_arr, env_masks_arr):
          cur_step.env_tokens = env_tokens_arr
          cur_step.env_masks = env_masks_arr
        else:
          # The observation would leave no room for a following assistant turn
          # (including its parser suffix). End here without recording it (env
          # tokens are loss-masked anyway) so the completion stays within the
          # training padding budget and never ends on an unrouted env turn.
          self.agent.trajectory.status = (
              agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED
          )
          self._log_trajectory_clip("MAX_CONTEXT_LIMIT_REACHED")
          done = True

      self._record_turn(cur_step, terminal=done or step_timed_out)

    if step_timed_out:
      cur_step.done = True
      return self._end_on_spent_budget()

    if truncated:
      self.agent.trajectory.status = (
          agent_types.TrajectoryStatus.MAX_STEPS_REACHED
      )
      self._log_trajectory_clip("MAX_STEPS_REACHED")

    return done

  async def _post_process_episode(self) -> None:
    """Computes episode-level results once the interaction loop ends.

    Any `final_reward` is added to the last step in memory and persisted via
    `metadata.final_reward` in `record_metadata()` so emitted steps
    are never overwritten.
    """
    self._finalize_terminal_step_routing()

    masked_out = self._should_mask_out(self.agent.trajectory.status)
    self.agent.trajectory.masked_out = masked_out
    if not masked_out:
      await self._append_final_reward()
    self.compute_mc_reward()
    self.compute_trajectory_reward()

  async def _append_final_reward(self):
    """Compute and add final reward to the last step of the episode.

    Applies `self.env.final_reward_fn` (if provided) once at episode end and
    adds the result to the terminal step's reward.
    """
    last_step = self.agent.get_current_step()
    final_reward_fn = self.env.final_reward_fn
    if last_step is None or final_reward_fn is None:
      logging.debug("%s Final reward function is skipped", self._debug_prefix)
      return
    if not callable(final_reward_fn):
      raise TypeError(
          "env.final_reward_fn must be callable or None, got"
          f" {type(final_reward_fn).__name__}"
      )
    with self._env_op_span("env_reward", None):
      final_reward, wall_time = await self._run_with_timing(
          final_reward_fn, timeout=self.final_reward_timeout
      )

    self.reward_time["reward_latency"] += wall_time
    self._final_reward = float(final_reward)
    last_step.reward += final_reward
    logging.debug(
        "%s Final reward computed: %s", self._debug_prefix, final_reward
    )

  def compute_trajectory_reward(self):
    """Computes and stores the total reward for the trajectory.

    The trajectory reward is the undiscounted sum of rewards from all steps and
    is stored in `trajectory.reward`.

    Returns:
        The updated trajectory with the `reward` attribute populated.
    """
    trajectory = self.agent.trajectory
    if not trajectory:
      return None
    trajectory.reward = float(
        np.sum(np.array([s.reward for s in trajectory.steps]))
    )
    return trajectory

  def compute_mc_reward(self):
    """Compute Monte Carlo rewards for all steps in the trajectory.

    Calculates discounted rewards working backwards from the final step.
    Each step's Monte Carlo reward (return) is its immediate reward plus the
    discounted reward of subsequent steps. The result is stored in
    `step.mc_return`.
    """
    trajectory = self.agent.trajectory
    g = 0.0
    for step in reversed(trajectory.steps):
      g = step.reward + self.gamma * g
      step.mc_return = g

  async def _close(self):
    """Clean up resources by closing the environment.

    Ensures proper cleanup of environment resources such as network
    connections, file handles, or external processes.
    """
    logging.debug("%s Closing environment.", self._debug_prefix)
    try:
      with self._env_op_span("env_close", None):
        _, wall_time = await self._run_with_timing(
            self.env.close, timeout=150.0
        )
      self.env_time["close_latency"] += wall_time
    except asyncio.TimeoutError:
      logging.error(
          "%s env.close() timed out after 150s — executor thread may be"
          " leaked. This will starve the thread pool over time.",
          self._debug_prefix,
      )
    finally:
      for k, v in self.env_time.items():
        logging.debug("%s k=%s v=%s", self._debug_prefix, k, v)
      for k, v in self.reward_time.items():
        logging.debug("%s k=%s v=%s", self._debug_prefix, k, v)
    logging.debug("%s Environment closed.", self._debug_prefix)
