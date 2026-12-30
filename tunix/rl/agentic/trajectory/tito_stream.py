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

"""Pure synchronous append-only TITO token-stream recorder."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses

import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.trajectory import router_replay_assembler
from tunix.rl.common import packing

IntLike = router_replay_assembler.IntLike
_validate_int_bound = router_replay_assembler.validate_int_bound

DEFAULT_FILTER_STATUSES: frozenset[agent_types.TrajectoryStatus] = frozenset({
    agent_types.TrajectoryStatus.MAX_CONTEXT_LIMIT_REACHED,
    agent_types.TrajectoryStatus.MAX_STEPS_REACHED,
    agent_types.TrajectoryStatus.TIMEOUT,
    agent_types.TrajectoryStatus.ENV_TIMEOUT,
})


@dataclasses.dataclass(frozen=True, kw_only=True)
class TurnPlan:
  """Exact sampler inputs derived from `TitoTokenStream` state.

  Attributes:
    turn_idx: 0-based turn index planned.
    prompt_token_ids: `None` on Turn 0 (caller tokenizes Turn 0), or 1D `int32`
      continuation token IDs on Turn `t > 0`.
    max_generation_steps: Remaining token budget after reserving
      `max_close_tokens`, or `None` when unbounded.
    routed_experts_prompt_start: Cumulative routed tokens already captured in
      prior turns.
    expected_prefill_delta: Number of newly prefilled tokens expected on this
      turn (`0` on untokenized Turn 0).
    stream_version: O(1) mutation epoch captured at planning time to reject
      stale plans without re-concatenating history.
  """

  turn_idx: int
  prompt_token_ids: np.ndarray | None
  max_generation_steps: int | None
  routed_experts_prompt_start: int
  expected_prefill_delta: int
  stream_version: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class CommittedTurn:
  """Per-turn artifacts returned by `TitoTokenStream.commit_turn()`."""

  turn_idx: int
  prompt_tokens: np.ndarray | None
  prompt_length: int | None
  assistant_tokens: np.ndarray
  assistant_masks: np.ndarray
  logprobs: np.ndarray | None
  topk_token_ids: np.ndarray | None
  topk_logprobs: np.ndarray | None
  policy_version: int | None
  routing: router_replay_assembler.CommittedTurnRouting | None


@dataclasses.dataclass(frozen=True, kw_only=True)
class TokenModeTensors:
  """Typed Token-mode RL tensors emitted by `TitoTokenStream.finalize()`."""

  prompt_tokens: np.ndarray | None
  prompt_length: int | None
  conversation_tokens: np.ndarray
  conversation_masks: np.ndarray
  assistant_turn_lengths: list[int]
  old_logprobs: np.ndarray | None
  old_topk_token_ids: np.ndarray | None
  old_topk_logprobs: np.ndarray | None
  routed_experts: np.ndarray | None
  policy_versions: list[int] | None
  masked_out: bool


@dataclasses.dataclass
class _StreamTurn:
  """Internal append-only turn record owned by `TitoTokenStream`."""

  sampled_len: int
  assistant_tokens: np.ndarray
  assistant_masks: np.ndarray
  logprobs: np.ndarray | None
  topk_token_ids: np.ndarray | None
  topk_logprobs: np.ndarray | None
  policy_version: int | None
  env_tokens: np.ndarray | None = None
  env_masks: np.ndarray | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PreparedAssistantPayload:
  n_sampled: int
  n_close: int
  last_sampled_token_id: int | None
  assistant_tokens: np.ndarray
  assistant_masks: np.ndarray
  step_logprobs: np.ndarray | None
  topk_token_ids: np.ndarray | None
  topk_logprobs: np.ndarray | None


def _concat_turns_topk(
    turns: Sequence[_StreamTurn],
    total_len: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Aligns per-turn top-k token IDs and logprobs to `conversation_tokens`."""
  first_k = next(
      (
          int(turn.topk_token_ids.shape[1])
          for turn in turns
          if turn.topk_token_ids is not None
      ),
      None,
  )
  if first_k is None:
    return None, None

  ids = np.zeros((total_len, first_k), dtype=np.int32)
  logps = np.full((total_len, first_k), -np.inf, dtype=np.float32)
  pos = 0
  for idx, turn in enumerate(turns):
    expected = (turn.sampled_len, first_k)
    if (
        turn.topk_token_ids is None
        or turn.topk_logprobs is None
        or turn.topk_token_ids.shape != expected
        or turn.topk_logprobs.shape != expected
    ):
      raise ValueError(
          f"Step {idx} missing or mismatched top-k logprobs; expected"
          f" {expected}."
      )
    ids[pos : pos + turn.sampled_len] = turn.topk_token_ids
    logps[pos : pos + turn.sampled_len] = turn.topk_logprobs
    pos += len(turn.assistant_tokens)
    if turn.env_tokens is not None:
      pos += len(turn.env_tokens)

  return ids, logps


def _step_to_stream_turn(idx: int, step: agent_types.Step) -> _StreamTurn:
  """Converts and validates one resumed `agent_types.Step` into `_StreamTurn`."""
  if step.assistant_tokens is None or step.assistant_masks is None:
    raise ValueError(
        f"Resumed step {idx} is missing assistant_tokens or assistant_masks."
    )
  asst_tokens = packing.as_token_ids(step.assistant_tokens)
  asst_mask = packing.as_token_ids(step.assistant_masks)
  if asst_tokens.size != asst_mask.size:
    raise ValueError(
        f"Resumed step {idx} assistant_masks length {asst_mask.size} != "
        f"assistant_tokens length {asst_tokens.size}."
    )
  logprobs: np.ndarray | None = None
  if step.logprobs is not None:
    logprobs = np.asarray(step.logprobs, dtype=np.float32)
    if logprobs.ndim != 1 or logprobs.size != asst_tokens.size:
      raise ValueError(
          f"Resumed step {idx} logprobs shape {logprobs.shape} != "
          f"({asst_tokens.size},)."
      )
  env_tokens: np.ndarray | None = None
  env_masks: np.ndarray | None = None
  if step.env_tokens is not None:
    if step.env_masks is None:
      raise ValueError(f"Resumed step {idx} has env_tokens without env_masks.")
    env_tokens = packing.as_token_ids(step.env_tokens)
    env_masks = packing.as_token_ids(step.env_masks)
    if env_tokens.size != env_masks.size:
      raise ValueError(
          f"Resumed step {idx} env_masks length {env_masks.size} != "
          f"env_tokens length {env_tokens.size}."
      )
    if np.any(env_masks != 0):
      raise ValueError(
          f"Resumed step {idx} env_masks must contain only zeros so"
          " environment/tool tokens do not receive policy-gradient loss."
      )
  elif step.env_masks is not None:
    raise ValueError(f"Resumed step {idx} has env_masks without env_tokens.")
  if not np.all((asst_mask == 0) | (asst_mask == 1)):
    raise ValueError(
        f"Resumed step {idx} assistant_masks must contain only 0/1 values."
    )
  sampled_len = int(np.count_nonzero(asst_mask))
  if not (asst_mask[:sampled_len].all() and not asst_mask[sampled_len:].any()):
    raise ValueError(
        f"Resumed step {idx} assistant_masks must be a contiguous prefix of"
        " 1s followed by 0s."
    )
  return _StreamTurn(
      sampled_len=sampled_len,
      assistant_tokens=asst_tokens,
      assistant_masks=asst_mask,
      logprobs=logprobs,
      topk_token_ids=None,
      topk_logprobs=None,
      policy_version=step.info.get("policy_version") if step.info else None,
      env_tokens=env_tokens,
      env_masks=env_masks,
  )


class TitoTokenStream:
  """Pure synchronous SSOT for TITO token continuity and RL tensor assembly.

  Owns an append-only list of committed turns and composes an orthogonal
  `RouterReplayAssembler` for MoE R3 delta stitching, avoiding mutable aliasing
  with caller-owned `agent_types.Trajectory` objects. Callers project returned
  `CommittedTurn` and `TokenModeTensors` values onto their own trajectory or
  wire representations.
  """

  def __init__(
      self,
      *,
      max_response_length: int | None = None,
      max_close_tokens: int = 0,
      overlong_filter: bool = True,
      filter_statuses: frozenset[agent_types.TrajectoryStatus] = (
          DEFAULT_FILTER_STATUSES
      ),
      routed_experts_encode_mode: packing.RoutedExpertsEncodeMode = "int16",
      routed_experts_num_experts: int | None = None,
  ) -> None:
    if max_response_length is not None:
      max_response_length = _validate_int_bound(
          max_response_length, name="max_response_length", min_value=1
      )
    max_close_tokens = _validate_int_bound(
        max_close_tokens, name="max_close_tokens", min_value=0
    )
    if not isinstance(overlong_filter, bool):
      raise TypeError(
          f"overlong_filter must be a bool, got {overlong_filter!r}."
      )

    self._max_response_length: int | None = max_response_length
    self._max_close_tokens: int = max_close_tokens
    self._overlong_filter: bool = overlong_filter
    self._filter_statuses: frozenset[agent_types.TrajectoryStatus] = frozenset(
        filter_statuses
    )
    self._routing = router_replay_assembler.RouterReplayAssembler(
        encode_mode=routed_experts_encode_mode,
        num_experts=routed_experts_num_experts,
    )
    self._prompt_tokens: np.ndarray | None = None
    self._prompt_length: int | None = None
    self._turns: list[_StreamTurn] = []
    self._response_token_count: int = 0
    self._last_sampled_token_id: int | None = None
    self._mutation_version: int = 0

  @property
  def num_turns(self) -> int:
    """Number of assistant turns committed so far."""
    return len(self._turns)

  @property
  def response_token_count(self) -> int:
    """Total recorded completion tokens (sampled + close + committed env)."""
    return self._response_token_count

  @property
  def last_sampled_token_id(self) -> int | None:
    """Final sampled token ID of the latest non-empty turn (pre-close)."""
    return self._last_sampled_token_id

  @property
  def prompt_tokens(self) -> np.ndarray | None:
    """Turn-0 echoed prompt token IDs (possibly left-padded), or `None`."""
    return self._prompt_tokens

  @property
  def prompt_length(self) -> int | None:
    """Unpadded length of Turn-0 prompt tokens, or `None`."""
    return self._prompt_length

  @property
  def routing(self) -> router_replay_assembler.RouterReplayAssembler:
    """Owned MoE Router Replay (R3) assembler for this episode."""
    return self._routing

  def seed_prefix(self, trajectory: agent_types.Trajectory) -> None:
    """Atomically validates and seeds inherited prompt and completed turns."""
    if self._turns or self._prompt_tokens is not None:
      raise ValueError("Cannot seed_prefix on a non-empty TitoTokenStream.")
    prompt_arr = packing.as_token_ids(trajectory.prompt_tokens)
    if trajectory.prompt_length is not None:
      prompt_len = _validate_int_bound(
          trajectory.prompt_length, name="prompt_length", min_value=1
      )
    else:
      prompt_len = int(prompt_arr.size)
    if prompt_len <= 0 or prompt_len > int(prompt_arr.size):
      raise ValueError(
          f"Resumed trajectory prompt_length ({prompt_len}) must satisfy"
          f" 0 < prompt_length <= len(prompt_tokens) ({prompt_arr.size})."
      )
    turns: list[_StreamTurn] = []
    response_count = 0
    last_sampled: int | None = None
    for idx, step in enumerate(trajectory.steps):
      turn = _step_to_stream_turn(idx, step)
      turns.append(turn)
      response_count += int(turn.assistant_tokens.size)
      if turn.env_tokens is not None:
        response_count += int(turn.env_tokens.size)
      if turn.sampled_len > 0:
        last_sampled = int(turn.assistant_tokens[turn.sampled_len - 1])
    # Validate and seed routing before committing stream state so errors never
    # leave a partially mutated stream behind.
    self._routing.seed_prefix(
        trajectory.prompt_routed_experts, trajectory.steps
    )
    self._prompt_tokens = prompt_arr
    self._prompt_length = prompt_len
    self._turns = turns
    self._response_token_count = response_count
    self._last_sampled_token_id = last_sampled
    self._mutation_version += 1

  def remaining_generation_budget(self, extra_tokens: int = 0) -> int | None:
    """Returns remaining token budget for next turn after reserving close tokens."""
    extra_int = _validate_int_bound(
        extra_tokens, name="extra_tokens", min_value=0
    )
    if self._max_response_length is None:
      return None
    return max(
        0,
        self._max_response_length
        - self._response_token_count
        - extra_int
        - self._max_close_tokens,
    )

  def should_mask_out(self, status: agent_types.TrajectoryStatus) -> bool:
    """Whether `overlong_filter` zeroes training masks for `status`."""
    return self._overlong_filter and status in self._filter_statuses

  def build_prompt_tokens(self) -> np.ndarray:
    """Builds exact continuation prompt IDs from recorded Turn-0 + turns."""
    if self._prompt_tokens is None or self._prompt_length is None:
      raise ValueError(
          "Cannot build continuation prompt tokens before Turn 0 is committed."
      )
    segments: list[np.ndarray] = [
        packing.unpad_prompt(self._prompt_tokens, self._prompt_length)
    ]
    for turn in self._turns:
      segments.append(turn.assistant_tokens)
      if turn.env_tokens is not None:
        segments.append(turn.env_tokens)
    return np.concatenate(segments, axis=0)

  def plan_turn(self) -> TurnPlan:
    """Plans exact token, budget, and R3 inputs for the next turn."""
    turn_idx = len(self._turns)
    if turn_idx == 0:
      prompt_ids = None
      routed_start = 0
      prefill_delta = 0
    else:
      prompt_ids = self.build_prompt_tokens()
      routed_start = self._routing.cumulative_routed_tokens
      prefill_delta = self._routing.expected_prefill_delta(int(prompt_ids.size))

    remaining = self.remaining_generation_budget()
    if remaining is not None and remaining <= 0:
      raise ValueError(
          f"Response token budget exhausted (used={self._response_token_count},"
          f" max_close_tokens={self._max_close_tokens},"
          f" max_response_length={self._max_response_length})."
      )
    return TurnPlan(
        turn_idx=turn_idx,
        prompt_token_ids=prompt_ids,
        max_generation_steps=remaining,
        routed_experts_prompt_start=routed_start,
        expected_prefill_delta=prefill_delta,
        stream_version=self._mutation_version,
    )

  def _validate_plan_freshness(self, plan: TurnPlan) -> None:
    """O(1) staleness check ensuring stream state did not change since plan."""
    if plan.turn_idx != len(self._turns):
      raise ValueError(
          f"Stale TurnPlan: expected turn_idx={len(self._turns)}, got"
          f" {plan.turn_idx}."
      )
    if plan.stream_version != self._mutation_version:
      raise ValueError(
          "Stale TurnPlan: stream was mutated after plan_turn() was called."
      )

  def validate_turn_echo(
      self,
      *,
      plan: TurnPlan,
      echoed_prompt_tokens: np.ndarray,
      echoed_prompt_length: int,
      has_routed_experts: bool,
      routed_token_count: int | None = None,
      sampled_token_count: int | None = None,
  ) -> np.ndarray:
    """Validates prompt echo, R3 presence, and optional raw R3 bounds."""
    self._validate_plan_freshness(plan)
    echo_arr = packing.as_token_ids(echoed_prompt_tokens)
    prompt_len = _validate_int_bound(
        echoed_prompt_length, name="echoed_prompt_length", min_value=0
    )
    if prompt_len > echo_arr.size:
      raise ValueError(
          f"echoed_prompt_length ({prompt_len}) exceeds echoed_prompt_tokens"
          f" length ({echo_arr.size})."
      )
    if plan.turn_idx == 0 and prompt_len == 0:
      raise ValueError("Turn 0 echoed_prompt_length must be positive, got 0.")
    if plan.turn_idx > 0:
      assert plan.prompt_token_ids is not None
      unpadded_echo = packing.unpad_prompt(echo_arr, prompt_len)
      if not np.array_equal(unpadded_echo, plan.prompt_token_ids):
        raise ValueError(
            f"Turn {plan.turn_idx} prompt echoed by model_call"
            f" (len {unpadded_echo.size}) differs from recorded history"
            f" (len {plan.prompt_token_ids.size}); check that model_call"
            " honors prompt_token_ids."
        )

    self._routing.validate_presence(has_routed_experts=has_routed_experts)
    if has_routed_experts and (routed_token_count is None) != (
        sampled_token_count is None
    ):
      raise ValueError(
          "routed_token_count and sampled_token_count must be provided"
          " together."
      )
    if has_routed_experts and routed_token_count is not None:
      assert sampled_token_count is not None
      self._routing.validate_tracked_bounds(
          turn_idx=plan.turn_idx,
          echoed_prompt_length=prompt_len,
          raw_routed_len=routed_token_count,
          n_sampled=sampled_token_count,
      )
    return echo_arr

  def _validate_step_topk(
      self,
      turn_idx: int,
      n_sampled: int,
      topk_token_ids: np.ndarray | None,
      topk_logprobs: np.ndarray | None,
  ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validates paired 2D `(n_sampled, k)` top-k arrays for a turn."""
    if (topk_token_ids is None) != (topk_logprobs is None):
      raise ValueError(
          f"Step {turn_idx} has incomplete top-k logprobs: both"
          " topk_token_ids and topk_logprobs must be provided together."
      )
    if topk_token_ids is None or topk_logprobs is None:
      return None, None
    topk_ids_arr = np.asarray(topk_token_ids)
    topk_lps_arr = np.asarray(topk_logprobs)
    if (
        topk_ids_arr.ndim != 2
        or topk_lps_arr.ndim != 2
        or topk_ids_arr.shape != topk_lps_arr.shape
        or topk_ids_arr.shape[0] != n_sampled
    ):
      raise ValueError(
          f"Step {turn_idx} mismatched top-k logprobs shapes:"
          f" ids={topk_ids_arr.shape}, logprobs={topk_lps_arr.shape},"
          f" expected ({n_sampled}, k)."
      )
    return topk_ids_arr, topk_lps_arr

  def _prepare_assistant_payload(
      self,
      *,
      plan: TurnPlan,
      sampled_token_ids: np.ndarray,
      missing_close_token_ids: np.ndarray,
      sampled_logprobs: np.ndarray | None,
      topk_token_ids: np.ndarray | None,
      topk_logprobs: np.ndarray | None,
  ) -> _PreparedAssistantPayload:
    """Validates and normalizes assistant tokens, masks, logprobs, and top-k."""
    sampled = packing.as_token_ids(sampled_token_ids)
    missing_close = packing.as_token_ids(missing_close_token_ids)
    n_sampled, n_close = int(sampled.size), int(missing_close.size)
    if (
        plan.max_generation_steps is not None
        and n_sampled > plan.max_generation_steps
    ):
      raise ValueError(
          f"Turn {plan.turn_idx} sampled {n_sampled} tokens, exceeding planned"
          f" max_generation_steps ({plan.max_generation_steps})."
      )
    if n_close > self._max_close_tokens:
      raise ValueError(
          f"missing_close_token_ids length ({n_close}) exceeds configured"
          f" max_close_tokens ({self._max_close_tokens})."
      )
    if n_close > 0:
      assistant_tokens = np.concatenate([sampled, missing_close], axis=0)
      assistant_masks = np.concatenate(
          [
              np.ones(n_sampled, dtype=np.int32),
              np.zeros(n_close, dtype=np.int32),
          ],
          axis=0,
      )
    else:
      assistant_tokens = sampled
      assistant_masks = np.ones(n_sampled, dtype=np.int32)

    step_logprobs: np.ndarray | None = None
    if sampled_logprobs is not None:
      logps_arr = np.asarray(sampled_logprobs)
      if logps_arr.ndim != 1 or logps_arr.shape[0] != n_sampled:
        raise ValueError(
            f"sampled_logprobs shape {logps_arr.shape} does not match"
            f" sampled_token_ids length ({n_sampled},)."
        )
      step_logprobs = (
          np.concatenate([logps_arr, np.zeros(n_close, dtype=np.float32)])
          if n_close > 0
          else logps_arr
      )

    topk_ids_arr, topk_lps_arr = self._validate_step_topk(
        plan.turn_idx, n_sampled, topk_token_ids, topk_logprobs
    )
    return _PreparedAssistantPayload(
        n_sampled=n_sampled,
        n_close=n_close,
        last_sampled_token_id=int(sampled[-1]) if n_sampled > 0 else None,
        assistant_tokens=assistant_tokens,
        assistant_masks=assistant_masks,
        step_logprobs=step_logprobs,
        topk_token_ids=topk_ids_arr,
        topk_logprobs=topk_lps_arr,
    )

  def commit_turn(
      self,
      *,
      plan: TurnPlan,
      echoed_prompt_tokens: np.ndarray,
      echoed_prompt_length: int,
      sampled_token_ids: np.ndarray,
      missing_close_token_ids: np.ndarray,
      sampled_logprobs: np.ndarray | None,
      topk_token_ids: np.ndarray | None = None,
      topk_logprobs: np.ndarray | None = None,
      encoded_routing: router_replay_assembler.EncodedTurnRouting | None = None,
      policy_version: int | None = None,
  ) -> CommittedTurn:
    """Atomically validates and appends one tracked turn to the stream."""
    echo_arr = self.validate_turn_echo(
        plan=plan,
        echoed_prompt_tokens=echoed_prompt_tokens,
        echoed_prompt_length=echoed_prompt_length,
        has_routed_experts=encoded_routing is not None,
    )
    payload = self._prepare_assistant_payload(
        plan=plan,
        sampled_token_ids=sampled_token_ids,
        missing_close_token_ids=missing_close_token_ids,
        sampled_logprobs=sampled_logprobs,
        topk_token_ids=topk_token_ids,
        topk_logprobs=topk_logprobs,
    )
    # All stream validation passed; commit routing atomically before updating
    # token stream fields (infallible assignments).
    committed_routing = self._routing.commit_tracked_turn(
        turn_idx=plan.turn_idx,
        echoed_prompt_length=int(echoed_prompt_length),
        n_sampled=payload.n_sampled,
        n_close=payload.n_close,
        encoded_routing=encoded_routing,
    )
    prompt_tokens_out: np.ndarray | None = None
    prompt_length_out: int | None = None
    if plan.turn_idx == 0:
      self._prompt_tokens = echo_arr
      self._prompt_length = int(echoed_prompt_length)
      prompt_tokens_out = echo_arr
      prompt_length_out = int(echoed_prompt_length)

    self._turns.append(
        _StreamTurn(
            sampled_len=payload.n_sampled,
            assistant_tokens=payload.assistant_tokens,
            assistant_masks=payload.assistant_masks,
            logprobs=payload.step_logprobs,
            topk_token_ids=payload.topk_token_ids,
            topk_logprobs=payload.topk_logprobs,
            policy_version=policy_version,
        )
    )
    self._response_token_count += payload.n_sampled + payload.n_close
    if payload.last_sampled_token_id is not None:
      self._last_sampled_token_id = payload.last_sampled_token_id
    self._mutation_version += 1

    return CommittedTurn(
        turn_idx=plan.turn_idx,
        prompt_tokens=prompt_tokens_out,
        prompt_length=prompt_length_out,
        assistant_tokens=payload.assistant_tokens,
        assistant_masks=payload.assistant_masks,
        logprobs=payload.step_logprobs,
        topk_token_ids=payload.topk_token_ids,
        topk_logprobs=payload.topk_logprobs,
        policy_version=policy_version,
        routing=committed_routing,
    )

  def commit_env_tokens(
      self,
      env_tokens: np.ndarray,
      env_masks: np.ndarray,
  ) -> bool:
    """Eagerly commits environment tokens onto the latest turn if budget fits.

    Args:
      env_tokens: 1D array of environment/tool observation token IDs.
      env_masks: 1D array of all-zero loss masks aligned with `env_tokens`.

    Returns:
      `True` if the environment tokens fit within the response budget and were
      committed; `False` (without mutating state) if appending them would leave
      no room for at least one sampled token plus `max_close_tokens`.

    Raises:
      ValueError: If called before Turn 0, if the latest turn already has
        `env_tokens`, if lengths differ, or if `env_masks` contains non-zero
        values.
    """
    if not self._turns:
      raise ValueError("Cannot commit env_tokens before Turn 0 is committed.")
    last_turn = self._turns[-1]
    if last_turn.env_tokens is not None:
      raise ValueError("Latest turn already has env_tokens committed.")
    tokens = packing.as_token_ids(env_tokens)
    masks = packing.as_token_ids(env_masks)
    if tokens.size != masks.size:
      raise ValueError(
          f"env_tokens length ({tokens.size}) does not match env_masks length"
          f" ({masks.size})."
      )
    if np.any(masks != 0):
      raise ValueError(
          "env_masks must contain only zeros so environment/tool tokens do"
          " not receive policy-gradient loss."
      )
    remaining = self.remaining_generation_budget(int(tokens.size))
    if remaining is not None and remaining <= 0:
      return False
    last_turn.env_tokens = tokens
    last_turn.env_masks = masks
    self._routing.attach_env_tokens(int(tokens.size))
    self._response_token_count += int(tokens.size)
    self._mutation_version += 1
    return True

  def commit_env_and_turn(
      self,
      *,
      env_tokens: np.ndarray,
      env_masks: np.ndarray,
      echoed_prompt_tokens: np.ndarray,
      echoed_prompt_length: int,
      sampled_token_ids: np.ndarray,
      missing_close_token_ids: np.ndarray,
      sampled_logprobs: np.ndarray | None,
      topk_token_ids: np.ndarray | None = None,
      topk_logprobs: np.ndarray | None = None,
      encoded_routing: router_replay_assembler.EncodedTurnRouting | None = None,
      policy_version: int | None = None,
  ) -> CommittedTurn:
    """Atomically commits env tokens and next turn, rolling back on error."""
    saved_count = self._response_token_count
    saved_version = self._mutation_version
    if not self.commit_env_tokens(env_tokens, env_masks):
      raise ValueError(
          f"Response budget exhausted during Turn {len(self._turns)} commit."
      )
    try:
      return self.commit_turn(
          plan=self.plan_turn(),
          echoed_prompt_tokens=echoed_prompt_tokens,
          echoed_prompt_length=echoed_prompt_length,
          sampled_token_ids=sampled_token_ids,
          missing_close_token_ids=missing_close_token_ids,
          sampled_logprobs=sampled_logprobs,
          topk_token_ids=topk_token_ids,
          topk_logprobs=topk_logprobs,
          encoded_routing=encoded_routing,
          policy_version=policy_version,
      )
    except BaseException:
      last_turn = self._turns[-1]
      last_turn.env_tokens = None
      last_turn.env_masks = None
      self._routing.detach_env_tokens()
      self._response_token_count = saved_count
      self._mutation_version = saved_version
      raise

  def finalize(
      self,
      *,
      status: agent_types.TrajectoryStatus,
  ) -> TokenModeTensors:
    """Finalizes terminal routing, applies overlong filter, and flattens."""
    masked_out = self.should_mask_out(status)
    tokens_parts: list[np.ndarray] = []
    masks_parts: list[np.ndarray] = []
    logprobs_parts: list[np.ndarray] = []
    for turn in self._turns:
      if turn.assistant_tokens.size > 0:
        tokens_parts.append(turn.assistant_tokens)
        masks_parts.append(turn.assistant_masks)
        logprobs_parts.append(
            turn.logprobs
            if turn.logprobs is not None
            else np.zeros(turn.assistant_tokens.size, dtype=np.float32)
        )
      if turn.env_tokens is not None and turn.env_tokens.size > 0:
        assert turn.env_masks is not None
        tokens_parts.append(turn.env_tokens)
        masks_parts.append(turn.env_masks)
        logprobs_parts.append(np.zeros(turn.env_tokens.size, dtype=np.float32))

    conversation_tokens = (
        np.concatenate(tokens_parts, axis=0)
        if tokens_parts
        else np.array([], dtype=np.int32)
    )
    raw_masks = (
        np.concatenate(masks_parts, axis=0)
        if masks_parts
        else np.array([], dtype=np.int32)
    )
    conversation_masks = np.zeros_like(raw_masks) if masked_out else raw_masks
    old_logprobs = (
        np.concatenate(logprobs_parts, axis=0) if logprobs_parts else None
    )
    old_topk_ids, old_topk_logps = _concat_turns_topk(
        self._turns, int(conversation_tokens.size)
    )
    routed_experts = self._routing.assemble()
    policy_versions = [
        turn.policy_version
        for turn in self._turns
        if turn.policy_version is not None
    ]
    return TokenModeTensors(
        prompt_tokens=self._prompt_tokens,
        prompt_length=self._prompt_length,
        conversation_tokens=conversation_tokens,
        conversation_masks=conversation_masks,
        assistant_turn_lengths=[turn.sampled_len for turn in self._turns],
        old_logprobs=old_logprobs,
        old_topk_token_ids=old_topk_ids,
        old_topk_logprobs=old_topk_logps,
        routed_experts=routed_experts,
        policy_versions=policy_versions or None,
        masked_out=masked_out,
    )
