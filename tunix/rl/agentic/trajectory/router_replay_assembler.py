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

"""Pure synchronous MoE Router Replay (R3) wire-encoding and stitching assembler."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses

from absl import logging
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.common import packing

IntLike = int | np.integer


def validate_int_bound(value: IntLike, *, name: str, min_value: int) -> int:
  """Validates `value` is a non-bool integer >= `min_value` and returns `int`."""
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, np.integer))
      or value < min_value
  ):
    bound = "positive" if min_value == 1 else "non-negative"
    raise ValueError(f"{name} must be a {bound} int, got {value!r}.")
  return int(value)


def encode_turn_routed_experts(
    routed: np.ndarray,
    encode_mode: packing.RoutedExpertsEncodeMode,
    num_experts: int | None,
    ep_enc: packing.RoutedExpertsWireEncoding | None,
    prompt_routed: np.ndarray | None,
    step_routed_pairs: Sequence[tuple[np.ndarray | None, np.ndarray | None]],
) -> tuple[
    np.ndarray,
    packing.RoutedExpertsWireEncoding | None,
    np.ndarray | None,
    list[tuple[np.ndarray | None, np.ndarray | None]] | None,
]:
  """Pure worker-thread helper that encodes one turn's `routed_experts`.

  Widens raw model output (including raw 0-based `uint8` arrays emitted by vLLM
  when `num_experts <= 256`, which must never be passed as `uint8` wire bytes)
  to `int16` before encoding, without mutating assembler state.

  Args:
    routed: Unbatched `(T, L, K)` raw expert IDs for this turn.
    encode_mode: Wire mode (`"auto"`, `"uint8"`, `"uint10"`, or `"int16"`).
    num_experts: Optional total expert count per MoE layer.
    ep_enc: Active episode wire tier from prior turns, or `None` on Turn 0.
    prompt_routed: Existing encoded `prompt_routed_experts`, if any.
    step_routed_pairs: Existing `(assistant, env)` routing for prior turns.

  Returns:
    `(encoded_turn, new_ep_enc, new_prompt, new_steps)` where `new_prompt` and
    `new_steps` are non-`None` only when this turn promoted `ep_enc`.
  """
  raw = np.asarray(routed)
  if raw.dtype.kind not in ("i", "u"):
    raise ValueError(
        f"routed_experts must have an integer dtype, got {raw.dtype}."
    )
  if (
      raw.size
      and (raw.dtype.itemsize > 2 or raw.dtype == np.uint16)
      and not (-32768 <= int(raw.min()) <= int(raw.max()) <= 32767)
  ):
    raise ValueError("routed_experts values exceed int16 range.")
  raw_i16 = np.asarray(raw, dtype=np.int16)
  if encode_mode == "auto" and num_experts is None and ep_enc != "int16":
    logging.log_first_n(
        logging.WARNING,
        "Encoding routed_experts with routed_experts_encode_mode='auto'"
        " and routed_experts_num_experts=None. For MoE models with >255"
        " experts, set routed_experts_num_experts (or"
        " routed_experts_encode_mode='uint10') to avoid re-encoding"
        " earlier turns on mid-episode tier promotion and tier mismatches"
        " across trajectories in a batch.",
        1,
    )
  effective_mode: packing.RoutedExpertsEncodeMode = (
      "int16" if ep_enc == "int16" else encode_mode
  )
  encoded = packing.encode_routed_experts(
      raw_i16, mode=effective_mode, num_experts=num_experts, batched=False
  )
  turn_enc = packing.routed_experts_encoding(encoded, batched=False)
  if ep_enc is None or ep_enc == turn_enc:
    return encoded, turn_enc, None, None
  if packing.widest_routed_encoding((ep_enc, turn_enc)) == ep_enc:
    return (
        packing.encode_routed_experts(raw_i16, mode=ep_enc, batched=False),
        ep_enc,
        None,
        None,
    )
  # Rare safety-net branch when `mode="auto"` and `num_experts=None` hits a
  # wider expert ID mid-episode: re-encode prior slices purely here.
  new_prompt = packing.encode_routed_experts(
      prompt_routed, mode=turn_enc, batched=False
  )
  new_steps = [
      (
          packing.encode_routed_experts(asst_r, mode=turn_enc, batched=False),
          packing.encode_routed_experts(env_r, mode=turn_enc, batched=False),
      )
      for asst_r, env_r in step_routed_pairs
  ]
  return encoded, turn_enc, new_prompt, new_steps


def _validate_routed_experts_presence(
    turn_idx: int,
    *,
    has_routed_experts: bool,
    prev_has_routed_experts: bool,
) -> None:
  """Verifies that `routed_experts` presence is consistent across turns."""
  if turn_idx <= 0 or has_routed_experts == prev_has_routed_experts:
    return
  if prev_has_routed_experts:
    raise ValueError(
        "model_call returned no routed_experts at turn"
        f" {turn_idx} after earlier turns did."
    )
  raise ValueError(
      "model_call first returned routed_experts at turn"
      f" {turn_idx}; earlier turns and the prompt have no routing."
  )


def pad_unset_rows(count: int, sample_arr: np.ndarray) -> np.ndarray:
  """Creates `count` unset routing rows matching `sample_arr`'s wire format."""
  # Compact `+1`-shifted `uint8` and `uint10` encodings both store
  # `UNSET_ROUTED_EXPERT` (`-1`) as all-zero bytes, avoiding bit-packing on the
  # event loop during terminal padding.
  pad_shape = (count,) + sample_arr.shape[1:]
  if sample_arr.dtype == np.uint8:
    return np.zeros(pad_shape, dtype=np.uint8)
  return np.full(
      pad_shape, agent_types.UNSET_ROUTED_EXPERT, dtype=sample_arr.dtype
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class EncodedTurnRouting:
  """Pure off-loop output of `encode_turn_routed_experts` (no mutation)."""

  encoded_turn: np.ndarray
  new_ep_enc: packing.RoutedExpertsWireEncoding | None
  promoted_prompt: np.ndarray | None
  promoted_steps: list[tuple[np.ndarray | None, np.ndarray | None]] | None


@dataclasses.dataclass(frozen=True, kw_only=True)
class CommittedTurnRouting:
  """Committed per-turn R3 slices returned by `RouterReplayAssembler`."""

  prefill_record: tuple[np.ndarray, int, int]
  prompt_routed_experts: np.ndarray | None
  prev_assistant_routed_experts: np.ndarray | None
  prev_env_routed_experts: np.ndarray | None
  cur_assistant_routed_experts: np.ndarray
  promoted: bool


@dataclasses.dataclass
class _RoutingTurn:
  """Internal append-only routing state owned by `RouterReplayAssembler`."""

  asst_token_len: int | None
  env_token_len: int | None = None
  asst_routed: np.ndarray | None = None
  env_routed: np.ndarray | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ValidatedRoutingBounds:
  expected_prefill: int
  needed_asst: int
  needed_env: int


def _routing_turn_from_step(step: agent_types.Step) -> _RoutingTurn:
  """Converts one resumed `agent_types.Step` into a `_RoutingTurn`."""
  asst_r = (
      np.asarray(step.assistant_routed_experts)
      if step.assistant_routed_experts is not None
      else None
  )
  env_r = (
      np.asarray(step.env_routed_experts)
      if step.env_routed_experts is not None
      else None
  )
  return _RoutingTurn(
      asst_token_len=(
          len(step.assistant_tokens)
          if step.assistant_tokens is not None
          else None
      ),
      env_token_len=(
          len(step.env_tokens) if step.env_tokens is not None else None
      ),
      asst_routed=asst_r,
      env_routed=env_r,
  )


class RouterReplayAssembler:
  """Pure synchronous per-episode MoE Router Replay (R3) assembler.

  Owns all per-episode routing buffers, wire-tier state (`auto`/`uint8`/
  `uint10`/`int16`), cumulative routed token offsets, multi-turn delta
  stitching, terminal unset padding, and final concatenation. Shared by both
  TITO-tracked token streams and untracked rollout loops without aliasing
  external `Trajectory` objects.
  """

  def __init__(
      self,
      *,
      encode_mode: packing.RoutedExpertsEncodeMode = "int16",
      num_experts: int | None = None,
  ) -> None:
    packing.validate_routed_experts_encode_config(encode_mode, num_experts)
    self._encode_mode: packing.RoutedExpertsEncodeMode = encode_mode
    self._num_experts: int | None = num_experts
    self._episode_encoding: packing.RoutedExpertsWireEncoding | None = None
    self._has_routed_experts: bool = False
    self._cumulative_routed_tokens: int = 0
    self._prompt_len: int = 0
    self._prompt_routed: np.ndarray | None = None
    self._turns: list[_RoutingTurn] = []

  @property
  def is_active(self) -> bool:
    """Whether routed_experts capture is active for this episode."""
    return self._has_routed_experts

  @property
  def num_turns(self) -> int:
    """Number of committed turns."""
    return len(self._turns)

  @property
  def cumulative_routed_tokens(self) -> int:
    """Total routed tokens captured so far (`routed_experts_prompt_start`)."""
    return self._cumulative_routed_tokens

  @property
  def episode_encoding(self) -> packing.RoutedExpertsWireEncoding | None:
    """Active wire encoding tier (`uint8`, `uint10`, or `int16`), or `None`."""
    return self._episode_encoding

  @property
  def prompt_routed_experts(self) -> np.ndarray | None:
    """Turn-0 prompt routing array, or `None` when inactive."""
    return self._prompt_routed

  @property
  def step_routings(
      self,
  ) -> tuple[tuple[np.ndarray | None, np.ndarray | None], ...]:
    """Read-only `(assistant_routed, env_routed)` pairs per committed turn."""
    return tuple((t.asst_routed, t.env_routed) for t in self._turns)

  def seed_prefix(
      self,
      prompt_routed: np.ndarray | None,
      steps: Sequence[agent_types.Step],
  ) -> None:
    """Seeds inherited prefix routing from a resumed `agent_types.Trajectory`."""
    if self._turns:
      raise ValueError(
          "Cannot seed_prefix on a non-empty RouterReplayAssembler."
      )
    if prompt_routed is not None:
      prompt_arr = np.asarray(prompt_routed)
      self._has_routed_experts = True
      self._prompt_routed = prompt_arr
      self._prompt_len = len(prompt_arr)
      self._episode_encoding = packing.routed_experts_encoding(
          prompt_arr, batched=False
      )
    self._turns = [_routing_turn_from_step(step) for step in steps]
    self._cumulative_routed_tokens = self._prompt_len + sum(
        (0 if turn.asst_routed is None else len(turn.asst_routed))
        + (0 if turn.env_routed is None else len(turn.env_routed))
        for turn in self._turns
    )

  def validate_presence(self, *, has_routed_experts: bool) -> None:
    """Validates R3 presence consistency before off-loop encoding."""
    _validate_routed_experts_presence(
        len(self._turns),
        has_routed_experts=has_routed_experts,
        prev_has_routed_experts=self._has_routed_experts,
    )

  def expected_prefill_delta(self, prompt_len: int) -> int:
    """Computes newly prefilled token count for a continuation prompt."""
    prompt_len_int = validate_int_bound(
        prompt_len, name="prompt_len", min_value=0
    )
    delta = prompt_len_int - self._cumulative_routed_tokens
    if delta < 0:
      raise ValueError(
          f"Cumulative routed tokens ({self._cumulative_routed_tokens}) exceeds"
          f" planned prompt length ({prompt_len_int})."
      )
    return delta

  def encode_pure(self, raw_routed: np.ndarray) -> EncodedTurnRouting:
    """Encodes one turn's raw `routed_experts` off-loop without mutating."""
    step_pairs = [(t.asst_routed, t.env_routed) for t in self._turns]
    encoded_turn, new_ep_enc, promoted_prompt, promoted_steps = (
        encode_turn_routed_experts(
            raw_routed,
            self._encode_mode,
            self._num_experts,
            self._episode_encoding,
            self._prompt_routed,
            step_pairs,
        )
    )
    return EncodedTurnRouting(
        encoded_turn=encoded_turn,
        new_ep_enc=new_ep_enc,
        promoted_prompt=promoted_prompt,
        promoted_steps=promoted_steps,
    )

  def _prev_needed_asst(self) -> int:
    """Returns unrouted trailing assistant tokens on the previous turn."""
    prev_idx = len(self._turns) - 1
    prev_turn = self._turns[prev_idx]
    if prev_turn.asst_token_len is None:
      return 0
    if prev_turn.asst_routed is None:
      raise ValueError(
          f"Step {prev_idx} is missing assistant_routed_experts while"
          " routed_experts is active."
      )
    needed_asst = prev_turn.asst_token_len - len(prev_turn.asst_routed)
    if needed_asst < 0:
      raise ValueError(
          f"Step {prev_idx} assistant_routed_experts length"
          f" ({len(prev_turn.asst_routed)}) exceeds assistant_tokens length"
          f" ({prev_turn.asst_token_len})."
      )
    return needed_asst

  def _validate_tracked_bounds_impl(
      self,
      *,
      turn_idx: int,
      echoed_prompt_length: int,
      routed_len: int,
      n_sampled: int,
  ) -> _ValidatedRoutingBounds:
    """Checks Turn-0 or continuation delta R3 row-count bounds."""
    if turn_idx == 0:
      expected_prefill = echoed_prompt_length
      if routed_len < expected_prefill:
        raise ValueError(
            f"Turn 0 routed_experts length ({routed_len}) is smaller than"
            f" prompt length ({expected_prefill})."
        )
      max_expected = expected_prefill + n_sampled
      if routed_len > max_expected:
        raise ValueError(
            f"Turn 0 routed_experts length ({routed_len}) exceeds prompt +"
            f" sampled length ({max_expected})."
        )
      return _ValidatedRoutingBounds(
          expected_prefill=expected_prefill, needed_asst=0, needed_env=0
      )

    prev_idx = turn_idx - 1
    prev_turn = self._turns[prev_idx]
    needed_asst = self._prev_needed_asst()
    needed_env = (
        prev_turn.env_token_len if prev_turn.env_token_len is not None else 0
    )
    expected_prefill = echoed_prompt_length - self._cumulative_routed_tokens
    if expected_prefill != needed_asst + needed_env:
      raise ValueError(
          f"Turn {turn_idx} expected prefill delta ({expected_prefill}) does"
          f" not match unrouted assistant ({needed_asst}) + env ({needed_env})."
      )
    if routed_len < needed_asst:
      raise ValueError(
          f"Insufficient delta_routed length {routed_len} to stitch"
          f" {needed_asst} trailing assistant tokens at step {prev_idx}."
      )
    if routed_len < expected_prefill:
      captured_env = max(0, routed_len - needed_asst)
      raise ValueError(
          f"Mismatch between captured env_routed_experts length {captured_env}"
          f" and env_tokens length {needed_env} at step {prev_idx}."
      )
    max_expected = expected_prefill + n_sampled
    if routed_len > max_expected:
      raise ValueError(
          f"Turn {turn_idx} routed_experts length ({routed_len}) exceeds"
          f" prefill delta + sampled length ({max_expected})."
      )
    return _ValidatedRoutingBounds(
        expected_prefill=expected_prefill,
        needed_asst=needed_asst,
        needed_env=needed_env,
    )

  def validate_tracked_bounds(
      self,
      *,
      turn_idx: int,
      echoed_prompt_length: int,
      raw_routed_len: int,
      n_sampled: int,
  ) -> None:
    """Fail-fast O(1) bounds check on raw `routed.shape[0]` before encoding."""
    if turn_idx != len(self._turns):
      raise ValueError(
          f"Stale turn_idx={turn_idx}; assembler currently has"
          f" {len(self._turns)} committed turn(s)."
      )
    self.validate_presence(has_routed_experts=True)
    self._validate_tracked_bounds_impl(
        turn_idx=turn_idx,
        echoed_prompt_length=validate_int_bound(
            echoed_prompt_length, name="echoed_prompt_length", min_value=0
        ),
        routed_len=validate_int_bound(
            raw_routed_len, name="raw_routed_len", min_value=0
        ),
        n_sampled=validate_int_bound(n_sampled, name="n_sampled", min_value=0),
    )

  def _validate_encoded_tier(self, encoded_routing: EncodedTurnRouting) -> None:
    """Verifies `encoded_routing` matches active episode tier or promotion."""
    turn_idx = len(self._turns)
    if encoded_routing.promoted_steps is not None:
      if len(encoded_routing.promoted_steps) != turn_idx:
        raise ValueError(
            "Stale EncodedTurnRouting: promoted_steps length"
            f" {len(encoded_routing.promoted_steps)} != turn_idx {turn_idx}."
        )
    elif (
        self._episode_encoding is not None
        and encoded_routing.new_ep_enc != self._episode_encoding
    ):
      raise ValueError(
          f"EncodedTurnRouting wire tier {encoded_routing.new_ep_enc!r} does"
          " not match active episode tier"
          f" {self._episode_encoding!r} without promotion."
      )

  def _apply_tier_promotion(self, encoded_routing: EncodedTurnRouting) -> bool:
    """Replaces stored slices with pre-computed promoted slices if needed."""
    self._episode_encoding = encoded_routing.new_ep_enc
    if encoded_routing.promoted_steps is None:
      return False
    self._prompt_routed = encoded_routing.promoted_prompt
    for turn_obj, (asst_r, env_r) in zip(
        self._turns, encoded_routing.promoted_steps, strict=True
    ):
      turn_obj.asst_routed = asst_r
      turn_obj.env_routed = env_r
    return True

  def commit_tracked_turn(
      self,
      *,
      turn_idx: int,
      echoed_prompt_length: int,
      n_sampled: int,
      n_close: int,
      encoded_routing: EncodedTurnRouting | None,
  ) -> CommittedTurnRouting | None:
    """Atomically validates and commits one tracked turn's routing."""
    if turn_idx != len(self._turns):
      raise ValueError(
          f"Stale turn_idx={turn_idx}; assembler currently has"
          f" {len(self._turns)} committed turn(s)."
      )
    prompt_len = validate_int_bound(
        echoed_prompt_length, name="echoed_prompt_length", min_value=0
    )
    sampled_int = validate_int_bound(n_sampled, name="n_sampled", min_value=0)
    close_int = validate_int_bound(n_close, name="n_close", min_value=0)
    n_asst_tokens = sampled_int + close_int
    self.validate_presence(has_routed_experts=encoded_routing is not None)
    if encoded_routing is None:
      if turn_idx == 0:
        self._prompt_len = prompt_len
      self._turns.append(_RoutingTurn(asst_token_len=n_asst_tokens))
      return None

    self._validate_encoded_tier(encoded_routing)
    encoded_turn = encoded_routing.encoded_turn
    bounds = self._validate_tracked_bounds_impl(
        turn_idx=turn_idx,
        echoed_prompt_length=prompt_len,
        routed_len=int(encoded_turn.shape[0]),
        n_sampled=sampled_int,
    )

    # Precompute all slices before mutating assembler state so commit is atomic.
    new_prompt_routed: np.ndarray | None = None
    stitched_prev_asst: np.ndarray | None = None
    has_prev_env = False
    prev_env_routed: np.ndarray | None = None
    if turn_idx == 0:
      prefill_record = (encoded_turn, 0, bounds.expected_prefill)
      new_prompt_routed = encoded_turn[: bounds.expected_prefill]
      cur_asst_routed = encoded_turn[bounds.expected_prefill :]
      new_cumulative = int(encoded_turn.shape[0])
    else:
      prev_turn = self._turns[-1]
      prev_asst_routed = (
          encoded_routing.promoted_steps[-1][0]
          if encoded_routing.promoted_steps is not None
          else prev_turn.asst_routed
      )
      if bounds.needed_asst > 0:
        assert prev_asst_routed is not None
        stitched_prev_asst = np.concatenate(
            [prev_asst_routed, encoded_turn[: bounds.needed_asst]], axis=0
        )
      has_prev_env = prev_turn.env_token_len is not None
      if has_prev_env:
        prev_env_routed = encoded_turn[
            bounds.needed_asst : bounds.expected_prefill
        ]
      prefill_record = (
          encoded_turn,
          self._cumulative_routed_tokens,
          bounds.expected_prefill,
      )
      cur_asst_routed = encoded_turn[bounds.expected_prefill :]
      new_cumulative = self._cumulative_routed_tokens + int(
          encoded_turn.shape[0]
      )

    promoted = self._apply_tier_promotion(encoded_routing)
    if turn_idx == 0:
      self._prompt_len = prompt_len
      self._prompt_routed = new_prompt_routed
      self._has_routed_experts = True
    else:
      prev_turn = self._turns[-1]
      if stitched_prev_asst is not None:
        prev_turn.asst_routed = stitched_prev_asst
      if has_prev_env:
        prev_turn.env_routed = prev_env_routed

    self._turns.append(
        _RoutingTurn(
            asst_token_len=n_asst_tokens,
            asst_routed=cur_asst_routed,
        )
    )
    self._cumulative_routed_tokens = new_cumulative
    return CommittedTurnRouting(
        prefill_record=prefill_record,
        prompt_routed_experts=self._prompt_routed
        if (turn_idx == 0 or promoted)
        else None,
        prev_assistant_routed_experts=stitched_prev_asst,
        prev_env_routed_experts=prev_env_routed,
        cur_assistant_routed_experts=cur_asst_routed,
        promoted=promoted,
    )

  def attach_env_tokens(self, env_len: int) -> None:
    """Records `env_len` on the most recent turn (eager Gym env commit)."""
    env_len_int = validate_int_bound(env_len, name="env_len", min_value=0)
    if not self._turns:
      raise ValueError("Cannot attach env tokens before Turn 0 is committed.")
    if self._turns[-1].env_token_len is not None:
      raise ValueError("Latest turn already has env tokens attached.")
    self._turns[-1].env_token_len = env_len_int

  def detach_env_tokens(self) -> None:
    """Clears uncommitted `env_token_len` on the latest turn during rollback."""
    if self._turns:
      self._turns[-1].env_token_len = None

  def commit_untracked_turn(
      self,
      *,
      encoded_routing: EncodedTurnRouting | None,
      prompt_len: int = 0,
  ) -> CommittedTurnRouting | None:
    """Atomically validates and commits one untracked turn's routing."""
    prompt_len_int = validate_int_bound(
        prompt_len, name="prompt_len", min_value=0
    )
    turn_idx = len(self._turns)
    self.validate_presence(has_routed_experts=encoded_routing is not None)
    if encoded_routing is None:
      if turn_idx == 0:
        self._prompt_len = prompt_len_int
      self._turns.append(_RoutingTurn(asst_token_len=None))
      return None

    self._validate_encoded_tier(encoded_routing)
    encoded = encoded_routing.encoded_turn
    if turn_idx == 0 and encoded.shape[0] < prompt_len_int:
      raise ValueError(
          f"Turn 0 routed_experts length ({encoded.shape[0]}) is smaller than"
          f" prompt length ({prompt_len_int})."
      )
    promoted = self._apply_tier_promotion(encoded_routing)
    if turn_idx == 0:
      self._prompt_len = prompt_len_int
      self._prompt_routed = encoded[:prompt_len_int]
      self._has_routed_experts = True
      prefill_record = (encoded, 0, prompt_len_int)
      cur_asst_routed = encoded[prompt_len_int:]
    else:
      prefill_record = (encoded, self._cumulative_routed_tokens, 0)
      cur_asst_routed = encoded
    self._turns.append(
        _RoutingTurn(asst_token_len=None, asst_routed=cur_asst_routed)
    )
    self._cumulative_routed_tokens += int(encoded.shape[0])
    return CommittedTurnRouting(
        prefill_record=prefill_record,
        prompt_routed_experts=self._prompt_routed
        if (turn_idx == 0 or promoted)
        else None,
        prev_assistant_routed_experts=None,
        prev_env_routed_experts=None,
        cur_assistant_routed_experts=cur_asst_routed,
        promoted=promoted,
    )

  def finalize_terminal_routing(self) -> bool:
    """Idempotently pads the final turn's unrouted trailing tokens with unset."""
    if not self._has_routed_experts or not self._turns:
      return False
    last_turn = self._turns[-1]
    if last_turn.asst_token_len is None or last_turn.asst_routed is None:
      return False

    updated = False
    needed_asst = last_turn.asst_token_len - len(last_turn.asst_routed)
    if needed_asst < 0:
      raise ValueError(
          f"Step {len(self._turns) - 1} assistant_routed_experts length"
          f" ({len(last_turn.asst_routed)}) exceeds assistant_tokens length"
          f" ({last_turn.asst_token_len})."
      )
    if needed_asst > 0:
      pad = pad_unset_rows(needed_asst, last_turn.asst_routed)
      last_turn.asst_routed = np.concatenate(
          [last_turn.asst_routed, pad], axis=0
      )
      updated = True

    if last_turn.env_token_len is not None and last_turn.env_routed is None:
      last_turn.env_routed = pad_unset_rows(
          last_turn.env_token_len, last_turn.asst_routed
      )
      updated = True
    return updated

  def _collect_turn_parts(self) -> list[np.ndarray]:
    """Validates and collects per-turn assistant and env routing slices."""
    parts: list[np.ndarray] = []
    for idx, turn in enumerate(self._turns):
      if turn.asst_token_len is not None:
        if turn.asst_routed is None:
          raise ValueError(
              f"Step {idx} has assistant_tokens (len {turn.asst_token_len}) but"
              " missing assistant_routed_experts while routed_experts is"
              " active."
          )
        if len(turn.asst_routed) != turn.asst_token_len:
          raise ValueError(
              f"Step {idx} assistant_routed_experts length"
              f" ({len(turn.asst_routed)}) does not match assistant_tokens"
              f" length ({turn.asst_token_len})."
          )
        parts.append(np.asarray(turn.asst_routed))
      elif turn.asst_routed is not None:
        parts.append(np.asarray(turn.asst_routed))
      if turn.env_token_len is None:
        continue
      if turn.env_routed is None:
        raise ValueError(
            f"Step {idx} has env_tokens (len {turn.env_token_len}) but"
            " missing env_routed_experts while routed_experts is active."
        )
      if len(turn.env_routed) != turn.env_token_len:
        raise ValueError(
            f"Step {idx} env_routed_experts length ({len(turn.env_routed)})"
            f" does not match env_tokens length ({turn.env_token_len})."
        )
      parts.append(np.asarray(turn.env_routed))
    return parts

  def _resolve_prompt_routed(
      self, sample_shape: tuple[int, ...], sample_dtype: np.dtype
  ) -> np.ndarray:
    """Returns validated Turn-0 prompt routing or empty `(0, ...)` prefix."""
    if self._prompt_len <= 0:
      return np.zeros((0,) + sample_shape, dtype=sample_dtype)
    if self._prompt_routed is None:
      raise ValueError(
          f"Trajectory has prompt_tokens (len {self._prompt_len}) but missing"
          " prompt_routed_experts while routed_experts is active."
      )
    if self._prompt_routed.shape[0] != self._prompt_len:
      raise ValueError(
          f"prompt_routed_experts shape {self._prompt_routed.shape} does not"
          f" match prompt_tokens length {self._prompt_len}."
      )
    return np.asarray(self._prompt_routed)

  def assemble(self) -> np.ndarray | None:
    """Finalizes terminal padding and concatenates prompt + step routing."""
    if not self._has_routed_experts:
      return None
    self.finalize_terminal_routing()
    parts = self._collect_turn_parts()
    sample_arr = next(iter(parts), self._prompt_routed)
    sample_shape, sample_dtype = (
        (sample_arr.shape[1:], sample_arr.dtype)
        if sample_arr is not None
        else ((0, 0), np.dtype(np.int16))
    )
    prompt_arr = self._resolve_prompt_routed(sample_shape, sample_dtype)
    return np.concatenate(
        [prompt_arr, *parts], axis=0, dtype=sample_dtype, casting="no"
    )
