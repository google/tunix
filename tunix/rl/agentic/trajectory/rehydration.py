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

"""JAX-free pure-NumPy Token-mode rehydration helpers for stored trajectories."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import time
from typing import Any, Dict, Final, List, Optional, Set, Tuple

import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.trajectory import router_replay_assembler
from tunix.rl.agentic.trajectory import tito_stream
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types

TERMINAL_COMPLETED_STATUSES: Final[frozenset[str]] = frozenset(
    s.name
    for s in agent_types.TrajectoryStatus
    if s != agent_types.TrajectoryStatus.RUNNING
    and s not in agent_types.INVALID_TRAJECTORY_STATUSES
)


def extract_env_handle(
    env: Any,
    info: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
  """Extracts a non-empty `env_handle` dict from reset `info` or `env`."""
  if isinstance(info, Mapping):
    info_handle = info.get("env_handle")
    if isinstance(info_handle, dict) and info_handle:
      return dict(info_handle)
  attr_handle = getattr(env, "env_handle", None)
  if isinstance(attr_handle, dict) and attr_handle:
    return dict(attr_handle)
  return None


def extract_fresh_env_handle(
    stored_meta: trajectory_types.TunixTrajectoryMetadata,
    *,
    now_s: float | None = None,
) -> dict[str, Any] | None:
  """Returns a copy of `stored_meta.env_handle` unless empty or lease-expired."""
  handle = stored_meta.env_handle
  if not isinstance(handle, dict) or not handle:
    return None
  expires_at = handle.get("lease_expires_at")
  if expires_at is None:
    expires_at = handle.get("expires_at")
  if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
    now = time.time() if now_s is None else now_s
    if now >= float(expires_at):
      return None
  return dict(handle)


def has_fresh_env_handle(
    stored_meta: trajectory_types.TunixTrajectoryMetadata,
    *,
    now_s: float | None = None,
) -> bool:
  """Returns whether `stored_meta` carries a non-empty, non-expired handle."""
  return extract_fresh_env_handle(stored_meta, now_s=now_s) is not None


def _step_has_required_arrays(
    step: trajectory_lib.Step,
    *,
    allow_terminal_no_tokens: bool,
    require_logprobs: bool,
    require_routed_experts: bool,
    require_policy_version: bool,
) -> bool:
  """Validates required training arrays on one stored agent or env step."""
  if step.source == trajectory_lib.Source.AGENT:
    agent_step = trajectory_types.TunixAgentStep.from_atif_step(step)
    required: list[object] = [
        agent_step.assistant_tokens,
        agent_step.assistant_masks,
    ]
    if require_policy_version:
      required.append(agent_step.policy_version)
    if require_logprobs:
      required.append(agent_step.logprobs)
    if require_routed_experts:
      required.extend((
          agent_step.prefill_routed_experts,
          agent_step.prefill_start,
          agent_step.prefill_num_context,
      ))
    return all(val is not None for val in required)
  env_step = trajectory_types.TunixEnvStep.from_atif_step(step)
  if allow_terminal_no_tokens and bool(env_step.done):
    return True
  return env_step.env_tokens is not None and env_step.env_masks is not None


def has_required_training_arrays(
    steps: Sequence[trajectory_lib.Step],
    *,
    require_logprobs: bool,
    require_routed_experts: bool,
    require_topk: bool = False,
    allow_terminal_no_tokens: bool = True,
    require_policy_version: bool = False,
) -> bool:
  """Returns True iff `steps` contains every array needed for Token-mode RL."""
  # Top-k logprobs/token IDs are not persisted in TrajectoryStore.
  if require_topk or len(steps) < 3:
    return False
  task_step = trajectory_types.TunixEnvStep.from_atif_step(steps[0])
  if task_step.env_tokens is None or len(task_step.env_tokens) == 0:
    return False
  last_idx = len(steps) - 1
  return all(
      _step_has_required_arrays(
          step,
          allow_terminal_no_tokens=allow_terminal_no_tokens and idx == last_idx,
          require_logprobs=require_logprobs,
          require_routed_experts=require_routed_experts,
          require_policy_version=require_policy_version,
      )
      for idx, step in enumerate(steps[1:], start=1)
  )


def finalize_terminal_step_routing(trajectory: agent_types.Trajectory) -> None:
  """Pads a terminal step's unrouted trailing tokens with unset routing.

  Autoregressive sampling only prefill-routes tokens that precede a subsequent
  turn. On episode termination, trailing assistant tokens (and any terminal
  environment tokens) were never prefilled; padding them with unset markers
  matches `RouterReplayAssembler.finalize_terminal_routing()`.

  Args:
    trajectory: Episode trajectory whose final step routing is padded in place.

  Raises:
    ValueError: If terminal routing rows exceed the corresponding token count.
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
    cur_len = 0 if cur is None else len(cur)
    missing = len(tokens) - cur_len
    if missing < 0:
      raise ValueError(
          f"Terminal step {attr} length {cur_len} exceeds token length"
          f" {len(tokens)}."
      )
    if missing == 0:
      continue
    pad = router_replay_assembler.pad_unset_rows(missing, asst_routed)
    setattr(
        final_step,
        attr,
        pad
        if cur is None
        else np.concatenate([cur, pad], dtype=asst_routed.dtype, casting="no"),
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
  mask_arr = _require_aligned(
      masks,
      expected_len=tok_arr.size,
      step_idx=step_idx,
      name=f"{label}_masks",
      dtype=np.int32,
  )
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
  routed_arr: Optional[np.ndarray] = None
  if has_routed_experts and (tok_arr.size > 0 or routed is not None):
    routed_arr = _require_aligned(
        routed,
        expected_len=tok_arr.size,
        step_idx=step_idx,
        name=f"{label}_routed_experts",
    )
  if tok_arr.size == 0:
    return 0
  parts["tokens"].append(tok_arr)
  parts["masks"].append(mask_arr)
  parts["logprobs"].append(lp_arr)
  if routed_arr is not None:
    parts["routed"].append(routed_arr)
  return int(np.count_nonzero(mask_arr))


def synthesize_conversation_text(
    trajectory: agent_types.Trajectory,
) -> List[Dict[str, Any]]:
  """Reconstructs OpenAI-style chat messages from a stored `Trajectory`.

  Synthesizes `user`/`assistant` message dicts from persisted task prompt,
  `model_response`, and `observation` strings. Leading system prompts are not
  persisted in `Trajectory` and are therefore omitted; tool observations are
  emitted with `role="user"`.

  Args:
    trajectory: Stored Tunix `Trajectory` to reconstruct messages from.

  Returns:
    List of OpenAI-style `{"role": ..., "content": ...}` message dicts.
  """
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


def _resolve_prompt_routing(
    trajectory: agent_types.Trajectory,
) -> np.ndarray:
  """Validates `prompt_routed_experts` presence and alignment with prompt length."""
  prompt_routed = trajectory.prompt_routed_experts
  if prompt_routed is None:
    raise ValueError(
        "Trajectory has step routed_experts but is missing"
        " prompt_routed_experts."
    )
  arr = np.asarray(prompt_routed)
  expected_len = (
      trajectory.prompt_length
      if trajectory.prompt_length is not None
      else len(trajectory.prompt_tokens)
  )
  if expected_len <= 0 or len(arr) != expected_len:
    raise ValueError(
        f"prompt_routed_experts length {len(arr)} does not match"
        f" prompt_length {expected_len}."
    )
  return arr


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
  if has_routed:
    parts["routed"].append(_resolve_prompt_routing(trajectory))

  assistant_turn_lengths: List[int] = []
  policy_versions: List[int] = []
  for idx, step in enumerate(trajectory.steps):
    if step.assistant_tokens is None:
      raise ValueError(
          f"Step {idx} is missing assistant_tokens; untracked trajectories"
          " cannot be rehydrated into Token mode."
      )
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


def assemble_token_dict(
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
  """Builds a Token-mode training dict from a token-tracked `Trajectory`.

  Reconstructs the training tensors (`prompt_tokens`, `prompt_length`,
  `conversation_tokens`, `conversation_masks`, `old_logprobs`, `routed_experts`,
  `assistant_turn_lengths`, `status`, `trajectory_reward`, `policy_versions`)
  matching live token-tracked `TrajectoryCollectEngine.collect("Token")`.

  Limitations vs. live `collect("Token")`:
  - Rehydrated `prompt_tokens` are unpadded (from step 0's `env_tokens`),
    whereas live `collect("Token")` returns them left-padded.
  - Untracked trajectories (steps with `assistant_tokens=None`) are not
    supported and raise `ValueError`.
  - Top-k logprobs are not persisted in `TrajectoryStore`, so
    `old_topk_token_ids` and `old_topk_logprobs` are always `None`.
  - When `conversation_text` is omitted, messages are synthesized from stored
    step text without leading system prompts.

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
  routed_experts: Optional[np.ndarray] = None
  if parts["routed"]:
    routed_experts = np.concatenate(
        parts["routed"],
        axis=0,
        dtype=parts["routed"][0].dtype,
        casting="no",
    )
  return assemble_token_dict(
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
      routed_experts=routed_experts,
      policy_versions=policy_versions or None,
      original_input=trajectory.task,
      group_id=group_id,
  )


def rehydrate_token_dict(
    stored: trajectory_types.TunixTrajectory | trajectory_lib.Trajectory[Any],
    *,
    overlong_filter: bool = False,
    filter_statuses: Optional[Set[agent_types.TrajectoryStatus]] = None,
    group_id: Any = None,
) -> Dict[str, Any]:
  """Rehydrates a stored token-tracked trajectory into a Token-mode dict.

  Converts `stored` via `converter.to_tunix_trajectory` (restoring any
  `metadata.final_reward` on complete trajectories), pads terminal routed-expert
  rows, and assembles the Token-mode dict via `trajectory_to_token_dict`.

  Args:
    stored: Persisted `TunixTrajectory` or base `Trajectory` loaded from store.
    overlong_filter: Whether to zero masks when `status` is in `filter_statuses`
      and `masked_out` is `None`.
    filter_statuses: Statuses treated as overlong when `overlong_filter=True`.
    group_id: Optional group identifier forwarded to the returned dict.

  Returns:
    Token-mode dictionary suitable for `EpisodeRunner._convert_to_trajectory`.

  Raises:
    ValueError: If `stored` is marked incomplete, has fewer converted turns
      than `final_metrics.total_steps`, or ends with an unpaired AGENT step on
      an interleaved trajectory.
  """
  if stored.is_incomplete:
    raise ValueError(
        "Cannot rehydrate an incomplete stored trajectory into a Token-mode"
        " training dict."
    )
  tunix_traj = converter_lib.to_tunix_trajectory(stored)
  expected_turns = (
      stored.final_metrics.total_steps
      if stored.final_metrics is not None
      else None
  )
  if expected_turns is not None and len(tunix_traj.steps) < expected_turns:
    raise ValueError(
        "Cannot rehydrate truncated trajectory: loaded"
        f" {len(tunix_traj.steps)} turn(s) but"
        f" final_metrics.total_steps={expected_turns}."
    )
  has_non_agent_step = any(
      step.source != trajectory_lib.Source.AGENT for step in stored.steps
  )
  if (
      has_non_agent_step
      and stored.steps
      and stored.steps[-1].source == trajectory_lib.Source.AGENT
  ):
    raise ValueError(
        "Cannot rehydrate trajectory with a trailing unpaired AGENT step."
    )
  finalize_terminal_step_routing(tunix_traj)
  return trajectory_to_token_dict(
      tunix_traj,
      overlong_filter=overlong_filter,
      filter_statuses=filter_statuses,
      group_id=group_id,
  )
