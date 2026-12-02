# Copyright 2026 Google LLC
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Option 5 & DeepSWE K8s sandbox adapter for Recipe 4 (Avalon-M1 RLCR/CISPO).

Bridges `examples.swarm_repair.custom_collective.Environment` onto Tunix's
existing `examples.deepswe.swe_env.SWEEnv` (Kubernetes `SandboxFleet` / Docker
`RepoEnv`) and provides an Option 5 `EpisodeRuntime` generation callback so
physical wall-clock deadlines cancel in-flight async `VllmSampler` requests.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
import json
from typing import Any

from examples.swarm_repair import custom_collective
from tunix.dist_rl.swarm import episode_runtime
from tunix.dist_rl.swarm import trace

_ALLOWED_TOOLS = frozenset({"file_editor", "search", "execute_bash", "str_replace_editor"})

DEEPSWE_TOOL_INSTRUCTIONS = """
Repository sandbox tools (invoke via {"action":"tool","tool":"<name>","arguments":{...}}):
- file_editor: view, create, or str_replace repository files.
- search: search symbols/files inside the repository.
- execute_bash: run bounded shell commands / pytest inside the isolated container.
All edits mutate the shared repository sandbox atomically; coordinate file ownership via mailboxes.
"""


def _format_r2egym_call(tool: str, arguments: Mapping[str, Any]) -> str:
  """Serializes a structured tool invocation into R2E-Gym XML action syntax."""
  if tool not in _ALLOWED_TOOLS:
    raise ValueError(f"Unsupported repository sandbox tool: {tool!r}.")
  lines = [f"<function={tool}>"]
  for key, val in sorted(arguments.items()):
    if not isinstance(key, str) or not key:
      raise ValueError("Tool argument keys must be non-empty strings.")
    rendered = val if isinstance(val, str) else json.dumps(val, sort_keys=True)
    lines.append(f"<parameter={key}>{rendered}</parameter>")
  lines.append("</function>")
  return "\n".join(lines)


class DeepSweCollectiveEnvironment:
  """Adapts one isolated `SWEEnv` instance to `custom_collective.Environment`."""

  tool_instructions: str = DEEPSWE_TOOL_INSTRUCTIONS

  def __init__(
      self,
      swe_env: Any,
      *,
      max_observation_chars: int = 4000,
      max_history_events: int = 12,
  ) -> None:
    self._swe_env = swe_env
    self._max_obs = int(max_observation_chars)
    self._max_hist = int(max_history_events)
    self._lock = asyncio.Lock()
    self._task_prompt: str = ""
    self._recent_events: list[str] = []
    self._closed = False
    self._settled = False

  async def initialize(self) -> str:
    """Acquires and resets the underlying sandbox, returning the task statement."""
    obs = await asyncio.to_thread(self._swe_env.reset)
    self._task_prompt = str(obs or "")[: self._max_obs]
    return self._task_prompt

  def observe(self, agent_id: str, role: str) -> Mapping[str, Any]:
    return {
        "task": self._task_prompt,
        "agent_id": agent_id,
        "role": role,
        "recent_repo_events": list(self._recent_events[-self._max_hist :]),
    }

  async def step(
      self, agent_id: str, tool: str, arguments: Mapping[str, Any]
  ) -> custom_collective.ToolResult:
    action_str = _format_r2egym_call(tool, arguments)
    async with self._lock:
      res = await asyncio.to_thread(self._swe_env.step, action_str)
    if isinstance(res, tuple) and len(res) >= 3:
      raw_obs, raw_done = res[0], bool(res[2])
    else:
      raw_obs = getattr(res, "observation", res)
      raw_done = bool(getattr(res, "done", False))
    obs = str(raw_obs)[: self._max_obs]
    summary = f"[{agent_id}:{tool}] {obs[:240]}"
    self._recent_events.append(summary)
    return custom_collective.ToolResult(
        observation=obs,
        reward=0.0,
        terminal=raw_done,
    )

  async def settle(self, final_text: str) -> float:
    """Evaluates repository patch tests once at finish or physical deadline."""
    del final_text
    if self._settled:
      return 0.0
    self._settled = True
    async with self._lock:
      reward_fn = getattr(self._swe_env, "final_reward_fn", None)
      if reward_fn is None:
        inner = getattr(self._swe_env, "env", None)
        reward_fn = getattr(inner, "compute_reward", None) if inner else None
      if reward_fn is None:
        return 0.0
      score = await asyncio.to_thread(reward_fn)
    return float(score)

  async def close(self) -> None:
    if self._closed:
      return
    self._closed = True
    await asyncio.to_thread(self._swe_env.close)


def make_option5_collective_generator(
    ctx: episode_runtime.EpisodeRuntime,
    *,
    policy_role: str = "swarm",
    policy_id: str = "shared_swarm",
    policy_version: int = 0,
) -> Callable[[str, str, str], Awaitable[trace.CallTrace]]:
  """Builds an async-cancellable Option 5 `generate` callback for `run_environment`.

  Every agent turn runs through `EpisodeRuntime.generate`, inheriting two-level
  sampler concurrency limits, Option 5 digest attestation, and true asyncio task
  cancellation when backed by an async `VllmSampler`.
  """

  async def _generate(agent_id: str, role: str, prompt: str) -> trace.CallTrace:
    action = await ctx.generate(policy_role, prompt)
    lps = (
        tuple(action.rollout_logprobs)
        if action.rollout_logprobs
        else tuple(0.0 for _ in action.completion_ids)
    )
    return trace.CallTrace(
        call_id=action.action_id,
        role=f"{agent_id}:{role}",
        policy_id=policy_id,
        policy_version=policy_version,
        prompt_ids=action.prompt_ids,
        completion_ids=action.completion_ids,
        rollout_logprobs=lps,
        loss_mask=tuple(1 for _ in action.completion_ids),
        text=action.text,
        trainable=True,
    )

  return _generate
