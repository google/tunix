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

"""End-to-end live-HTTP & unit tests for `OpenAISessionDriver`."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
import contextlib
import dataclasses
import os
import subprocess
import sys
from typing import Any

if os.environ.get("_OPENAI_SESSION_DRIVER_LAZY_SUBPROCESS") == "1":
  import tunix.rl.rollout.openai_session_driver  # pylint: disable=g-import-not-at-top,unused-import
  import tunix.rl.rollout.session_runner  # pylint: disable=g-import-not-at-top,unused-import

  _FORBIDDEN = (
      "aiohttp",
      "vllm",
      "openai",
      "jax",
      "flax",
      "torch",
      "tunix.rl.infra.worker",
  )
  _LOADED = [
      mod
      for mod in sys.modules
      if any(mod == bad or mod.startswith(f"{bad}.") for bad in _FORBIDDEN)
  ]
  if _LOADED:
    raise AssertionError(f"Unexpected eager imports: {_LOADED}")
  sys.exit(0)

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
from absl.testing import parameterized  # pylint: disable=g-import-not-at-top
import aiohttp  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top
from tunix.common import configs as common_configs  # pylint: disable=g-import-not-at-top
from tunix.rl.agentic.agents import agent_types  # pylint: disable=g-import-not-at-top
from tunix.rl.agentic.agents import model_agent  # pylint: disable=g-import-not-at-top
from tunix.rl.agentic.environments import base_environment  # pylint: disable=g-import-not-at-top
from tunix.rl.agentic.trajectory import tito_stream  # pylint: disable=g-import-not-at-top
from tunix.rl.common import datatypes  # pylint: disable=g-import-not-at-top
from tunix.rl.common import packing  # pylint: disable=g-import-not-at-top
from tunix.rl.infra.worker import staging_buffer as staging_buffer_lib  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import episode_runner  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import openai_renderer  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import openai_server  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import openai_session_driver  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import openai_types  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import openai_wire  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import sampler as sampler_lib  # pylint: disable=g-import-not-at-top
from tunix.rl.rollout import session_runner  # pylint: disable=g-import-not-at-top
from tunix.tests.rl import openai_chat_testing  # pylint: disable=g-import-not-at-top
from tunix.tests.rl import test_utils  # pylint: disable=g-import-not-at-top
from tunix.trajectory import converter as converter_lib  # pylint: disable=g-import-not-at-top
from tunix.trajectory import in_memory_store  # pylint: disable=g-import-not-at-top
from tunix.trajectory import trajectory_types  # pylint: disable=g-import-not-at-top

_ExitReason = session_runner.RunnerExitReason
_TermReason = openai_wire.SessionTerminalReason
_TrajStatus = agent_types.TrajectoryStatus
_Outcome = session_runner.SessionOutcome
_Endpoint = session_runner.SessionEndpoint
_Client = aiohttp.ClientSession

_SAMPLE_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run shell command.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
            },
        },
    },
)
_TOKENIZER_FACTORIES = {
    "qwen3": (openai_chat_testing.make_qwen3_tokenizer, True),
    "qwen3.5": (openai_chat_testing.make_qwen35_tokenizer, True),
    "gemma4": (openai_chat_testing.make_gemma4_tokenizer, False),
    "llama3": (openai_chat_testing.make_llama3_tokenizer, True),
}


def _fake_reasoning_parser(text: str) -> tuple[str | None, str | None]:
  if text.startswith("<think>") and "</think>" in text:
    before, _, after = text.partition("</think>")
    return (
        before.removeprefix("<think>").strip("\n"),
        after.lstrip("\n") or None,
    )
  if text.startswith("<|channel>thought\n") and "<channel|>" in text:
    before, _, after = text.partition("<channel|>")
    return before.removeprefix("<|channel>thought\n").strip("\n"), after or None
  return None, text


def _fake_tool_parser(
    text: str,
) -> tuple[str | None, Sequence[openai_types.WireToolCall]]:
  if text.startswith("CALL:"):
    return None, (
        openai_types.WireToolCall(
            id="raw_id",
            name=text.removeprefix("CALL:"),
            arguments='{"cmd":"ls"}',
        ),
    )
  return text, ()


def _make_renderer(
    family: str = "qwen3",
    *,
    preserve_reasoning: bool = False,
    eos_token_ids: Sequence[int] | None = None,
) -> tuple[
    openai_chat_testing.FakeJinjaTokenizer, openai_renderer.HfJinjaChatRenderer
]:
  tok_fn, has_tools = _TOKENIZER_FACTORIES[family]
  tok = tok_fn()
  renderer = openai_renderer.HfJinjaChatRenderer(
      tok,
      profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES[family],
      eos_token_ids=eos_token_ids,
      preserve_reasoning_on_stripping_template=preserve_reasoning,
      reasoning_parser_fn=_fake_reasoning_parser,
      tool_parser_fn=_fake_tool_parser if has_tools else None,
  )
  return tok, renderer


@dataclasses.dataclass
class _TurnScript:
  text: str | None = None
  routed_len_override: int | None = None
  emit_topk: bool = True
  error: datatypes.ErrorInfo | None = None
  finish_reason: str = "stop"
  echo_prompt_override: Sequence[int] | None = None


class _ScriptedRLSampler:
  """Typed `Sampler` fake emitting deterministic tokens, logprobs, topk, R3."""

  def __init__(
      self,
      tokenizer: openai_chat_testing.FakeJinjaTokenizer,
      turns: Sequence[_TurnScript | str],
      *,
      supports_stop_strings: bool = True,
      routed_experts_excludes_last_token: bool = True,
      emit_logprobs: bool = True,
      topk: int | None = None,
      moe_shape: tuple[int, int] | None = None,
      on_sample_turn: (
          Callable[
              [int, sampler_lib.SamplingRequest], asyncio.Future[Any] | None
          ]
          | None
      ) = None,
  ) -> None:
    self._tokenizer = tokenizer
    self._turns = [
        _TurnScript(text=t) if isinstance(t, str) else t for t in turns
    ]
    self.supports_stop_strings = supports_stop_strings
    self.supports_sampling_overrides = False
    self.routed_experts_excludes_last_token = routed_experts_excludes_last_token
    self._emit_logprobs = emit_logprobs
    self._topk = topk
    self._moe_shape = moe_shape
    self._on_sample_turn = on_sample_turn
    self.requests: list[sampler_lib.SamplingRequest] = []
    self.responses: list[sampler_lib.SamplingResponse] = []
    self.released_routes: list[str] = []
    self.cancelled_count = 0

  def routed_experts_shape(self) -> tuple[int, int] | None:
    return self._moe_shape

  def release_route(self, route_key: str) -> None:
    self.released_routes.append(route_key)

  async def sample(
      self,
      sampling_requests: (
          sampler_lib.SamplingRequest | Sequence[sampler_lib.SamplingRequest]
      ),
  ) -> sampler_lib.SamplingResponse:
    assert isinstance(sampling_requests, sampler_lib.SamplingRequest)
    turn_idx = len(self.requests)
    self.requests.append(sampling_requests)
    if self._on_sample_turn is not None:
      gate = self._on_sample_turn(turn_idx, sampling_requests)
      if gate is not None:
        try:
          await gate
        except asyncio.CancelledError:
          self.cancelled_count += 1
          raise

    script = self._turns[min(turn_idx, len(self._turns) - 1)]
    if script.error is not None:
      err_resp = sampler_lib.SamplingResponse(
          request_id=sampling_requests.request_id, error=script.error
      )
      self.responses.append(err_resp)
      return err_resp

    if isinstance(sampling_requests.prompt, str):
      prompt_arr = np.asarray(
          self._tokenizer.encode(
              sampling_requests.prompt, add_special_tokens=False
          ),
          dtype=np.int32,
      )
    else:
      prompt_arr = np.asarray(sampling_requests.prompt, dtype=np.int32)
    assert script.text is not None
    raw = np.asarray(
        self._tokenizer.encode(script.text, add_special_tokens=False),
        dtype=np.int32,
    )
    if sampling_requests.max_tokens is not None:
      raw = raw[: sampling_requests.max_tokens]
    n_gen = int(raw.size)

    lps = (
        (-0.1 * np.arange(1, n_gen + 1, dtype=np.float32))
        if self._emit_logprobs
        else None
    )
    tk_ids, tk_lps = None, None
    if self._topk is not None and script.emit_topk:
      tk_ids = (
          np.tile(np.arange(self._topk, dtype=np.int32), (n_gen, 1)) + turn_idx
      )
      tk_lps = np.full(
          (n_gen, self._topk), -0.5 - 0.1 * turn_idx, dtype=np.float32
      )
    routed = None
    if self._moe_shape is not None:
      layers, top_k = self._moe_shape
      prefill = (
          int(prompt_arr.size) - sampling_requests.routed_experts_prompt_start
      )
      if script.routed_len_override is not None:
        n_rows = script.routed_len_override
      elif self.routed_experts_excludes_last_token:
        n_rows = prefill + max(0, n_gen - 1)
      else:
        n_rows = prefill + n_gen
      base = np.arange(n_rows * layers * top_k, dtype=np.int16).reshape(
          (n_rows, layers, top_k)
      )
      routed = ((base + turn_idx * 17) % 128).astype(np.int16)

    echoed_prompt = (
        np.asarray(script.echo_prompt_override, dtype=np.int32)
        if script.echo_prompt_override is not None
        else prompt_arr
    )
    resp = sampler_lib.SamplingResponse(
        request_id=sampling_requests.request_id,
        text=self._tokenizer.decode(raw.tolist(), skip_special_tokens=False),
        prompt_token_ids=echoed_prompt,
        token_ids=raw,
        logprobs=lps,
        topk_token_ids=tk_ids,
        topk_logprobs=tk_lps,
        finish_reason=script.finish_reason,
        routed_experts=routed,
    )
    self.responses.append(resp)
    return resp


class _FnRunner:
  """Adapts `(endpoint, client)` or `(endpoint)` coroutines to a runner."""

  def __init__(
      self, fn: Callable[..., Awaitable[_Outcome]], *, with_client: bool = True
  ) -> None:
    self._fn = fn
    self._with_client = with_client

  async def run(
      self,
      *,
      request: datatypes.RolloutRequest,
      endpoint: _Endpoint,
      episode_timeout_s: float,
      teardown_timeout_s: float,
  ) -> _Outcome:
    del request, episode_timeout_s, teardown_timeout_s
    if not self._with_client:
      return await self._fn(endpoint)
    async with aiohttp.ClientSession() as client:
      return await self._fn(endpoint, client)


def _rl_cfg(**overrides: Any) -> openai_wire.OpenAIServerConfig:
  defaults: dict[str, Any] = dict(
      mode=openai_wire.OpenAIServerMode.RL_SESSION,
      bind_host="127.0.0.1",
      bind_port=0,
      served_model_name="tunix-policy",
      runner_name="test_runner",
      max_turns=10,
      teardown_timeout_s=2.0,
  )
  defaults.update(overrides)
  return openai_wire.OpenAIServerConfig(**defaults)


def _roll_cfg(**overrides: Any) -> common_configs.RolloutConfig:
  defaults: dict[str, Any] = dict(
      partial_rollout=True,
      max_prompt_length=4096,
      max_tokens_to_generate=256,
      max_response_length=1024,
      return_logprobs=True,
      overlong_filter=False,
      episode_timeout=30.0,
  )
  defaults.update(overrides)
  return common_configs.RolloutConfig(**defaults)


def _staging_buf() -> staging_buffer_lib.RolloutStagingBuffer:
  return staging_buffer_lib.RolloutStagingBuffer(
      "w-driver-test", "inst-test", max_bytes=1024 * 1024
  )


async def _reserve(
    buf: staging_buffer_lib.RolloutStagingBuffer, size: int = 64 * 1024
) -> staging_buffer_lib.StagingReservation:
  res = await buf.reserve(size)
  assert res.attach_to_task()
  return res


@contextlib.asynccontextmanager
async def _running_server(
    cfg: openai_wire.OpenAIServerConfig,
    *,
    renderer: openai_renderer.HfJinjaChatRenderer,
    supports_tool_parsing: bool | None = None,
) -> AsyncIterator[openai_server.OpenAIRolloutServer]:
  srv = openai_server.OpenAIRolloutServer(
      cfg,
      worker_id="w-driver-test",
      instance_id="inst-test",
      renderer=renderer,
      supports_tool_parsing=supports_tool_parsing,
  )
  await srv.start()
  try:
    yield srv
  finally:
    await srv.stop()


def _make_driver(
    *,
    srv: openai_server.OpenAIRolloutServer,
    sampler: _ScriptedRLSampler,
    renderer: openai_renderer.HfJinjaChatRenderer,
    runner: session_runner.AgentSessionRunner,
    roll_cfg: common_configs.RolloutConfig | None = None,
    request: datatypes.RolloutRequest | None = None,
    traj_id: str | None = None,
    **kwargs: Any,
) -> openai_session_driver.OpenAISessionDriver:
  req = request or datatypes.RolloutRequest(prompt="u0", prompt_id="p0")
  return openai_session_driver.OpenAISessionDriver(
      traj_id=traj_id if traj_id is not None else req.traj_id,
      request=req,
      sampler=sampler,  # pyrefly: ignore[bad-argument-type]
      renderer=renderer,
      server=srv,
      runner=runner,
      rollout_config=roll_cfg or _roll_cfg(),
      **kwargs,
  )


async def _run_session(
    *,
    sampler: _ScriptedRLSampler,
    renderer: openai_renderer.HfJinjaChatRenderer,
    runner: session_runner.AgentSessionRunner,
    srv_cfg: openai_wire.OpenAIServerConfig | None = None,
    roll_cfg: common_configs.RolloutConfig | None = None,
    request: datatypes.RolloutRequest | None = None,
    supports_tool_parsing: bool | None = None,
    **driver_kwargs: Any,
) -> tuple[
    openai_session_driver.OpenAISessionDriver,
    agent_types.TrajectoryItem | trajectory_types.TrajectoryError,
]:
  cfg = srv_cfg or _rl_cfg()
  async with _running_server(
      cfg, renderer=renderer, supports_tool_parsing=supports_tool_parsing
  ) as srv:
    driver = _make_driver(
        srv=srv,
        sampler=sampler,
        renderer=renderer,
        runner=runner,
        roll_cfg=roll_cfg,
        request=request,
        **driver_kwargs,
    )
    return driver, await driver.run_episode()


async def _chat(
    client: _Client,
    endpoint: _Endpoint,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    max_tokens: int | None = None,
    stop: Sequence[str] | None = None,
) -> tuple[int, dict[str, Any]]:
  payload: dict[str, Any] = {
      "model": endpoint.model,
      "messages": list(messages),
      "stream": False,
  }
  if tools is not None:
    payload["tools"] = list(tools)
  if max_tokens is not None:
    payload["max_tokens"] = max_tokens
  if stop is not None:
    payload["stop"] = list(stop)
  async with client.post(
      f"{endpoint.base_url}/chat/completions",
      json=payload,
      headers={"Authorization": f"Bearer {endpoint.api_key}"},
  ) as resp:
    return resp.status, await resp.json()


def _seq_runner(
    calls: Sequence[tuple[Sequence[Mapping[str, Any]], dict[str, Any]]],
    *,
    out: list[tuple[int, dict[str, Any]]] | None = None,
    reward: float | None = 1.0,
    exit_reason: _ExitReason = _ExitReason.COMPLETED,
    diagnostics: Mapping[str, Any] | None = None,
) -> _FnRunner:
  """Posts each `(messages, kwargs)` turn in order and returns `_Outcome`."""

  async def _fn(ep: _Endpoint, client: _Client) -> _Outcome:
    for msgs, kw in calls:
      status, body = await _chat(client, ep, msgs, **kw)
      if out is not None:
        out.append((status, body))
    return _Outcome(
        exit_reason=exit_reason, reward=reward, diagnostics=diagnostics or {}
    )

  return _FnRunner(_fn)


class OpenAISessionDriverTest(parameterized.TestCase):

  def test_lazy_import_does_not_pull_http_or_ml_deps(self) -> None:
    if sys.executable:
      code = (
          f"import sys; sys.path[:] = {sys.path!r}; "
          "import tunix.rl.rollout.session_runner; "
          "import tunix.rl.rollout.openai_session_driver; "
          "bad = [m for m in sys.modules if any(m == x or m.startswith(x + '.')"
          " for x in ('aiohttp', 'vllm', 'openai', 'jax', 'flax', 'torch',"
          " 'tunix.rl.infra.worker'))]; "
          "assert not bad, f'unexpected eager imports: {bad}'"
      )
      cmd, env = [sys.executable, "-c", code], os.environ
    else:
      cmd = [sys.argv[0]]
      env = {**os.environ, "_OPENAI_SESSION_DRIVER_LAZY_SUBPROCESS": "1"}
    proc = subprocess.run(
        cmd, env=env, check=False, capture_output=True, text=True
    )
    self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")

  def test_init_rejects_invalid_args(self) -> None:
    tok, renderer = _make_renderer("qwen3")
    sampler = _ScriptedRLSampler(tok, ["ok<|im_end|>"])
    srv = openai_server.OpenAIRolloutServer(
        _rl_cfg(), worker_id="w0", renderer=renderer
    )
    runner = _FnRunner(
        lambda _: asyncio.sleep(0, _Outcome(exit_reason=_ExitReason.COMPLETED)),
        with_client=False,
    )
    eval_cfg = openai_wire.OpenAIServerConfig(
        mode=openai_wire.OpenAIServerMode.STATELESS_EVAL
    )
    eval_srv = openai_server.OpenAIRolloutServer(
        eval_cfg,
        worker_id="w0",
        sampler=sampler,  # pyrefly: ignore[bad-argument-type]
        renderer=renderer,
    )

    invalid_cases: tuple[tuple[dict[str, Any], type[Exception], str], ...] = (
        ({"traj_id": ""}, ValueError, "traj_id"),
        ({"srv": eval_srv}, ValueError, "server.mode=RL_SESSION"),
        ({"on_generation_ended": 123}, TypeError, "on_generation_ended"),
        ({"clock": 123}, TypeError, "clock"),
    )
    for kw, exc_cls, pat in invalid_cases:
      merged: dict[str, Any] = {
          "srv": srv,
          "sampler": sampler,
          "renderer": renderer,
          "runner": runner,
      }
      merged.update(kw)
      with self.assertRaisesRegex(exc_cls, pat):
        _make_driver(**merged)

  def test_resolve_driver_bounds_precedence_and_validation(self) -> None:
    srv_cfg = _rl_cfg(max_turns=10)
    roll_cfg = _roll_cfg(
        max_prompt_length=64, max_response_length=512, episode_timeout=30.0
    )
    dense_req = datatypes.RolloutRequest(
        prompt="u0", prompt_id="p0", max_turns=4, max_response_length=256
    )
    self.assertEqual(
        openai_session_driver._resolve_driver_bounds(
            dense_req, roll_cfg, srv_cfg, max_prompt_length=None
        ),
        (4, None, 256, 30.0),
    )
    high_turns_staged = datatypes.RolloutRequest(
        prompt="u0",
        prompt_id="p1",
        max_turns=25,
        stage_routed_experts=True,
    )
    self.assertEqual(
        openai_session_driver._resolve_driver_bounds(
            high_turns_staged, roll_cfg, srv_cfg, max_prompt_length=None
        ),
        (10, 64, 512, 30.0),
    )
    self.assertEqual(
        openai_session_driver._resolve_driver_bounds(
            high_turns_staged, roll_cfg, srv_cfg, max_prompt_length=128
        ),
        (10, 128, 512, 30.0),
    )
    with self.assertRaises(ValueError):
      openai_session_driver._resolve_driver_bounds(
          dense_req, roll_cfg, srv_cfg, max_prompt_length=0
      )

  def test_token_mode_schema_parity_and_collector_protocol_conformance(
      self,
  ) -> None:
    class _SingleStepEnv(base_environment.BaseTaskEnv):

      def _initial_observation(self) -> dict[str, str]:
        return {"question": "u0"}

      def _step_impl(self, action: Any) -> base_environment.EnvStepResult:
        del action
        return base_environment.EnvStepResult(
            observation={"done": "yes"}, reward=1.0, done=True, info={}
        )

    class _SimpleParser:

      def parse(
          self,
          messages: Any = None,
          add_generation_prompt: bool = False,
          is_first_msg: bool = False,
          **kwargs: Any,
      ) -> str:
        del messages, add_generation_prompt, is_first_msg, kwargs
        return "u0"

      def update_assistant_end_tokens(
          self, tokens: np.ndarray
      ) -> tuple[np.ndarray, int]:
        return tokens, 0

    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3")
      roll_cfg = _roll_cfg(
          max_response_length=64,
          eos_tokens=list(renderer.eos_token_ids),
          return_logprobs=True,
      )
      req = datatypes.RolloutRequest(
          prompt="u0",
          prompt_id="p_schema",
          max_response_length=64,
          metadata={"group_id": "g_schema"},
      )
      runner_engine = episode_runner.EpisodeRunner(
          traj_id="traj_col",
          request=req,
          sampler=_ScriptedRLSampler(  # pyrefly: ignore[bad-argument-type]
              tok, ["ok<|im_end|>"], topk=2, moe_shape=(2, 2)
          ),
          env_client=_SingleStepEnv(
              task={"question": "u0"}, max_steps=1, group_id="g_schema"
          ),
          agent=model_agent.ModelAgent("test_agent"),
          tokenizer=tok,
          chat_parser=_SimpleParser(),
          config=roll_cfg,
      )
      self.assertIsInstance(runner_engine, session_runner.RolloutEpisodeDriver)
      collector_item = await runner_engine.run_episode()
      _, driver_item = await _run_session(
          sampler=_ScriptedRLSampler(
              tok, ["ok<|im_end|>"], topk=2, moe_shape=(2, 2)
          ),
          renderer=renderer,
          runner=_seq_runner([([{"role": "user", "content": "u0"}], {})]),
          roll_cfg=roll_cfg,
          request=req,
      )
      self.assertIsInstance(driver_item, agent_types.TrajectoryItem)
      assert isinstance(driver_item, agent_types.TrajectoryItem)
      self.assertIsInstance(collector_item, agent_types.TrajectoryItem)
      assert isinstance(collector_item, agent_types.TrajectoryItem)
      self.assertEqual(
          set(driver_item.traj.keys()) - {"session_metrics"},
          set(collector_item.traj.keys()),
      )
      self.assertLessEqual(
          set(collector_item.metadata.keys()),
          set(driver_item.metadata.keys()),
      )

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("qwen3_with_tools", "qwen3", True, False),
      ("qwen35_preserve_thinking", "qwen3.5", True, True),
      ("gemma4_text_turns", "gemma4", False, True),
  )
  def test_live_http_multi_turn_across_model_families_and_store(
      self, family: str, use_tools: bool, preserve_reasoning: bool
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer(
          family, preserve_reasoning=preserve_reasoning
      )
      eos = tok.decode([int(renderer.close_tokens[0])])
      if use_tools:
        replies = [
            f"<think>plan</think>CALL:bash{eos}",
            f"<think>done</think>final answer{eos}",
        ]
      else:
        replies = [
            f"<|channel>thought\nplan<channel|>step 1{eos}",
            f"<|channel>thought\ndone<channel|>final answer{eos}",
        ]
      sampler = _ScriptedRLSampler(tok, replies, topk=2, moe_shape=(2, 2))
      store = in_memory_store.InMemoryTrajectoryStore[
          trajectory_types.TunixTrajectoryMetadata
      ]()

      async def _agent(ep: _Endpoint, client: _Client) -> _Outcome:
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Solve task 1."},
        ]
        tools = _SAMPLE_TOOLS if use_tools else None
        s0, b0 = await _chat(client, ep, msgs, tools=tools)
        self.assertEqual(s0, 200)
        asst0 = b0["choices"][0]["message"]
        msgs.append(asst0)
        if use_tools:
          tc_id = asst0["tool_calls"][0]["id"]
          self.assertEqual(tc_id, "call_0_0")
          msgs.append({
              "role": "tool",
              "tool_call_id": tc_id,
              "name": "bash",
              "content": "file_a.py",
          })
        else:
          msgs.append({"role": "user", "content": "Now finish."})
        s1, b1 = await _chat(client, ep, msgs, tools=tools)
        self.assertEqual((s1, b1["choices"][0]["finish_reason"]), (200, "stop"))
        ep.end_generation()
        return _Outcome(
            exit_reason=_ExitReason.COMPLETED,
            reward=1.0,
            metrics={"verifier_score": 1.0},
            diagnostics={"instance": family},
        )

      req = datatypes.RolloutRequest(
          prompt="Solve task 1.",
          prompt_id=f"pid_{family}",
          group_index=1,
          metadata={"group_id": "grp_1", "env_config": {"secret": True}},
      )
      driver, res = await _run_session(
          sampler=sampler,
          renderer=renderer,
          runner=_FnRunner(_agent),
          srv_cfg=_rl_cfg(
              preserve_reasoning_on_stripping_template=preserve_reasoning
          ),
          roll_cfg=_roll_cfg(store_routed_experts=True),
          request=req,
          supports_tool_parsing=use_tools,
          trajectory_store=store,
      )
      self.assertIsInstance(driver, session_runner.RolloutEpisodeDriver)
      self.assertTrue(driver.session_id.startswith("sess_"))
      self.assertNotIn(req.traj_id, driver.session_id)
      self.assertTrue(driver.is_done)
      self.assertEqual(driver.committed_turns, 2)
      self.assertEqual(sampler.released_routes, [driver.session_id])
      self.assertIsInstance(res, agent_types.TrajectoryItem)
      assert isinstance(res, agent_types.TrajectoryItem)

      traj = res.traj
      self.assertEqual(traj["status"], "SUCCEEDED")
      self.assertEqual(traj["trajectory_reward"], 1.0)
      self.assertEqual(traj["group_id"], "grp_1")
      self.assertEqual(traj["original_input"], "Solve task 1.")
      self.assertIn(
          "final answer", datatypes.assistant_text(traj["conversation_text"])
      )
      self.assertLen(traj["assistant_turn_lengths"], 2)
      self.assertLen(traj["prompt_tokens"], traj["prompt_length"])
      conv_len = len(traj["conversation_tokens"])
      self.assertLen(traj["conversation_masks"], conv_len)
      self.assertLen(traj["old_logprobs"], conv_len)
      self.assertEqual(traj["old_topk_token_ids"].shape, (conv_len, 2))
      self.assertEqual(
          traj["routed_experts"].shape[0], traj["prompt_length"] + conv_len
      )
      self.assertEqual(traj["policy_versions"], [0, 0])
      self.assertEqual(traj["session_metrics"]["tito_prefix_hit_rate"], 1.0)
      self.assertEqual(traj["session_metrics"]["verifier_score"], 1.0)
      self.assertEqual(
          res.metadata["session_diagnostics"], {"instance": family}
      )
      self.assertNotIn("env_config", res.metadata)
      self.assertEqual(
          res.metadata["template_thinking_preserved"], family == "gemma4"
      )
      self.assertFalse(res.metadata["clipped"])
      self.assertEqual(res.metadata["raw_length"], conv_len)
      self.assertLen(
          driver.get_accumulated_token_ids(), traj["prompt_length"] + conv_len
      )
      stored = store.get_trajectories([req.traj_id])[req.traj_id]
      self.assertLen(stored.steps, 5)
      self.assertEqual((stored.status, stored.total_reward), ("SUCCEEDED", 1.0))
      reconstructed = converter_lib.to_tunix_trajectory(stored)
      self.assertLen(reconstructed.steps, 2)
      self.assertEqual(reconstructed.steps[-1].reward, 1.0)
      self.assertTrue(reconstructed.steps[-1].done)
      self.assertEqual(reconstructed.steps[0].mc_return, 1.0)
      self.assertEqual(reconstructed.steps[1].mc_return, 1.0)
      self.assertIsNotNone(reconstructed.prompt_routed_experts)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("vllm_excludes_last_uint8", True, "uint8"),
      ("full_routing_int16", False, "int16"),
  )
  def test_whole_stream_token_mask_logprob_and_r3_parity_with_staging(
      self,
      excludes_last_token: bool,
      encode_mode: packing.RoutedExpertsEncodeMode,
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3")
      sampler = _ScriptedRLSampler(
          tok,
          [
              "<think>t0</think>CALL:bash<|im_end|>",
              "<think>t1</think>CALL:bash<|im_end|>",
              "<think>t2</think>done!<|im_end|>",
          ],
          routed_experts_excludes_last_token=excludes_last_token,
          topk=3,
          moe_shape=(2, 4),
      )
      roll_cfg = _roll_cfg(
          routed_experts_encode_mode=encode_mode, routed_experts_num_experts=128
      )
      buf = _staging_buf()
      reservation = await _reserve(buf, 512 * 1024)

      async def _agent(ep: _Endpoint, client: _Client) -> _Outcome:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": "start"}]
        for i in range(3):
          code, body = await _chat(client, ep, msgs, tools=_SAMPLE_TOOLS)
          self.assertEqual(code, 200)
          asst = body["choices"][0]["message"]
          msgs.append(asst)
          if i < 2:
            msgs.append({
                "role": "tool",
                "tool_call_id": asst["tool_calls"][0]["id"],
                "name": "bash",
                "content": f"obs_{i}",
            })
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=0.5)

      req = datatypes.RolloutRequest(
          prompt="start", prompt_id="p_parity", stage_routed_experts=True
      )
      _, item = await _run_session(
          sampler=sampler,
          renderer=renderer,
          runner=_FnRunner(_agent),
          roll_cfg=roll_cfg,
          request=req,
          supports_tool_parsing=True,
      )
      self.assertIsInstance(item, agent_types.TrajectoryItem)
      assert isinstance(item, agent_types.TrajectoryItem)
      # Driver leaves inline routed_experts intact; RolloutManager owns staging.
      self.assertIsNone(item.routed_experts_ref)
      self.assertIn("routed_experts", item.traj)
      buf.stage_trajectory_item(reservation, item, traj_id=req.traj_id)
      self.assertIsNotNone(item.routed_experts_ref)
      self.assertNotIn("routed_experts", item.traj)
      self.assertEqual(buf.reserved_bytes, 0)
      assert item.routed_experts_ref is not None
      staged_routed = buf.fetch_staged([item.routed_experts_ref.ref_id])[
          item.routed_experts_ref.ref_id
      ]

      ref = tito_stream.TitoTokenStream(
          max_response_length=roll_cfg.max_response_length,
          max_close_tokens=renderer.max_close_tokens,
          overlong_filter=roll_cfg.overlong_filter,
          routed_experts_encode_mode=encode_mode,
          routed_experts_num_experts=128,
      )
      for idx, (s_req, s_resp) in enumerate(
          zip(sampler.requests, sampler.responses, strict=True)
      ):
        if idx > 0:
          delta = np.asarray(s_req.prompt, dtype=np.int32)[
              ref.build_prompt_tokens().size :
          ]
          self.assertTrue(
              ref.commit_env_tokens(
                  delta, np.zeros(delta.shape, dtype=np.int32)
              )
          )
        assert s_resp.routed_experts is not None
        ref.commit_turn(
            plan=ref.plan_turn(),
            echoed_prompt_tokens=s_resp.prompt_token_ids,
            echoed_prompt_length=int(s_resp.prompt_token_ids.size),
            sampled_token_ids=s_resp.token_ids,
            missing_close_token_ids=renderer.compute_missing_close_tokens(
                s_resp.token_ids
            ),
            sampled_logprobs=s_resp.logprobs,
            topk_token_ids=s_resp.topk_token_ids,
            topk_logprobs=s_resp.topk_logprobs,
            encoded_routing=ref.routing.encode_pure(s_resp.routed_experts),
            policy_version=0,
        )
      ref_t = ref.finalize(status=_TrajStatus.SUCCEEDED)
      for key, expected in (
          ("prompt_tokens", ref_t.prompt_tokens),
          ("conversation_tokens", ref_t.conversation_tokens),
          ("conversation_masks", ref_t.conversation_masks),
          ("old_logprobs", ref_t.old_logprobs),
          ("old_topk_token_ids", ref_t.old_topk_token_ids),
          ("old_topk_logprobs", ref_t.old_topk_logprobs),
      ):
        np.testing.assert_array_equal(item.traj[key], expected)
      self.assertEqual(item.traj["prompt_length"], ref_t.prompt_length)
      self.assertEqual(
          item.traj["assistant_turn_lengths"], ref_t.assistant_turn_lengths
      )
      np.testing.assert_array_equal(staged_routed, ref_t.routed_experts)

    asyncio.run(_run())

  @parameterized.named_parameters(
      (
          "normal_eos",
          "qwen3",
          "hello<|im_end|>",
          None,
          10,
          "stop",
          False,
          1,
      ),
      (
          "alt_eos_at_budget",
          "qwen3",
          "abcdefg<|endoftext|>",
          None,
          10,
          "stop",
          False,
          2,
      ),
      (
          "length_qwen3",
          "qwen3",
          "abcdefghij",
          None,
          10,
          "length",
          True,
          2,
      ),
      (
          "length_llama3",
          "llama3",
          "1234567890",
          None,
          10,
          "length",
          True,
          1,
      ),
      (
          "client_max_tokens",
          "qwen3",
          "1234567890",
          4,
          20,
          "length",
          False,
          2,
      ),
  )
  def test_turn_closure_and_clipped_metadata(
      self,
      family: str,
      reply: str,
      client_max_tokens: int | None,
      max_resp: int,
      expected_finish: str,
      expected_clipped: bool,
      expected_close_count: int,
  ) -> None:

    async def _run() -> None:
      eos_override = (151645, 151643) if family == "qwen3" else None
      tok, renderer = _make_renderer(family, eos_token_ids=eos_override)
      sampler = _ScriptedRLSampler(tok, [reply])
      out: list[tuple[int, dict[str, Any]]] = []
      kw: dict[str, Any] = {}
      if client_max_tokens is not None:
        kw["max_tokens"] = client_max_tokens
      _, item = await _run_session(
          sampler=sampler,
          renderer=renderer,
          runner=_seq_runner(
              [([{"role": "user", "content": "q"}], kw)], out=out
          ),
          roll_cfg=_roll_cfg(
              max_response_length=max_resp,
              eos_tokens=list(renderer.eos_token_ids),
              return_logprobs=(client_max_tokens is None),
          ),
          request=datatypes.RolloutRequest(
              prompt="q", prompt_id="p_close", max_response_length=max_resp
          ),
      )
      self.assertIsInstance(item, agent_types.TrajectoryItem)
      assert isinstance(item, agent_types.TrajectoryItem)
      self.assertEqual(out[0][0], 200)
      self.assertEqual(
          out[0][1]["choices"][0]["finish_reason"], expected_finish
      )
      self.assertEqual(item.metadata["clipped"], expected_clipped)
      self.assertEqual(
          item.traj["status"],
          "MAX_CONTEXT_LIMIT_REACHED" if expected_clipped else "SUCCEEDED",
      )
      self.assertEqual(
          int(np.sum(item.traj["conversation_masks"] == 0)),
          expected_close_count,
      )
      if client_max_tokens is not None:
        self.assertEqual(sampler.requests[0].max_tokens, client_max_tokens)
        self.assertIsNone(item.traj["old_logprobs"])

    asyncio.run(_run())

  def test_prefix_matching_openhands_miniswe_and_422_aborts(self) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      base_cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)

      # 1. OpenHands cosmetic re-render across 3 turns -> counted once.
      oh_out: list[tuple[int, dict[str, Any]]] = []
      u0 = {"role": "user", "content": "u0"}
      oh_m1 = [
          u0,
          {"role": "assistant", "content": "FIRST (reformatted)"},
          {"role": "user", "content": "u1"},
      ]
      oh_m2 = [
          *oh_m1,
          {"role": "assistant", "content": "second reply"},
          {"role": "user", "content": "u2"},
      ]
      _, item1 = await _run_session(
          sampler=_ScriptedRLSampler(
              tok,
              [
                  "first reply<|im_end|>",
                  "second reply<|im_end|>",
                  "third reply<|im_end|>",
              ],
          ),
          renderer=renderer,
          runner=_seq_runner(
              [([u0], {}), (oh_m1, {}), (oh_m2, {})], out=oh_out
          ),
          srv_cfg=base_cfg,
      )
      self.assertEqual([c for c, _ in oh_out], [200, 200, 200])
      self.assertIsInstance(item1, agent_types.TrajectoryItem)
      assert isinstance(item1, agent_types.TrajectoryItem)
      self.assertEqual(
          item1.traj["session_metrics"]["rerendered_replies_total"], 1.0
      )
      self.assertEqual(
          item1.traj["session_metrics"]["tito_prefix_hit_rate"], 1.0
      )
      self.assertTrue(item1.metadata["template_thinking_preserved"])

      # 2. mini-swe-agent dropped reply allowed when allow_dropped_replies=True.
      ms_out: list[tuple[int, dict[str, Any]]] = []
      _, item2 = await _run_session(
          sampler=_ScriptedRLSampler(
              tok, ["unparseable<|im_end|>", "fixed reply<|im_end|>"]
          ),
          renderer=renderer,
          runner=_seq_runner(
              [([u0], {}), ([u0, {"role": "user", "content": "fmt err"}], {})],
              out=ms_out,
              reward=0.5,
          ),
          srv_cfg=_rl_cfg(
              allow_dropped_replies=True,
              preserve_reasoning_on_stripping_template=True,
          ),
      )
      self.assertEqual([c for c, _ in ms_out], [200, 200])
      self.assertIsInstance(item2, agent_types.TrajectoryItem)
      assert isinstance(item2, agent_types.TrajectoryItem)
      self.assertEqual(
          item2.traj["session_metrics"]["dropped_replies_total"], 1.0
      )
      self.assertIn(
          "unparseable",
          datatypes.assistant_text(item2.traj["conversation_text"]),
      )

      # 3. Mid-session tools mutation -> 422; prefix divergence -> 422.
      bad_tool = [
          {"type": "function", "function": {"name": "x", "parameters": {}}}
      ]
      cases = (
          (
              "tools_changed",
              True,
              [
                  ([u0], {"tools": _SAMPLE_TOOLS}),
                  (
                      [
                          u0,
                          {"role": "assistant", "content": "ok"},
                          {"role": "user", "content": "u1"},
                      ],
                      {"tools": bad_tool},
                  ),
              ],
          ),
          (
              "prefix_divergence",
              False,
              [
                  ([u0], {}),
                  (
                      [
                          {"role": "user", "content": "rewritten"},
                          {"role": "assistant", "content": "ok"},
                          {"role": "user", "content": "u1"},
                      ],
                      {},
                  ),
              ],
          ),
      )
      for expected_code, tools_flag, calls in cases:
        out: list[tuple[int, dict[str, Any]]] = []
        _, err = await _run_session(
            sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
            renderer=renderer,
            runner=_seq_runner(calls, out=out),
            srv_cfg=base_cfg,
            supports_tool_parsing=tools_flag,
        )
        self.assertEqual(
            [(out[0][0], "ok"), (out[1][0], out[1][1]["error"]["code"])],
            [(200, "ok"), (422, expected_code)],
        )
        self.assertIsInstance(err, trajectory_types.TrajectoryError)

    asyncio.run(_run())

  def test_stripping_guard_and_class_c_template_error(self) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3.5", preserve_reasoning=False)
      codes: list[tuple[int, str]] = []

      async def _agent(ep: _Endpoint, client: _Client) -> _Outcome:
        c_bad, b_bad = await _chat(
            client,
            ep,
            [
                {"role": "user", "content": "u0"},
                {"role": "system", "content": "mid"},
            ],
        )
        codes.append((c_bad, b_bad["error"]["code"]))
        self.assertIsNone(ep.get_terminal_reason())
        c0, _ = await _chat(client, ep, [{"role": "user", "content": "u0"}])
        codes.append((c0, "ok"))
        c1, b1 = await _chat(
            client,
            ep,
            [
                {"role": "user", "content": "u0"},
                {"role": "assistant", "content": "reply0"},
                {"role": "user", "content": "u1"},
            ],
        )
        codes.append((c1, b1["error"]["code"]))
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      _, res = await _run_session(
          sampler=_ScriptedRLSampler(
              tok, ["reply0<|im_end|>", "reply1<|im_end|>"]
          ),
          renderer=renderer,
          runner=_FnRunner(_agent),
          srv_cfg=_rl_cfg(preserve_reasoning_on_stripping_template=False),
      )
      self.assertEqual(
          codes,
          [
              (400, "template_render_error"),
              (200, "ok"),
              (400, "template_stripping_error"),
          ],
      )
      self.assertIsInstance(res, trajectory_types.TrajectoryError)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("max_turns_gradable", "max_turns", _ExitReason.HARNESS_ERROR, False),
      ("max_turns_overlong_masked", "max_turns", _ExitReason.COMPLETED, True),
      (
          "context_limit_gradable",
          "context_limit",
          _ExitReason.HARNESS_ERROR,
          False,
      ),
  )
  def test_sealed_limits_run_verifier_and_grade(
      self, seal_kind: str, runner_exit: _ExitReason, overlong_filter: bool
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      max_resp = 12 if seal_kind == "context_limit" else 256
      buf = _staging_buf()
      reservation = await _reserve(buf)
      expected_term = (
          _TermReason.MAX_STEPS_REACHED
          if seal_kind == "max_turns"
          else _TermReason.MAX_CONTEXT_LIMIT_REACHED
      )
      expected_status = (
          "MAX_STEPS_REACHED"
          if seal_kind == "max_turns"
          else "MAX_CONTEXT_LIMIT_REACHED"
      )

      async def _agent(ep: _Endpoint, client: _Client) -> _Outcome:
        self.assertEqual(
            (await _chat(client, ep, [{"role": "user", "content": "u0"}]))[0],
            200,
        )
        c1, b1 = await _chat(
            client,
            ep,
            [
                {"role": "user", "content": "u0"},
                {"role": "assistant", "content": "first"},
                {"role": "user", "content": "long observation payload"},
            ],
        )
        self.assertEqual(c1, 400)
        self.assertEqual(ep.get_terminal_reason(), expected_term)
        c2, b2 = await _chat(client, ep, [{"role": "user", "content": "div"}])
        self.assertEqual((c2, b2["error"]["code"]), (400, b1["error"]["code"]))
        ep.end_generation()
        self.assertEqual(ep.get_terminal_reason(), expected_term)
        return _Outcome(exit_reason=runner_exit, reward=0.75)

      req_seal = datatypes.RolloutRequest(
          prompt="u0",
          prompt_id="p_seal",
          max_response_length=max_resp,
          stage_routed_experts=True,
      )
      _, item = await _run_session(
          sampler=_ScriptedRLSampler(
              tok, ["first<|im_end|>"], moe_shape=(2, 2)
          ),
          renderer=renderer,
          runner=_FnRunner(_agent),
          srv_cfg=_rl_cfg(
              max_turns=1 if seal_kind == "max_turns" else 5,
              preserve_reasoning_on_stripping_template=True,
          ),
          roll_cfg=_roll_cfg(
              max_response_length=max_resp, overlong_filter=overlong_filter
          ),
          request=req_seal,
      )
      self.assertIsInstance(item, agent_types.TrajectoryItem)
      assert isinstance(item, agent_types.TrajectoryItem)
      buf.stage_trajectory_item(reservation, item, traj_id=req_seal.traj_id)
      self.assertEqual(item.traj["status"], expected_status)
      self.assertEqual(item.traj["trajectory_reward"], 0.75)
      self.assertEqual(buf.reserved_bytes, 0)
      if overlong_filter:
        self.assertEqual(int(np.sum(item.traj["conversation_masks"])), 0)
        self.assertIsNone(item.routed_experts_ref)
        self.assertEqual(buf.used_bytes, 0)
      else:
        self.assertGreater(int(np.sum(item.traj["conversation_masks"])), 0)
        self.assertIsNotNone(item.routed_experts_ref)

    asyncio.run(_run())

  def test_end_generation_release_idempotency_and_no_phantom_commit(
      self,
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)

      # 1. Immediate route + slot release when idle, idempotent.
      sampler1 = _ScriptedRLSampler(tok, ["patch<|im_end|>"], moe_shape=(2, 2))
      gen_ended = 0

      def _inc() -> None:
        nonlocal gen_ended
        gen_ended += 1

      async def _agent1(ep: _Endpoint, client: _Client) -> _Outcome:
        self.assertEqual(
            (await _chat(client, ep, [{"role": "user", "content": "fix"}]))[0],
            200,
        )
        self.assertEmpty(sampler1.released_routes)
        self.assertEqual(gen_ended, 0)
        ep.end_generation()
        ep.end_generation()
        self.assertEqual(sampler1.released_routes, [ep.session_id])
        self.assertEqual(gen_ended, 1)
        self.assertEqual(ep.get_terminal_reason(), _TermReason.GENERATION_ENDED)
        c, b = await _chat(
            client,
            ep,
            [
                {"role": "user", "content": "fix"},
                {"role": "assistant", "content": "patch"},
                {"role": "user", "content": "more"},
            ],
        )
        self.assertEqual((c, b["error"]["code"]), (400, "generation_ended"))
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      d1, item1 = await _run_session(
          sampler=sampler1,
          renderer=renderer,
          runner=_FnRunner(_agent1),
          srv_cfg=cfg,
          request=datatypes.RolloutRequest(
              prompt="fix", prompt_id="p_eg", stage_routed_experts=True
          ),
          on_generation_ended=_inc,
      )
      self.assertIsInstance(item1, agent_types.TrajectoryItem)
      assert isinstance(item1, agent_types.TrajectoryItem)
      self.assertIn("routed_experts", item1.traj)
      self.assertEqual(sampler1.released_routes, [d1.session_id])
      self.assertEqual(gen_ended, 1)

      # 2. In-flight Turn 1 is cancelled by end_generation() and defers
      #    on_generation_ended + route release until execute_turn() unwinds.
      t1_entered = asyncio.Event()
      t1_allow_unwind = asyncio.Event()
      gen_ended_2 = 0

      def _inc2() -> None:
        nonlocal gen_ended_2
        gen_ended_2 += 1

      def _gate(turn_idx: int, _: Any) -> asyncio.Future[Any] | None:
        if turn_idx != 1:
          return None

        async def _wait_and_unwind() -> None:
          t1_entered.set()
          try:
            await asyncio.sleep(30.0)
          except asyncio.CancelledError:
            await t1_allow_unwind.wait()
            raise

        return asyncio.ensure_future(_wait_and_unwind())

      sampler2 = _ScriptedRLSampler(
          tok,
          ["visible turn0<|im_end|>", "phantom turn1<|im_end|>"],
          on_sample_turn=_gate,
      )
      t1_resp: list[tuple[int, str]] = []

      async def _racing(ep: _Endpoint, client: _Client) -> _Outcome:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": "u0"}]
        self.assertEqual((await _chat(client, ep, msgs))[0], 200)
        msgs.extend([
            {"role": "assistant", "content": "visible turn0"},
            {"role": "user", "content": "u1"},
        ])
        req_task = asyncio.create_task(_chat(client, ep, msgs))
        await asyncio.wait_for(t1_entered.wait(), timeout=5.0)
        ep.end_generation()
        await asyncio.sleep(0.02)
        # Active turn is still unwinding cancellation -> callback deferred.
        self.assertEqual(gen_ended_2, 0)
        self.assertEmpty(sampler2.released_routes)
        t1_allow_unwind.set()
        c, b = await req_task
        t1_resp.append((c, b["error"]["code"]))
        self.assertEqual(gen_ended_2, 1)
        self.assertEqual(sampler2.released_routes, [ep.session_id])
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      d2, item2 = await _run_session(
          sampler=sampler2,
          renderer=renderer,
          runner=_FnRunner(_racing),
          srv_cfg=cfg,
          on_generation_ended=_inc2,
      )
      self.assertEqual(t1_resp, [(400, "generation_ended")])
      self.assertEqual(sampler2.cancelled_count, 1)
      self.assertEqual(gen_ended_2, 1)
      self.assertIsInstance(item2, agent_types.TrajectoryItem)
      assert isinstance(item2, agent_types.TrajectoryItem)
      self.assertEqual(d2.committed_turns, 1)
      self.assertLen(item2.traj["assistant_turn_lengths"], 1)
      asst_text = datatypes.assistant_text(item2.traj["conversation_text"])
      self.assertIn("visible turn0", asst_text)
      self.assertNotIn("phantom turn1", asst_text)
      self.assertEqual(sampler2.released_routes, [d2.session_id])

      # 3. Pre-sample guard: end_generation() between prepare and execute
      #    aborts before invoking sampler.sample().
      sampler3 = _ScriptedRLSampler(tok, ["never<|im_end|>"])
      async with _running_server(cfg, renderer=renderer) as srv3:
        d3 = _make_driver(
            srv=srv3,
            sampler=sampler3,
            renderer=renderer,
            runner=_seq_runner([]),
        )
        parsed = openai_wire.ParsedChatCompletionRequest(
            requested_model=cfg.served_model_name,
            served_model=cfg.served_model_name,
            messages=({"role": "user", "content": "u0"},),
            request_digest="d0",
        )
        prepared = d3.prepare_turn(parsed)
        d3.end_generation()
        with self.assertRaises(openai_wire.SessionSealedError) as ctx:
          await d3.execute_turn(prepared)
        self.assertEqual(ctx.exception.code, "generation_ended")
        self.assertEmpty(sampler3.requests)

      # 4. Paused Turn 1 is cancelled by end_generation() without ever calling
      #    sampler.sample() after resume().
      sampler4 = _ScriptedRLSampler(
          tok, ["turn0<|im_end|>", "never_sampled<|im_end|>"]
      )
      gen_ended_4 = 0

      def _inc4() -> None:
        nonlocal gen_ended_4
        gen_ended_4 += 1

      holder4: list[openai_session_driver.OpenAISessionDriver] = []
      paused_resp: list[tuple[int, str]] = []

      async def _paused_end_gen(ep: _Endpoint, client: _Client) -> _Outcome:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": "u0"}]
        self.assertEqual((await _chat(client, ep, msgs))[0], 200)
        holder4[0].pause()
        msgs.extend([
            {"role": "assistant", "content": "turn0"},
            {"role": "user", "content": "u1"},
        ])
        req_task = asyncio.create_task(_chat(client, ep, msgs))
        await test_utils.wait_until(
            lambda: holder4[0].inflight_phase == "paused"
        )
        ep.end_generation()
        c, b = await req_task
        paused_resp.append((c, b["error"]["code"]))
        holder4[0].resume()
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      async with _running_server(cfg, renderer=renderer) as srv4:
        d4 = _make_driver(
            srv=srv4,
            sampler=sampler4,
            renderer=renderer,
            runner=_FnRunner(_paused_end_gen),
            on_generation_ended=_inc4,
        )
        holder4.append(d4)
        item4 = await d4.run_episode()
      self.assertEqual(paused_resp, [(400, "generation_ended")])
      self.assertLen(sampler4.requests, 1)
      self.assertEqual(gen_ended_4, 1)
      self.assertIsInstance(item4, agent_types.TrajectoryItem)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("zero_turn", 0, _ExitReason.COMPLETED, 1.0, "EmptySessionError"),
      ("infra_error", 1, _ExitReason.INFRA_ERROR, None, "RunnerInfraError"),
      (
          "verifier_err",
          1,
          _ExitReason.VERIFIER_ERROR,
          None,
          "RunnerVerifierError",
      ),
      ("open_harness", 1, _ExitReason.HARNESS_ERROR, 0.0, "RunnerHarnessError"),
      ("missing_reward", 1, _ExitReason.COMPLETED, None, "MissingRewardError"),
  )
  def test_error_outcomes_return_trajectory_error_and_release_route(
      self,
      num_turns: int,
      exit_reason: _ExitReason,
      reward: float | None,
      expected_err_type: str,
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3")
      sampler = _ScriptedRLSampler(tok, ["ok<|im_end|>"], moe_shape=(2, 2))
      calls = [([{"role": "user", "content": "hi"}], {})] if num_turns else []
      req = datatypes.RolloutRequest(
          prompt="hi", prompt_id="p_err", stage_routed_experts=True
      )
      driver, err = await _run_session(
          sampler=sampler,
          renderer=renderer,
          runner=_seq_runner(
              calls,
              reward=reward,
              exit_reason=exit_reason,
              diagnostics={"phase": "test"},
          ),
          request=req,
      )
      self.assertIsInstance(err, trajectory_types.TrajectoryError)
      assert isinstance(err, trajectory_types.TrajectoryError)
      self.assertEqual(err.error_type, expected_err_type)
      self.assertEqual(err.trajectory_id, req.traj_id)
      self.assertEqual(err.metadata["session_diagnostics"], {"phase": "test"})
      self.assertEqual(sampler.released_routes, [driver.session_id])

    asyncio.run(_run())

  def test_turn0_aborts_ignored_stop_and_runner_exception(self) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3")
      sampler = _ScriptedRLSampler(tok, ["ok<|im_end|>"])

      # Dense default: RolloutConfig.max_prompt_length is NOT enforced unless
      # stage_routed_experts=True or explicit ctor max_prompt_length is given.
      out_dense: list[tuple[int, dict[str, Any]]] = []
      _, item_dense = await _run_session(
          sampler=sampler,
          renderer=renderer,
          runner=_seq_runner(
              [([{"role": "user", "content": "x" * 60}], {})], out=out_dense
          ),
          roll_cfg=_roll_cfg(max_prompt_length=10),
          request=datatypes.RolloutRequest(
              prompt="x" * 60, prompt_id="p_dense", stage_routed_experts=False
          ),
      )
      self.assertEqual(out_dense[0][0], 200)
      self.assertIsInstance(item_dense, agent_types.TrajectoryItem)

      # Staged routing AND explicit ctor cap enforce max_prompt_length -> 400.
      for staged, explicit_cap in ((True, None), (False, 10)):
        out1: list[tuple[int, dict[str, Any]]] = []
        _, e1 = await _run_session(
            sampler=sampler,
            renderer=renderer,
            runner=_seq_runner(
                [([{"role": "user", "content": "x" * 60}], {})], out=out1
            ),
            roll_cfg=_roll_cfg(max_prompt_length=10),
            request=datatypes.RolloutRequest(
                prompt="x" * 60,
                prompt_id="p_long",
                stage_routed_experts=staged,
            ),
            max_prompt_length=explicit_cap,
        )
        self.assertEqual(
            (out1[0][0], out1[0][1]["error"]["code"]),
            (400, "prompt_too_long"),
        )
        self.assertIsInstance(e1, trajectory_types.TrajectoryError)

      out2: list[tuple[int, dict[str, Any]]] = []
      _, e2 = await _run_session(
          sampler=sampler,
          renderer=renderer,
          runner=_seq_runner(
              [([{"role": "user", "content": "hi"}], {})], out=out2
          ),
          roll_cfg=_roll_cfg(max_response_length=2),
          request=datatypes.RolloutRequest(
              prompt="hi", prompt_id="p_z", max_response_length=2
          ),
      )
      self.assertEqual(
          (out2[0][0], out2[0][1]["error"]["code"]),
          (400, "context_limit_reached"),
      )
      self.assertIsInstance(e2, trajectory_types.TrajectoryError)
      assert isinstance(e2, trajectory_types.TrajectoryError)
      self.assertEqual(e2.error_type, "EmptySessionError")

      # Client `stop` strings are ignored in RL_SESSION (server-authoritative
      # EOS/stop policy) even when sampler.supports_stop_strings is False.
      out3: list[tuple[int, dict[str, Any]]] = []
      stop_sampler = _ScriptedRLSampler(
          tok, ["ok<|im_end|>"], supports_stop_strings=False
      )
      _, item3 = await _run_session(
          sampler=stop_sampler,
          renderer=renderer,
          runner=_seq_runner(
              [([{"role": "user", "content": "hi"}], {"stop": ["DONE"]})],
              out=out3,
          ),
      )
      self.assertEqual(out3[0][0], 200)
      self.assertIsNone(stop_sampler.requests[0].stop)
      self.assertIsInstance(item3, agent_types.TrajectoryItem)

      async def _boom(_: _Endpoint) -> _Outcome:
        raise RuntimeError("runner exploded")

      d4, e4 = await _run_session(
          sampler=sampler,
          renderer=renderer,
          runner=_FnRunner(_boom, with_client=False),
      )
      self.assertIsInstance(e4, trajectory_types.TrajectoryError)
      assert isinstance(e4, trajectory_types.TrajectoryError)
      self.assertEqual(e4.error_type, "RuntimeError")
      self.assertIn("runner exploded", e4.error_message)
      self.assertIn(d4.session_id, sampler.released_routes)

    asyncio.run(_run())

  def test_error_attribution_non_outcome_and_internal_runner_cancel(
      self,
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)
      store = in_memory_store.InMemoryTrajectoryStore[
          trajectory_types.TunixTrajectoryMetadata
      ]()

      # 1. Late on_fatal_error after end_generation() is ignored.
      holder: list[openai_session_driver.OpenAISessionDriver] = []

      async def _late_fatal_agent(ep: _Endpoint, client: _Client) -> _Outcome:
        self.assertEqual(
            (await _chat(client, ep, [{"role": "user", "content": "u0"}]))[0],
            200,
        )
        ep.end_generation()
        holder[0].on_fatal_error(RuntimeError("late sampler failure"))
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      async with _running_server(cfg, renderer=renderer) as srv:
        d1 = _make_driver(
            srv=srv,
            sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
            renderer=renderer,
            runner=_FnRunner(_late_fatal_agent),
        )
        holder.append(d1)
        item1 = await d1.run_episode()
      self.assertIsInstance(item1, agent_types.TrajectoryItem)
      assert isinstance(item1, agent_types.TrajectoryItem)
      self.assertEqual(item1.traj["status"], "SUCCEEDED")

      # 2. Root-cause 422 SessionFatalError takes precedence over runner crash.
      crash_422_codes: list[int] = []

      async def _crash_on_422(ep: _Endpoint, client: _Client) -> _Outcome:
        c0, _ = await _chat(client, ep, [{"role": "user", "content": "u0"}])
        crash_422_codes.append(c0)
        code, _ = await _chat(
            client,
            ep,
            [
                {"role": "user", "content": "diverged"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "u1"},
            ],
        )
        crash_422_codes.append(code)
        raise RuntimeError("http 422 sdk crash")

      _, e2 = await _run_session(
          sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
          renderer=renderer,
          runner=_FnRunner(_crash_on_422),
          srv_cfg=cfg,
      )
      self.assertEqual(crash_422_codes, [200, 422])
      self.assertIsInstance(e2, trajectory_types.TrajectoryError)
      assert isinstance(e2, trajectory_types.TrajectoryError)
      self.assertEqual(e2.error_type, "SessionFatalError")
      self.assertIn("History prefix diverged", e2.error_message)

      # 3. Runner returning None or raising internal CancelledError produces
      #    TrajectoryError, sets is_done, and marks FAILED.
      async def _return_none(_: _Endpoint) -> Any:
        return None

      async def _internal_cancel(_: _Endpoint) -> _Outcome:
        raise asyncio.CancelledError("internal sub-task cancel")

      for fn, expected_type, pid in (
          (_return_none, "TypeError", "p_none"),
          (_internal_cancel, "RuntimeError", "p_intcan"),
      ):
        req = datatypes.RolloutRequest(
            prompt="u0", prompt_id=pid, stage_routed_experts=True
        )
        d, err = await _run_session(
            sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
            renderer=renderer,
            runner=_FnRunner(fn, with_client=False),
            request=req,
            trajectory_store=store,
        )
        self.assertIsInstance(err, trajectory_types.TrajectoryError)
        assert isinstance(err, trajectory_types.TrajectoryError)
        self.assertEqual(err.error_type, expected_type)
        self.assertTrue(d.is_done)
        self.assertEqual(
            store.get_trajectories_metadata([req.traj_id])[req.traj_id].status,
            "FAILED",
        )

    asyncio.run(_run())

  def test_pause_resume_weight_sync_and_policy_versions(self) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      entered = [asyncio.Event(), asyncio.Event()]
      release = [asyncio.Event(), asyncio.Event()]

      def _gate(turn_idx: int, _: Any) -> asyncio.Future[Any]:
        entered[turn_idx].set()
        return asyncio.ensure_future(release[turn_idx].wait())

      sampler = _ScriptedRLSampler(
          tok, ["turn0<|im_end|>", "turn1<|im_end|>"], on_sample_turn=_gate
      )
      cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)
      live_pv = [2]
      fake_now = [100.0]
      t1_started = asyncio.Event()

      async def _agent(ep: _Endpoint, client: _Client) -> _Outcome:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": "u0"}]
        self.assertEqual((await _chat(client, ep, msgs))[0], 200)
        msgs.extend([
            {"role": "assistant", "content": "turn0"},
            {"role": "user", "content": "u1"},
        ])
        t1_started.set()
        self.assertEqual((await _chat(client, ep, msgs))[0], 200)
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      req = datatypes.RolloutRequest(
          prompt="u0", prompt_id="p_sync", target_policy_version=1
      )
      async with _running_server(cfg, renderer=renderer) as srv:
        driver = _make_driver(
            srv=srv,
            sampler=sampler,
            renderer=renderer,
            runner=_FnRunner(_agent),
            request=req,
            policy_version_fn=lambda: live_pv[0],
            clock=lambda: fake_now[0],
        )
        ep_task = asyncio.create_task(driver.run_episode())
        await asyncio.wait_for(entered[0].wait(), timeout=5.0)
        self.assertEqual(driver.inflight_phase, "sampling")
        fake_now[0] = 100.2
        driver.pause()
        self.assertTrue(driver.is_paused)
        release[0].set()

        await asyncio.wait_for(t1_started.wait(), timeout=5.0)
        await test_utils.wait_until(lambda: driver.inflight_phase == "paused")
        self.assertFalse(entered[1].is_set())

        fake_now[0] = 101.95
        live_pv[0] = 5
        driver.resume()
        self.assertFalse(driver.is_paused)
        await asyncio.wait_for(entered[1].wait(), timeout=5.0)
        self.assertEqual(driver.inflight_phase, "sampling")
        fake_now[0] = 102.25
        release[1].set()

        item = await asyncio.wait_for(ep_task, timeout=5.0)
        self.assertIsInstance(item, agent_types.TrajectoryItem)
        assert isinstance(item, agent_types.TrajectoryItem)
        self.assertEqual(driver.inflight_phase, "env")
        self.assertEqual(item.traj["policy_versions"], [2, 5])
        self.assertEqual(
            [r.cache_salt for r in sampler.requests], ["policy_v2", "policy_v2"]
        )
        self.assertEqual(
            [r.request_id for r in sampler.requests],
            [f"{driver.session_id}:t0:a0", f"{driver.session_id}:t1:a0"],
        )
        self.assertAlmostEqual(item.traj["sampler_time_s"], 0.5)
        self.assertAlmostEqual(
            item.traj["session_metrics"]["pause_wait_seconds"], 1.75
        )

    asyncio.run(_run())

  def test_duplicate_traj_id_sessions_and_pause_aware_timeout(self) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)

      # 1. Concurrent duplicate-traj_id drivers emit distinct request_ids.
      shared_sampler = _ScriptedRLSampler(tok, ["ok<|im_end|>"])
      req_a = datatypes.RolloutRequest(prompt="u0", prompt_id="p_dup")
      async with _running_server(cfg, renderer=renderer) as srv:
        one_turn = _seq_runner([([{"role": "user", "content": "u0"}], {})])
        da = _make_driver(
            srv=srv,
            sampler=shared_sampler,
            renderer=renderer,
            runner=one_turn,
            request=req_a,
            traj_id="shared_traj",
        )
        db = _make_driver(
            srv=srv,
            sampler=shared_sampler,
            renderer=renderer,
            runner=one_turn,
            request=req_a,
            traj_id="shared_traj",
        )
        ia, ib = await asyncio.gather(da.run_episode(), db.run_episode())
      self.assertIsInstance(ia, agent_types.TrajectoryItem)
      self.assertIsInstance(ib, agent_types.TrajectoryItem)
      self.assertNotEqual(da.session_id, db.session_id)
      self.assertEqual(
          {r.request_id for r in shared_sampler.requests},
          {f"{da.session_id}:t0:a0", f"{db.session_id}:t0:a0"},
      )
      self.assertEqual(
          {r.route_key for r in shared_sampler.requests},
          {da.session_id, db.session_id},
      )

      # 2. Pause longer than episode_timeout_s (mid-episode and pre-start)
      #    suspends the timeout countdown and completes SUCCEEDED.
      entered, release = asyncio.Event(), asyncio.Event()

      def _gate(turn_idx: int, _: Any) -> asyncio.Future[Any] | None:
        if turn_idx != 0:
          return None
        entered.set()
        return asyncio.ensure_future(release.wait())

      async with _running_server(cfg, renderer=renderer) as srv:
        d_mid = _make_driver(
            srv=srv,
            sampler=_ScriptedRLSampler(
                tok, ["ok<|im_end|>"], on_sample_turn=_gate
            ),
            renderer=renderer,
            runner=_seq_runner([([{"role": "user", "content": "u0"}], {})]),
            roll_cfg=_roll_cfg(episode_timeout=0.15),
        )
        t_mid = asyncio.create_task(d_mid.run_episode())
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        d_mid.pause()
        await asyncio.sleep(0.3)
        d_mid.resume()
        release.set()
        i_mid = await asyncio.wait_for(t_mid, timeout=5.0)
        self.assertIsInstance(i_mid, agent_types.TrajectoryItem)
        assert isinstance(i_mid, agent_types.TrajectoryItem)
        self.assertEqual(i_mid.traj["status"], "SUCCEEDED")

        d_pre = _make_driver(
            srv=srv,
            sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
            renderer=renderer,
            runner=_seq_runner([([{"role": "user", "content": "u0"}], {})]),
            roll_cfg=_roll_cfg(episode_timeout=0.15),
        )
        d_pre.pause()
        t_pre = asyncio.create_task(d_pre.run_episode())
        await asyncio.sleep(0.3)
        self.assertFalse(t_pre.done())
        d_pre.resume()
        i_pre = await asyncio.wait_for(t_pre, timeout=5.0)
        self.assertIsInstance(i_pre, agent_types.TrajectoryItem)
        assert isinstance(i_pre, agent_types.TrajectoryItem)
        self.assertEqual(i_pre.traj["status"], "SUCCEEDED")

    asyncio.run(_run())

  def test_r3_length_mismatch_and_store_failure_safety(self) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3")
      one_turn = _seq_runner([([{"role": "user", "content": "hi"}], {})])
      # Pass exact P + G rows under routed_experts_excludes_last_token=True:
      # RouterReplayAssembler accepts [P, P + G], so only
      # _validate_turn_routed_experts() rejects the off-by-one length.
      turn0_prompt_len = int(
          renderer.render_turn0([{"role": "user", "content": "hi"}]).size
      )
      turn0_gen_len = len(
          tok.encode("hello<|im_end|>", add_special_tokens=False)
      )
      _, err = await _run_session(
          sampler=_ScriptedRLSampler(
              tok,
              [
                  _TurnScript(
                      text="hello<|im_end|>",
                      routed_len_override=turn0_prompt_len + turn0_gen_len,
                  )
              ],
              moe_shape=(2, 2),
          ),
          renderer=renderer,
          runner=one_turn,
          request=datatypes.RolloutRequest(
              prompt="hi", prompt_id="p_r3bad", stage_routed_experts=True
          ),
      )
      self.assertIsInstance(err, trajectory_types.TrajectoryError)
      assert isinstance(err, trajectory_types.TrajectoryError)
      self.assertEqual(err.error_type, "ValueError")
      self.assertIn("routed_experts len", err.error_message)

      # Sampler ErrorInfo and echoed prompt mismatch abort cleanly.
      for script, expected_msg in (
          (
              _TurnScript(
                  error=datatypes.ErrorInfo(
                      error_type="BackendError", message="engine crash"
                  )
              ),
              "BackendError",
          ),
          (
              _TurnScript(text="ok<|im_end|>", echo_prompt_override=[999, 998]),
              "echoed prompt",
          ),
          (
              _TurnScript(text="partial", finish_reason="abort"),
              "finish_reason='abort'",
          ),
      ):
        _, err_bad = await _run_session(
            sampler=_ScriptedRLSampler(tok, [script]),
            renderer=renderer,
            runner=one_turn,
            request=datatypes.RolloutRequest(
                prompt="hi", prompt_id="p_bad_s", stage_routed_experts=True
            ),
        )
        self.assertIsInstance(err_bad, trajectory_types.TrajectoryError)
        assert isinstance(err_bad, trajectory_types.TrajectoryError)
        self.assertIn(expected_msg, err_bad.error_message)

      class _FailingStore:

        def __init__(self) -> None:
          self.turns_at_write: list[int] = []

        def add_step(self, step: Any, metadata: Any) -> None:
          del step, metadata
          self.turns_at_write.append(driver2.committed_turns)
          raise RuntimeError("disk full")

        def update_metadata(self, metadata: Any) -> None:
          del metadata
          raise RuntimeError("disk full")

        def update_metrics(self, trajectory_id: str, metrics: Any) -> None:
          del trajectory_id, metrics

        def flush(self) -> None:
          pass

        def close(self) -> None:
          pass

      failing = _FailingStore()
      async with _running_server(_rl_cfg(), renderer=renderer) as srv:
        driver2 = _make_driver(
            srv=srv,
            sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
            renderer=renderer,
            runner=one_turn,
            trajectory_store=failing,  # pyrefly: ignore[bad-argument-type]
        )
        item2 = await driver2.run_episode()
        self.assertIsInstance(item2, agent_types.TrajectoryItem)
        # Both per-turn and terminal store writes run after Turn 1 commits.
        self.assertEqual(failing.turns_at_write, [1, 1])

    asyncio.run(_run())

  def test_timeout_outer_cancel_during_teardown_and_late_runner_error(
      self,
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3")
      store = in_memory_store.InMemoryTrajectoryStore[
          trajectory_types.TunixTrajectoryMetadata
      ]()

      # 1. Normal episode_timeout_s -> seals/unregisters AND releases idle
      #    route/slot BEFORE runner teardown (blocking phantom turns and
      #    late-error hijack of TIMEOUT).
      teardown_ran = False
      teardown_http_status: list[int] = []
      teardown_release_snapshot: list[tuple[list[str], int]] = []
      idle_gen_ended = 0
      turn0_done = asyncio.Event()

      def _inc_idle_gen_ended() -> None:
        nonlocal idle_gen_ended
        idle_gen_ended += 1

      async def _hang(ep: _Endpoint, client: _Client) -> _Outcome:
        nonlocal teardown_ran
        self.assertEqual(
            (await _chat(client, ep, [{"role": "user", "content": "hi"}]))[0],
            200,
        )
        turn0_done.set()
        try:
          await asyncio.sleep(10.0)
        except asyncio.CancelledError:
          teardown_ran = True
          # Idle route + slot must already be released before runner teardown.
          teardown_release_snapshot.append(
              (list(sampler1.released_routes), idle_gen_ended)
          )
          # Session must already be unregistered before runner teardown runs.
          late_status, _ = await _chat(
              client,
              ep,
              [
                  {"role": "user", "content": "hi"},
                  {"role": "assistant", "content": "ok"},
                  {"role": "user", "content": "late phantom"},
              ],
          )
          teardown_http_status.append(late_status)
          raise
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      sampler1 = _ScriptedRLSampler(
          tok, ["ok<|im_end|>", "phantom<|im_end|>"], moe_shape=(2, 2)
      )
      fake_now = [100.0]
      async with _running_server(
          _rl_cfg(teardown_timeout_s=1.0), renderer=renderer
      ) as srv1:
        d1 = _make_driver(
            srv=srv1,
            sampler=sampler1,
            renderer=renderer,
            runner=_FnRunner(_hang),
            roll_cfg=_roll_cfg(episode_timeout=10.0),
            request=datatypes.RolloutRequest(
                prompt="hi", prompt_id="p_to", stage_routed_experts=True
            ),
            on_generation_ended=_inc_idle_gen_ended,
            clock=lambda: fake_now[0],
        )
        t1 = asyncio.create_task(d1.run_episode())
        await asyncio.wait_for(turn0_done.wait(), timeout=5.0)
        fake_now[0] = 111.0
        d1.pause()
        d1.resume()
        item1 = await asyncio.wait_for(t1, timeout=5.0)
      self.assertTrue(teardown_ran)
      self.assertEqual(teardown_release_snapshot, [([d1.session_id], 1)])
      self.assertEqual(idle_gen_ended, 1)
      self.assertEqual(teardown_http_status, [410])
      self.assertEqual(d1.committed_turns, 1)
      self.assertIsInstance(item1, agent_types.TrajectoryItem)
      assert isinstance(item1, agent_types.TrajectoryItem)
      self.assertEqual(item1.traj["status"], "TIMEOUT")
      self.assertEqual(item1.traj["trajectory_reward"], 0.0)
      self.assertFalse(item1.is_valid)
      self.assertEqual(sampler1.released_routes, [d1.session_id])

      # 2. Outer ep_task.cancel() during timeout teardown -> CancelledError.
      in_teardown = asyncio.Event()

      async def _slow_teardown(_: _Endpoint) -> _Outcome:
        try:
          await asyncio.sleep(30.0)
        except asyncio.CancelledError:
          in_teardown.set()
          await asyncio.sleep(5.0)
          raise
        return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

      req2 = datatypes.RolloutRequest(
          prompt="hi", prompt_id="p_tocan", stage_routed_experts=True
      )
      async with _running_server(
          _rl_cfg(teardown_timeout_s=2.0), renderer=renderer
      ) as srv:
        d2 = _make_driver(
            srv=srv,
            sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
            renderer=renderer,
            runner=_FnRunner(_slow_teardown, with_client=False),
            roll_cfg=_roll_cfg(episode_timeout=0.05),
            request=req2,
            trajectory_store=store,
        )
        ep_task = asyncio.create_task(d2.run_episode())
        await asyncio.wait_for(in_teardown.wait(), timeout=5.0)
        ep_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await ep_task
        self.assertTrue(d2.is_done)
        self.assertEqual(d2.get_terminal_reason(), _TermReason.CANCELLED)
        meta2 = store.get_trajectories_metadata([req2.traj_id])[req2.traj_id]
        self.assertEqual(meta2.status, "CANCELLED")

      # 3. Runner outliving teardown_timeout_s & raising emits no loop error.
      loop = asyncio.get_running_loop()
      loop_errors: list[dict[str, Any]] = []
      prev = loop.get_exception_handler()
      loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))
      try:
        late_done = asyncio.Event()

        async def _late_boom(_: _Endpoint) -> _Outcome:
          try:
            await asyncio.sleep(30.0)
          except asyncio.CancelledError:
            await asyncio.sleep(0.12)
            late_done.set()
            raise RuntimeError("late teardown boom") from None
          return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

        _, err3 = await _run_session(
            sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
            renderer=renderer,
            runner=_FnRunner(_late_boom, with_client=False),
            srv_cfg=_rl_cfg(teardown_timeout_s=0.04),
            roll_cfg=_roll_cfg(episode_timeout=0.05),
        )
        self.assertIsInstance(err3, trajectory_types.TrajectoryError)
        await asyncio.wait_for(late_done.wait(), timeout=5.0)
        await asyncio.sleep(0.05)
        self.assertEmpty(loop_errors)
      finally:
        loop.set_exception_handler(prev)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("direct_task_cancel", False),
      ("rollout_manager_driver_then_task_cancel", True),
  )
  def test_cancel_mid_turn_awaits_detached_task_and_pre_start_cancel(
      self, call_driver_cancel_first: bool
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3")
      store = in_memory_store.InMemoryTrajectoryStore[
          trajectory_types.TunixTrajectoryMetadata
      ]()

      async with _running_server(_rl_cfg(), renderer=renderer) as srv:
        if call_driver_cancel_first:
          ran, gen_ended = False, 0

          def _inc() -> None:
            nonlocal gen_ended
            gen_ended += 1

          async def _never(_: _Endpoint) -> _Outcome:
            nonlocal ran
            ran = True
            return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

          d_pre = _make_driver(
              srv=srv,
              sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
              renderer=renderer,
              runner=_FnRunner(_never, with_client=False),
              on_generation_ended=_inc,
          )
          d_pre.cancel()
          self.assertTrue(d_pre.is_done)
          self.assertEqual(gen_ended, 1)
          with self.assertRaises(asyncio.CancelledError):
            await d_pre.run_episode()
          self.assertFalse(ran)

        entered, cleanup_done = asyncio.Event(), asyncio.Event()

        def _gate(unused_turn: int, unused_req: Any) -> asyncio.Future[None]:
          del unused_turn, unused_req

          async def _block() -> None:
            try:
              entered.set()
              await asyncio.sleep(30.0)
            except asyncio.CancelledError:
              await asyncio.sleep(0.05)
              cleanup_done.set()
              raise

          return asyncio.ensure_future(_block())

        sampler = _ScriptedRLSampler(
            tok, ["never<|im_end|>"], on_sample_turn=_gate
        )
        req_mid = datatypes.RolloutRequest(
            prompt="hi", prompt_id="p_can", stage_routed_experts=True
        )
        runner_cleanup_done = asyncio.Event()

        async def _runner_with_cleanup(
            ep: _Endpoint, client: _Client
        ) -> _Outcome:
          try:
            await _chat(client, ep, [{"role": "user", "content": "hi"}])
          except asyncio.CancelledError:
            await asyncio.sleep(0.02)
            runner_cleanup_done.set()
            raise
          return _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)

        driver = _make_driver(
            srv=srv,
            sampler=sampler,
            renderer=renderer,
            runner=_FnRunner(_runner_with_cleanup),
            request=req_mid,
            trajectory_store=store,
        )
        ep_task = asyncio.create_task(driver.run_episode())
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        self.assertEqual(driver.inflight_phase, "sampling")
        if call_driver_cancel_first:
          driver.cancel()
          # Started episodes stay is_done=False until detached turn drains.
          self.assertFalse(driver.is_done)
        ep_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await ep_task

        self.assertTrue(cleanup_done.is_set())
        self.assertTrue(runner_cleanup_done.is_set())
        self.assertEqual(sampler.cancelled_count, 1)
        self.assertTrue(driver.is_done)
        self.assertEqual(driver.inflight_phase, "env")
        self.assertEqual(set(sampler.released_routes), {driver.session_id})
        self.assertEqual(
            store.get_trajectories_metadata([req_mid.traj_id])[
                req_mid.traj_id
            ].status,
            "CANCELLED",
        )

    asyncio.run(_run())

  def test_register_and_finalize_failures_release_slot(
      self,
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)

      # 1. Stopped server fails register_session() without leaking slot.
      stopped_srv = openai_server.OpenAIRolloutServer(
          cfg, worker_id="w-driver-test", renderer=renderer
      )
      await stopped_srv.start()
      await stopped_srv.stop()
      gen_ended = 0

      def _inc() -> None:
        nonlocal gen_ended
        gen_ended += 1

      store = in_memory_store.InMemoryTrajectoryStore[
          trajectory_types.TunixTrajectoryMetadata
      ]()
      req1 = datatypes.RolloutRequest(
          prompt="u0", prompt_id="p_regfail", stage_routed_experts=True
      )
      d1 = _make_driver(
          srv=stopped_srv,
          sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
          renderer=renderer,
          runner=_FnRunner(
              lambda _: asyncio.sleep(
                  0, _Outcome(exit_reason=_ExitReason.COMPLETED, reward=1.0)
              ),
              with_client=False,
          ),
          request=req1,
          trajectory_store=store,
          on_generation_ended=_inc,
      )
      with self.assertRaisesRegex(RuntimeError, "stopped"):
        await d1.run_episode()
      self.assertTrue(d1.is_done)
      self.assertEqual(gen_ended, 1)
      self.assertEqual(
          store.get_trajectories_metadata([req1.traj_id])[req1.traj_id].status,
          "FAILED",
      )

      # 2. _stream.finalize() raising (cross-turn top-k mismatch) marks FAILED.
      u0 = {"role": "user", "content": "u0"}
      two_turns = _seq_runner([
          ([u0], {}),
          (
              [
                  u0,
                  {"role": "assistant", "content": "turn0"},
                  {"role": "user", "content": "u1"},
              ],
              {},
          ),
      ])
      req2 = datatypes.RolloutRequest(
          prompt="u0", prompt_id="p_finerr", stage_routed_experts=True
      )
      d2, err2 = await _run_session(
          sampler=_ScriptedRLSampler(
              tok,
              [
                  _TurnScript(text="turn0<|im_end|>", emit_topk=True),
                  _TurnScript(text="turn1<|im_end|>", emit_topk=False),
              ],
              topk=2,
              moe_shape=(2, 2),
          ),
          renderer=renderer,
          runner=two_turns,
          srv_cfg=cfg,
          request=req2,
          trajectory_store=store,
      )
      self.assertIsInstance(err2, trajectory_types.TrajectoryError)
      assert isinstance(err2, trajectory_types.TrajectoryError)
      self.assertEqual(err2.error_type, "ValueError")
      self.assertIn("top-k", err2.error_message)
      self.assertTrue(d2.is_done)
      self.assertEqual(
          store.get_trajectories_metadata([req2.traj_id])[req2.traj_id].status,
          "FAILED",
      )

    asyncio.run(_run())

  def test_post_commit_truncation_overlong_filter_0tok_clip_and_hit_rate(
      self,
  ) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)

      # 1. Single-turn truncation at max_response_length seals
      #    MAX_CONTEXT_LIMIT_REACHED without Turn 1, activating overlong_filter.
      _, item1 = await _run_session(
          sampler=_ScriptedRLSampler(tok, ["abcdefghij"]),
          renderer=renderer,
          runner=_seq_runner([([{"role": "user", "content": "q"}], {})]),
          srv_cfg=cfg,
          roll_cfg=_roll_cfg(
              max_response_length=10,
              eos_tokens=list(renderer.eos_token_ids),
              overlong_filter=True,
          ),
          request=datatypes.RolloutRequest(
              prompt="q", prompt_id="p_overlong", max_response_length=10
          ),
      )
      self.assertIsInstance(item1, agent_types.TrajectoryItem)
      assert isinstance(item1, agent_types.TrajectoryItem)
      self.assertEqual(item1.traj["status"], "MAX_CONTEXT_LIMIT_REACHED")
      self.assertTrue(item1.metadata["clipped"])
      self.assertEqual(int(np.sum(item1.traj["conversation_masks"])), 0)
      self.assertFalse(item1.is_valid)

      # 2. 0-token continuation hitting max_response_length still marks clipped.
      meta_0tok: dict[str, Any] = {}
      openai_session_driver._annotate_response_budget(
          traj_id="t_0tok",
          conversation_tokens=np.array([1, 2, 3, 4], dtype=np.int32),
          last_finish_reason="length",
          max_response_length=4,
          metadata=meta_0tok,
      )
      self.assertTrue(meta_0tok["clipped"])
      self.assertEqual(meta_0tok["raw_length"], 4)

      # 3. Template-render-failed (400) continuation turn passes prefix match
      #    but must not inflate prefix match counters.
      tok35, renderer35 = _make_renderer("qwen3.5", preserve_reasoning=True)
      u0 = {"role": "user", "content": "u0"}
      out_hit: list[tuple[int, dict[str, Any]]] = []
      d3, item3 = await _run_session(
          sampler=_ScriptedRLSampler(
              tok35, ["first<|im_end|>", "second<|im_end|>"]
          ),
          renderer=renderer35,
          runner=_seq_runner(
              [
                  ([u0], {}),
                  # Mid-conversation system message passes match_history_prefix
                  # then fails render_delta_tokens with 400.
                  (
                      [
                          u0,
                          {"role": "assistant", "content": "first"},
                          {"role": "system", "content": "mid"},
                      ],
                      {},
                  ),
                  (
                      [
                          u0,
                          {"role": "assistant", "content": "first"},
                          {"role": "user", "content": "u1"},
                      ],
                      {},
                  ),
              ],
              out=out_hit,
          ),
          srv_cfg=cfg,
      )
      self.assertEqual([c for c, _ in out_hit], [200, 400, 200])
      self.assertEqual(out_hit[1][1]["error"]["code"], "template_render_error")
      self.assertIsInstance(item3, agent_types.TrajectoryItem)
      assert isinstance(item3, agent_types.TrajectoryItem)
      # Rejected Turn 1 was neither counted as a hit nor an attempt.
      self.assertEqual(d3._prefix_match_attempts, 1)  # pylint: disable=protected-access
      self.assertEqual(d3._prefix_match_hits, 1)  # pylint: disable=protected-access
      self.assertAlmostEqual(
          item3.traj["session_metrics"]["tito_prefix_hit_rate"], 1.0
      )

    asyncio.run(_run())

  def test_stream_lock_after_finalize_and_double_cancel_drain(self) -> None:
    async def _run() -> None:
      tok, renderer = _make_renderer("qwen3", preserve_reasoning=True)
      cfg = _rl_cfg(preserve_reasoning_on_stripping_template=True)

      # 1. prepare_turn() after stream finalize fails fast with
      #    SessionGoneError.
      d_fin, item_fin = await _run_session(
          sampler=_ScriptedRLSampler(tok, ["ok<|im_end|>"]),
          renderer=renderer,
          runner=_seq_runner([([{"role": "user", "content": "u0"}], {})]),
          srv_cfg=cfg,
      )
      self.assertIsInstance(item_fin, agent_types.TrajectoryItem)
      parsed = openai_wire.ParsedChatCompletionRequest(
          requested_model=cfg.served_model_name,
          served_model=cfg.served_model_name,
          messages=(
              {"role": "user", "content": "u0"},
              {"role": "assistant", "content": "ok"},
              {"role": "user", "content": "late"},
          ),
          request_digest="d_late",
      )
      # Simulate a worker thread that passed _check_open_for_prepare() just
      # before finalize() ran -> _stream_finalized raises SessionGoneError.
      d_fin._sealed_error = None  # pylint: disable=protected-access
      with self.assertRaisesRegex(
          openai_wire.SessionGoneError, "already finalized"
      ):
        d_fin.prepare_turn(parsed)

      # 2. Double-cancel while shielded drain is actively waiting still awaits
      #    turn unwind deterministically.
      entered, drain_done = asyncio.Event(), asyncio.Event()
      drain_entered = asyncio.Event()

      def _gate(unused_turn: int, unused_req: Any) -> asyncio.Future[None]:
        del unused_turn, unused_req

        async def _slow_cleanup() -> None:
          try:
            entered.set()
            await asyncio.sleep(30.0)
          except asyncio.CancelledError:
            await asyncio.sleep(0.08)
            drain_done.set()
            raise

        return asyncio.ensure_future(_slow_cleanup())

      sampler = _ScriptedRLSampler(
          tok, ["never<|im_end|>"], on_sample_turn=_gate
      )
      async with _running_server(cfg, renderer=renderer) as srv:
        driver = _make_driver(
            srv=srv,
            sampler=sampler,
            renderer=renderer,
            runner=_seq_runner([([{"role": "user", "content": "hi"}], {})]),
        )
        orig_drain = driver._drain_detached_tasks_shielded

        async def _tracking_drain(tasks: list[asyncio.Task[Any]]) -> None:
          drain_entered.set()
          await orig_drain(tasks)

        driver._drain_detached_tasks_shielded = _tracking_drain  # type: ignore[method-assign]
        ep_task = asyncio.create_task(driver.run_episode())
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        ep_task.cancel()
        await asyncio.wait_for(drain_entered.wait(), timeout=5.0)
        await asyncio.sleep(0)
        # Second cancel while shielded drain is in flight must not skip drain.
        ep_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
          await ep_task
      self.assertTrue(drain_done.is_set())
      self.assertTrue(driver.is_done)
      self.assertEqual(driver.inflight_phase, "env")

      # 3. Detached turn outliving teardown_timeout_s is abandoned using event
      #    loop time even when an injected clock stays frozen.
      stubborn_entered = asyncio.Event()
      stubborn_release = asyncio.Event()

      def _stubborn_gate(
          unused_turn: int, unused_req: Any
      ) -> asyncio.Future[None]:
        del unused_turn, unused_req

        async def _ignore_cancel() -> None:
          stubborn_entered.set()
          while not stubborn_release.is_set():
            try:
              await stubborn_release.wait()
            except asyncio.CancelledError:
              continue

        return asyncio.ensure_future(_ignore_cancel())

      stubborn_sampler = _ScriptedRLSampler(
          tok, ["never<|im_end|>"], on_sample_turn=_stubborn_gate
      )
      try:
        async with _running_server(
            _rl_cfg(
                teardown_timeout_s=0.05,
                preserve_reasoning_on_stripping_template=True,
            ),
            renderer=renderer,
        ) as srv_stub:
          d_stub = _make_driver(
              srv=srv_stub,
              sampler=stubborn_sampler,
              renderer=renderer,
              runner=_seq_runner([([{"role": "user", "content": "hi"}], {})]),
              clock=lambda: 100.0,
          )
          stub_task = asyncio.create_task(d_stub.run_episode())
          await asyncio.wait_for(stubborn_entered.wait(), timeout=5.0)
          stub_task.cancel()
          with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(stub_task, timeout=2.0)
          self.assertTrue(d_stub.is_done)
      finally:
        stubborn_release.set()

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
