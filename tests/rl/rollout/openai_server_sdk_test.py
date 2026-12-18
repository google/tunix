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

"""End-to-end `openai.AsyncOpenAI` SDK tests for `OpenAIRolloutServer`."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
import contextlib
import dataclasses
import json
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import aiohttp
from aiohttp import web
import numpy as np
import openai
from tunix.rl.rollout import openai_renderer
from tunix.rl.rollout import openai_server
from tunix.rl.rollout import openai_types
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import sampler as sampler_lib
from tunix.tests.rl import openai_chat_testing


def _parse_reasoning(text: str) -> tuple[str | None, str | None]:
  if text.startswith("<think>") and "</think>" in text:
    before, _, after = text.partition("</think>")
    return before.removeprefix("<think>"), after or None
  return None, text


def _parse_tools(
    text: str,
) -> tuple[str | None, Sequence[openai_types.WireToolCall]]:
  if text.startswith("CALL:"):
    name = text.removeprefix("CALL:")
    return None, (
        openai_types.WireToolCall(
            id="raw", name=name, arguments='{"cmd":"ls"}'
        ),
    )
  return text, ()


class _FakeEvalSampler:
  """In-memory `Sampler` fake for SDK `STATELESS_EVAL` tests."""

  def __init__(
      self,
      tokenizer: openai_chat_testing.FakeJinjaTokenizer,
      reply_text: str,
  ) -> None:
    self._tokenizer = tokenizer
    self.reply_text = reply_text
    self.requests: list[sampler_lib.SamplingRequest] = []

  @property
  def supports_stop_strings(self) -> bool:
    return True

  @property
  def supports_sampling_overrides(self) -> bool:
    return True

  async def sample(
      self,
      sampling_requests: (
          sampler_lib.SamplingRequest | Sequence[sampler_lib.SamplingRequest]
      ),
  ) -> sampler_lib.SamplingResponse:
    assert isinstance(sampling_requests, sampler_lib.SamplingRequest)
    self.requests.append(sampling_requests)
    tokens = np.asarray(
        self._tokenizer.encode(self.reply_text, add_special_tokens=False),
        dtype=np.int32,
    )
    return sampler_lib.SamplingResponse(
        request_id=sampling_requests.request_id,
        text=self.reply_text,
        prompt_token_ids=np.asarray(sampling_requests.prompt, dtype=np.int32),
        token_ids=tokens,
    )

  def release_route(self, route_key: str) -> None:
    del route_key


@dataclasses.dataclass
class _PreparedSdkTurn:
  request_digest: str
  turn_num: int


class _FakeSdkRLHandler:
  """In-memory `RLSessionHandler` fake for `openai.AsyncOpenAI` tests."""

  def __init__(
      self,
      *,
      served_model: str = "tunix-policy",
      prepare_exc: Exception | None = None,
      execute_exc: Exception | None = None,
      content: str | None = "sdk reply",
      reasoning_content: str | None = None,
      tool_calls: tuple[openai_types.WireToolCall, ...] = (),
      finish_reason: openai_types.FinishReason = "stop",
      delay_s: float = 0.0,
      started_event: asyncio.Event | None = None,
      release_event: asyncio.Event | None = None,
  ) -> None:
    self._served_model = served_model
    self.prepare_exc = prepare_exc
    self.execute_exc = execute_exc
    self.content = content
    self.reasoning_content = reasoning_content
    self.tool_calls = tool_calls
    self.finish_reason = finish_reason
    self.delay_s = delay_s
    self.started_event = started_event
    self.release_event = release_event
    self.execute_calls = 0
    self.fatal_errors: list[Exception] = []

  def prepare_turn(
      self, parsed_req: openai_wire.ParsedChatCompletionRequest
  ) -> _PreparedSdkTurn:
    if self.prepare_exc is not None:
      raise self.prepare_exc
    return _PreparedSdkTurn(
        request_digest=parsed_req.request_digest,
        turn_num=self.execute_calls + 1,
    )

  async def execute_turn(
      self, prepared: _PreparedSdkTurn
  ) -> openai_wire.WireTurnResult:
    self.execute_calls += 1
    if self.started_event is not None:
      self.started_event.set()
    if self.delay_s > 0.0:
      await asyncio.sleep(self.delay_s)
    if self.release_event is not None:
      await self.release_event.wait()
    if self.execute_exc is not None:
      raise self.execute_exc
    return openai_wire.WireTurnResult(
        completion_id=f"chatcmpl-sdk-{prepared.turn_num}",
        created=1700000100 + prepared.turn_num,
        model=self._served_model,
        completion=openai_types.ParsedCompletion(
            raw_decoded_text=self.content or "",
            content=self.content,
            reasoning_content=self.reasoning_content,
            tool_calls=self.tool_calls,
            finish_reason=self.finish_reason,
        ),
        usage=openai_wire.ChatCompletionUsage(
            prompt_tokens=12, completion_tokens=6
        ),
    )

  def on_fatal_error(self, exc: Exception) -> None:
    self.fatal_errors.append(exc)


class _CountingHttpProxy:
  """Local reverse proxy counting raw HTTP requests emitted by `AsyncOpenAI`."""

  def __init__(self, target_origin: str) -> None:
    self._target_origin = target_origin.rstrip("/")
    self.request_count = 0
    self._runner: web.AppRunner | None = None
    self._client: aiohttp.ClientSession | None = None
    self.port = 0

  @property
  def origin(self) -> str:
    return f"http://127.0.0.1:{self.port}"

  async def start(self) -> None:
    self._client = aiohttp.ClientSession()
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", self._forward)
    self._runner = web.AppRunner(app, access_log=None)
    await self._runner.setup()
    site = web.TCPSite(self._runner, "127.0.0.1", 0)
    await site.start()
    self.port = int(self._runner.addresses[0][1])

  async def stop(self) -> None:
    if self._runner is not None:
      await self._runner.cleanup()
    if self._client is not None:
      await self._client.close()

  async def _forward(self, request: web.Request) -> web.Response:
    assert self._client is not None
    self.request_count += 1
    body = await request.read()
    forward_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }
    url = f"{self._target_origin}{request.raw_path}"
    async with self._client.request(
        request.method, url, data=body, headers=forward_headers
    ) as upstream:
      resp_body = await upstream.read()
      resp_headers = {
          k: v
          for k, v in upstream.headers.items()
          if k.lower() not in ("transfer-encoding", "content-encoding")
      }
      return web.Response(
          status=upstream.status, body=resp_body, headers=resp_headers
      )


@contextlib.asynccontextmanager
async def _running_server(
    cfg: openai_wire.OpenAIServerConfig, **kwargs: Any
) -> AsyncIterator[openai_server.OpenAIRolloutServer]:
  srv = openai_server.OpenAIRolloutServer(cfg, **kwargs)
  await srv.start()
  try:
    yield srv
  finally:
    await srv.stop()


def _rl_cfg(**overrides: Any) -> openai_wire.OpenAIServerConfig:
  defaults: dict[str, Any] = dict(
      mode=openai_wire.OpenAIServerMode.RL_SESSION,
      bind_host="127.0.0.1",
      bind_port=0,
      runner_name="sdk_runner",
  )
  defaults.update(overrides)
  return openai_wire.OpenAIServerConfig(**defaults)


class OpenAIServerSdkTest(parameterized.TestCase):

  def test_stateless_eval_nonstream_and_stream_with_tools_and_usage(self):
    async def _run():
      tok = openai_chat_testing.make_qwen3_tokenizer()
      renderer = openai_renderer.HfJinjaChatRenderer(
          tok,
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"],
          reasoning_parser_fn=_parse_reasoning,
          tool_parser_fn=_parse_tools,
      )
      sampler = _FakeEvalSampler(
          tok, reply_text="<think>check</think>CALL:shell<|im_end|>"
      )
      cfg = openai_wire.OpenAIServerConfig(
          mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
          bind_host="127.0.0.1",
          bind_port=0,
          served_model_name="qwen3-eval",
      )
      async with _running_server(
          cfg, worker_id="eval-sdk", sampler=sampler, renderer=renderer
      ) as srv:
        async with openai.AsyncOpenAI(
            base_url=f"{srv.base_url}/v1", api_key="unused", max_retries=2
        ) as client:
          models = await client.models.list()
          self.assertEqual([m.id for m in models.data], ["qwen3-eval"])

          tools: Any = [{
              "type": "function",
              "function": {"name": "shell", "parameters": {"type": "object"}},
          }]
          comp = await client.chat.completions.create(
              model="qwen3-eval",
              messages=[{"role": "user", "content": "list files"}],
              tools=tools,
              temperature=0.0,
              top_p=0.9,
              stop=["DONE"],
          )
          self.assertEqual(comp.model, "qwen3-eval")
          self.assertEqual(comp.choices[0].finish_reason, "tool_calls")
          assert comp.choices[0].message.tool_calls is not None
          tc = comp.choices[0].message.tool_calls[0]
          self.assertEqual(tc.id, "call_0_0")
          assert tc.type == "function"
          self.assertEqual(tc.function.name, "shell")
          self.assertEqual(tc.function.arguments, '{"cmd":"ls"}')
          assert comp.usage is not None
          self.assertGreater(comp.usage.total_tokens, 0)

          stream = await client.chat.completions.create(
              model="qwen3-eval",
              messages=[{"role": "user", "content": "list files"}],
              tools=tools,
              stream=True,
              stream_options={"include_usage": True},
          )
          seen_tool_names: list[str] = []
          seen_finish: str | None = None
          seen_usage: Any = None
          async for chunk in stream:
            if chunk.usage is not None:
              seen_usage = chunk.usage
            if chunk.choices:
              delta = chunk.choices[0].delta
              if delta.tool_calls:
                for call in delta.tool_calls:
                  if call.function and call.function.name:
                    seen_tool_names.append(call.function.name)
              if chunk.choices[0].finish_reason:
                seen_finish = chunk.choices[0].finish_reason
          self.assertEqual(seen_tool_names, ["shell"])
          self.assertEqual(seen_finish, "tool_calls")
          self.assertIsNotNone(seen_usage)
          self.assertGreater(seen_usage.total_tokens, 0)

    asyncio.run(_run())

  def test_rl_session_stream_with_keepalive_tool_calls_and_include_usage(self):
    async def _run():
      handler = _FakeSdkRLHandler(
          served_model="tunix-rl",
          content=None,
          reasoning_content="thinking",
          tool_calls=(
              openai_types.WireToolCall(
                  id="call_0_0", name="read_file", arguments='{"path":"a.py"}'
              ),
          ),
          finish_reason="tool_calls",
          delay_s=0.1,
      )
      cfg = _rl_cfg(served_model_name="tunix-rl", sse_keepalive_interval_s=0.03)
      async with _running_server(
          cfg, worker_id="w-sdk", supports_tool_parsing=True
      ) as srv:
        session_url = srv.register_session(
            session_id="sess-sdk-1", api_key="rl-secret", handler=handler
        )
        async with openai.AsyncOpenAI(
            base_url=session_url, api_key="rl-secret", max_retries=2
        ) as client:
          tools: Any = [{
              "type": "function",
              "function": {"name": "read_file"},
          }]
          comp = await client.chat.completions.create(
              model="tunix-rl",
              messages=[{"role": "user", "content": "read a.py"}],
              tools=tools,
          )
          self.assertEqual(comp.choices[0].finish_reason, "tool_calls")
          assert comp.choices[0].message.tool_calls is not None
          rl_tc = comp.choices[0].message.tool_calls[0]
          assert rl_tc.type == "function"
          self.assertEqual(rl_tc.function.name, "read_file")

          stream = await client.chat.completions.create(
              model="tunix-rl",
              messages=[
                  {"role": "user", "content": "read a.py"},
                  {"role": "user", "content": "and summarize"},
              ],
              tools=tools,
              stream=True,
              stream_options={"include_usage": True},
          )
          tool_args: list[str] = []
          final_usage: Any = None
          async for chunk in stream:
            if chunk.usage is not None:
              final_usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta.tool_calls:
              for call in chunk.choices[0].delta.tool_calls:
                if call.function and call.function.arguments:
                  tool_args.append(call.function.arguments)
          self.assertEqual(tool_args, ['{"path":"a.py"}'])
          self.assertIsNotNone(final_usage)
          self.assertEqual(final_usage.total_tokens, 18)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("status_400", 400, openai.BadRequestError),
      ("status_401", 401, openai.AuthenticationError),
      ("status_410", 410, openai.APIStatusError),
      ("status_422", 422, openai.UnprocessableEntityError),
      ("status_503", 503, openai.InternalServerError),
  )
  def test_x_should_retry_false_prevents_retry_amplification(
      self, status_code: int, expected_exc: type[openai.APIStatusError]
  ):
    async def _run():
      async with _running_server(
          _rl_cfg(), worker_id="w-retry", instance_id="inst-r"
      ) as srv:
        proxy = _CountingHttpProxy(srv.base_url)
        await proxy.start()
        try:
          prepare_exc = None
          if status_code == 422:
            prepare_exc = openai_wire.SessionFatalError(
                "prefix mismatch", http_status=422, code="prefix_divergence"
            )
          srv.register_session(
              session_id="s-ok",
              api_key="good-key",
              handler=_FakeSdkRLHandler(prepare_exc=prepare_exc),
          )
          if status_code == 503:
            srv.mark_stopped()

          sid = "s-missing" if status_code == 410 else "s-ok"
          api_key = "wrong-key" if status_code == 401 else "good-key"
          proxy_base = f"{proxy.origin}/w/w-retry/inst-r/s/{sid}/v1"
          extra_kwargs: dict[str, Any] = {"n": 2} if status_code == 400 else {}

          async with openai.AsyncOpenAI(
              base_url=proxy_base, api_key=api_key, max_retries=2
          ) as client:
            with self.assertRaises(expected_exc) as ctx:
              await client.chat.completions.create(
                  model="tunix-policy",
                  messages=[{"role": "user", "content": "hi"}],
                  **extra_kwargs,
              )
            self.assertEqual(ctx.exception.status_code, status_code)
            self.assertEqual(proxy.request_count, 1)
        finally:
          await proxy.stop()

    asyncio.run(_run())

  def test_retry_after_mid_turn_disconnect_returns_cached_single_execution(
      self,
  ):
    async def _run():
      started = asyncio.Event()
      release = asyncio.Event()
      handler = _FakeSdkRLHandler(
          content="cached sdk response",
          started_event=started,
          release_event=release,
      )
      async with _running_server(
          _rl_cfg(), worker_id="w-cache", instance_id="inst-c"
      ) as srv:
        session_url = srv.register_session(
            session_id="s-cache", api_key="k", handler=handler
        )
        _, writer = await asyncio.open_connection("127.0.0.1", srv.port)
        body = json.dumps({
            "model": "tunix-policy",
            "messages": [{"role": "user", "content": "hello retry"}],
        }).encode("utf-8")
        path = "/w/w-cache/inst-c/s/s-cache/v1/chat/completions"
        writer.write(
            (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{srv.port}\r\n"
                "Authorization: Bearer k\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("utf-8")
            + body
        )
        await writer.drain()
        await asyncio.wait_for(started.wait(), timeout=2.0)
        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(0.05)

        release.set()
        await asyncio.sleep(0.05)

        async with openai.AsyncOpenAI(
            base_url=session_url, api_key="k", max_retries=2
        ) as client:
          comp = await client.chat.completions.create(
              model="tunix-policy",
              messages=[{"role": "user", "content": "hello retry"}],
              max_tokens=32,
          )
          self.assertEqual(
              comp.choices[0].message.content, "cached sdk response"
          )

          stream = await client.chat.completions.create(
              model="tunix-policy",
              messages=[{"role": "user", "content": "hello retry"}],
              stream=True,
              stream_options={"include_usage": True},
          )
          parts: list[str] = []
          async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
              parts.append(chunk.choices[0].delta.content)
          self.assertEqual("".join(parts), "cached sdk response")
        self.assertEqual(handler.execute_calls, 1)

    asyncio.run(_run())

  def test_post_header_inband_sse_error_raises_openai_api_error(self):
    async def _run():
      release = asyncio.Event()
      handler = _FakeSdkRLHandler(
          release_event=release,
          execute_exc=openai_wire.SessionFatalError(
              "mid-stream abort", http_status=400, code="abort_code"
          ),
      )
      async with _running_server(_rl_cfg(), worker_id="w-sse-err") as srv:
        session_url = srv.register_session(
            session_id="s-err", api_key="k", handler=handler
        )
        async with openai.AsyncOpenAI(
            base_url=session_url, api_key="k", max_retries=2
        ) as client:
          stream = await client.chat.completions.create(
              model="tunix-policy",
              messages=[{"role": "user", "content": "trigger error"}],
              stream=True,
          )
          release.set()
          with self.assertRaisesRegex(openai.APIError, "mid-stream abort"):
            async for _ in stream:
              pass

    asyncio.run(_run())


if __name__ == "__main__":
  absltest.main()
