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

"""Unit & live-HTTP tests for `openai_wire` and `OpenAIRolloutServer`."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import threading
from typing import Any

if os.environ.get("_OPENAI_SERVER_LAZY_SUBPROCESS") == "1":
  import tunix.dist_rl.rollout.openai_server  # pylint: disable=g-import-not-at-top,unused-import
  import tunix.dist_rl.rollout.openai_wire  # pylint: disable=g-import-not-at-top,unused-import

  _FORBIDDEN = ("aiohttp", "vllm", "openai", "jax", "flax")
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
from tunix.dist_rl.common import datatypes  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.rollout import openai_renderer  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.rollout import openai_server  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.rollout import openai_types  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.rollout import openai_wire  # pylint: disable=g-import-not-at-top
from tunix.dist_rl.rollout import sampler as sampler_lib  # pylint: disable=g-import-not-at-top
from tunix.tests.rl import openai_chat_testing  # pylint: disable=g-import-not-at-top


class _FakeClock:
  """Deterministic monotonic clock for `EvalRouteReaper` TTL tests."""

  def __init__(self, initial_s: float = 100.0) -> None:
    self.now_s = initial_s

  def __call__(self) -> float:
    return self.now_s

  def advance(self, delta_s: float) -> None:
    self.now_s += delta_s


def _fake_reasoning_parser(text: str) -> tuple[str | None, str | None]:
  if text.startswith("<think>") and "</think>" in text:
    before, _, after = text.partition("</think>")
    return before.removeprefix("<think>"), after or None
  return None, text


def _fake_tool_parser(
    text: str,
) -> tuple[str | None, Sequence[openai_types.WireToolCall]]:
  if text.startswith("CALL:"):
    fn_name = text.removeprefix("CALL:")
    return None, (
        openai_types.WireToolCall(
            id="raw_id", name=fn_name, arguments='{"arg":1}'
        ),
    )
  return text, ()


def _make_renderer(
    *,
    with_tool_parser: bool = True,
    reject_mid_system: bool = False,
) -> tuple[
    openai_chat_testing.FakeJinjaTokenizer, openai_renderer.HfJinjaChatRenderer
]:
  if reject_mid_system:
    tok = openai_chat_testing.make_qwen35_tokenizer()
    profile = openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3.5"]
  elif with_tool_parser:
    tok = openai_chat_testing.make_qwen3_tokenizer()
    profile = openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"]
  else:
    tok = openai_chat_testing.make_gemma4_tokenizer()
    profile = openai_types.MODEL_FAMILY_OPENAI_PROFILES["gemma4"]
  renderer = openai_renderer.HfJinjaChatRenderer(
      tok,
      profile=profile,
      reasoning_parser_fn=_fake_reasoning_parser,
      tool_parser_fn=_fake_tool_parser if with_tool_parser else None,
  )
  return tok, renderer


class _FakeEvalSampler:
  """In-memory `Sampler` fake recording requests, route releases, and gates."""

  def __init__(
      self,
      tokenizer: openai_chat_testing.FakeJinjaTokenizer,
      *,
      reply_text: str = "hello world<|im_end|>",
      supports_stop_strings: bool = True,
      supports_sampling_overrides: bool = True,
      fail_with_error: bool = False,
  ) -> None:
    self._tokenizer = tokenizer
    self.reply_text = reply_text
    self._supports_stop_strings = supports_stop_strings
    self._supports_sampling_overrides = supports_sampling_overrides
    self.fail_with_error = fail_with_error
    self.requests: list[sampler_lib.SamplingRequest] = []
    self.released_routes: list[str] = []
    self.entered_event: asyncio.Event | None = None
    self.release_gate: asyncio.Event | None = None
    self.cancelled_event: asyncio.Event | None = None
    self.cancelled_count = 0

  @property
  def supports_stop_strings(self) -> bool:
    return self._supports_stop_strings

  @property
  def supports_sampling_overrides(self) -> bool:
    return self._supports_sampling_overrides

  async def sample(
      self,
      sampling_requests: (
          sampler_lib.SamplingRequest | Sequence[sampler_lib.SamplingRequest]
      ),
  ) -> sampler_lib.SamplingResponse:
    assert isinstance(sampling_requests, sampler_lib.SamplingRequest)
    self.requests.append(sampling_requests)
    if self.entered_event is not None:
      self.entered_event.set()
    try:
      if self.release_gate is not None:
        await self.release_gate.wait()
    except asyncio.CancelledError:
      self.cancelled_count += 1
      if self.cancelled_event is not None:
        self.cancelled_event.set()
      raise
    if self.fail_with_error:
      return sampler_lib.SamplingResponse(
          request_id=sampling_requests.request_id,
          error=datatypes.ErrorInfo(
              error_type="RuntimeError", message="synthetic sampler failure"
          ),
      )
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
    self.released_routes.append(route_key)


@dataclasses.dataclass
class _PreparedFakeTurn:
  parsed_req: openai_wire.ParsedChatCompletionRequest
  request_digest: str
  turn_num: int


class _FakeRLSessionHandler:
  """Controllable `RLSessionHandler` fake for testing `RL_SESSION` server."""

  def __init__(
      self,
      *,
      served_model: str = "tunix-policy",
      prepare_exc: Exception | None = None,
      execute_exc: Exception | None = None,
      reply_content: str | None = "turn ok",
      reasoning_content: str | None = None,
      tool_calls: tuple[openai_types.WireToolCall, ...] = (),
      finish_reason: openai_types.FinishReason = "stop",
      delay_s: float = 0.0,
      block_event: asyncio.Event | None = None,
      started_event: asyncio.Event | None = None,
      prepare_entered: threading.Event | None = None,
      prepare_release: threading.Event | None = None,
  ) -> None:
    self._served_model = served_model
    self.prepare_exc = prepare_exc
    self.execute_exc = execute_exc
    self.reply_content = reply_content
    self.reasoning_content = reasoning_content
    self.tool_calls = tool_calls
    self.finish_reason = finish_reason
    self.delay_s = delay_s
    self.block_event = block_event
    self.started_event = started_event
    self.prepare_entered = prepare_entered
    self.prepare_release = prepare_release
    self.prepare_calls: list[openai_wire.ParsedChatCompletionRequest] = []
    self.execute_calls = 0
    self.cancelled_executions = 0
    self.fatal_errors: list[Exception] = []

  def prepare_turn(
      self, parsed_req: openai_wire.ParsedChatCompletionRequest
  ) -> _PreparedFakeTurn:
    self.prepare_calls.append(parsed_req)
    if self.prepare_entered is not None:
      self.prepare_entered.set()
    if self.prepare_release is not None:
      self.prepare_release.wait(timeout=5.0)
    if self.prepare_exc is not None:
      raise self.prepare_exc
    return _PreparedFakeTurn(
        parsed_req=parsed_req,
        request_digest=parsed_req.request_digest,
        turn_num=len(self.prepare_calls),
    )

  async def execute_turn(
      self, prepared: _PreparedFakeTurn
  ) -> openai_wire.WireTurnResult:
    self.execute_calls += 1
    if self.started_event is not None:
      self.started_event.set()
    try:
      if self.delay_s > 0.0:
        await asyncio.sleep(self.delay_s)
      if self.block_event is not None:
        await self.block_event.wait()
    except asyncio.CancelledError:
      self.cancelled_executions += 1
      raise
    if self.execute_exc is not None:
      raise self.execute_exc
    return openai_wire.WireTurnResult(
        completion_id=f"chatcmpl-turn-{prepared.turn_num}",
        created=1700000000 + prepared.turn_num,
        model=self._served_model,
        completion=openai_types.ParsedCompletion(
            raw_decoded_text=self.reply_content or "",
            content=self.reply_content,
            reasoning_content=self.reasoning_content,
            tool_calls=self.tool_calls,
            finish_reason=self.finish_reason,
        ),
        usage=openai_wire.ChatCompletionUsage(
            prompt_tokens=10, completion_tokens=5
        ),
    )

  def on_fatal_error(self, exc: Exception) -> None:
    self.fatal_errors.append(exc)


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


def _eval_cfg(**overrides: Any) -> openai_wire.OpenAIServerConfig:
  defaults: dict[str, Any] = dict(
      mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
      bind_host="127.0.0.1",
      bind_port=0,
  )
  defaults.update(overrides)
  return openai_wire.OpenAIServerConfig(**defaults)


def _rl_cfg(**overrides: Any) -> openai_wire.OpenAIServerConfig:
  defaults: dict[str, Any] = dict(
      mode=openai_wire.OpenAIServerMode.RL_SESSION,
      bind_host="127.0.0.1",
      bind_port=0,
      runner_name="test_runner",
  )
  defaults.update(overrides)
  return openai_wire.OpenAIServerConfig(**defaults)


def _valid_payload(**overrides: Any) -> dict[str, Any]:
  base: dict[str, Any] = {
      "model": "tunix-policy",
      "messages": [{"role": "user", "content": "Solve 1 + 1."}],
  }
  base.update(overrides)
  return base


def _parse_sse_body(raw_text: str) -> tuple[list[str], list[str]]:
  """Splits raw SSE response text into `(comments, data_payloads)`."""
  comments: list[str] = []
  data_payloads: list[str] = []
  for raw_block in raw_text.split("\n\n"):
    block = raw_block.strip()
    if not block:
      continue
    if block.startswith(":"):
      comments.append(block)
    elif block.startswith("data: "):
      data_payloads.append(block.removeprefix("data: "))
  return comments, data_payloads


async def _send_raw_post(
    port: int,
    path: str,
    body: bytes,
    *,
    auth_header: bytes | None = None,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
  reader, writer = await asyncio.open_connection("127.0.0.1", port)
  header = (
      f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n".encode("ascii")
      + (b"Authorization: " + auth_header + b"\r\n" if auth_header else b"")
      + (
          "Content-Type: application/json\r\n"
          f"Content-Length: {len(body)}\r\n"
          "Connection: close\r\n\r\n"
      ).encode("ascii")
  )
  writer.write(header + body)
  await writer.drain()
  return reader, writer


class OpenAIWireAndReaperTest(parameterized.TestCase):

  def test_lazy_import_does_not_pull_aiohttp_vllm_openai_or_jax(self):
    if sys.executable:
      code = (
          "import sys; "
          f"sys.path[:] = {sys.path!r}; "
          "import tunix.dist_rl.rollout.openai_wire; "
          "import tunix.dist_rl.rollout.openai_server; "
          "bad = [m for m in sys.modules if any(m == x or m.startswith(x + '.')"
          " for x in ('aiohttp', 'vllm', 'openai', 'jax', 'flax'))]; "
          "assert not bad, f'unexpected eager imports: {bad}'"
      )
      cmd = [sys.executable, "-c", code]
      env = os.environ
    else:
      cmd = [sys.argv[0]]
      env = {**os.environ, "_OPENAI_SERVER_LAZY_SUBPROCESS": "1"}
    proc = subprocess.run(
        cmd, env=env, check=False, capture_output=True, text=True
    )
    self.assertEqual(
        proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )

  @parameterized.named_parameters(
      (
          "rl_missing_runner",
          dict(mode=openai_wire.OpenAIServerMode.RL_SESSION),
          ValueError,
          "runner_name is required",
      ),
      (
          "bool_port",
          dict(bind_port=True),
          TypeError,
          "bind_port must be an int",
      ),
      ("port_too_high", dict(bind_port=65536), ValueError, "bind_port must be"),
      ("zero_turns", dict(max_turns=0), ValueError, "max_turns must be >= 1"),
      (
          "nan_float",
          dict(sse_keepalive_interval_s=float("nan")),
          ValueError,
          "must be finite",
      ),
      ("zero_float", dict(eval_route_ttl_s=0.0), ValueError, "finite and > 0"),
      ("empty_host", dict(bind_host="  "), ValueError, "non-empty string"),
  )
  def test_server_config_validation_errors(
      self,
      kwargs: Mapping[str, Any],
      exc_type: type[Exception],
      err_regex: str,
  ):
    with self.assertRaisesRegex(exc_type, err_regex):
      openai_wire.OpenAIServerConfig(**kwargs)

  @parameterized.named_parameters(
      ("empty_model", _valid_payload(model="   "), "invalid_model"),
      ("missing_messages", {"model": "tunix-policy"}, "missing_messages"),
      ("empty_messages", _valid_payload(messages=[]), "invalid_messages"),
      (
          "assistant_prefill",
          _valid_payload(
              messages=[
                  {"role": "user", "content": "hi"},
                  {"role": "assistant", "content": "prefix"},
              ]
          ),
          "assistant_prefill_unsupported",
      ),
      (
          "missing_user",
          _valid_payload(messages=[{"role": "system", "content": "sys"}]),
          "missing_user_message",
      ),
      (
          "multimodal_image",
          _valid_payload(
              messages=[{
                  "role": "user",
                  "content": [{"type": "image_url", "image_url": {"url": "x"}}],
              }]
          ),
          "invalid_messages",
      ),
      (
          "tool_choice_required",
          _valid_payload(
              tools=[{"type": "function", "function": {"name": "f"}}],
              tool_choice="required",
          ),
          "unsupported_tool_choice",
      ),
      ("max_tokens_bool", _valid_payload(max_tokens=True), "invalid_parameter"),
      (
          "conflicting_max_tokens",
          _valid_payload(max_tokens=16, max_completion_tokens=32),
          "conflicting_max_tokens",
      ),
      ("stop_empty", _valid_payload(stop=""), "invalid_stop"),
      (
          "stop_too_many",
          _valid_payload(stop=["a", "b", "c", "d", "e"]),
          "invalid_stop",
      ),
      ("stream_non_bool", _valid_payload(stream="true"), "invalid_stream"),
      (
          "stream_options_without_stream",
          _valid_payload(stream=False, stream_options={"include_usage": True}),
          "invalid_stream_options",
      ),
      (
          "stream_options_unknown",
          _valid_payload(stream=True, stream_options={"bad": True}),
          "invalid_stream_options",
      ),
      (
          "response_format_json",
          _valid_payload(response_format={"type": "json_object"}),
          "unsupported_response_format",
      ),
      ("n_gt_1", _valid_payload(n=2), "unsupported_parameter"),
      ("best_of", _valid_payload(best_of=2), "unsupported_parameter"),
      ("logprobs_true", _valid_payload(logprobs=True), "unsupported_parameter"),
      (
          "nonzero_penalty",
          _valid_payload(presence_penalty=0.5),
          "unsupported_parameter",
      ),
      ("neg_temp", _valid_payload(temperature=-0.1), "invalid_parameter"),
      ("top_p_zero", _valid_payload(top_p=0.0), "invalid_parameter"),
      ("top_p_gt_1", _valid_payload(top_p=1.2), "invalid_parameter"),
      (
          "parallel_non_bool",
          _valid_payload(parallel_tool_calls="no"),
          "invalid_parameter",
      ),
      (
          "legacy_functions",
          _valid_payload(functions=[{"name": "legacy_fn"}]),
          "legacy_functions_unsupported",
      ),
  )
  def test_parse_chat_completion_rejects_invalid_fields(
      self, payload: Mapping[str, Any], expected_code: str
  ):
    with self.assertRaises(openai_wire.SessionRequestError) as ctx:
      openai_wire.parse_chat_completion_request(
          payload,
          mode=openai_wire.OpenAIServerMode.RL_SESSION,
          served_model_name="tunix-policy",
          supports_tool_parsing=True,
      )
    self.assertEqual(ctx.exception.http_status, 400)
    self.assertEqual(ctx.exception.code, expected_code)

  def test_tools_rejected_when_tool_parsing_unavailable(self):
    payload = _valid_payload(
        tools=[{"type": "function", "function": {"name": "get_weather"}}]
    )
    with self.assertRaises(openai_wire.SessionRequestError) as ctx:
      openai_wire.parse_chat_completion_request(
          payload,
          mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
          served_model_name="tunix-policy",
          supports_tool_parsing=False,
      )
    self.assertEqual(ctx.exception.code, "tools_unsupported")

  def test_rl_vs_eval_sampling_overrides_and_warn_once(self):
    warnings = openai_wire.OnceWarningTracker()
    payload = _valid_payload(
        model="other-model",
        temperature=0.0,
        top_p=0.8,
        top_k=40,
        seed=42,
        reasoning_effort="high",
        parallel_tool_calls=False,
        user="u1",
        store=False,
        metadata={"tag": "x"},
        response_format={"type": "text"},
        n=1,
        logprobs=False,
        presence_penalty=0.0,
        frequency_penalty=0,
    )
    with self.assertLogs(level="WARNING") as first_logs:
      rl_req = openai_wire.parse_chat_completion_request(
          payload,
          mode=openai_wire.OpenAIServerMode.RL_SESSION,
          served_model_name="tunix-policy",
          supports_tool_parsing=True,
          warnings=warnings,
      )
    self.assertIsNone(rl_req.temperature)
    self.assertIsNone(rl_req.top_p)
    self.assertEqual(rl_req.served_model, "tunix-policy")
    self.assertEqual(rl_req.requested_model, "other-model")
    joined = "\n".join(first_logs.output)
    for expected in ("other-model", "temperature", "top_p", "parallel_tool"):
      self.assertIn(expected, joined)

    with self.assertNoLogs(level="WARNING"):
      rl_req_2 = openai_wire.parse_chat_completion_request(
          payload,
          mode=openai_wire.OpenAIServerMode.RL_SESSION,
          served_model_name="tunix-policy",
          supports_tool_parsing=True,
          warnings=warnings,
      )
    self.assertEqual(rl_req.request_digest, rl_req_2.request_digest)

    eval_req = openai_wire.parse_chat_completion_request(
        _valid_payload(temperature=-0.0, top_p=0.85, stop="END"),
        mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
        served_model_name="tunix-policy",
        supports_tool_parsing=True,
    )
    self.assertEqual(eval_req.temperature, 0.0)
    self.assertEqual(eval_req.top_p, 0.85)
    self.assertEqual(eval_req.stop, ("END",))

  def test_unrecognized_fields_warn_once_bounded_and_truncated(self):
    warnings = openai_wire.OnceWarningTracker()
    many_unknowns: dict[str, Any] = {"a" * 10240: 1}
    for idx in range(105):
      many_unknowns[f"unknown_key_{idx:03d}"] = idx

    with self.assertLogs(level="WARNING") as logs:
      openai_wire.parse_chat_completion_request(
          _valid_payload(**many_unknowns),
          mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
          served_model_name="tunix-policy",
          supports_tool_parsing=True,
          warnings=warnings,
      )
    self.assertEqual(warnings.tracked_key_count, 1)
    self.assertLen(logs.output, 1)
    self.assertIn("a" * 64 + "...", logs.output[0])
    self.assertNotIn("a" * 65, logs.output[0])
    self.assertIn("(+98 more)", logs.output[0])

    with self.assertNoLogs(level="WARNING"):
      openai_wire.parse_chat_completion_request(
          _valid_payload(**{f"other_key_{i}": i for i in range(100)}),
          mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
          served_model_name="tunix-policy",
          supports_tool_parsing=True,
          warnings=warnings,
      )
    self.assertEqual(warnings.tracked_key_count, 1)

  def test_once_warning_tracker_max_keys_cap_and_validation(self):
    bad_caps: tuple[Any, ...] = (0, -3, True, "10")
    for bad_cap in bad_caps:
      with self.assertRaisesRegex(ValueError, "max_keys"):
        openai_wire.OnceWarningTracker(max_keys=bad_cap)

    tracker = openai_wire.OnceWarningTracker(max_keys=2)
    with self.assertLogs(level="WARNING") as logs:
      self.assertTrue(tracker.warn_once("k1", "first %s", 1))
      self.assertFalse(tracker.warn_once("k1", "dup %s", 1))
      self.assertTrue(tracker.warn_once("k2", "second %s", 2))
      self.assertFalse(tracker.warn_once("k3", "capped %s", 3))
    self.assertEqual(tracker.tracked_key_count, 2)
    self.assertLen(logs.output, 2)

  def test_eval_route_reaper_lru_ttl_and_release_all(self):
    clock = _FakeClock(100.0)
    released: list[str] = []

    def _release(key: str) -> None:
      released.append(key)
      if key == "boom":
        raise RuntimeError("transient release error")

    reaper = openai_wire.EvalRouteReaper(
        max_routes=2, ttl_s=10.0, release_route_fn=_release, clock_fn=clock
    )
    self.assertEqual(reaper.touch("r1"), ())
    clock.advance(1.0)
    self.assertEqual(reaper.touch("r2"), ())
    clock.advance(1.0)
    self.assertEqual(reaper.touch("r1"), ())
    clock.advance(1.0)
    self.assertEqual(reaper.touch("boom"), ("r2",))
    self.assertEqual(released, ["r2"])
    self.assertEqual(reaper.active_count, 2)

    clock.advance(9.0)
    self.assertEqual(reaper.reap_expired(), ("r1",))
    self.assertEqual(reaper.active_count, 1)

    reaper.touch("r3")
    with self.assertLogs(level="ERROR"):
      cleared = reaper.release_all()
    self.assertEqual(cleared, ("boom", "r3"))
    self.assertEqual(reaper.active_count, 0)
    self.assertEqual(released, ["r2", "r1", "boom", "r3"])

  def test_server_init_validation_errors(self):
    with self.assertRaisesRegex(ValueError, "DISABLED"):
      openai_server.OpenAIRolloutServer(
          openai_wire.OpenAIServerConfig(), worker_id="w0"
      )
    with self.assertRaisesRegex(ValueError, "both sampler and renderer"):
      openai_server.OpenAIRolloutServer(_eval_cfg(), worker_id="w0")

    tok, renderer = _make_renderer(with_tool_parser=True)
    sampler = _FakeEvalSampler(tok)
    for bad_cap, exc_type in ((0, ValueError), (True, TypeError)):
      with self.assertRaisesRegex(exc_type, "default_max_tokens"):
        openai_server.OpenAIRolloutServer(
            _eval_cfg(),
            worker_id="w0",
            sampler=sampler,
            renderer=renderer,
            default_max_tokens=bad_cap,
        )

    srv = openai_server.OpenAIRolloutServer(_rl_cfg(), worker_id="w0")
    with self.assertRaisesRegex(RuntimeError, "not been started"):
      _ = srv.port
    with self.assertRaisesRegex(RuntimeError, "STATELESS_EVAL"):
      asyncio.run(srv.pause_for_weight_sync())


class StatelessEvalServerTest(parameterized.TestCase):

  def test_eval_healthz_models_nonstream_and_stream_with_tools(self):
    async def _run():
      tok, renderer = _make_renderer(with_tool_parser=True)
      sampler = _FakeEvalSampler(
          tok, reply_text="<think>plan</think>CALL:run_bash<|im_end|>"
      )
      async with _running_server(
          _eval_cfg(served_model_name="qwen3-eval"),
          worker_id="eval-0",
          sampler=sampler,
          renderer=renderer,
      ) as srv:
        async with aiohttp.ClientSession() as client:
          async with client.get(f"{srv.base_url}/healthz") as resp:
            self.assertEqual(resp.status, 200)
            body = await resp.json()
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["mode"], "stateless_eval")

          async with client.get(f"{srv.base_url}/v1/models") as resp:
            self.assertEqual(resp.status, 200)
            models = await resp.json()
            self.assertEqual(models["data"][0]["id"], "qwen3-eval")

          tools = [{"type": "function", "function": {"name": "run_bash"}}]
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(
                  model="qwen3-eval",
                  tools=tools,
                  tool_choice="auto",
                  temperature=0.0,
                  top_p=0.95,
                  stop=["STOP"],
              ),
              headers={"X-Tunix-Session-Id": "eval-route-1"},
          ) as resp:
            self.assertEqual(resp.status, 200)
            data = await resp.json()
            self.assertEqual(data["model"], "qwen3-eval")
            choice = data["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(choice["message"]["reasoning_content"], "plan")
            self.assertIsNone(choice["message"]["content"])
            self.assertEqual(
                choice["message"]["tool_calls"][0]["function"]["name"],
                "run_bash",
            )

          self.assertEqual(sampler.requests[-1].temperature, 0.0)
          self.assertEqual(sampler.requests[-1].top_p, 0.95)
          self.assertEqual(sampler.requests[-1].stop, ("STOP",))
          self.assertEqual(sampler.requests[-1].route_key, "eval-route-1")

          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(
                  model="qwen3-eval",
                  tools=tools,
                  tool_choice="none",
                  stream=True,
                  stream_options={"include_usage": True},
              ),
          ) as resp:
            self.assertEqual(resp.status, 200)
            raw_sse = await resp.text()
          _, frames = _parse_sse_body(raw_sse)
          self.assertEqual(frames[-1], "[DONE]")
          chunks = [json.loads(f) for f in frames[:-1]]
          self.assertEqual(
              chunks[0]["choices"][0]["delta"]["role"], "assistant"
          )
          self.assertEqual(
              chunks[1]["choices"][0]["delta"]["reasoning_content"], "plan"
          )
          self.assertEqual(
              chunks[2]["choices"][0]["delta"]["content"], "CALL:run_bash"
          )
          self.assertEqual(chunks[3]["choices"][0]["finish_reason"], "stop")
          self.assertEqual(chunks[4]["choices"], [])
          self.assertGreater(chunks[4]["usage"]["total_tokens"], 0)

    asyncio.run(_run())

  def test_eval_capability_limits_and_template_errors(self):
    async def _run():
      tok, renderer = _make_renderer(
          with_tool_parser=True, reject_mid_system=True
      )
      sampler = _FakeEvalSampler(
          tok,
          supports_stop_strings=False,
          supports_sampling_overrides=False,
      )
      async with _running_server(
          _eval_cfg(max_request_bytes=256),
          worker_id="eval-1",
          sampler=sampler,
          renderer=renderer,
          max_model_len=80,
      ) as srv:
        async with aiohttp.ClientSession() as client:
          # Unsupported stop strings -> pre-header 400.
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(stop=["END"], stream=True),
          ) as resp:
            self.assertEqual(resp.status, 400)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")

          # Unsupported temperature/top_p overrides -> pre-header 400.
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(temperature=0.5, stream=True),
          ) as resp:
            self.assertEqual(resp.status, 400)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")
            body = await resp.json()
            self.assertEqual(
                body["error"]["code"], "sampling_overrides_unsupported"
            )

          # max_tokens capped to max_model_len - prompt_len.
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(
                  messages=[{"role": "user", "content": "hi"}],
                  max_tokens=500,
              ),
          ) as resp:
            self.assertEqual(resp.status, 200)
          prompt_len = int(sampler.requests[-1].prompt.shape[0])
          self.assertEqual(sampler.requests[-1].max_tokens, 80 - prompt_len)

          # prompt_len >= max_model_len -> pre-header 400.
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(
                  messages=[{"role": "user", "content": "x" * 70}],
                  stream=True,
              ),
          ) as resp:
            self.assertEqual(resp.status, 400)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")

          # Mid-chat system template render error -> pre-header 400.
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(
                  messages=[
                      {"role": "user", "content": "u"},
                      {"role": "system", "content": "bad"},
                  ],
                  stream=True,
              ),
          ) as resp:
            self.assertEqual(resp.status, 400)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")

          # Payload > max_request_bytes -> 413.
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              data=b'{"model":"m","messages":[{"role":"user","content":"'
              + b"a" * 300
              + b'"}]}',
              headers={"Content-Type": "application/json"},
          ) as resp:
            self.assertEqual(resp.status, 413)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")

    asyncio.run(_run())

  def test_eval_pause_drain_route_release_resume_and_stopped_503(self):
    async def _run():
      clock = _FakeClock(10.0)
      tok, renderer = _make_renderer(with_tool_parser=True)
      sampler = _FakeEvalSampler(tok)
      sampler.entered_event = asyncio.Event()
      sampler.release_gate = asyncio.Event()
      async with _running_server(
          _eval_cfg(eval_max_pinned_routes=2, eval_route_ttl_s=60.0),
          worker_id="eval-2",
          sampler=sampler,
          renderer=renderer,
          clock_fn=clock,
      ) as srv:
        async with aiohttp.ClientSession() as client:
          req1_task = asyncio.create_task(
              client.post(
                  f"{srv.base_url}/v1/chat/completions",
                  json=_valid_payload(),
                  headers={"X-Tunix-Session-Id": "route-a"},
              )
          )
          await asyncio.wait_for(sampler.entered_event.wait(), timeout=2.0)

          pause_task = asyncio.create_task(
              srv.pause_for_weight_sync(drain_timeout_s=5.0)
          )
          await asyncio.sleep(0.02)
          self.assertFalse(pause_task.done())

          req2_task = asyncio.create_task(
              client.post(
                  f"{srv.base_url}/v1/chat/completions",
                  json=_valid_payload(),
                  headers={"X-Tunix-Session-Id": "route-b"},
              )
          )
          await asyncio.sleep(0.05)
          self.assertLen(sampler.requests, 1)

          sampler.release_gate.set()
          async with await req1_task as resp1:
            self.assertEqual(resp1.status, 200)
          await asyncio.wait_for(pause_task, timeout=2.0)
          self.assertEqual(sampler.released_routes, ["route-a"])

          srv.resume_after_weight_sync()
          async with await req2_task as resp2:
            self.assertEqual(resp2.status, 200)
          self.assertEqual(sampler.requests[1].route_key, "route-b")

          # Live HTTP LRU + TTL eviction via X-Tunix-Session-Id header.
          for route, delta in (("route-c", 1.0), ("route-d", 1.0)):
            clock.advance(delta)
            async with client.post(
                f"{srv.base_url}/v1/chat/completions",
                json=_valid_payload(),
                headers={"X-Tunix-Session-Id": route},
            ) as resp:
              self.assertEqual(resp.status, 200)
          self.assertEqual(sampler.released_routes, ["route-a", "route-b"])

          clock.advance(61.0)
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(),
              headers={"X-Tunix-Session-Id": "route-e"},
          ) as resp5:
            self.assertEqual(resp5.status, 200)
          self.assertEqual(
              sampler.released_routes,
              ["route-a", "route-b", "route-c", "route-d"],
          )

          srv.mark_stopped()
          for method, path in (
              ("GET", "/healthz"),
              ("GET", "/v1/models"),
              ("POST", "/v1/chat/completions"),
          ):
            async with client.request(
                method, f"{srv.base_url}{path}", json=_valid_payload()
            ) as resp:
              self.assertEqual(resp.status, 503)
              self.assertEqual(resp.headers.get("x-should-retry"), "false")
      self.assertIn("route-e", sampler.released_routes)

    asyncio.run(_run())

  def test_eval_pause_drain_timeout_raises(self):
    async def _run():
      tok, renderer = _make_renderer(with_tool_parser=True)
      sampler = _FakeEvalSampler(tok)
      sampler.entered_event = asyncio.Event()
      sampler.release_gate = asyncio.Event()
      async with _running_server(
          _eval_cfg(), worker_id="eval-to", sampler=sampler, renderer=renderer
      ) as srv:
        async with aiohttp.ClientSession() as client:
          req_task = asyncio.create_task(
              client.post(
                  f"{srv.base_url}/v1/chat/completions", json=_valid_payload()
              )
          )
          await asyncio.wait_for(sampler.entered_event.wait(), timeout=2.0)
          with self.assertRaises(TimeoutError):
            await srv.pause_for_weight_sync(drain_timeout_s=0.05)
          sampler.release_gate.set()
          async with await req_task as resp:
            self.assertEqual(resp.status, 200)

    asyncio.run(_run())

  def test_eval_unexpected_render_exception_returns_json_500(self):
    class _ExplodingTokenizer(openai_chat_testing.FakeJinjaTokenizer):

      def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
        if kwargs.get("add_generation_prompt"):
          raise RuntimeError("unexpected template engine crash")
        return super().apply_chat_template(*args, **kwargs)

    async def _run():
      tok = _ExplodingTokenizer(
          openai_chat_testing.QWEN3_TEMPLATE,
          special_tokens=openai_chat_testing.QWEN_SPECIAL_TOKENS,
          eos_token_id=151645,
      )
      renderer = openai_renderer.HfJinjaChatRenderer(
          tok,
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"],
          reasoning_parser_fn=_fake_reasoning_parser,
          tool_parser_fn=_fake_tool_parser,
      )
      async with _running_server(
          _eval_cfg(),
          worker_id="eval-err",
          sampler=_FakeEvalSampler(tok),
          renderer=renderer,
      ) as srv:
        async with aiohttp.ClientSession() as client:
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(stream=True),
          ) as resp:
            self.assertEqual(resp.status, 500)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")
            self.assertEqual(resp.content_type, "application/json")
            body = await resp.json()
            self.assertEqual(
                body["error"]["code"], "template_render_internal_error"
            )

    asyncio.run(_run())

  def test_eval_multiturn_tool_call_ids_and_default_max_tokens(self):
    async def _run():
      tok, renderer = _make_renderer(with_tool_parser=True)
      sampler = _FakeEvalSampler(tok, reply_text="CALL:run_bash<|im_end|>")
      tools = [{"type": "function", "function": {"name": "run_bash"}}]
      async with _running_server(
          _eval_cfg(), worker_id="eval-mt", sampler=sampler, renderer=renderer
      ) as srv:
        async with aiohttp.ClientSession() as client:
          turn0_msgs: list[dict[str, Any]] = [
              {"role": "user", "content": "step 0"}
          ]
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(messages=turn0_msgs, tools=tools),
          ) as resp0:
            self.assertEqual(resp0.status, 200)
            tc0 = (await resp0.json())["choices"][0]["message"]["tool_calls"][0]
          self.assertEqual(tc0["id"], "call_0_0")

          turn1_msgs: list[dict[str, Any]] = [
              *turn0_msgs,
              {"role": "assistant", "content": None, "tool_calls": [tc0]},
              {"role": "tool", "tool_call_id": tc0["id"], "content": "ok"},
          ]
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(messages=turn1_msgs, tools=tools),
          ) as resp1:
            self.assertEqual(resp1.status, 200)
            tc1 = (await resp1.json())["choices"][0]["message"]["tool_calls"][0]
          self.assertEqual(tc1["id"], "call_1_0")

      # default_max_tokens=4 reports finish_reason="length" when no EOS.
      sampler_cap = _FakeEvalSampler(tok, reply_text="abcd")
      async with _running_server(
          _eval_cfg(),
          worker_id="eval-cap",
          sampler=sampler_cap,
          renderer=renderer,
          default_max_tokens=4,
      ) as srv:
        async with aiohttp.ClientSession() as client:
          async with client.post(
              f"{srv.base_url}/v1/chat/completions", json=_valid_payload()
          ) as resp:
            self.assertEqual(
                (await resp.json())["choices"][0]["finish_reason"], "length"
            )
          self.assertEqual(sampler_cap.requests[-1].max_tokens, 4)

          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(max_tokens=10),
          ) as resp2:
            self.assertEqual(
                (await resp2.json())["choices"][0]["finish_reason"], "stop"
            )
          self.assertEqual(sampler_cap.requests[-1].max_tokens, 10)

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("non_streaming", False),
      ("streaming", True),
  )
  def test_eval_client_disconnect_cancels_inflight_sampling(self, stream: bool):
    async def _run():
      tok, renderer = _make_renderer(with_tool_parser=True)
      sampler = _FakeEvalSampler(tok)
      sampler.entered_event = asyncio.Event()
      sampler.release_gate = asyncio.Event()
      sampler.cancelled_event = asyncio.Event()
      async with _running_server(
          _eval_cfg(sse_keepalive_interval_s=0.03),
          worker_id="eval-disc",
          sampler=sampler,
          renderer=renderer,
      ) as srv:
        body = json.dumps(_valid_payload(stream=stream)).encode("utf-8")
        _, writer = await _send_raw_post(srv.port, "/v1/chat/completions", body)
        await asyncio.wait_for(sampler.entered_event.wait(), timeout=2.0)

        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(sampler.cancelled_event.wait(), timeout=2.0)
        self.assertEqual(sampler.cancelled_count, 1)
        await asyncio.wait_for(
            srv.pause_for_weight_sync(drain_timeout_s=1.0), timeout=2.0
        )

    asyncio.run(_run())

  def test_eval_healthz_reaps_expired_routes_and_reports_count(self):
    async def _run():
      clock = _FakeClock(50.0)
      tok, renderer = _make_renderer(with_tool_parser=True)
      sampler = _FakeEvalSampler(tok)
      async with _running_server(
          _eval_cfg(eval_route_ttl_s=10.0),
          worker_id="eval-hz",
          sampler=sampler,
          renderer=renderer,
          clock_fn=clock,
      ) as srv:
        async with aiohttp.ClientSession() as client:
          async with client.post(
              f"{srv.base_url}/v1/chat/completions",
              json=_valid_payload(),
              headers={"X-Tunix-Session-Id": "route-hz"},
          ) as resp:
            self.assertEqual(resp.status, 200)
          async with client.get(f"{srv.base_url}/healthz") as hz1:
            self.assertEqual((await hz1.json())["pinned_routes"], 1)

          clock.advance(11.0)
          async with client.get(f"{srv.base_url}/healthz") as hz2:
            self.assertEqual((await hz2.json())["pinned_routes"], 0)
          self.assertEqual(sampler.released_routes, ["route-hz"])

    asyncio.run(_run())


class RLSessionServerTest(parameterized.TestCase):

  def test_auth_after_resolve_410_before_401_and_401_zero_mutation(self):
    async def _run():
      async with _running_server(
          _rl_cfg(max_invalid_requests_per_session=2),
          worker_id="w-1",
          instance_id="inst-abc",
      ) as srv:
        handler = _FakeRLSessionHandler()
        url = srv.register_session(
            session_id="sess-1", api_key="secret-token", handler=handler
        )
        async with aiohttp.ClientSession() as client:
          # Unknown session with wrong bearer token -> 410 BEFORE 401.
          bad_sess_url = (
              f"{srv.base_url}/w/w-1/inst-abc/s/unknown/v1/chat/completions"
          )
          async with client.post(
              bad_sess_url,
              json=_valid_payload(stream=True),
              headers={"Authorization": "Bearer wrong"},
          ) as resp:
            self.assertEqual(resp.status, 410)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")

          # Mismatched instance_id with no auth header -> 410 BEFORE 401.
          bad_inst_url = (
              f"{srv.base_url}/w/w-1/inst-stale/s/sess-1/v1/chat/completions"
          )
          async with client.post(
              bad_inst_url, json=_valid_payload(stream=True)
          ) as resp:
            self.assertEqual(resp.status, 410)

          # Wrong bearer token 4x (> max_invalid=2) touches ZERO session state.
          for bad_auth in ("", "Basic abc", "Bearer wrong", "Bearer \u2603"):
            hdrs = {"Authorization": bad_auth} if bad_auth else {}
            async with client.post(
                f"{url}/chat/completions",
                json=_valid_payload(stream=True),
                headers=hdrs,
            ) as resp:
              self.assertEqual(resp.status, 401)
              self.assertEqual(resp.headers.get("x-should-retry"), "false")

          # Non-UTF-8 raw bearer bytes also return 401 with zero mutation.
          reader, writer = await _send_raw_post(
              srv.port,
              "/w/w-1/inst-abc/s/sess-1/v1/chat/completions",
              json.dumps(_valid_payload()).encode("utf-8"),
              auth_header=b"Bearer \xff",
          )
          raw_resp = await asyncio.wait_for(reader.read(), timeout=2.0)
          writer.close()
          await writer.wait_closed()
          self.assertTrue(raw_resp.startswith(b"HTTP/1.1 401"))
          self.assertIn(b"x-should-retry: false", raw_resp.lower())

          self.assertEmpty(handler.fatal_errors)
          async with client.get(
              f"{url}/models",
              headers={"Authorization": "Bearer secret-token"},
          ) as resp:
            self.assertEqual(resp.status, 200)
          async with client.post(
              f"{url}/chat/completions",
              json=_valid_payload(),
              headers={"Authorization": "Bearer secret-token"},
          ) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(
                (await resp.json())["choices"][0]["message"]["content"],
                "turn ok",
            )

    asyncio.run(_run())

  @parameterized.named_parameters(
      ("non_streaming", False),
      ("streaming_pre_header", True),
  )
  def test_three_class_error_taxonomy_and_max_invalid_escalation(
      self, stream: bool
  ):
    async def _run():
      auth = {"Authorization": "Bearer tok"}
      async with _running_server(
          _rl_cfg(max_invalid_requests_per_session=2), worker_id="w-tax"
      ) as srv:
        async with aiohttp.ClientSession() as client:
          # Class A: seals session without aborting; Turn-0 still replays.
          sealed_h = _FakeRLSessionHandler()
          sealed_url = srv.register_session(
              session_id="s-sealed", api_key="tok", handler=sealed_h
          )
          turn0 = _valid_payload(stream=stream)
          async with client.post(
              f"{sealed_url}/chat/completions", json=turn0, headers=auth
          ) as resp:
            self.assertEqual(resp.status, 200)

          sealed_h.prepare_exc = openai_wire.SessionSealedError(
              "Budget exhausted",
              terminal_reason=(
                  openai_wire.SessionTerminalReason.MAX_CONTEXT_LIMIT_REACHED
              ),
          )
          turn1 = _valid_payload(
              messages=[{"role": "user", "content": "next turn"}], stream=stream
          )
          for _ in range(2):
            async with client.post(
                f"{sealed_url}/chat/completions", json=turn1, headers=auth
            ) as resp:
              self.assertEqual(resp.status, 400)
              self.assertEqual(resp.headers.get("x-should-retry"), "false")
              self.assertEqual(resp.content_type, "application/json")
          self.assertLen(sealed_h.prepare_calls, 2)
          self.assertEmpty(sealed_h.fatal_errors)
          async with client.post(
              f"{sealed_url}/chat/completions", json=turn0, headers=auth
          ) as resp:
            self.assertEqual(resp.status, 200)

          # Class B (422): aborts session once, subsequent calls get 410.
          fatal_h = _FakeRLSessionHandler(
              prepare_exc=openai_wire.SessionFatalError(
                  "Prefix diverged", http_status=422, code="prefix_divergence"
              )
          )
          fatal_url = srv.register_session(
              session_id="s-fatal", api_key="tok", handler=fatal_h
          )
          async with client.post(
              f"{fatal_url}/chat/completions",
              json=_valid_payload(stream=stream),
              headers=auth,
          ) as resp:
            self.assertEqual(resp.status, 422)
            self.assertEqual(resp.headers.get("x-should-retry"), "false")
          self.assertLen(fatal_h.fatal_errors, 1)
          async with client.post(
              f"{fatal_url}/chat/completions",
              json=_valid_payload(stream=stream),
              headers=auth,
          ) as resp:
            self.assertEqual(resp.status, 410)

          # Class C: stays OPEN on 1st error, escalates to abort on 2nd.
          class_c_h = _FakeRLSessionHandler()
          class_c_url = srv.register_session(
              session_id="s-class-c", api_key="tok", handler=class_c_h
          )
          async with client.post(
              f"{class_c_url}/chat/completions",
              json=_valid_payload(n=2, stream=stream),
              headers=auth,
          ) as resp:
            self.assertEqual(resp.status, 400)
          self.assertEmpty(class_c_h.fatal_errors)

          async with client.post(
              f"{class_c_url}/chat/completions",
              data=b"{not-valid-json",
              headers={**auth, "Content-Type": "application/json"},
          ) as resp:
            self.assertEqual(resp.status, 400)
          self.assertLen(class_c_h.fatal_errors, 1)
          async with client.post(
              f"{class_c_url}/chat/completions",
              json=_valid_payload(stream=stream),
              headers=auth,
          ) as resp:
            self.assertEqual(resp.status, 410)

    asyncio.run(_run())

  def test_detached_turn_inflight_and_post_commit_dedup_and_conflict(self):
    async def _run():
      started = asyncio.Event()
      release = asyncio.Event()
      handler = _FakeRLSessionHandler(
          reply_content="deduped answer",
          reasoning_content="step 1",
          block_event=release,
          started_event=started,
      )
      auth = {"Authorization": "Bearer k"}
      async with _running_server(_rl_cfg(), worker_id="w-dedup") as srv:
        url = srv.register_session(
            session_id="s-dedup", api_key="k", handler=handler
        )
        async with aiohttp.ClientSession() as client:
          t1 = asyncio.create_task(
              client.post(
                  f"{url}/chat/completions",
                  json=_valid_payload(stream=False, max_tokens=16),
                  headers=auth,
              )
          )
          await asyncio.wait_for(started.wait(), timeout=2.0)

          t2 = asyncio.create_task(
              client.post(
                  f"{url}/chat/completions",
                  json=_valid_payload(
                      stream=True,
                      stream_options={"include_usage": True},
                      max_tokens=64,
                  ),
                  headers=auth,
              )
          )
          await asyncio.sleep(0.03)

          async with client.post(
              f"{url}/chat/completions",
              json=_valid_payload(
                  messages=[{"role": "user", "content": "different prompt"}]
              ),
              headers=auth,
          ) as resp3:
            self.assertEqual(resp3.status, 400)
            self.assertEqual(resp3.headers.get("x-should-retry"), "false")

          release.set()
          async with await t1 as r1:
            b1 = await r1.json()
            self.assertEqual(
                b1["choices"][0]["message"]["content"], "deduped answer"
            )
          async with await t2 as r2:
            _, frames = _parse_sse_body(await r2.text())
            self.assertEqual(frames[-1], "[DONE]")
            chunks = [json.loads(f) for f in frames[:-1]]
            self.assertEqual(
                chunks[2]["choices"][0]["delta"]["content"], "deduped answer"
            )
            self.assertEqual(chunks[-1]["usage"]["total_tokens"], 15)

          async with client.post(
              f"{url}/chat/completions",
              json=_valid_payload(stream=False, max_tokens=128),
              headers=auth,
          ) as r4:
            self.assertEqual((await r4.json())["id"], b1["id"])

          self.assertLen(handler.prepare_calls, 1)
          self.assertEqual(handler.execute_calls, 1)

    asyncio.run(_run())

  def test_tcp_disconnect_mid_turn_does_not_cancel_detached_execution(self):
    async def _run():
      started = asyncio.Event()
      release = asyncio.Event()
      handler = _FakeRLSessionHandler(
          reply_content="survived disconnect",
          block_event=release,
          started_event=started,
      )
      async with _running_server(_rl_cfg(), worker_id="w-disc") as srv:
        url = srv.register_session(
            session_id="s-disc", api_key="k", handler=handler
        )
        _, writer = await _send_raw_post(
            srv.port,
            f"/w/w-disc/{srv.instance_id}/s/s-disc/v1/chat/completions",
            json.dumps(_valid_payload()).encode("utf-8"),
            auth_header=b"Bearer k",
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(0.05)
        self.assertEqual(handler.cancelled_executions, 0)

        release.set()
        await asyncio.sleep(0.05)

        async with aiohttp.ClientSession() as client:
          async with client.post(
              f"{url}/chat/completions",
              json=_valid_payload(stream=True),
              headers={"Authorization": "Bearer k"},
          ) as resp:
            self.assertEqual(resp.status, 200)
            _, frames = _parse_sse_body(await resp.text())
          chunks = [json.loads(f) for f in frames[:-1]]
          self.assertEqual(
              chunks[1]["choices"][0]["delta"]["content"],
              "survived disconnect",
          )
        self.assertEqual(handler.execute_calls, 1)
        self.assertEqual(handler.cancelled_executions, 0)

    asyncio.run(_run())

  def test_sse_keepalive_pre_header_and_post_header_inband_errors(self):
    async def _run():
      auth = {"Authorization": "Bearer k"}
      async with _running_server(
          _rl_cfg(sse_keepalive_interval_s=0.04), worker_id="w-sse"
      ) as srv:
        async with aiohttp.ClientSession() as client:
          slow_url = srv.register_session(
              session_id="s-slow",
              api_key="k",
              handler=_FakeRLSessionHandler(
                  reply_content="slow ok", delay_s=0.14
              ),
          )
          async with client.post(
              f"{slow_url}/chat/completions",
              json=_valid_payload(stream=True),
              headers=auth,
          ) as resp:
            self.assertEqual(resp.status, 200)
            comments, frames = _parse_sse_body(await resp.text())
          self.assertGreaterEqual(len(comments), 2)
          self.assertTrue(all(c == ": keepalive" for c in comments))
          self.assertEqual(frames[-1], "[DONE]")

          # Immediate failure returns pre-header JSON 422 even on stream=True.
          pre_url = srv.register_session(
              session_id="s-preerr",
              api_key="k",
              handler=_FakeRLSessionHandler(
                  delay_s=0.0,
                  execute_exc=openai_wire.SessionFatalError(
                      "immediate failure",
                      http_status=422,
                      code="immediate_fatal",
                  ),
              ),
          )
          async with client.post(
              f"{pre_url}/chat/completions",
              json=_valid_payload(stream=True),
              headers=auth,
          ) as resp:
            self.assertEqual(resp.status, 422)
            self.assertEqual(resp.content_type, "application/json")
            self.assertEqual(resp.headers.get("x-should-retry"), "false")

          # Post-header failure emits in-band SSE error frame.
          abort_h = _FakeRLSessionHandler(
              delay_s=0.02,
              execute_exc=openai_wire.SessionFatalError(
                  "sampler exploded", http_status=400, code="sampler_fatal"
              ),
          )
          abort_url = srv.register_session(
              session_id="s-abort", api_key="k", handler=abort_h
          )
          async with client.post(
              f"{abort_url}/chat/completions",
              json=_valid_payload(stream=True),
              headers=auth,
          ) as resp:
            self.assertEqual(resp.status, 200)
            _, frames = _parse_sse_body(await resp.text())
          self.assertLen(frames, 1)
          err_obj = json.loads(frames[0])
          self.assertIn("sampler exploded", err_obj["error"]["message"])
          self.assertEqual(err_obj["error"]["code"], "sampler_fatal")
          self.assertLen(abort_h.fatal_errors, 1)

    asyncio.run(_run())

  def test_seal_session_pre_turn_and_mid_prepare_blocks_execution(self):
    async def _run():
      auth = {"Authorization": "Bearer k"}
      seal_err = openai_wire.SessionSealedError(
          "Sealed via end_generation()",
          terminal_reason=openai_wire.SessionTerminalReason.GENERATION_ENDED,
      )
      prepare_entered = threading.Event()
      prepare_release = threading.Event()
      try:
        async with _running_server(_rl_cfg(), worker_id="w-seal") as srv:
          pre_h = _FakeRLSessionHandler()
          pre_url = srv.register_session(
              session_id="s-pre-seal", api_key="k", handler=pre_h
          )
          srv.seal_session("s-pre-seal", seal_err)

          race_h = _FakeRLSessionHandler(
              prepare_entered=prepare_entered, prepare_release=prepare_release
          )
          race_url = srv.register_session(
              session_id="s-race-seal", api_key="k", handler=race_h
          )
          async with aiohttp.ClientSession() as client:
            async with client.post(
                f"{pre_url}/chat/completions",
                json=_valid_payload(stream=True),
                headers=auth,
            ) as resp:
              self.assertEqual(resp.status, 400)
              self.assertEqual(resp.headers.get("x-should-retry"), "false")
            self.assertEmpty(pre_h.prepare_calls)
            self.assertEmpty(pre_h.fatal_errors)

            req_task = asyncio.create_task(
                client.post(
                    f"{race_url}/chat/completions",
                    json=_valid_payload(stream=True),
                    headers=auth,
                )
            )
            while not prepare_entered.is_set():
              await asyncio.sleep(0.01)
            srv.seal_session("s-race-seal", seal_err)
            prepare_release.set()

            async with await req_task as resp:
              self.assertEqual(resp.status, 400)
              self.assertEqual(resp.content_type, "application/json")
              self.assertIn(
                  "end_generation()", (await resp.json())["error"]["message"]
              )
            self.assertLen(race_h.prepare_calls, 1)
            self.assertEqual(race_h.execute_calls, 0)
            self.assertEmpty(race_h.fatal_errors)
      finally:
        prepare_release.set()

    asyncio.run(_run())

  def test_unregister_and_close_immediately_cancel_tasks_and_return_503(self):
    async def _run():
      auth = {"Authorization": "Bearer k"}
      started = asyncio.Event()
      never_set = asyncio.Event()
      prepare_entered = threading.Event()
      prepare_release = threading.Event()
      try:
        async with _running_server(
            _rl_cfg(parser_thread_pool_size=1), worker_id="w-stop"
        ) as srv:
          unreg_h = _FakeRLSessionHandler(
              block_event=never_set, started_event=started
          )
          unreg_url = srv.register_session(
              session_id="s-unreg", api_key="k", handler=unreg_h
          )
          async with aiohttp.ClientSession() as client:
            unreg_req = asyncio.create_task(
                client.post(
                    f"{unreg_url}/chat/completions",
                    json=_valid_payload(),
                    headers=auth,
                )
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            cancelled = srv.unregister_session("s-unreg")
            self.assertLen(cancelled, 1)
            await asyncio.gather(*cancelled, return_exceptions=True)
            self.assertEqual(unreg_h.cancelled_executions, 1)
            self.assertEqual(srv.unregister_session("s-unreg"), ())
            async with await unreg_req as resp:
              self.assertEqual(resp.status, 410)

            # Saturate 1-thread executor queue then call close_immediately().
            block_url = srv.register_session(
                session_id="s-block",
                api_key="k",
                handler=_FakeRLSessionHandler(
                    prepare_entered=prepare_entered,
                    prepare_release=prepare_release,
                ),
            )
            queue_url = srv.register_session(
                session_id="s-queued",
                api_key="k",
                handler=_FakeRLSessionHandler(),
            )
            req1 = asyncio.create_task(
                client.post(
                    f"{block_url}/chat/completions",
                    json=_valid_payload(),
                    headers=auth,
                )
            )
            while not prepare_entered.is_set():
              await asyncio.sleep(0.01)
            req2 = asyncio.create_task(
                client.post(
                    f"{queue_url}/chat/completions",
                    json=_valid_payload(),
                    headers=auth,
                )
            )
            await asyncio.sleep(0.05)

            srv.close_immediately()
            self.assertTrue(srv.is_stopped)
            prepare_release.set()

            async with await req2 as resp2:
              self.assertEqual(resp2.status, 503)
              self.assertEqual(resp2.headers.get("x-should-retry"), "false")
              self.assertEqual(
                  (await resp2.json())["error"]["code"], "server_stopped"
              )
            try:
              async with await req1:
                pass
            except aiohttp.ClientError:
              pass
      finally:
        prepare_release.set()

    asyncio.run(_run())

  def test_closed_event_loop_and_wildcard_bind_warning(self):
    tok, renderer = _make_renderer(with_tool_parser=True)
    sampler = _FakeEvalSampler(tok)
    srv = openai_server.OpenAIRolloutServer(
        _eval_cfg(), worker_id="w-closed", sampler=sampler, renderer=renderer
    )
    loop = asyncio.new_event_loop()
    try:
      loop.run_until_complete(srv.start())
      assert srv.route_reaper is not None
      srv.route_reaper.touch("pinned-before-close")
    finally:
      loop.run_until_complete(srv.stop())
      loop.close()

    srv.mark_stopped()
    srv.close_immediately()
    self.assertTrue(srv.is_stopped)
    self.assertIn("pinned-before-close", sampler.released_routes)

    async def _check_wildcard():
      async with _running_server(
          _rl_cfg(bind_host="0.0.0.0", advertise_host=None), worker_id="w-wild"
      ) as wild_srv:
        with self.assertLogs(level="WARNING") as logs:
          url1 = wild_srv.base_url
        self.assertEqual(url1, f"http://127.0.0.1:{wild_srv.port}")
        self.assertIn("0.0.0.0", "\n".join(logs.output))
        with self.assertNoLogs(level="WARNING"):
          self.assertEqual(wild_srv.base_url, url1)

    asyncio.run(_check_wildcard())


if __name__ == "__main__":
  absltest.main()
