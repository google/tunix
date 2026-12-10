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

"""vLLM Train-Serve Parity tests for `HfJinjaChatRenderer`."""

from collections.abc import Mapping, Sequence
from concurrent import futures
import copy
import importlib
import inspect
import json
import sys
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.dist_rl.rollout import openai_renderer
from tunix.dist_rl.rollout import openai_types
from tunix.tests.rl import openai_chat_testing
from tunix.tests.rl import vllm_testing


def _ensure_optional_vllm_parser_deps() -> None:
  """Stubs optional parser deps omitted from minimal vLLM test builds.

  vLLM's `registered_adapters` module eagerly imports `MistralParser`, which
  imports `ijson` and `mistral_common` at module top level. Environments with
  full vLLM installations import the real packages; minimal test builds stub
  only the missing modules so Qwen3/Gemma4 engine parsers can load.
  """
  try:
    importlib.import_module("ijson")
  except ImportError:
    ijson_stub = types.ModuleType("ijson")
    setattr(ijson_stub, "coroutine", lambda func: func)
    sys.modules["ijson"] = ijson_stub
  for mod_name in (
      "mistral_common",
      "mistral_common.protocol",
      "mistral_common.protocol.instruct",
      "mistral_common.protocol.instruct.tool_calls",
      "mistral_common.tokens",
      "mistral_common.tokens.tokenizers",
      "mistral_common.tokens.tokenizers.base",
  ):
    try:
      importlib.import_module(mod_name)
    except ImportError:
      sys.modules[mod_name] = mock.MagicMock()


vllm_testing.prepare_vllm_import()
_ensure_optional_vllm_parser_deps()

from vllm import reasoning as vllm_reasoning  # pylint: disable=g-import-not-at-top
from vllm import tool_parsers as vllm_tool_parsers  # pylint: disable=g-import-not-at-top
from vllm.entrypoints.openai.chat_completion import protocol as vllm_chat_protocol  # pylint: disable=g-import-not-at-top
from vllm.renderers.chat_utils import chat_message as vllm_chat_message  # pylint: disable=g-import-not-at-top

_SEARCH_TOOL: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search docs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query", "limit"],
            },
        },
    },
)


# TODO(tunix-dev): Drive this oracle through vLLM's serving parser pipeline
# (its composed parser plus chat message assembly) once that API is available
# in every supported vLLM build, so that it stops mirroring the renderer's own
# parser glue.
def _direct_vllm_parse(
    *,
    tokenizer: openai_chat_testing.FakeJinjaTokenizer,
    profile: openai_types.OpenAIModelProfile,
    decoded_text: str,
    tools_enabled: bool,
    tools: Sequence[Mapping[str, Any]] | None,
) -> tuple[str | None, str | None, list[tuple[str, str]]]:
  """Invokes vLLM's ReasoningParserManager and ToolParserManager directly."""
  req_kwargs: dict[str, Any] = {
      "model": "tunix",
      "messages": [{"role": "user", "content": ""}],
      "tool_choice": "none",
  }
  if tools_enabled and tools:
    req_kwargs["tools"] = [dict(t) for t in tools]
    req_kwargs["tool_choice"] = "auto"
  request = vllm_chat_protocol.ChatCompletionRequest(**req_kwargs)

  vllm_tok = cast(Any, tokenizer)
  reasoning: str | None = None
  content: str | None = decoded_text
  if profile.vllm_reasoning_parser is not None:
    r_cls = vllm_reasoning.ReasoningParserManager.get_reasoning_parser(
        profile.vllm_reasoning_parser
    )
    r_parser = r_cls(
        vllm_tok, chat_template_kwargs=dict(profile.template_kwargs)
    )
    reasoning, content = r_parser.extract_reasoning(decoded_text, request)

  tool_calls: list[tuple[str, str]] = []
  if tools_enabled and profile.vllm_tool_call_parser is not None and content:
    t_cls = vllm_tool_parsers.ToolParserManager.get_tool_parser(
        profile.vllm_tool_call_parser
    )
    params = inspect.signature(t_cls.__init__).parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    t_kwargs: dict[str, Any] = {}
    if accepts_var_kw or "chat_template_kwargs" in params:
      t_kwargs["chat_template_kwargs"] = dict(profile.template_kwargs)
    if request.tools is not None and (accepts_var_kw or "tools" in params):
      t_kwargs["tools"] = list(request.tools)
    t_parser = t_cls(vllm_tok, **t_kwargs)
    if profile.vllm_reasoning_parser is None and hasattr(
        t_parser, "skip_reasoning_parsing"
    ):
      setattr(t_parser, "skip_reasoning_parsing", True)
    extracted = t_parser.extract_tool_calls(content, request)
    if extracted.tools_called:
      for tc in extracted.tool_calls:
        args = tc.function.arguments
        args_str = (
            args
            if isinstance(args, str)
            else json.dumps(args, ensure_ascii=False)
        )
        tool_calls.append((tc.function.name, args_str))
      content = extracted.content
      if content is not None and not content.strip():
        content = None
    else:
      content = extracted.content

  return reasoning, content, tool_calls


class OpenAIRendererVllmParityTest(parameterized.TestCase):

  def test_all_registered_model_profiles_resolve_in_vllm_registries(self):
    for family, profile in openai_types.MODEL_FAMILY_OPENAI_PROFILES.items():
      if profile.vllm_reasoning_parser is not None:
        r_cls = vllm_reasoning.ReasoningParserManager.get_reasoning_parser(
            profile.vllm_reasoning_parser
        )
        self.assertIsNotNone(
            r_cls, msg=f"Missing reasoning parser for {family}"
        )
      if profile.vllm_tool_call_parser is not None:
        t_cls = vllm_tool_parsers.ToolParserManager.get_tool_parser(
            profile.vllm_tool_call_parser
        )
        self.assertIsNotNone(t_cls, msg=f"Missing tool parser for {family}")

  @parameterized.named_parameters(
      dict(
          testcase_name="qwen3_plain_chat_no_thinking",
          profile=openai_types.OpenAIModelProfile(
              template_kwargs={"enable_thinking": False},
              vllm_reasoning_parser="qwen3",
              vllm_tool_call_parser="hermes",
              extra_control_tokens=("<|im_start|>", "<|im_end|>"),
          ),
          template=openai_chat_testing.QWEN3_TEMPLATE,
          specials=openai_chat_testing.QWEN_SPECIAL_TOKENS,
          eos_id=151645,
          template_defaults={},
          model_output="Hello from Qwen3!",
          close_suffix="<|im_end|>",
          tools_enabled=False,
          tools=None,
          expected_reasoning=None,
          expected_content="Hello from Qwen3!",
          expected_calls=[],
      ),
      dict(
          testcase_name="qwen3_thinking_and_hermes_tool_call",
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"],
          template=openai_chat_testing.QWEN3_TEMPLATE,
          specials=openai_chat_testing.QWEN_SPECIAL_TOKENS,
          eos_id=151645,
          template_defaults={},
          model_output=(
              "<think>\nNeed to search docs.\n</think>\n\n"
              '<tool_call>\n{"name": "search_docs", "arguments": '
              '{"query": "tunix", "limit": 3}}\n</tool_call>'
          ),
          close_suffix="<|im_end|>",
          tools_enabled=True,
          tools=_SEARCH_TOOL,
          expected_reasoning="\nNeed to search docs.\n",
          expected_content=None,
          expected_calls=[("search_docs", '{"query": "tunix", "limit": 3}')],
      ),
      dict(
          testcase_name="qwen35_thinking_xml_tool_call_with_schema_coercion",
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3.5"],
          template=openai_chat_testing.QWEN35_TEMPLATE,
          specials=openai_chat_testing.QWEN_SPECIAL_TOKENS,
          eos_id=151645,
          template_defaults={},
          model_output=(
              "Check index\n</think>\n\n"
              "<tool_call>\n<function=search_docs>\n"
              "<parameter=query>\ntunix\n</parameter>\n"
              "<parameter=limit>\n5\n</parameter>\n"
              "</function>\n</tool_call>"
          ),
          close_suffix="<|im_end|>",
          tools_enabled=True,
          tools=_SEARCH_TOOL,
          expected_reasoning="Check index\n",
          expected_content=None,
          expected_calls=[("search_docs", '{"query": "tunix", "limit": 5}')],
      ),
      dict(
          testcase_name="llama3_json_tool_call",
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["llama3"],
          template=openai_chat_testing.SIMPLE_UNIFORM_TEMPLATE,
          specials=openai_chat_testing.LLAMA3_SPECIAL_TOKENS,
          eos_id=128009,
          template_defaults={
              "start_tok": "<|start_header_id|>",
              "end_tok": "<|eot_id|>",
          },
          model_output=(
              '<|python_tag|>{"name": "search_docs", '
              '"parameters": {"query": "rl", "limit": 2}}'
          ),
          close_suffix="<|eot_id|>",
          tools_enabled=True,
          tools=_SEARCH_TOOL,
          expected_reasoning=None,
          expected_content=None,
          expected_calls=[("search_docs", '{"query": "rl", "limit": 2}')],
      ),
      dict(
          testcase_name="deepseek_r1_reasoning_and_v3_tool_call",
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["deepseek_r1"],
          template=openai_chat_testing.SIMPLE_UNIFORM_TEMPLATE,
          specials=openai_chat_testing.DEEPSEEK_SPECIAL_TOKENS,
          eos_id=100001,
          template_defaults={
              "start_tok": "<｜begin▁of▁sentence｜>",
              "end_tok": "<｜end▁of▁sentence｜>",
          },
          model_output=(
              "<think>Plan query</think>"
              "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function"
              "<｜tool▁sep｜>search_docs\n```json\n"
              '{"query": "moe", "limit": 4}\n```'
              "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
          ),
          close_suffix="<｜end▁of▁sentence｜>",
          tools_enabled=True,
          tools=_SEARCH_TOOL,
          expected_reasoning="Plan query",
          expected_content=None,
          expected_calls=[("search_docs", '{"query": "moe", "limit": 4}')],
      ),
      dict(
          testcase_name="gemma4_text_tool_channel_reasoning",
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["gemma4"],
          template=openai_chat_testing.SIMPLE_UNIFORM_TEMPLATE,
          specials=openai_chat_testing.GEMMA4_SPECIAL_TOKENS,
          eos_id=100106,
          template_defaults={"start_tok": "<|turn>", "end_tok": "<turn|>\n"},
          model_output=(
              "<|channel>thought\nLet me verify.\n<channel|>Answer: 42"
          ),
          close_suffix="<turn|>",
          tools_enabled=False,
          tools=None,
          expected_reasoning="Let me verify.",
          expected_content="Answer: 42",
          expected_calls=[],
      ),
  )
  def test_train_serve_parity_against_direct_vllm_parsers(
      self,
      profile: openai_types.OpenAIModelProfile,
      template: str,
      specials: Mapping[str, int],
      eos_id: int,
      template_defaults: Mapping[str, str],
      model_output: str,
      close_suffix: str,
      tools_enabled: bool,
      tools: Sequence[Mapping[str, Any]] | None,
      expected_reasoning: str | None,
      expected_content: str | None,
      expected_calls: Sequence[tuple[str, str]],
  ):
    tokenizer = openai_chat_testing.FakeJinjaTokenizer(
        template,
        special_tokens=specials,
        eos_token_id=eos_id,
        template_defaults=template_defaults,
    )
    renderer = openai_renderer.HfJinjaChatRenderer(tokenizer, profile=profile)
    sampled = np.asarray(
        tokenizer.encode(model_output + close_suffix, add_special_tokens=False),
        dtype=np.int32,
    )
    parsed = renderer.parse_completion(
        sampled,
        turn_idx=2,
        max_generation_steps=512,
        tools_enabled=tools_enabled,
        tools_for_vllm=tools,
    )
    direct_reasoning, direct_content, direct_calls = _direct_vllm_parse(
        tokenizer=tokenizer,
        profile=profile,
        decoded_text=model_output,
        tools_enabled=tools_enabled,
        tools=tools,
    )
    self.assertEqual(parsed.reasoning_content, direct_reasoning)
    self.assertEqual(parsed.content, direct_content)
    self.assertEqual(
        [(tc.name, tc.arguments) for tc in parsed.tool_calls], direct_calls
    )
    self.assertEqual(parsed.reasoning_content, expected_reasoning)
    self.assertEqual(parsed.content, expected_content)
    self.assertEqual(
        [(tc.name, tc.arguments) for tc in parsed.tool_calls],
        list(expected_calls),
    )
    self.assertEqual(
        [tc.id for tc in parsed.tool_calls],
        [f"call_2_{i}" for i in range(len(expected_calls))],
    )
    self.assertEqual(
        parsed.finish_reason, "tool_calls" if expected_calls else "stop"
    )

  def test_qwen35_vllm_parsed_tool_calls_roundtrip_into_tito_delta(self):
    tokenizer = openai_chat_testing.make_qwen35_tokenizer()
    profile = openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3.5"]
    renderer = openai_renderer.HfJinjaChatRenderer(
        tokenizer, profile=profile, eos_token_ids=(151645, 151643)
    )
    turn0_msgs = [
        {"role": "system", "content": "Use tools carefully."},
        {"role": "user", "content": "Find tunix docs."},
    ]
    t0_ids = renderer.render_turn0(turn0_msgs, tools=_SEARCH_TOOL)
    asst0_raw = (
        "Search first\n</think>\n\n"
        "<tool_call>\n<function=search_docs>\n"
        "<parameter=query>\ntunix\n</parameter>\n"
        "<parameter=limit>\n3\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    sampled0 = np.asarray(
        tokenizer.encode(asst0_raw + "<|im_end|>", add_special_tokens=False),
        dtype=np.int32,
    )
    missing0 = renderer.compute_missing_close_tokens(sampled0)
    parsed0 = renderer.parse_completion(
        sampled0,
        turn_idx=0,
        max_generation_steps=256,
        tools_enabled=True,
        tools_for_vllm=_SEARCH_TOOL,
    )
    self.assertEqual(parsed0.finish_reason, "tool_calls")
    self.assertEqual(
        [(tc.id, tc.name, tc.arguments) for tc in parsed0.tool_calls],
        [("call_0_0", "search_docs", '{"query": "tunix", "limit": 3}')],
    )

    tool1_msg = {
        "role": "tool",
        "tool_call_id": "call_0_0",
        "name": "search_docs",
        "content": "Hit 1",
    }
    delta1 = renderer.render_delta_tokens(
        [tool1_msg], prev_tool_calls=parsed0.tool_calls, tools=_SEARCH_TOOL
    )
    tito_turn1_prompt = np.concatenate(
        [t0_ids, sampled0, missing0, delta1.token_ids]
    )
    expected_str = tokenizer.apply_chat_template(
        [
            *turn0_msgs,
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Search first",
                "tool_calls": [{
                    "id": "call_0_0",
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "arguments": {"query": "tunix", "limit": 3},
                    },
                }],
            },
            tool1_msg,
        ],
        tools=list(_SEARCH_TOOL),
        add_generation_prompt=True,
        tokenize=False,
        **profile.template_kwargs,
    )
    expected_ids = np.asarray(
        tokenizer.encode(expected_str, add_special_tokens=False),
        dtype=np.int32,
    )
    np.testing.assert_array_equal(tito_turn1_prompt, expected_ids)

  def test_concurrent_parse_completion_thread_local_reasoning_parser(self):
    tokenizer = openai_chat_testing.make_qwen3_tokenizer()
    renderer = openai_renderer.HfJinjaChatRenderer(
        tokenizer,
        profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"],
        eos_token_ids=(151645, 151643),
    )

    def _run_one(idx: int) -> tuple[str | None, str | None]:
      raw = f"<think>thought-{idx}</think>answer-{idx}<|im_end|>"
      toks = np.asarray(
          tokenizer.encode(raw, add_special_tokens=False), dtype=np.int32
      )
      parsed = renderer.parse_completion(
          toks, turn_idx=idx, max_generation_steps=128
      )
      return parsed.reasoning_content, parsed.content

    with futures.ThreadPoolExecutor(max_workers=4) as pool:
      results = list(pool.map(_run_one, range(16)))
    self.assertEqual(
        results, [(f"thought-{i}", f"answer-{i}") for i in range(16)]
    )

  @parameterized.named_parameters(
      ("empty_name", ""),
      ("whitespace_name", "   "),
  )
  def test_parse_completion_malformed_empty_tool_name_falls_back_to_content(
      self, bad_name: str
  ):
    tokenizer = openai_chat_testing.make_qwen3_tokenizer()
    renderer = openai_renderer.HfJinjaChatRenderer(
        tokenizer,
        profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"],
        eos_token_ids=(151645, 151643),
    )
    malformed_output = (
        f'<tool_call>\n{{"name": "{bad_name}", "arguments": {{}}}}\n'
        "</tool_call>"
    )
    sampled = np.asarray(
        tokenizer.encode(
            malformed_output + "<|im_end|>", add_special_tokens=False
        ),
        dtype=np.int32,
    )
    with self.assertLogs(level="WARNING") as cm:
      parsed = renderer.parse_completion(
          sampled,
          turn_idx=0,
          max_generation_steps=256,
          tools_enabled=True,
          tools_for_vllm=_SEARCH_TOOL,
      )
    self.assertTrue(
        any("malformed tool call" in line for line in cm.output),
        msg=f"Expected warning log, got {cm.output}",
    )
    self.assertEqual(parsed.tool_calls, ())
    self.assertEqual(parsed.content, malformed_output)
    self.assertEqual(parsed.finish_reason, "stop")

  @parameterized.named_parameters(
      dict(
          testcase_name="qwen3_prompt_parity",
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3"],
          template=openai_chat_testing.QWEN3_TEMPLATE,
      ),
      dict(
          testcase_name="qwen3_no_thinking_prompt_parity",
          profile=openai_types.OpenAIModelProfile(
              template_kwargs={"enable_thinking": False},
              vllm_reasoning_parser="qwen3",
              vllm_tool_call_parser="hermes",
              extra_control_tokens=("<|im_start|>", "<|im_end|>"),
          ),
          template=openai_chat_testing.QWEN3_TEMPLATE,
      ),
      dict(
          testcase_name="qwen35_prompt_parity",
          profile=openai_types.MODEL_FAMILY_OPENAI_PROFILES["qwen3.5"],
          template=openai_chat_testing.QWEN35_TEMPLATE,
      ),
  )
  def test_prompt_side_train_serve_parity_against_vllm_chat_pipeline(
      self,
      profile: openai_types.OpenAIModelProfile,
      template: str,
  ):
    tokenizer = openai_chat_testing.FakeJinjaTokenizer(
        template,
        special_tokens=openai_chat_testing.QWEN_SPECIAL_TOKENS,
        eos_token_id=151645,
    )
    renderer = openai_renderer.HfJinjaChatRenderer(
        tokenizer, profile=profile, eos_token_ids=(151645, 151643)
    )
    raw_tools: list[dict[str, Any]] = [
        {"type": "function", "function": {"name": "ping"}},
        {
            "function": {
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query", "limit"],
                },
                "name": "search_docs",
                "unknown_fn_extra": "drop_me",
                "strict": True,
            },
            "type": "function",
            "defer_loading": True,
            "unknown_top_extra": 123,
        },
    ]
    raw_messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Use tools accurately."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Part 1"},
                {"type": "text", "text": "Part 2"},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Need docs lookup",
            "tool_calls": [{
                "id": "call_0_0",
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "arguments": '{"query": "tunix", "limit": 3}',
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0_0",
            "name": "search_docs",
            "content": [
                {"type": "text", "text": "Result line 1"},
                {"type": "text", "text": "Result line 2"},
            ],
        },
    ]

    vllm_req = vllm_chat_protocol.ChatCompletionRequest(
        model="tunix",
        messages=copy.deepcopy(raw_messages),
        tools=copy.deepcopy(raw_tools),
    )
    assert vllm_req.tools is not None
    vllm_tool_dicts = [tool.model_dump() for tool in vllm_req.tools]
    stub_model_config = types.SimpleNamespace(
        multimodal_config=None,
        enable_prompt_embeds=False,
        is_multimodal_model=False,
        allowed_local_media_path="",
        allowed_media_domains=None,
        hf_config=types.SimpleNamespace(),
    )
    vllm_conversation, _, _ = vllm_chat_message.parse_chat_messages(
        vllm_req.messages,
        model_config=cast(Any, stub_model_config),
        content_format="string",
    )
    vllm_prompt_str = tokenizer.apply_chat_template(
        vllm_conversation,
        tools=vllm_tool_dicts,
        add_generation_prompt=True,
        tokenize=False,
        **profile.template_kwargs,
    )
    vllm_prompt_ids = np.asarray(
        tokenizer.encode(vllm_prompt_str, add_special_tokens=False),
        dtype=np.int32,
    )

    tunix_prompt_ids = renderer.render_turn0(raw_messages, tools=raw_tools)
    tunix_prompt_str = tokenizer.decode(
        tunix_prompt_ids.tolist(), skip_special_tokens=False
    )
    self.assertEqual(tunix_prompt_str, vllm_prompt_str)
    np.testing.assert_array_equal(tunix_prompt_ids, vllm_prompt_ids)


if __name__ == "__main__":
  absltest.main()
