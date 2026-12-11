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

"""Shared Jinja chat templates and deterministic tokenizer for OpenAI tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from transformers.utils import chat_template_utils

# Self-contained Jinja templates reproducing the exact closure, stripping,
# `|tojson`, `|items`, and native tool-call mechanics of Qwen3, Qwen3.5, and
# Gemma 4 without referencing external filesystem paths. `LLAMA3_TEMPLATE`
# reproduces only the Llama 3 turn framing and has no `tool_calls` branch.
# TODO(tunix-dev): Also cover a real checkpoint tokenizer with its upstream
# chat template (e.g. Qwen3) in a test job that can download from the
# HuggingFace Hub; these fixtures are hand-written copies.

QWEN3_TEMPLATE = """\
{%- if tools %}
    {{- '<|im_start|>system\\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\\n\\n' }}
    {%- endif %}
    {{- '<tools>' }}
    {%- for tool in tools %}
        {{- '\\n' }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- '\\n</tools><|im_end|>\\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = '' %}
    {%- endif %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
        {%- endif %}
        {%- if loop.index0 > ns.last_query_index %}
            {%- if loop.last or (not loop.last and reasoning_content) %}
                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}
            {%- else %}
                {{- '<|im_start|>' + message.role + '\\n' + content }}
            {%- endif %}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' }}
        {{- message.content }}
        {{- '\\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- endif %}
{%- endif %}"""

QWEN35_TEMPLATE = """\
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\\n<tools>' }}
    {%- for tool in tools %}
        {{- '\\n' }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- '\\n</tools>' }}
    {%- if messages[0].role == 'system' %}
        {%- set content = messages[0].content|trim %}
        {%- if content %}
            {{- '\\n\\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\\n' + messages[0].content|trim + '<|im_end|>\\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = message.content|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = (message.content or '')|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\\n\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                    {%- else %}
                        {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\\n' }}
                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                        {{- args_value }}
                        {{- '\\n</parameter>\\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' }}
        {{- content }}
        {{- '\\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\\n' }}
    {%- else %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- endif %}
{%- endif %}"""

GEMMA4_TEMPLATE = """\
{%- macro strip_thinking(text) -%}
    {%- set ns = namespace(result='') -%}
    {%- for part in text.split('<channel|>') -%}
        {%- if '<|channel>' in part -%}
            {%- set ns.result = ns.result + part.split('<|channel>')[0] -%}
        {%- else -%}
            {%- set ns.result = ns.result + part -%}
        {%- endif -%}
    {%- endfor -%}
    {{- ns.result | trim -}}
{%- endmacro -%}
{%- set ns = namespace(prev_message_type=None, prev_non_tool_role=None) -%}
{%- set loop_messages = messages -%}
{%- set enable_thinking = enable_thinking | default(false) -%}
{%- set preserve_thinking = preserve_thinking | default(false) -%}
{{- bos_token -}}
{%- if enable_thinking or tools or (messages and messages[0]['role'] in ['system', 'developer']) -%}
    {{- '<|turn>system\\n' -}}
    {%- if enable_thinking -%}
        {{- '<|think|>\\n' -}}
    {%- endif -%}
    {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
        {{- messages[0]['content'] | trim -}}
        {%- set loop_messages = messages[1:] -%}
    {%- endif -%}
    {{- '<turn|>\\n' -}}
{%- endif -%}
{%- set ns_turn = namespace(last_user_idx=-1) -%}
{%- for i in range(loop_messages | length) -%}
    {%- if loop_messages[i]['role'] == 'user' -%}
        {%- set ns_turn.last_user_idx = i -%}
    {%- endif -%}
{%- endfor -%}
{%- for message in loop_messages -%}
    {%- if message['role'] != 'tool' -%}
        {%- set ns.prev_message_type = None -%}
        {%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}
        {{- '<|turn>' + role + '\\n' -}}
        {%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}
        {%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) or (preserve_thinking and message.get('tool_calls')) -%}
        {%- if thinking_text and thinking_gate -%}
            {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
        {%- endif -%}
        {%- if message.get('tool_calls') -%}
            {%- for tool_call in message.get('tool_calls') -%}
                {%- set function = tool_call['function'] -%}
                {{- '<|tool_call>call:' + function['name'] + '{' -}}
                {%- if function['arguments'] is mapping -%}
                    {%- for key, value in function['arguments'] | dictsort -%}
                        {{- key -}}:{{- value -}}
                        {%- if not loop.last %},{% endif -%}
                    {%- endfor -%}
                {%- else -%}
                    {{- raise_exception('arguments must be mapping') -}}
                {%- endif -%}
                {{- '}<tool_call|>' -}}
            {%- endfor -%}
            {%- set ns.prev_message_type = 'tool_call' -%}
        {%- endif -%}
        {%- set ns_tr_out = namespace(flag=false) -%}
        {%- if message.get('tool_calls') -%}
            {%- set ns_tool_scan = namespace(stopped=false) -%}
            {%- for k in range(loop.index0 + 1, loop_messages | length) -%}
                {%- if ns_tool_scan.stopped -%}
                {%- elif loop_messages[k]['role'] != 'tool' -%}
                    {%- set ns_tool_scan.stopped = true -%}
                {%- else -%}
                    {%- set follow = loop_messages[k] -%}
                    {{- '<|tool_response>response:' + (follow.get('name') or 'unknown') + '{value:<|"|>' + follow['content'] + '<|"|>}<tool_response|>' -}}
                    {%- set ns_tr_out.flag = true -%}
                    {%- set ns.prev_message_type = 'tool_response' -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- set captured_content = strip_thinking(message.get('content') or '') if role == 'model' else (message.get('content') or '') | trim -%}
        {{- captured_content -}}
        {%- set has_content = captured_content | trim | length > 0 -%}
        {%- set next_nt = namespace(found=false) -%}
        {%- for j in range(loop.index0 + 1, loop_messages | length) -%}
            {%- if not next_nt.found and loop_messages[j]['role'] != 'tool' -%}
                {%- set next_nt.found = true -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if ns.prev_message_type == 'tool_call' and not ns_tr_out.flag -%}
            {{- '<|tool_response>' -}}
        {%- elif not (ns_tr_out.flag and not has_content and not next_nt.found) -%}
            {{- '<turn|>\\n' -}}
        {%- endif -%}
        {%- set ns.prev_non_tool_role = message['role'] -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}
        {{- '<|turn>model\\n' -}}
        {%- if not enable_thinking -%}
            {{- '<|channel>thought\\n<channel|>' -}}
        {%- endif -%}
    {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}
        {{- '<|channel>thought\\n' -}}
    {%- endif -%}
{%- endif -%}"""

LLAMA3_TEMPLATE = """\
{{- bos_token -}}
{%- for message in messages -%}
    {{- '<|start_header_id|>' + message.role + '<|end_header_id|>\\n\\n' + message.content + '<|eot_id|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}
{%- endif -%}"""

SIMPLE_UNIFORM_TEMPLATE = """\
{%- for message in messages -%}
    {{- start_tok + message.role + '\\n' + (message.content or '') + end_tok -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- start_tok + 'assistant\\n' -}}
{%- endif -%}"""

QWEN_SPECIAL_TOKENS: Mapping[str, int] = {
    "<|endoftext|>": 151643,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<tool_call>": 151657,
    "</tool_call>": 151658,
    "<think>": 151667,
    "</think>": 151668,
}

GEMMA4_SPECIAL_TOKENS: Mapping[str, int] = {
    "<bos>": 100002,
    "<|turn>": 100105,
    "<turn|>": 100106,
    "<|think|>": 100107,
    "<|channel>": 100108,
    "<channel|>": 100109,
    "<|tool_call>": 100110,
    "<tool_call|>": 100111,
    "<|tool_response>": 100112,
    "<tool_response|>": 100113,
    '<|"|>': 100114,
}

LLAMA3_SPECIAL_TOKENS: Mapping[str, int] = {
    "<|begin_of_text|>": 128000,
    "<|end_of_text|>": 128001,
    "<|start_header_id|>": 128006,
    "<|end_header_id|>": 128007,
    "<|eot_id|>": 128009,
    "<|python_tag|>": 128010,
}

DEEPSEEK_SPECIAL_TOKENS: Mapping[str, int] = {
    "<｜begin▁of▁sentence｜>": 100000,
    "<｜end▁of▁sentence｜>": 100001,
    "<think>": 100002,
    "</think>": 100003,
    "<｜tool▁calls▁begin｜>": 100004,
    "<｜tool▁calls▁end｜>": 100005,
    "<｜tool▁call▁begin｜>": 100006,
    "<｜tool▁call▁end｜>": 100007,
    "<｜tool▁sep｜>": 100008,
}


class FakeJinjaTokenizer:
  """Deterministic HF- and vLLM-compatible Jinja tokenizer for tests."""

  def __init__(
      self,
      chat_template: str,
      *,
      special_tokens: Mapping[str, int],
      eos_token_id: int | Sequence[int] | None,
      bos_token: str = "",
      merged_tokens: Mapping[str, int] | None = None,
      template_defaults: Mapping[str, Any] | None = None,
  ) -> None:
    self.chat_template = chat_template
    self.eos_token_id = eos_token_id
    self._bos_token = bos_token
    self._special_tokens = dict(special_tokens)
    self._merged_tokens = dict(merged_tokens or {})
    self._template_defaults = dict(template_defaults or {})

    self._vocab: dict[str, int] = {chr(b): b for b in range(256)}
    self._id_to_token: dict[int, str] = {b: chr(b) for b in range(256)}
    for tok, tid in {**self._special_tokens, **self._merged_tokens}.items():
      if tid < 256:
        raise ValueError(
            f"Multi-char token {tok!r} ID {tid} collides with ASCII range."
        )
      self._vocab[tok] = tid
      self._id_to_token[tid] = tok

    self._sorted_multi_tokens = sorted(
        list(self._special_tokens) + list(self._merged_tokens),
        key=len,
        reverse=True,
    )

  @property
  def all_special_tokens(self) -> list[str]:
    return list(self._special_tokens.keys())

  @property
  def all_special_ids(self) -> list[int]:
    return list(self._special_tokens.values())

  def get_vocab(self) -> dict[str, int]:
    return dict(self._vocab)

  def apply_chat_template(
      self,
      conversation: Sequence[Mapping[str, Any]],
      *,
      add_generation_prompt: bool = False,
      tokenize: bool = False,
      **kwargs: Any,
  ) -> str:
    """Renders `conversation` via HuggingFace's Jinja template helper."""
    if tokenize:
      raise AssertionError("HfJinjaChatRenderer must call tokenize=False")
    tools = kwargs.pop("tools", None)
    render_kwargs: dict[str, Any] = {
        **self._template_defaults,
        **kwargs,
    }
    if self._bos_token:
      render_kwargs.setdefault("bos_token", self._bos_token)
    rendered, _ = chat_template_utils.render_jinja_template(
        conversations=[[dict(m) for m in conversation]],
        tools=tools,
        chat_template=self.chat_template,
        add_generation_prompt=add_generation_prompt,
        **render_kwargs,
    )
    return rendered[0]

  def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
    """Tokenizes `text` greedily using registered multi-char tokens and bytes.

    Like HuggingFace tokenizers with a BOS post-processor, prepends the BOS
    token when `add_special_tokens` is true and a `bos_token` is configured.

    Args:
      text: Text to tokenize.
      add_special_tokens: Whether to prepend the configured BOS token.

    Returns:
      Token IDs for `text`.
    """
    ids: list[int] = []
    if add_special_tokens and self._bos_token:
      ids.append(self._vocab[self._bos_token])
    pos = 0
    length = len(text)
    while pos < length:
      matched = False
      for tok in self._sorted_multi_tokens:
        if text.startswith(tok, pos):
          ids.append(self._vocab[tok])
          pos += len(tok)
          matched = True
          break
      if not matched:
        ch = text[pos]
        if ch not in self._vocab:
          new_id = max(self._id_to_token) + 1
          self._vocab[ch] = new_id
          self._id_to_token[new_id] = ch
        ids.append(self._vocab[ch])
        pos += 1
    return ids

  def decode(
      self, token_ids: Sequence[int], *, skip_special_tokens: bool = False
  ) -> str:
    special_ids = set(self._special_tokens.values())
    return "".join(
        self._id_to_token[int(tid)]
        for tid in token_ids
        if not (skip_special_tokens and int(tid) in special_ids)
    )


def make_qwen3_tokenizer(
    *, merged_tokens: Mapping[str, int] | None = None
) -> FakeJinjaTokenizer:
  return FakeJinjaTokenizer(
      QWEN3_TEMPLATE,
      special_tokens=QWEN_SPECIAL_TOKENS,
      eos_token_id=151645,
      merged_tokens=merged_tokens,
  )


def make_qwen35_tokenizer() -> FakeJinjaTokenizer:
  return FakeJinjaTokenizer(
      QWEN35_TEMPLATE,
      special_tokens=QWEN_SPECIAL_TOKENS,
      eos_token_id=151645,
  )


def make_gemma4_tokenizer() -> FakeJinjaTokenizer:
  return FakeJinjaTokenizer(
      GEMMA4_TEMPLATE,
      special_tokens=GEMMA4_SPECIAL_TOKENS,
      eos_token_id=100106,
      bos_token="<bos>",
  )


def make_llama3_tokenizer() -> FakeJinjaTokenizer:
  return FakeJinjaTokenizer(
      LLAMA3_TEMPLATE,
      special_tokens=LLAMA3_SPECIAL_TOKENS,
      eos_token_id=128009,
      bos_token="<|begin_of_text|>",
  )
