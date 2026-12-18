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

"""HuggingFace Jinja chat renderer, sanitizer, and vLLM parser bridge."""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import importlib
import inspect
import json
import re
import secrets
import threading
from typing import Any, Protocol, TypeAlias

from absl import logging
import numpy as np
from tunix.rl.rollout import openai_messages
from tunix.rl.rollout import openai_types

ReasoningParserFn: TypeAlias = Callable[[str], tuple[str | None, str | None]]
ToolParserFn: TypeAlias = Callable[
    [str], tuple[str | None, Sequence[openai_types.WireToolCall]]
]

_ASST_SENTINEL = "__TUNIX_ASST_SENTINEL_7F3A9C2E__"
_DELTA_SENTINEL = "__TUNIX_DELTA_SENTINEL_4B8D1E6A__"
_THINK_SENTINEL = "__TUNIX_THINK_SENTINEL_9C5E2A1F__"

# Delta probes render this fixed schema whenever a request carries tools: cut
# safety depends on whether the template renders a tools header, not on the
# caller's schemas, so probe results can be cached across tool sets.
_PROBE_TOOLS: tuple[Mapping[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "probe_tool",
            "description": "Probe tool.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
)
_PROBE_PREV_TOOL_CALLS: tuple[openai_types.WireToolCall, ...] = (
    openai_types.WireToolCall(
        id="probe_call_0", name="probe_tool", arguments="{}"
    ),
)
# Bounds the probe cache when the number of parallel tool responses varies.
_MAX_DELTA_PROBE_CACHE_ENTRIES = 512

# Non-structural XML tags that legitimately appear in prompts and code snippets
# even when registered in a tokenizer's special-token table. Structural
# delimiters (including Gemma 4 `<|channel>`/`<|tool_response>` and
# `<tool_response>`) are intentionally NOT exempt.
_NON_STRUCTURAL_TOOL_TAGS: frozenset[str] = frozenset({
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
})


class ChatTokenizerLike(Protocol):
  """Minimal HuggingFace-compatible tokenizer contract for chat rendering.

  `get_vocab()` is not called by the renderer itself; vLLM reasoning and tool
  parsers read it from the tokenizer they are constructed with.
  """

  @property
  def eos_token_id(self) -> int | Sequence[int] | None: ...

  @property
  def all_special_tokens(self) -> Sequence[str]: ...

  def get_vocab(self) -> Mapping[str, int]: ...

  def apply_chat_template(
      self,
      conversation: Sequence[Mapping[str, Any]],
      *,
      add_generation_prompt: bool = False,
      tokenize: bool = False,
      **kwargs: Any,
  ) -> str: ...

  def encode(
      self, text: str, *, add_special_tokens: bool = True
  ) -> Sequence[int]: ...

  def decode(
      self, token_ids: Sequence[int], *, skip_special_tokens: bool = False
  ) -> str: ...


def _instantiate_vllm_parser(
    parser_cls: type[Any],
    tokenizer: ChatTokenizerLike,
    *,
    chat_template_kwargs: Mapping[str, bool | str],
    tools: Sequence[Any] | None = None,
) -> Any:
  """Instantiates a vLLM reasoning or tool parser with version-safe kwargs."""
  params = inspect.signature(parser_cls.__init__).parameters
  accepts_var_kw = any(
      p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
  )
  init_kwargs: dict[str, Any] = {}
  if accepts_var_kw or "chat_template_kwargs" in params:
    init_kwargs["chat_template_kwargs"] = dict(chat_template_kwargs)
  if tools is not None and (accepts_var_kw or "tools" in params):
    init_kwargs["tools"] = list(tools)
  return parser_cls(tokenizer, **init_kwargs)


def _build_vllm_chat_request(
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    tools_enabled: bool,
) -> Any:
  """Constructs a minimal vLLM `ChatCompletionRequest` for parser context."""
  protocol_mod = importlib.import_module(
      "vllm.entrypoints.openai.chat_completion.protocol"
  )
  req_kwargs: dict[str, Any] = {
      "model": "tunix",
      "messages": [{"role": "user", "content": ""}],
      "tool_choice": "none",
  }
  if tools_enabled and tools:
    req_kwargs["tools"] = [dict(tool) for tool in tools]
    req_kwargs["tool_choice"] = "auto"
  return protocol_mod.ChatCompletionRequest(**req_kwargs)


def _resolve_eos_token_ids(
    tokenizer: ChatTokenizerLike,
    eos_token_ids: Sequence[int] | None,
) -> frozenset[int]:
  """Resolves and validates EOS token IDs from explicit config or tokenizer."""
  raw_ids: Any = (
      eos_token_ids if eos_token_ids is not None else tokenizer.eos_token_id
  )
  if raw_ids is None:
    raise ValueError(
        "eos_token_ids must be provided when tokenizer.eos_token_id is None."
    )
  if isinstance(raw_ids, int) and not isinstance(raw_ids, bool):
    raw_ids = (raw_ids,)
  elif not isinstance(raw_ids, Sequence) or isinstance(
      raw_ids, (str, bytes, bytearray)
  ):
    raise TypeError(
        "eos_token_ids must be int, Sequence[int], or None, got"
        f" {type(raw_ids).__name__}."
    )
  if any(isinstance(tid, bool) or not isinstance(tid, int) for tid in raw_ids):
    raise TypeError("eos_token_ids must contain int values (not bool).")
  validated = frozenset(raw_ids)
  if not validated:
    raise ValueError("eos_token_ids must not be empty.")
  return validated


def _build_probe_delta_messages(
    delta_role_pattern: tuple[str, ...],
) -> list[dict[str, Any]]:
  """Builds synthetic delta messages, each carrying its own unique sentinel."""
  messages: list[dict[str, Any]] = []
  for idx, role in enumerate(delta_role_pattern):
    msg: dict[str, Any] = {
        "role": role,
        "content": f"{_DELTA_SENTINEL}{idx}__",
    }
    if role == "tool":
      msg["tool_call_id"] = f"probe_call_{idx}"
      msg["name"] = "probe_tool"
    messages.append(msg)
  return messages


def _blank_to_none(text: str | None) -> str | None:
  """Maps whitespace-only content left beside tool calls to `None`."""
  return None if text is not None and not text.strip() else text


def _control_token_boundary_fragments(
    control_tokens: frozenset[str],
) -> tuple[frozenset[str], frozenset[str]]:
  """Returns the partial control tokens that matter at either end of a string.

  The first set holds proper suffixes of control tokens, which matter at the
  start of a string, and the second holds proper prefixes, which matter at its
  end. A token contributes only at an end where it is delimited by a non-word
  character such as `<` or `>`, so ordinary identifier text never counts as a
  fragment.

  Args:
    control_tokens: The renderer's non-empty control tokens.

  Returns:
    `(leading_fragments, trailing_fragments)`.
  """

  def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"

  suffixes: set[str] = set()
  prefixes: set[str] = set()
  for tok in control_tokens:
    if not _is_word_char(tok[-1]):
      suffixes.update(tok[i:] for i in range(1, len(tok)))
    if not _is_word_char(tok[0]):
      prefixes.update(tok[:i] for i in range(1, len(tok)))
  return frozenset(suffixes), frozenset(prefixes)


def _strip_boundary_fragments(
    text: str,
    *,
    leading: frozenset[str],
    trailing: frozenset[str],
    max_fragment_len: int,
) -> str:
  """Strips fragments from both ends of `text` until neither end has one.

  Each step removes the longest fragment at one end and looks at no more than
  `max_fragment_len` characters, so the cost stays linear in `len(text)` even
  for long runs of fragment characters.

  Args:
    text: Text that contains no whole control token.
    leading: Fragments to remove from the start of `text`.
    trailing: Fragments to remove from the end of `text`.
    max_fragment_len: Length of the longest fragment in either set.

  Returns:
    The middle of `text` that is left once both ends are fragment-free.
  """
  start, end = 0, len(text)
  while end > start:
    for size in range(min(max_fragment_len, end - start), 0, -1):
      if text[end - size : end] in trailing:
        end -= size
        break
    else:
      break
  while end > start:
    for size in range(min(max_fragment_len, end - start), 0, -1):
      if text[start : start + size] in leading:
        start += size
        break
    else:
      break
  return text[start:end]


def _truncate_at_earliest_stop(
    text: str, stop_strings: Sequence[str] | None
) -> tuple[str, str | None]:
  """Truncates `text` before the stop string that completes earliest.

  Matches vLLM's detokenizer: among the stop strings found in `text`, the one
  whose match ends first wins, and ties go to `stop_strings` order.

  Args:
    text: Decoded completion text.
    stop_strings: Stop strings to search for; empty strings are ignored.

  Returns:
    `(text truncated before the winning match, matched stop string)`, or
    `(text, None)` when no stop string matches.
  """
  matches = [
      (pos, stop_str)
      for stop_str in (stop_strings or ())
      if stop_str and (pos := text.find(stop_str)) != -1
  ]
  if not matches:
    return text, None
  pos, matched_stop = min(matches, key=lambda item: item[0] + len(item[1]))
  return text[:pos], matched_stop


def _derive_finish_reason(
    *,
    num_sampled: int,
    max_generation_steps: int | None,
    ended_with_eos_or_close: bool,
    matched_stop: str | None,
    has_tool_calls: bool,
) -> openai_types.FinishReason:
  """Deterministically derives OpenAI `finish_reason` from tokens and budget."""
  hit_length = (
      max_generation_steps is not None
      and num_sampled >= max_generation_steps
      and not ended_with_eos_or_close
      and matched_stop is None
  )
  if hit_length:
    return "length"
  if has_tool_calls:
    return "tool_calls"
  return "stop"


def _parse_tool_call_arguments_dict(raw_args: str) -> dict[str, Any]:
  """Deserializes OpenAI wire tool-call JSON arguments to a `dict`."""
  # Match vLLM `chat_message.py`: coerce malformed/non-object JSON arguments in
  # historical assistant turns to `{}` with a warning so multi-turn
  # conversations stay recoverable and preserve train-serve prompt parity.
  if raw_args.strip():
    try:
      parsed = json.loads(raw_args)
      if isinstance(parsed, dict):
        return parsed
    except json.JSONDecodeError:
      pass
  logging.warning(
      "Tool call arguments invalid (%d chars); coercing to empty object {}.",
      len(raw_args),
  )
  return {}


def _canonicalize_tool_for_template(
    raw_tool: Mapping[str, Any],
) -> dict[str, Any]:
  """Canonicalizes an OpenAI tool dict to match vLLM `tool.model_dump()`."""
  if not isinstance(raw_tool, Mapping):
    raise ValueError(
        f"Each tool entry must be a mapping, got {type(raw_tool).__name__}."
    )
  tool_type = raw_tool.get("type", "function")
  if tool_type != "function":
    raise ValueError(
        f"Unsupported tool type {tool_type!r}; only 'function' tools are"
        " supported."
    )
  raw_fn = raw_tool.get("function")
  if not isinstance(raw_fn, Mapping):
    raise ValueError("Tool entry requires a 'function' mapping.")
  fn_name = raw_fn.get("name")
  if not isinstance(fn_name, str) or not fn_name:
    raise ValueError("Tool function requires a non-empty string 'name'.")
  raw_params = raw_fn.get("parameters")
  fn_dict: dict[str, Any] = {
      "name": fn_name,
      "description": raw_fn.get("description"),
      "parameters": (
          dict(raw_params) if isinstance(raw_params, Mapping) else raw_params
      ),
  }
  if raw_fn.get("strict") is not None:
    fn_dict["strict"] = raw_fn["strict"]
  top_defer = raw_tool.get("defer_loading")
  fn_defer = raw_fn.get("defer_loading")
  effective_fn_defer = top_defer if fn_defer is None else fn_defer
  if effective_fn_defer is not None:
    fn_dict["defer_loading"] = effective_fn_defer
  result: dict[str, Any] = {"type": "function", "function": fn_dict}
  if top_defer is not None:
    result["defer_loading"] = top_defer
  return result


def _stamp_tool_calls(
    raw_tool_calls: Sequence[Any],
    *,
    turn_idx: int,
    parser_name: str | None = None,
) -> tuple[openai_types.WireToolCall, ...] | None:
  """Stamps deterministic `call_{turn_idx}_{call_idx}` IDs onto tool calls."""
  stamped: list[openai_types.WireToolCall] = []
  for call_idx, raw_tc in enumerate(raw_tool_calls):
    if isinstance(raw_tc, openai_types.WireToolCall):
      raw_name, raw_args, raw_type = raw_tc.name, raw_tc.arguments, raw_tc.type
    else:
      raw_name = raw_tc.function.name
      raw_args = raw_tc.function.arguments
      raw_type = raw_tc.type
    if not isinstance(raw_name, str) or not raw_name.strip():
      logging.warning(
          "vLLM tool parser %r returned malformed tool call with invalid"
          " function name %r; falling back to plain content.",
          parser_name,
          raw_name,
      )
      return None
    args_str = (
        raw_args
        if isinstance(raw_args, str)
        else json.dumps(raw_args, ensure_ascii=False)
    )
    call_type = (
        raw_type
        if isinstance(raw_type, str) and raw_type.strip()
        else "function"
    )
    stamped.append(
        openai_types.WireToolCall(
            id=f"call_{turn_idx}_{call_idx}",
            name=raw_name,
            arguments=args_str,
            type=call_type,
        )
    )
  return tuple(stamped)


class HfJinjaChatRenderer:
  """HuggingFace Jinja chat renderer with TITO sentinel-cut delta tokenization.

  Implements uniform assistant turn-closure derivation, single-render
  sentinel-cut delta tokenization with lazy structural/BPE and think-stripping
  guards, model-specific control-token sanitization, and vLLM-parity completion
  parsing.
  """

  def __init__(
      self,
      tokenizer: ChatTokenizerLike,
      *,
      profile: openai_types.OpenAIModelProfile,
      eos_token_ids: Sequence[int] | None = None,
      preserve_reasoning_on_stripping_template: bool = False,
      reasoning_parser_fn: ReasoningParserFn | None = None,
      tool_parser_fn: ToolParserFn | None = None,
  ) -> None:
    """Initializes the renderer and derives uniform assistant turn closure."""
    self._tokenizer = tokenizer
    self._profile = profile
    self._eos_token_ids = _resolve_eos_token_ids(tokenizer, eos_token_ids)
    self._preserve_reasoning_on_stripping_template = (
        preserve_reasoning_on_stripping_template
    )
    self._reasoning_parser_fn = reasoning_parser_fn
    self._tool_parser_fn = tool_parser_fn

    self._close_str, self._close_tokens = self._derive_uniform_closure()
    self._control_tokens = self._collect_control_tokens()
    if self._control_tokens:
      sorted_tokens = sorted(
          self._control_tokens, key=lambda tok: (-len(tok), tok)
      )
      self._control_token_re: re.Pattern[str] | None = re.compile(
          "|".join(map(re.escape, sorted_tokens))
      )
    else:
      self._control_token_re = None
    self._leading_fragments, self._trailing_fragments = (
        _control_token_boundary_fragments(self._control_tokens)
    )
    self._max_fragment_len = max(
        map(len, self._leading_fragments | self._trailing_fragments),
        default=0,
    )

    self._lock = threading.Lock()
    self._thread_local = threading.local()
    # LRU of delta probe results keyed by `(has_tools, prev_had_tool_calls,
    # delta_role_pattern)`; the value is whether the template strips thinking.
    self._delta_probe_cache: collections.OrderedDict[
        tuple[bool, bool, tuple[str, ...]], bool
    ] = collections.OrderedDict()
    self._warned_stripping = False
    self._vllm_reasoning_parser_cls: type[Any] | None = None
    self._vllm_tool_parser_cls: type[Any] | None = None

  @property
  def profile(self) -> openai_types.OpenAIModelProfile:
    return self._profile

  @property
  def close_str(self) -> str:
    return self._close_str

  @property
  def close_tokens(self) -> np.ndarray:
    return self._close_tokens

  @property
  def max_close_tokens(self) -> int:
    return int(self._close_tokens.shape[0])

  @property
  def eos_token_ids(self) -> frozenset[int]:
    return self._eos_token_ids

  @property
  def control_tokens(self) -> frozenset[str]:
    return self._control_tokens

  @property
  def supports_tool_parsing(self) -> bool:
    """Whether tool-call extraction is available via profile or custom hook."""
    return (
        self._tool_parser_fn is not None
        or self._profile.vllm_tool_call_parser is not None
    )

  def sanitize_text(self, text: str) -> str:
    """Recursively strips this model's control tokens from `text`."""
    if not text or self._control_token_re is None:
      return text
    sanitized = text
    while True:
      updated = self._control_token_re.sub("", sanitized)
      if updated == sanitized:
        return sanitized
      sanitized = updated

  # TODO(tunix-dev): Stripping fields cannot stop a template that supplies both
  # ends of a token around an identifier (`<` + `|im_end|` + `>`). Validating
  # the rendered text for unexpected control tokens would cover that case.
  def _sanitize_identifier(self, text: str) -> str:
    """Sanitizes an identifier against one-sided control-token completion.

    Templates put literal text right next to names, IDs, and keys, e.g.
    `<function=NAME>`. On top of `sanitize_text`, this drops any leading or
    trailing fragment of a control token, so that a dangling `<|im_end|` and
    the template's `>` cannot join into a real `<|im_end|>`. An identifier
    made only of such fragments, e.g. a lone `<`, becomes empty.

    Args:
      text: An identifier-like field such as a tool name, call ID, or key.

    Returns:
      The identifier without control tokens or boundary fragments of them.
    """
    # Trimming the ends cannot create a new whole token, so one pass of
    # whole-token sanitization up front is enough.
    return _strip_boundary_fragments(
        self.sanitize_text(text),
        leading=self._leading_fragments,
        trailing=self._trailing_fragments,
        max_fragment_len=self._max_fragment_len,
    )

  def compute_missing_close_tokens(
      self, sampled_token_ids: Sequence[int] | np.ndarray
  ) -> np.ndarray:
    """Returns `close_tokens[k:]` for the longest suffix/prefix overlap `k`."""
    sampled = np.asarray(sampled_token_ids, dtype=np.int32)
    if sampled.ndim != 1:
      raise ValueError(
          f"sampled_token_ids must be 1D, got shape {sampled.shape}."
      )
    max_overlap = min(int(sampled.shape[0]), int(self._close_tokens.shape[0]))
    for overlap in range(max_overlap, 0, -1):
      if np.array_equal(sampled[-overlap:], self._close_tokens[:overlap]):
        return self._close_tokens[overlap:].copy()
    return self._close_tokens.copy()

  # TODO(tunix-dev): Merge system messages into one leading message when the
  # request carries a `developer` message and the template has no `developer`
  # role, as vLLM serve does. Callers that normalize messages first no longer
  # know the raw roles, so they need to pass that through.
  def render_turn0(
      self,
      messages: Sequence[Mapping[str, Any]],
      *,
      tools: Sequence[Mapping[str, Any]] | None = None,
  ) -> np.ndarray:
    """Renders and tokenizes the Turn-0 prompt (`add_generation_prompt=True`)."""
    normalized = openai_messages.normalize_chat_messages(messages)
    if not normalized:
      raise ValueError("Turn 0 messages must not be empty.")
    if normalized[-1]["role"] == "assistant":
      raise ValueError(
          "Assistant prefill is not supported: Turn 0 messages must not end"
          " with role='assistant'."
      )
    if not any(msg["role"] == "user" for msg in normalized):
      raise ValueError(
          "Turn 0 messages must contain at least one 'user' message."
      )
    template_messages = self._prepare_messages_for_template(normalized)
    rendered = self._apply_template(
        template_messages, tools=tools, add_generation_prompt=True
    )
    return np.asarray(self._encode(rendered), dtype=np.int32)

  def render_delta_tokens(
      self,
      delta_messages: Sequence[Mapping[str, Any]],
      *,
      prev_tool_calls: Sequence[openai_types.WireToolCall] = (),
      tools: Sequence[Mapping[str, Any]] | None = None,
  ) -> openai_types.DeltaRenderResult:
    """Renders Turn t > 0 delta messages via single-render sentinel cutting."""
    normalized_delta = openai_messages.normalize_chat_messages(delta_messages)
    if not normalized_delta:
      raise ValueError("delta_messages must not be empty.")
    if any(msg["role"] == "assistant" for msg in normalized_delta):
      raise ValueError("delta_messages must not contain assistant messages.")

    delta_role_pattern = tuple(msg["role"] for msg in normalized_delta)
    strips_thinking = self._probe_delta_rendering(
        has_tools=bool(tools),
        prev_had_tool_calls=bool(prev_tool_calls),
        delta_role_pattern=delta_role_pattern,
    )
    thinking_preserved = self._enforce_think_stripping_policy(
        strips_thinking, delta_role_pattern
    )

    prepared_delta = self._prepare_messages_for_template(normalized_delta)
    # A per-call nonce keeps `tools` and message text from ever matching the
    # sentinel, which would move the cut.
    sentinel = f"{_ASST_SENTINEL}{secrets.token_hex(8)}__"
    sentinel_user = {"role": "user", "content": "u"}
    sentinel_assistant = self._build_sentinel_assistant(
        prev_tool_calls, sentinel=sentinel
    )
    full = self._apply_template(
        [sentinel_user, sentinel_assistant, *prepared_delta],
        tools=tools,
        add_generation_prompt=True,
    )
    cut = self._locate_sentinel_cut(full, sentinel=sentinel)
    delta_text = full[cut:]
    token_ids = np.asarray(self._encode(delta_text), dtype=np.int32)
    return openai_types.DeltaRenderResult(
        token_ids=token_ids,
        delta_text=delta_text,
        template_thinking_preserved=thinking_preserved,
    )

  def parse_completion(
      self,
      sampled_token_ids: Sequence[int] | np.ndarray,
      *,
      turn_idx: int,
      max_generation_steps: int | None,
      stop_strings: Sequence[str] | None = None,
      tools_enabled: bool = False,
      tools_for_vllm: Sequence[Mapping[str, Any]] | None = None,
  ) -> openai_types.ParsedCompletion:
    """Decodes and parses sampled turn tokens into OpenAI wire fields.

    Known divergences from vLLM serve:

    * With `tools_enabled=False`, tool-call markup stays in `content`, whereas
      vLLM strips it when both the reasoning and the tool parser are
      engine-based (e.g. `qwen3` with `qwen3_coder`).
    * Special tokens sampled mid-sequence always stay in the decoded text.
      vLLM drops them by default and keeps them only when a parser asks for
      them, as `hermes` does for requests with tools.

    Args:
      sampled_token_ids: Sampled completion token IDs for one turn.
      turn_idx: Zero-based assistant turn index, used in tool call IDs.
      max_generation_steps: Sampling token budget, or None if unbounded.
      stop_strings: Custom stop strings that were applied while sampling.
      tools_enabled: Whether to extract tool calls from the completion.
      tools_for_vllm: The request's tool definitions. Required with
        `tools_enabled` unless a `tool_parser_fn` was injected, because vLLM
        serve returns tool calls only for requests that declare tools.

    Returns:
      The parsed completion.

    Raises:
      ValueError: If an argument is out of range, or `tools_enabled` is set
        without a usable tool parser or without `tools_for_vllm`.
      TypeError: If `stop_strings` is a bare `str` or bytes.
    """
    if turn_idx < 0:
      raise ValueError(f"turn_idx must be >= 0, got {turn_idx!r}.")
    if max_generation_steps is not None and max_generation_steps < 1:
      raise ValueError(
          f"max_generation_steps must be >= 1, got {max_generation_steps!r}."
      )
    # A bare `str` would otherwise be matched one character at a time.
    if isinstance(stop_strings, (str, bytes, bytearray)):
      raise TypeError(
          "stop_strings must be a sequence of str, got"
          f" {type(stop_strings).__name__}."
      )
    if tools_enabled and self._tool_parser_fn is None:
      if self._profile.vllm_tool_call_parser is None:
        raise ValueError(
            "tools_enabled=True requires"
            " OpenAIModelProfile.vllm_tool_call_parser (or an injected"
            " tool_parser_fn)."
        )
      if not tools_for_vllm:
        raise ValueError(
            "tools_enabled=True requires non-empty tools_for_vllm when parsing"
            " with a vLLM tool parser."
        )
    tokens = np.array(sampled_token_ids, dtype=np.int32, copy=True)
    if tokens.ndim != 1:
      raise ValueError(
          f"sampled_token_ids must be 1D, got shape {tokens.shape}."
      )

    stripped_tokens, ended_with_eos_or_close = self._strip_trailing_close_eos(
        tokens
    )
    # TODO(tunix-dev): Resolve `skip_special_tokens` the way vLLM serve does
    # (default on, turned off by parsers that need the special tokens).
    decoded = self._tokenizer.decode(
        stripped_tokens.tolist(), skip_special_tokens=False
    )
    decoded, matched_stop = _truncate_at_earliest_stop(decoded, stop_strings)

    needs_vllm_req = (
        self._reasoning_parser_fn is None
        and self._profile.vllm_reasoning_parser is not None
    ) or (
        tools_enabled
        and self._tool_parser_fn is None
        and self._profile.vllm_tool_call_parser is not None
    )
    vllm_request = None
    if needs_vllm_req:
      vllm_request = _build_vllm_chat_request(
          tools=tools_for_vllm, tools_enabled=tools_enabled
      )

    reasoning_content, content = self._run_reasoning_parser(
        decoded, vllm_request
    )
    content, tool_calls = self._run_tool_parser(
        content=content,
        tools_enabled=tools_enabled,
        turn_idx=turn_idx,
        vllm_request=vllm_request,
    )
    finish_reason = _derive_finish_reason(
        num_sampled=int(tokens.shape[0]),
        max_generation_steps=max_generation_steps,
        ended_with_eos_or_close=ended_with_eos_or_close,
        matched_stop=matched_stop,
        has_tool_calls=bool(tool_calls),
    )
    return openai_types.ParsedCompletion(
        raw_decoded_text=decoded,
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        matched_stop=matched_stop,
    )

  # ---------------------------------------------------------------------------
  # Private helpers
  # ---------------------------------------------------------------------------

  def _apply_template(
      self,
      messages: Sequence[Mapping[str, Any]],
      *,
      tools: Sequence[Mapping[str, Any]] | None,
      add_generation_prompt: bool,
  ) -> str:
    """Applies the tokenizer's Jinja template with profile kwargs."""
    kwargs: dict[str, Any] = dict(self._profile.template_kwargs)
    if tools:
      kwargs["tools"] = [self._sanitize_tool_for_template(t) for t in tools]
    rendered = self._tokenizer.apply_chat_template(
        list(messages),
        add_generation_prompt=add_generation_prompt,
        tokenize=False,
        **kwargs,
    )
    if not isinstance(rendered, str):
      raise TypeError(
          "tokenizer.apply_chat_template(..., tokenize=False) must return str,"
          f" got {type(rendered).__name__}."
      )
    return rendered

  def _encode(self, text: str) -> list[int]:
    return [
        int(tok)
        for tok in self._tokenizer.encode(text, add_special_tokens=False)
    ]

  def _derive_uniform_closure(self) -> tuple[str, np.ndarray]:
    """Derives and validates uniform `close_str` and `close_tokens` at init."""
    rendered = self._apply_template(
        [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": _ASST_SENTINEL},
        ],
        tools=None,
        add_generation_prompt=False,
    )
    asst_pos = rendered.find(_ASST_SENTINEL)
    if asst_pos < 0 or rendered.find(_ASST_SENTINEL, asst_pos + 1) != -1:
      raise openai_types.StructuralCutError(
          "Chat template did not render assistant sentinel uniquely during"
          " close_str derivation."
      )
    close_str = rendered[asst_pos + len(_ASST_SENTINEL) :]
    if not close_str:
      raise openai_types.StructuralCutError(
          "Derived assistant turn close_str is empty; template is incompatible"
          " with uniform TITO closure."
      )
    close_tokens = np.asarray(self._encode(close_str), dtype=np.int32)
    if close_tokens.ndim != 1 or close_tokens.shape[0] < 1:
      raise openai_types.StructuralCutError(
          f"Derived close_str {close_str!r} tokenized to empty sequence."
      )
    if int(close_tokens[0]) not in self._eos_token_ids:
      raise openai_types.StructuralCutError(
          f"First token of close_str {close_str!r} (id={int(close_tokens[0])})"
          f" is not in eos_token_ids {sorted(self._eos_token_ids)}."
      )
    close_tokens.flags.writeable = False
    return close_str, close_tokens

  def _collect_control_tokens(self) -> frozenset[str]:
    """Builds the model-specific control-token set excluding exempt tags."""
    tokens: set[str] = set(self._profile.extra_control_tokens)
    for tok in self._tokenizer.all_special_tokens:
      if (
          isinstance(tok, str)
          and tok
          and tok not in _NON_STRUCTURAL_TOOL_TAGS
      ):
        tokens.add(tok)
    stripped_close = self._close_str.strip()
    if stripped_close:
      tokens.add(stripped_close)
    first_close_str = self._tokenizer.decode(
        [int(self._close_tokens[0])], skip_special_tokens=False
    ).strip()
    if first_close_str:
      tokens.add(first_close_str)
    return frozenset(tokens)

  def _sanitize_json_strings(self, value: Any) -> Any:
    """Recursively sanitizes the string keys and values of a JSON value.

    Object keys are sanitized as identifiers, string values as free text.

    Args:
      value: A JSON-compatible value.

    Returns:
      A sanitized copy of `value`.
    """
    if isinstance(value, str):
      return self.sanitize_text(value)
    if isinstance(value, Mapping):
      return {
          (
              self._sanitize_identifier(key) if isinstance(key, str) else key
          ): self._sanitize_json_strings(val)
          for key, val in value.items()
      }
    if isinstance(value, (list, tuple)):
      return [self._sanitize_json_strings(item) for item in value]
    return value

  def _sanitize_tool_for_template(
      self, raw_tool: Mapping[str, Any]
  ) -> dict[str, Any]:
    """Canonicalizes one tool definition and sanitizes its strings."""
    tool = self._sanitize_json_strings(
        _canonicalize_tool_for_template(raw_tool)
    )
    # Keep the declared name identical to how a call to this tool is rendered.
    tool["function"]["name"] = self._sanitize_identifier(
        tool["function"]["name"]
    )
    return tool

  def _prepare_messages_for_template(
      self, normalized_messages: Sequence[Mapping[str, Any]]
  ) -> list[dict[str, Any]]:
    """Sanitizes all roles and prepares assistant fields for Jinja templates."""
    prepared: list[dict[str, Any]] = []
    for msg in normalized_messages:
      copied = dict(msg)
      copied["content"] = self.sanitize_text(copied["content"])
      for key in ("name", "tool_call_id"):
        if key in copied:
          copied[key] = self._sanitize_identifier(copied[key])
      if copied["role"] == "assistant":
        if "reasoning_content" in copied:
          clean_reasoning = self.sanitize_text(copied["reasoning_content"])
          copied["reasoning_content"] = clean_reasoning
          # Match vLLM `chat_message.py` by populating both reasoning keys.
          copied["reasoning"] = clean_reasoning
        if "tool_calls" in copied:
          copied["tool_calls"] = [
              {
                  "id": self._sanitize_identifier(tc["id"]),
                  "type": self._sanitize_identifier(tc["type"]),
                  "function": {
                      "name": self._sanitize_identifier(
                          tc["function"]["name"]
                      ),
                      "arguments": self._sanitize_json_strings(
                          _parse_tool_call_arguments_dict(
                              tc["function"]["arguments"]
                          )
                      ),
                  },
              }
              for tc in copied["tool_calls"]
          ]
      prepared.append(copied)
    return prepared

  def _build_sentinel_assistant(
      self,
      prev_tool_calls: Sequence[openai_types.WireToolCall],
      *,
      sentinel: str = _ASST_SENTINEL,
  ) -> dict[str, Any]:
    """Builds the sentinel assistant turn for single-render delta cutting."""
    sentinel_assistant: dict[str, Any] = {
        "role": "assistant",
        "content": sentinel,
    }
    if prev_tool_calls:
      sentinel_assistant["tool_calls"] = [
          {
              "id": self._sanitize_identifier(tc.id),
              "type": self._sanitize_identifier(tc.type),
              "function": {
                  "name": self._sanitize_identifier(tc.name),
                  "arguments": {},
              },
          }
          for tc in prev_tool_calls
      ]
    return sentinel_assistant

  # TODO(tunix-dev): Fall back to anchoring on the sentinel user turn for
  # templates that omit assistant `content` when `tool_calls` is set (e.g.
  # Llama 3.1 tool templates), which currently fail fast here.
  def _locate_sentinel_cut(
      self, full: str, *, sentinel: str = _ASST_SENTINEL
  ) -> int:
    """Returns the character offset immediately after sentinel `close_str`."""
    asst_pos = full.find(sentinel)
    if asst_pos < 0:
      raise openai_types.StructuralCutError(
          "Assistant sentinel missing from rendered delta template."
      )
    search_start = asst_pos + len(sentinel)
    # With a second occurrence, the first match could sit ahead of the
    # sentinel turn and move the cut, leaking that turn into the delta.
    if full.find(sentinel, search_start) != -1:
      raise openai_types.StructuralCutError(
          "Assistant sentinel rendered more than once; cannot locate the"
          " delta cut."
      )
    close_pos = full.find(self._close_str, search_start)
    if close_pos < search_start:
      raise openai_types.StructuralCutError(
          f"Expected close_str {self._close_str!r} after assistant sentinel"
          " was not found."
      )
    return close_pos + len(self._close_str)

  def _probe_delta_rendering(
      self,
      *,
      has_tools: bool,
      prev_had_tool_calls: bool,
      delta_role_pattern: tuple[str, ...],
  ) -> bool:
    """Lazily probes one delta shape; returns whether thinking is stripped.

    The structural-cut, BPE-boundary, and think-stripping probes render only
    synthetic messages and `_PROBE_TOOLS`, so one result is cached per
    `(has_tools, prev_had_tool_calls, delta_role_pattern)`.

    Args:
      has_tools: Whether the request carries tool definitions.
      prev_had_tool_calls: Whether the previous assistant turn called tools.
      delta_role_pattern: Roles of the delta messages, in order.

    Returns:
      Whether the template strips the previous assistant turn's thinking once
      the delta messages follow it.

    Raises:
      StructuralCutError: If the cut would not isolate the delta messages.
      BpeBoundaryError: If tokenization merges across the cut.
    """
    cache_key = (has_tools, prev_had_tool_calls, delta_role_pattern)
    with self._lock:
      strips_thinking = self._delta_probe_cache.get(cache_key)
      if strips_thinking is not None:
        self._delta_probe_cache.move_to_end(cache_key)
        return strips_thinking

    probe_tools = _PROBE_TOOLS if has_tools else None
    probe_assistant = self._build_sentinel_assistant(
        _PROBE_PREV_TOOL_CALLS if prev_had_tool_calls else ()
    )
    probe_delta = _build_probe_delta_messages(delta_role_pattern)
    self._run_structural_and_bpe_probe(
        probe_assistant,
        probe_delta,
        tools=probe_tools,
        prev_had_tool_calls=prev_had_tool_calls,
        delta_role_pattern=delta_role_pattern,
    )
    strips_thinking = self._detect_template_think_stripping(
        probe_assistant, probe_delta, tools=probe_tools
    )

    with self._lock:
      self._delta_probe_cache[cache_key] = strips_thinking
      self._delta_probe_cache.move_to_end(cache_key)
      while len(self._delta_probe_cache) > _MAX_DELTA_PROBE_CACHE_ENTRIES:
        self._delta_probe_cache.popitem(last=False)
    return strips_thinking

  def _run_structural_and_bpe_probe(
      self,
      probe_assistant: Mapping[str, Any],
      probe_delta: Sequence[Mapping[str, Any]],
      *,
      tools: Sequence[Mapping[str, Any]] | None,
      prev_had_tool_calls: bool,
      delta_role_pattern: tuple[str, ...],
  ) -> None:
    """Validates structural cut safety and BPE boundary invariance."""
    full = self._apply_template(
        [{"role": "user", "content": "u"}, probe_assistant, *probe_delta],
        tools=tools,
        add_generation_prompt=True,
    )
    cut = self._locate_sentinel_cut(full)
    # Every delta message must render after the cut, in order. A template that
    # drops or hoists one would silently lose it from the delta.
    delta_positions = [full.find(msg["content"]) for msg in probe_delta]
    if delta_positions[0] < cut or any(
        prev >= cur for prev, cur in zip(delta_positions, delta_positions[1:])
    ):
      raise openai_types.StructuralCutError(
          "Template failed structural cut probe for"
          f" prev_had_tool_calls={prev_had_tool_calls},"
          f" delta_role_pattern={delta_role_pattern}: cut={cut},"
          f" delta_positions={delta_positions} (likely role- or tool-dependent"
          " turn closure, or a dropped or reordered delta message)."
      )
    prefix_ids = self._encode(full[:cut])
    suffix_ids = self._encode(full[cut:])
    full_ids = self._encode(full)
    if prefix_ids + suffix_ids != full_ids:
      raise openai_types.BpeBoundaryError(
          "BPE merge detected across sentinel cut boundary for"
          f" delta_role_pattern={delta_role_pattern}: len(prefix)+len(suffix)="
          f"{len(prefix_ids) + len(suffix_ids)} vs len(full)={len(full_ids)}."
      )

  def _detect_template_think_stripping(
      self,
      probe_assistant: Mapping[str, Any],
      probe_delta: Sequence[Mapping[str, Any]],
      *,
      tools: Sequence[Mapping[str, Any]] | None,
  ) -> bool:
    """Probes whether the template drops prior assistant thinking on delta."""

    def _render(assistant: Mapping[str, Any], *, with_delta: bool) -> str:
      return self._apply_template(
          [
              {"role": "user", "content": "u"},
              assistant,
              *(probe_delta if with_delta else ()),
          ],
          tools=tools,
          add_generation_prompt=with_delta,
      )

    # Thinking passed in the structured reasoning fields.
    structured_assistant = {
        **probe_assistant,
        "reasoning": _THINK_SENTINEL,
        "reasoning_content": _THINK_SENTINEL,
    }
    structured_preserved = False
    if _THINK_SENTINEL in _render(structured_assistant, with_delta=False):
      if _THINK_SENTINEL not in _render(structured_assistant, with_delta=True):
        return True
      structured_preserved = True

    # Thinking inlined in `content` as a `<think>` block.
    inline_assistant = {
        **probe_assistant,
        "content": f"<think>\n{_THINK_SENTINEL}\n</think>\n\n{_ASST_SENTINEL}",
    }
    baseline = _render(inline_assistant, with_delta=False)
    if _THINK_SENTINEL not in baseline:
      # The template strips inline thinking on every assistant turn (e.g.
      # DeepSeek-R1 `content.split('</think>')[-1]`). That loses the thinking
      # unless the structured fields carry it instead.
      return not structured_preserved and _ASST_SENTINEL in baseline
    return _THINK_SENTINEL not in _render(inline_assistant, with_delta=True)

  def _enforce_think_stripping_policy(
      self, strips_thinking: bool, delta_role_pattern: tuple[str, ...]
  ) -> bool:
    """Raises or warns once on think-stripping templates; returns the flag."""
    if not strips_thinking:
      return False
    if not self._preserve_reasoning_on_stripping_template:
      raise openai_types.TemplateStrippingError(
          "Chat template strips historical assistant thinking blocks for"
          f" delta_role_pattern={delta_role_pattern}, causing a train/eval"
          " prompt-distribution mismatch under TITO. Set"
          " preserve_reasoning_on_stripping_template=True to opt in."
      )
    should_warn = False
    with self._lock:
      if not self._warned_stripping:
        self._warned_stripping = True
        should_warn = True
    if should_warn:
      logging.warning(
          "Chat template strips historical assistant thinking for"
          " delta_role_pattern=%s; preserving prior reasoning tokens in TITO"
          " prompt buffer (preserve_reasoning_on_stripping_template=True).",
          delta_role_pattern,
      )
    return True

  def _strip_trailing_close_eos(
      self, tokens: np.ndarray
  ) -> tuple[np.ndarray, bool]:
    """Strips trailing `close_tokens` and `eos_token_ids` from `tokens`."""
    num_tokens = int(tokens.shape[0])
    end = num_tokens
    close_len = int(self._close_tokens.shape[0])
    while end > 0:
      if (
          close_len > 0
          and end >= close_len
          and np.array_equal(tokens[end - close_len : end], self._close_tokens)
      ):
        end -= close_len
        continue
      if int(tokens[end - 1]) in self._eos_token_ids:
        end -= 1
        continue
      break
    return tokens[:end], end < num_tokens

  def _get_thread_local_reasoning_parser(self, parser_name: str) -> Any:
    """Returns a thread-local vLLM reasoning parser instance."""
    parser = getattr(self._thread_local, "reasoning_parser", None)
    if parser is not None:
      return parser
    with self._lock:
      if self._vllm_reasoning_parser_cls is None:
        reasoning_mod = importlib.import_module("vllm.reasoning")
        self._vllm_reasoning_parser_cls = (
            reasoning_mod.ReasoningParserManager.get_reasoning_parser(
                parser_name
            )
        )
      parser_cls = self._vllm_reasoning_parser_cls
    parser = _instantiate_vllm_parser(
        parser_cls,
        self._tokenizer,
        chat_template_kwargs=self._profile.template_kwargs,
    )
    self._thread_local.reasoning_parser = parser
    return parser

  def _run_reasoning_parser(
      self,
      decoded_text: str,
      vllm_request: Any,
  ) -> tuple[str | None, str | None]:
    """Extracts `(reasoning_content, content)` via injected or vLLM parser."""
    if self._reasoning_parser_fn is not None:
      return self._reasoning_parser_fn(decoded_text)
    parser_name = self._profile.vllm_reasoning_parser
    if parser_name is None:
      return None, decoded_text
    parser = self._get_thread_local_reasoning_parser(parser_name)
    return parser.extract_reasoning(decoded_text, vllm_request)

  def _run_tool_parser(
      self,
      *,
      content: str | None,
      tools_enabled: bool,
      turn_idx: int,
      vllm_request: Any,
  ) -> tuple[str | None, tuple[openai_types.WireToolCall, ...]]:
    """Extracts `(content, tool_calls)` with deterministic turn/call IDs."""
    if not tools_enabled or not content:
      return content, ()

    if self._tool_parser_fn is not None:
      parsed_content, raw_calls = self._tool_parser_fn(content)
      stamped = _stamp_tool_calls(raw_calls, turn_idx=turn_idx)
      if stamped is None:
        return content, ()
      if stamped:
        parsed_content = _blank_to_none(parsed_content)
      return parsed_content, stamped

    parser_name = self._profile.vllm_tool_call_parser
    assert parser_name is not None
    with self._lock:
      if self._vllm_tool_parser_cls is None:
        tool_mod = importlib.import_module("vllm.tool_parsers")
        self._vllm_tool_parser_cls = (
            tool_mod.ToolParserManager.get_tool_parser(parser_name)
        )
      parser_cls = self._vllm_tool_parser_cls
    # TODO(tunix-dev): Reuse tool parser instances per thread and tool set
    # once vLLM parsers are confirmed safe to share across requests. Building
    # one per call re-reads the tokenizer vocabulary on every tool turn.
    parser = _instantiate_vllm_parser(
        parser_cls,
        self._tokenizer,
        chat_template_kwargs=self._profile.template_kwargs,
        tools=vllm_request.tools,
    )
    if self._profile.vllm_reasoning_parser is None and hasattr(
        parser, "skip_reasoning_parsing"
    ):
      parser.skip_reasoning_parsing = True

    extracted = parser.extract_tool_calls(content, vllm_request)
    if not extracted.tools_called or not extracted.tool_calls:
      return extracted.content, ()

    stamped_calls = _stamp_tool_calls(
        extracted.tool_calls, turn_idx=turn_idx, parser_name=parser_name
    )
    if stamped_calls is None:
      return content, ()
    return _blank_to_none(extracted.content), stamped_calls
