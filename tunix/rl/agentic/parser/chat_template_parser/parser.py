# Copyright 2025 Google LLC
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

"""Base classes and factory for parsing chat messages into model-specific formats."""

import abc
from collections.abc import Mapping
import dataclasses
import re
from typing import Any, Dict, List, Literal, Tuple

import numpy as np
from tunix.utils import token_sanitization

dataclass = dataclasses.dataclass
abstractmethod = abc.abstractmethod
ABC = abc.ABC


@dataclass
class TokenConfig:
  """Token configuration for different chat templates."""

  bos_token: str = ""
  eos_token: str = ""
  eot_token: str = ""
  system_token: str = ""
  user_token: str = ""
  assistant_token: str = ""
  tool_start_token: str = ""
  tool_end_token: str = ""
  tool_response_start_token: str = ""
  tool_response_end_token: str = ""
  # Separator inserted between consecutive messages by `parse()`. Match what
  # the model's `apply_chat_template` writes between successive messages so
  # incremental per-message rendering can be concatenated without a fixup.
  message_separator: str = ""


class BaseChatTemplateParser(ABC):
  """Abstract base class for chat template parsers."""

  def __init__(self, tokenizer, enable_thinking: bool = True):
    self.tokenizer = tokenizer
    self.enable_thinking = enable_thinking
    self.tokens = self._init_tokens()
    self.generation_prompt = self._init_generation_prompt()
    # message_separator is a per-turn formatting hint (e.g. "\n"), not a
    # control token; including it would strip every newline from message
    # content. Similarly, tool_start_token and tool_end_token (e.g.
    # "\n<tool_call>\n" and "\n</tool_call>") legitimately appear inside
    # tool-use system prompts and assistant tool-call turns.
    self._tokens_to_sanitize = {
        v
        for k, v in dataclasses.asdict(self.tokens).items()
        if k
        not in (
            "message_separator",
            "tool_start_token",
            "tool_end_token",
        )
        and isinstance(v, str)
        and v
    }

  @abstractmethod
  def _init_tokens(self) -> TokenConfig:
    """Initialize token configuration."""
    pass

  @abstractmethod
  def _init_generation_prompt(self) -> str:
    """Initialize generation prompt."""
    pass

  def parse(
      self,
      messages: List[Dict[str, str]],
      add_generation_prompt: bool = False,
      is_first_msg: bool = False,
  ) -> str:
    """Parse messages into chat template format.

    When `is_first_msg=False` the call renders a continuation of an existing
    conversation, so the result is prefixed with `message_separator` to
    re-introduce the inter-message boundary that the previous turn's eot did
    not emit. This lets per-message incremental rendering be concatenated
    directly to prior tokens without external fixups.
    """
    parts = []

    if is_first_msg:
      first_chunk = self._handle_first_message(messages)
      if first_chunk:
        parts.append(first_chunk)

    for message in messages:
      parts.append(self._parse_message(message))

    if add_generation_prompt:
      parts.append(self.generation_prompt)

    sep = self.tokens.message_separator
    result = sep.join(parts)
    if not is_first_msg and result:
      result = sep + result
    return result

  def _handle_first_message(self, messages: List[Dict[str, str]]) -> str:
    """Handle special logic for first message."""
    del messages  # Unused in the base implementation.
    return self.tokens.bos_token

  def _parse_message(self, message: Dict[str, str]) -> str:
    """Parse a single message based on its role."""
    role = message["role"]
    content = token_sanitization.sanitize_control_tokens(
        message["content"],
        extra_tokens=self._tokens_to_sanitize,
        include_default=not self._tokens_to_sanitize,
    )

    parser_map = {
        "system": self._parse_system,
        "user": self._parse_user,
        "assistant": self._parse_assistant,
        "tool": self._parse_tool,
    }

    if role not in parser_map:
      raise NotImplementedError(f"Unsupported message role: {role}")

    return parser_map[role](content)

  def _parse_system(self, content: str) -> str:
    return self.tokens.system_token + content + self.tokens.eot_token

  def _parse_user(self, content: str) -> str:
    return self.tokens.user_token + content + self.tokens.eot_token

  def _parse_assistant(self, content: str) -> str:
    return self.tokens.assistant_token + content + self.tokens.eot_token

  def _parse_tool(self, content: str) -> str:
    return (
        self.tokens.user_token
        + self.tokens.tool_response_start_token
        + content
        + self.tokens.tool_response_end_token
        + self.tokens.eot_token
    )

  @property
  def newline_tokens(self) -> list[int]:
    """Returns the tokenized newline "\n"."""
    return []

  def update_assistant_end_tokens(
      self,
      tokens: np.ndarray,
  ) -> Tuple[np.ndarray, int]:
    """Ensures the assistant response ends with the correct tokens."""
    return tokens, 0


# TODO(tunix-dev): Merge into `BaseChatTemplateParser` so the rollout path has
# a single parser hierarchy. This needs `TokenConfig` to become optional (or to
# grow an empty "no template" variant) so raw text can subclass it instead of
# duck-typing the interface.
class RawTextParser:
  """Prompt parser that applies no chat template at all.

  Joins message contents with newlines, so the model continues the prompt
  verbatim instead of being handed a fresh assistant turn. Recipes that build
  a completion-style prompt -- one that deliberately ends mid-structure, e.g.
  with an opened tag the model is expected to close -- need this: a chat
  template would terminate the user turn and re-open an assistant turn,
  orphaning whatever the prompt left open.

  Duck-types the chat-parser interface used by the rollout path (``parse`` /
  ``update_assistant_end_tokens``) without deriving from
  ``BaseChatTemplateParser``, which is built around a ``TokenConfig`` that raw
  text has no use for.
  """

  def __init__(self, tokenizer: Any = None, enable_thinking: bool = False):
    # enable_thinking is accepted for interface parity with the template
    # parsers; raw text has no thinking block to open or suppress.
    del enable_thinking
    self.tokenizer = tokenizer

  def parse(
      self,
      messages: List[Dict[str, str]],
      add_generation_prompt: bool = False,
      is_first_msg: bool = False,
  ) -> str:
    """Joins the message contents with newlines, applying no chat template."""
    del add_generation_prompt, is_first_msg
    parts = []
    for message in messages:
      role = message.get("role")
      content = message.get("content", "")
      if role in ("system", "user", "assistant") and content:
        parts.append(content)
    return "\n".join(parts)

  def update_assistant_end_tokens(
      self, tokens: np.ndarray
  ) -> Tuple[np.ndarray, int]:
    """No end-of-turn tokens to add for raw text."""
    return tokens, 0


class DefaultChatTemplateParser(BaseChatTemplateParser):
  """Default parser using tokenizer's built-in chat template."""

  def _init_tokens(self) -> TokenConfig:
    return TokenConfig()

  def _init_generation_prompt(self) -> str:
    return ""

  def parse(
      self,
      messages: List[Dict[str, str]],
      add_generation_prompt: bool = False,
      is_first_msg: bool = False,
  ) -> str:
    return self.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


class QwenChatTemplateParser(BaseChatTemplateParser):
  """Parser for Qwen models."""

  def _init_tokens(self) -> TokenConfig:
    return TokenConfig(
        bos_token=self.tokenizer.bos_token,
        eos_token=self.tokenizer.eos_token,
        eot_token="<|im_end|>",
        system_token="<|im_start|>system\n",
        user_token="<|im_start|>user\n",
        assistant_token=self._get_assistant_token(),
        tool_start_token="\n<tool_call>\n",
        tool_end_token="\n</tool_call>",
        tool_response_start_token="<tool_response>\n",
        tool_response_end_token="\n</tool_response>",
        message_separator="\n",
    )

  def _get_assistant_token(self) -> str:
    token = "<|im_start|>assistant\n"
    if not self.enable_thinking:
      token += "<think>\n\n</think>\n\n"
    return token

  def _init_generation_prompt(self) -> str:
    return self.tokens.assistant_token

  def _handle_first_message(self, messages: List[Dict[str, str]]) -> str:
    """Add default system message if first message is not system."""
    if messages[0]["role"] != "system":
      return self._parse_system(
          "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
      )
    return ""

  def preprocess_messages(
      self, messages: List[Dict[str, str]]
  ) -> List[Dict[str, str]]:
    """Marks runs of consecutive tool messages, as the Qwen chat template sees them.

    The template renders back-to-back tool messages as one user turn with one
    <tool_response> block per message. Each message in a run of two or more
    gets a `tool_group` of "first", "middle" or "last", so it renders correctly
    on its own (`tokenize_and_generate_masks` renders one message at a time).
    Marked messages are copies; the input list is returned unchanged when it
    has no such run.

    Args:
      messages: The messages to render.

    Returns:
      The messages, with runs of tool messages marked.
    """
    runs = []
    i = 0
    while i < len(messages):
      j = i
      if messages[i]["role"] == "tool":
        while j + 1 < len(messages) and messages[j + 1]["role"] == "tool":
          j += 1
        if j > i:
          runs.append((i, j))
      i = j + 1
    if not runs:
      return messages
    marked = list(messages)
    for start, end in runs:
      for k in range(start, end + 1):
        group = "first" if k == start else "last" if k == end else "middle"
        marked[k] = {**messages[k], "tool_group": group}
    return marked

  def parse(
      self,
      messages: List[Dict[str, str]],
      add_generation_prompt: bool = False,
      is_first_msg: bool = False,
  ) -> str:
    return super().parse(
        self.preprocess_messages(messages),
        add_generation_prompt=add_generation_prompt,
        is_first_msg=is_first_msg,
    )

  def _parse_message(self, message: Dict[str, str]) -> str:
    group = message.get("tool_group")
    if message["role"] != "tool" or not group:
      return super()._parse_message(message)
    content = token_sanitization.sanitize_control_tokens(
        message["content"],
        extra_tokens=self._tokens_to_sanitize,
        include_default=not self._tokens_to_sanitize,
    )
    block = (
        self.tokens.tool_response_start_token
        + content
        + self.tokens.tool_response_end_token
    )
    # parse() joins messages with message_separator ("\n"), which is the
    # template's newline between </tool_response> and the next <tool_response>.
    if group == "first":
      return self.tokens.user_token + block
    if group == "last":
      return block + self.tokens.eot_token
    return block


class Qwen35ChatTemplateParser(QwenChatTemplateParser):
  r"""Parser for Qwen3.5 models matching `chat_template.jinja`.

  Unlike Qwen3, Qwen3.5's official chat template prefills `<think>\n` in the
  generation prompt when `enable_thinking=True` (and
  `<think>\n\n</think>\n\n` when `enable_thinking=False`). Without the
  `<think>\n` prefill, Qwen3.5 randomly emits empty `<think>\n\n</think>`
  blocks on turn 0 and locks into non-thinking mode for the rest of the
  episode.
  """

  def __init__(self, tokenizer, enable_thinking: bool = True):
    super().__init__(tokenizer, enable_thinking=enable_thinking)
    # `assistant_token` includes `<think>\n`, so add the base `<|im_start|>`
    # control token to prevent unsanitized turn injection in user/tool outputs.
    self._tokens_to_sanitize.add("<|im_start|>")

  def _get_assistant_token(self) -> str:
    if self.enable_thinking:
      return "<|im_start|>assistant\n<think>\n"
    return "<|im_start|>assistant\n<think>\n\n</think>\n\n"

  def _parse_assistant(self, content: str) -> str:
    if not self.enable_thinking:
      return super()._parse_assistant(content)
    if content.startswith("<think>"):
      return "<|im_start|>assistant\n" + content + self.tokens.eot_token
    if "</think>" in content:
      return (
          "<|im_start|>assistant\n<think>\n" + content + self.tokens.eot_token
      )
    return (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        + content
        + self.tokens.eot_token
    )


Qwen38ReasoningEffort = Literal["xhigh", "medium", "low"]

_QWEN38_REASONING_INSTRUCTIONS: dict[Qwen38ReasoningEffort, str] = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the"
        " task, validate key assumptions, consider plausible alternatives, and"
        " prioritize correctness, consistency, and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused,"
        " moving directly to the conclusion without unnecessary elaboration."
    ),
}


class Qwen38ChatTemplateParser(QwenChatTemplateParser):
  r"""Chat template parser mirroring the Qwen3.8 Jinja chat template.

  Differences from `QwenChatTemplateParser`:
    - `reasoning_effort` in `{"xhigh", "medium", "low"}` (default `"xhigh"`)
      injects the matching instruction into the system prompt when
      `enable_thinking=True`.
    - Empty system messages are omitted when no reasoning instruction is
      active, and no default system prompt is injected.
    - All role contents (and `reasoning_content`) are stripped of leading and
      trailing whitespace, matching Jinja `|trim`.
    - Every assistant turn renders a `<think>...</think>` block populated solely
      from `message["reasoning_content"]`; inline `<think>...</think>` in
      `content` is left untouched (matching the Qwen3.8 Jinja template; TITO
      rollout replays token IDs directly).
    - The generation prompt prefills `<think>\n` when `enable_thinking=True`
      and `<think>\n\n</think>\n\n` when `enable_thinking=False`.
  """

  def __init__(
      self,
      tokenizer: Any,
      enable_thinking: bool = True,
      reasoning_effort: Qwen38ReasoningEffort = "xhigh",
  ):
    if reasoning_effort not in _QWEN38_REASONING_INSTRUCTIONS:
      supported = ", ".join(repr(k) for k in _QWEN38_REASONING_INSTRUCTIONS)
      raise ValueError(
          f"Unsupported reasoning_effort {reasoning_effort!r}; expected one of:"
          f" {supported}."
      )
    self._reasoning_instructions = (
        _QWEN38_REASONING_INSTRUCTIONS[reasoning_effort]
        if enable_thinking
        else ""
    )
    super().__init__(tokenizer, enable_thinking=enable_thinking)
    # Also sanitize bare `<|im_start|>` so non-standard or trailing turn
    # prefixes (e.g. `<|im_start|>developer\n`, `<|im_start|>assistant\r\n`)
    # cannot survive into rendered prompts.
    self._tokens_to_sanitize.add("<|im_start|>")

  def _get_assistant_token(self) -> str:
    return "<|im_start|>assistant\n"

  def _init_generation_prompt(self) -> str:
    # Matches the base Qwen3.8 chat template where `enable_thinking=False`
    # closes an empty `<think>` block. Always-thinking checkpoint templates
    # (such as Qwen3.8-2.4T-A95B-FP8) reject `enable_thinking=False`, so callers
    # targeting those checkpoints should keep `enable_thinking=True`.
    think = "<think>\n" if self.enable_thinking else "<think>\n\n</think>\n\n"
    return self.tokens.assistant_token + think

  def _sanitize(self, text: str) -> str:
    return token_sanitization.sanitize_control_tokens(
        text,
        extra_tokens=self._tokens_to_sanitize,
        include_default=not self._tokens_to_sanitize,
    )

  def _handle_first_message(self, messages: List[Dict[str, str]]) -> str:
    if (
        messages
        and messages[0]["role"] != "system"
        and self._reasoning_instructions
    ):
      return self._parse_system("")
    return ""

  def preprocess_messages(
      self, messages: List[Dict[str, str]]
  ) -> List[Dict[str, str]]:
    """Validates system placement, drops empty leading system, and marks tools.

    Refines `QwenChatTemplateParser.preprocess_messages`: drops a leading
    `system` message whose sanitized, trimmed content is empty when no
    reasoning instruction is active (so the returned list may be shorter than
    `messages`), then marks consecutive `tool` message runs as in the parent.

    Args:
      messages: The messages to render.

    Returns:
      Preprocessed messages with any dropped empty leading system omitted and
      consecutive tool runs annotated with `tool_group`.

    Raises:
      ValueError: If any `system` message appears after index 0.
    """
    if any(msg["role"] == "system" for msg in messages[1:]):
      raise ValueError("System message must be at the beginning.")
    if (
        messages
        and messages[0]["role"] == "system"
        and not self._reasoning_instructions
        and not self._sanitize(messages[0]["content"]).strip()
    ):
      messages = messages[1:]
    return super().preprocess_messages(messages)

  def parse(
      self,
      messages: List[Dict[str, str]],
      add_generation_prompt: bool = False,
      is_first_msg: bool = False,
  ) -> str:
    """Formats messages using Qwen3.8 chat template rules.

    Refines `QwenChatTemplateParser.parse` by rejecting an empty `messages`
    list on the opening turn (`is_first_msg=True`) in addition to enforcing
    `preprocess_messages` checks.

    Args:
      messages: Chat messages to render.
      add_generation_prompt: Whether to append the assistant generation prompt.
      is_first_msg: Whether `messages` opens a new conversation (no leading
        separator; injects reasoning-effort system header when applicable).

    Returns:
      The rendered chat template string.

    Raises:
      ValueError: If `is_first_msg` is True and `messages` is empty, or if a
        `system` message appears after index 0.
      TypeError: If an assistant message's `reasoning_content` is neither
        `None` nor `str`.
    """
    if is_first_msg and not messages:
      raise ValueError("No messages provided.")
    return super().parse(
        messages,
        add_generation_prompt=add_generation_prompt,
        is_first_msg=is_first_msg,
    )

  def _parse_system(self, content: str) -> str:
    body = "\n\n".join(
        part for part in (self._reasoning_instructions, content.strip()) if part
    )
    return self.tokens.system_token + body + self.tokens.eot_token

  def _parse_message(self, message: Dict[str, str]) -> str:
    content = self._sanitize(message["content"]).strip()
    if message["role"] != "assistant":
      return super()._parse_message({**message, "content": content})
    reasoning = ""
    if (
        "reasoning_content" in message
        and message["reasoning_content"] is not None
    ):
      raw_reasoning = message["reasoning_content"]
      if not isinstance(raw_reasoning, str):
        raise TypeError(
            "Assistant message 'reasoning_content' must be a str, got"
            f" {type(raw_reasoning).__name__}."
        )
      reasoning = self._sanitize(raw_reasoning).strip()
    return (
        f"{self.tokens.assistant_token}<think>\n{reasoning}\n</think>\n\n"
        f"{content}{self.tokens.eot_token}"
    )


class LlamaChatTemplateParser(BaseChatTemplateParser):
  """Parser for Llama models."""

  def _init_tokens(self) -> TokenConfig:
    return TokenConfig(
        bos_token="<|begin_of_text|>",
        eot_token="<|eot_id|>",
        system_token="<|start_header_id|>system<|end_header_id|>\n\n",
        user_token="<|start_header_id|>user<|end_header_id|>\n\n",
        assistant_token="<|start_header_id|>assistant<|end_header_id|>\n\n",
        tool_start_token="<|start_header_id|>tool<|end_header_id|>\n\n",
        tool_end_token="<|eot_id|>",
        tool_response_start_token=(
            "<|start_header_id|>tool_response<|end_header_id|>\n\n"
        ),
        tool_response_end_token="<|eot_id|>",
    )

  def _init_generation_prompt(self) -> str:
    return self.tokens.assistant_token


class GemmaChatTemplateParser(BaseChatTemplateParser):
  """Parser for Gemma models."""

  def _init_tokens(self) -> TokenConfig:
    return TokenConfig(
        bos_token="<bos>",
        eot_token="<end_of_turn>\n",
        user_token="<start_of_turn>user\n",
        assistant_token="<start_of_turn>model\n",
    )

  def _parse_assistant(self, content: str) -> str:
    return self.tokens.assistant_token + content

  def _parse_system(self, content: str) -> str:
    # This should not be called if parse() is used, as it handles the system
    # prompt by merging it. Raise error for unexpected system messages.
    raise ValueError(
        "Gemma models do not support system messages directly. The system"
        " prompt should be the first message and is handled by merging with"
        " the first user message."
    )

  def preprocess_messages(
      self, messages: List[Dict[str, str]]
  ) -> List[Dict[str, str]]:
    """Preprocesses messages, merging system prompt into the first user prompt."""
    processed_messages = list(messages)
    if processed_messages and processed_messages[0]["role"] == "system":
      system_message = processed_messages.pop(0)
      if processed_messages and processed_messages[0]["role"] == "user":
        processed_messages[0] = {
            **processed_messages[0],
            "content": (
                system_message["content"]
                + "\n"
                + processed_messages[0]["content"]
            ),
        }
      else:
        processed_messages.insert(
            0, {"role": "user", "content": system_message["content"]}
        )
    return processed_messages

  def parse(
      self,
      messages: List[Dict[str, str]],
      add_generation_prompt: bool = False,
      is_first_msg: bool = False,
  ) -> str:
    """Parses messages for Gemma. System prompt is prepended to user prompt."""
    processed_messages = self.preprocess_messages(messages)

    result = ""

    for message in processed_messages:
      result += self._parse_message(message)

    if add_generation_prompt:
      result += self.generation_prompt

    return result

  def _init_generation_prompt(self) -> str:
    return self.tokens.assistant_token


class Gemma4ChatTemplateParser(BaseChatTemplateParser):
  """Parser for Gemma 4 models."""

  def __init__(
      self,
      tokenizer,
      enable_thinking: bool = True,
  ):
    super().__init__(tokenizer, enable_thinking=enable_thinking)
    # Also sanitize the base <turn|> token (without trailing newline) to guard
    # against model-generated control tokens trailing in message contents.
    self._tokens_to_sanitize.add("<turn|>")

  def _init_tokens(self) -> TokenConfig:
    return TokenConfig(
        bos_token="<bos>",
        eot_token="<turn|>\n",
        system_token=self._get_system_token(),
        user_token="<|turn>user\n",
        assistant_token=self._get_assistant_token(),
        tool_start_token="<|tool_call>",
        tool_end_token="<tool_call|>",
        tool_response_start_token="<|tool_response>",
        tool_response_end_token="<tool_response|>",
        message_separator="",
    )

  def _get_system_token(self) -> str:
    token = "<|turn>system\n"
    if self.enable_thinking:
      token += "<|think|>"
    return token

  def _get_assistant_token(self) -> str:
    token = "<|turn>model\n"
    if not self.enable_thinking:
      token += "<|channel>thought\n<channel|>"
    return token

  def _init_generation_prompt(self) -> str:
    return self.tokens.assistant_token

  def _handle_first_message(self, messages: List[Dict[str, str]]) -> str:
    """Prepend bos and system think token if needed."""
    prefix = self.tokens.bos_token
    if messages and messages[0]["role"] not in ("system", "developer"):
      if self.enable_thinking:
        prefix += "<|turn>system\n<|think|><turn|>\n"
    return prefix

  def _parse_tool(self, content: str) -> str:
    return (
        self.tokens.tool_response_start_token
        + content
        + self.tokens.tool_response_end_token
    )

  def _parse_system(self, content: str) -> str:
    return self.tokens.system_token + content.strip() + self.tokens.eot_token

  def _parse_user(self, content: str) -> str:
    return self.tokens.user_token + content.strip() + self.tokens.eot_token

  def _parse_assistant(self, content: str) -> str:
    """Parses an assistant message, optionally stripping thinking blocks."""
    # TODO(linchai): Support stripping thinking tokens in multi-turn.
    # Historical thinking tokens are typically stripped per official Gemma 4
    # guidelines to match inference-time prompt formatting.
    cleaned_content = content.strip()
    prefix = (
        "<|turn>model\n"
        if self.enable_thinking
        else self.tokens.assistant_token
    )
    if cleaned_content.endswith("<turn|>"):
      return prefix + cleaned_content + "\n"
    return prefix + cleaned_content + self.tokens.eot_token

  def update_assistant_end_tokens(
      self,
      tokens: np.ndarray,
  ) -> Tuple[np.ndarray, int]:
    """Ensures the assistant response ends with the correct tokens."""
    # We append "\n" when pasing assistant message above so here we need to match the tokens with newline,
    # otherwise there will be logprobs mismatch between rollout and trainer.
    tokens = np.concatenate(
        [tokens, np.array(self.newline_tokens, dtype=np.int32)], axis=0
    )
    return tokens, len(self.newline_tokens)

  @property
  def newline_tokens(self) -> list[int]:
    """Returns the tokenized newline "\n"."""
    nl_str = "\n"
    try:
      suffix_tokens = self.tokenizer.encode(nl_str, add_special_tokens=False)
    except TypeError:
      suffix_tokens = self.tokenizer.encode(nl_str)
    bos_id = getattr(self.tokenizer, "bos_id", None)
    if bos_id is not None:
      bos_id = bos_id() if callable(bos_id) else bos_id
    eos_id = getattr(self.tokenizer, "eos_id", None)
    if eos_id is not None:
      eos_id = eos_id() if callable(eos_id) else eos_id
    return [t for t in suffix_tokens if t != bos_id and t != eos_id]


_MODEL_SEGMENT_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:gemma[-_]?[1-9]|qwen[-_]?[1-9]"
    r"|llama[-_]?[1-9]|phi[-_]?[1-9]"
    r"|(?:deepseek|mistral|mixtral)(?![a-z]))",
    re.IGNORECASE,
)

# Keep in sync with tunix.generate.vllm_model_config._QWEN3P8_PATTERN.
_QWEN3P8_PATTERN = re.compile(
    r"(?<![a-z0-9])qwen[-_]?3(?:[._]8|p8)(?![a-z0-9])",
    re.IGNORECASE,
)
_QWEN3P8_PARSER_KEY = "qwen3.8"

MODEL_FAMILY_CHAT_PARSERS: dict[str, type[BaseChatTemplateParser]] = {
    "gemma-4": Gemma4ChatTemplateParser,
    "gemma4": Gemma4ChatTemplateParser,
    # Sentinel key: matched via `_QWEN3P8_PATTERN` in `resolve_chat_parser_cls`
    # instead of raw substring matching to avoid colliding with `qwen3_8b`.
    _QWEN3P8_PARSER_KEY: Qwen38ChatTemplateParser,
    "qwen-3.5": Qwen35ChatTemplateParser,
    "qwen3.5": Qwen35ChatTemplateParser,
    "qwen3_5": Qwen35ChatTemplateParser,
    "qwen3p5": Qwen35ChatTemplateParser,
    "qwen35": Qwen35ChatTemplateParser,
    "qwen": QwenChatTemplateParser,
    "llama": LlamaChatTemplateParser,
    "gemma": GemmaChatTemplateParser,
}


def _target_model_segment(model_name: str) -> str:
  """Returns the last path segment in `model_name` naming a model family."""
  segments = [seg for seg in re.split(r"[/\\]+", model_name) if seg]
  for seg in reversed(segments):
    if _MODEL_SEGMENT_PATTERN.search(seg):
      return seg
  return segments[-1] if segments else model_name


def resolve_chat_parser_cls(
    model_name: str,
    parsers: Mapping[str, type[BaseChatTemplateParser]] | None = None,
) -> type[BaseChatTemplateParser]:
  """Resolves the chat template parser class for a model ID or path.

  When `"qwen3.8"` is present in `parsers` (or the default
  `MODEL_FAMILY_CHAT_PARSERS`), it is matched using `_QWEN3P8_PATTERN` before
  falling back to substring matching for all other keys.

  Args:
    model_name: Hugging Face model ID, local path, or Tunix selector.
    parsers: Optional override mapping from family keys to parser classes;
      defaults to `MODEL_FAMILY_CHAT_PARSERS`.

  Returns:
    The matched `BaseChatTemplateParser` subclass, or
    `DefaultChatTemplateParser` if no family key matches.
  """
  parser_map = MODEL_FAMILY_CHAT_PARSERS if parsers is None else parsers
  segment = _target_model_segment(model_name).lower()
  if _QWEN3P8_PARSER_KEY in parser_map and _QWEN3P8_PATTERN.search(segment):
    return parser_map[_QWEN3P8_PARSER_KEY]
  for family, parser_cls in parser_map.items():
    if family != _QWEN3P8_PARSER_KEY and family in segment:
      return parser_cls
  return DefaultChatTemplateParser
