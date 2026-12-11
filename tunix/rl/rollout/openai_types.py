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

"""Typed contracts and model profiles for the OpenAI chat renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import re
import types
from typing import Any, Literal, TypeAlias

import numpy as np

FinishReason: TypeAlias = Literal["stop", "length", "tool_calls"]
CanonicalRole: TypeAlias = Literal["system", "user", "assistant", "tool"]

_EMPTY_MAPPING: Mapping[str, Any] = types.MappingProxyType({})

_QWEN_CONTROL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
)

_MODEL_SEGMENT_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:gemma[-_]?[1-9]|qwen[-_]?[1-9]"
    r"|llama[-_]?[1-9]|phi[-_]?[1-9]"
    r"|(?:deepseek|mistral|mixtral)(?![a-z]))",
    re.IGNORECASE,
)

# Ordered most-specific first; `qwen3.8` uses a negative alphanumeric lookahead
# so `qwen3_8b` (8B parameter size) resolves to `qwen3` rather than `qwen3.8`.
# Families that no preset fits (Qwen3-Coder, which emits XML tool calls, other
# dotted Qwen3 versions such as Qwen3.6, and non-R1 DeepSeek models, which do
# not always emit `</think>`) match no pattern, so resolution fails fast and
# callers must pass an explicit profile.
# TODO(tunix-dev): Share the segment and family matchers with
# `tunix.generate.vllm_model_config` and the agentic chat template parser.
# Until then, keep the Qwen and Gemma boundary lookarounds in sync with
# `tunix.generate.vllm_model_config`, which unlike this module still treats
# other dotted Qwen3 versions as Qwen3.
_MODEL_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "deepseek_r1",
        re.compile(
            r"(?<![a-z0-9])deepseek[-_]?r1(?![a-z0-9])", re.IGNORECASE
        ),
    ),
    (
        "qwen3.8",
        re.compile(
            r"(?<![a-z0-9])qwen[-_]?3(?:[._]8|p8)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "qwen3.5",
        re.compile(
            r"(?<![a-z0-9])qwen[-_]?3(?:[._]5|p5)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "qwen3",
        # The last lookahead rejects a dotted version suffix such as `.6` but
        # keeps a parameter size such as `_8b` or `_0.6b`.
        re.compile(
            r"(?<![a-z0-9])qwen[-_]?3(?![a-z0-9])(?![-_]?coder)"
            r"(?![._]\d+(?![a-z0-9]|\.\d+[a-z]))",
            re.IGNORECASE,
        ),
    ),
    (
        "llama3",
        re.compile(r"(?<![a-z0-9])llama[-_]?3(?![a-z0-9])", re.IGNORECASE),
    ),
    (
        "gemma4",
        re.compile(r"(?<![a-z0-9])gemma[-_]?4(?![a-z0-9])", re.IGNORECASE),
    ),
)


def _require_non_empty_str(value: Any, name: str) -> None:
  if not isinstance(value, str):
    raise TypeError(f"{name} must be a str, got {type(value).__name__}.")
  if not value.strip():
    raise ValueError(f"{name} must be a non-empty string.")


class TemplateStrippingError(ValueError):
  """Chat template strips historical assistant thinking across turns."""


class StructuralCutError(ValueError):
  """Single-render sentinel cut failed structural validation."""


class BpeBoundaryError(ValueError):
  """Tokenizing across the sentinel cut boundary changes BPE tokenization."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class OpenAIModelProfile:
  """Per-model-family profile reusing vLLM tool and reasoning parsers."""

  template_kwargs: Mapping[str, bool | str] = dataclasses.field(
      default_factory=lambda: _EMPTY_MAPPING
  )
  vllm_reasoning_parser: str | None = None
  vllm_tool_call_parser: str | None = None
  extra_control_tokens: tuple[str, ...] = ()

  def __post_init__(self) -> None:
    if not isinstance(self.template_kwargs, Mapping):
      raise TypeError("OpenAIModelProfile.template_kwargs must be a Mapping.")
    validated: dict[str, bool | str] = {}
    for key, val in self.template_kwargs.items():
      _require_non_empty_str(key, "OpenAIModelProfile.template_kwargs key")
      if not isinstance(val, (bool, str)):
        raise TypeError(
            f"OpenAIModelProfile.template_kwargs[{key!r}] must be bool or str."
        )
      validated[key] = val
    object.__setattr__(
        self, "template_kwargs", types.MappingProxyType(validated)
    )
    if self.vllm_reasoning_parser is not None:
      _require_non_empty_str(
          self.vllm_reasoning_parser,
          "OpenAIModelProfile.vllm_reasoning_parser",
      )
    if self.vllm_tool_call_parser is not None:
      _require_non_empty_str(
          self.vllm_tool_call_parser,
          "OpenAIModelProfile.vllm_tool_call_parser",
      )
    # A bare `str` would otherwise register every character as a control token.
    if not isinstance(self.extra_control_tokens, Sequence) or isinstance(
        self.extra_control_tokens, (str, bytes, bytearray)
    ):
      raise TypeError(
          "OpenAIModelProfile.extra_control_tokens must be a sequence of str,"
          f" got {type(self.extra_control_tokens).__name__}."
      )
    for token in self.extra_control_tokens:
      _require_non_empty_str(token, "OpenAIModelProfile.extra_control_tokens")
    object.__setattr__(
        self, "extra_control_tokens", tuple(self.extra_control_tokens)
    )


# Parser keys are verified against vLLM's `ToolParserManager` and
# `ReasoningParserManager` registries.
MODEL_FAMILY_OPENAI_PROFILES: Mapping[str, OpenAIModelProfile] = (
    types.MappingProxyType({
        "qwen3": OpenAIModelProfile(
            template_kwargs={"enable_thinking": True},
            vllm_reasoning_parser="qwen3",
            vllm_tool_call_parser="hermes",
            extra_control_tokens=_QWEN_CONTROL_TOKENS,
        ),
        "qwen3.5": OpenAIModelProfile(
            template_kwargs={"enable_thinking": True},
            vllm_reasoning_parser="qwen3",
            vllm_tool_call_parser="qwen3_coder",
            extra_control_tokens=_QWEN_CONTROL_TOKENS,
        ),
        "qwen3.8": OpenAIModelProfile(
            template_kwargs={"enable_thinking": True},
            vllm_reasoning_parser="qwen3",
            vllm_tool_call_parser="qwen3_coder",
            extra_control_tokens=_QWEN_CONTROL_TOKENS,
        ),
        # Llama 3 templates that omit assistant `content` when `tool_calls` is
        # set fail fast in the structural probe on tool-call continuations.
        "llama3": OpenAIModelProfile(
            template_kwargs={},
            vllm_reasoning_parser=None,
            vllm_tool_call_parser="llama3_json",
            extra_control_tokens=(
                "<|begin_of_text|>",
                "<|end_of_text|>",
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
                "<|eom_id|>",
            ),
        ),
        # DeepSeek-R1 only: the `deepseek_r1` reasoning parser treats output
        # without `</think>` as pure reasoning, which is wrong for non-thinking
        # DeepSeek models.
        "deepseek_r1": OpenAIModelProfile(
            template_kwargs={},
            vllm_reasoning_parser="deepseek_r1",
            vllm_tool_call_parser="deepseek_v3",
            extra_control_tokens=(
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
            ),
        ),
        # Gemma 4 text-tool profile (native tool_calls use role-dependent turn
        # closure and fail fast in the structural probe).
        "gemma4": OpenAIModelProfile(
            template_kwargs={"enable_thinking": True},
            vllm_reasoning_parser="gemma4",
            vllm_tool_call_parser=None,
            extra_control_tokens=("<|turn>", "<turn|>", "<|think|>"),
        ),
    })
)


def _target_model_segment(model_name: str) -> str:
  segments = [seg for seg in re.split(r"[/\\]+", model_name) if seg]
  for seg in reversed(segments):
    if _MODEL_SEGMENT_PATTERN.search(seg):
      return seg
  return segments[-1] if segments else model_name


def _match_family_key(text: str, *, full: bool = False) -> str | None:
  """Returns the first family whose pattern matches in (or all of) `text`."""
  for family_key, pattern in _MODEL_FAMILY_PATTERNS:
    if pattern.fullmatch(text) if full else pattern.search(text):
      return family_key
  return None


def resolve_model_profile(
    model_name: str | None = None,
    *,
    profile_name: str | None = None,
    profiles: Mapping[str, OpenAIModelProfile] | None = None,
) -> OpenAIModelProfile:
  """Resolves an `OpenAIModelProfile` from an explicit key or model ID."""
  profile_map = MODEL_FAMILY_OPENAI_PROFILES if profiles is None else profiles
  if profile_name is not None:
    _require_non_empty_str(profile_name, "profile_name")
    normalized = profile_name.strip().lower()
    # Explicit names must match a whole alias (`qwen3_5`, `gemma-4`), so that
    # e.g. `qwen3_coder` raises instead of silently resolving to `qwen3`.
    alias_key = _match_family_key(normalized, full=True)
    for candidate in (profile_name, normalized, alias_key):
      if candidate is not None and candidate in profile_map:
        return profile_map[candidate]
    raise ValueError(
        f"Unknown OpenAI model profile {profile_name!r}. Available profiles:"
        f" {sorted(profile_map)}."
    )

  if model_name is None:
    raise ValueError("Either profile_name or model_name must be provided.")
  _require_non_empty_str(model_name, "model_name")
  family_key = _match_family_key(_target_model_segment(model_name).lower())
  if family_key is not None and family_key in profile_map:
    return profile_map[family_key]
  raise ValueError(
      f"Could not resolve OpenAIModelProfile for model {model_name!r}. Pass an"
      f" explicit profile_name from {sorted(profile_map)}."
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class WireToolCall:
  """Canonical OpenAI function tool call emitted on the wire."""

  id: str
  name: str
  arguments: str
  type: str = "function"

  def __post_init__(self) -> None:
    _require_non_empty_str(self.id, "WireToolCall.id")
    _require_non_empty_str(self.name, "WireToolCall.name")
    _require_non_empty_str(self.type, "WireToolCall.type")

  def to_openai_dict(self) -> dict[str, str | dict[str, str]]:
    """Serializes this tool call to OpenAI Chat Completions wire format."""
    return {
        "id": self.id,
        "type": self.type,
        "function": {
            "name": self.name,
            "arguments": self.arguments,
        },
    }


@dataclasses.dataclass(frozen=True, kw_only=True)
class ParsedCompletion:
  """Structured result of decoding and parsing one sampled assistant turn."""

  raw_decoded_text: str
  content: str | None
  reasoning_content: str | None = None
  tool_calls: tuple[WireToolCall, ...] = ()
  finish_reason: FinishReason
  matched_stop: str | None = None


# `eq=False` keeps identity equality and hashing: the generated field-wise
# `__eq__` and `__hash__` do not work on the `np.ndarray` field.
@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class DeltaRenderResult:
  """Result of single-render sentinel-cut delta tokenization for Turn t > 0.

  Attributes:
    token_ids: Read-only 1D int32 delta token IDs.
    delta_text: Rendered delta text that `token_ids` encodes.
    template_thinking_preserved: Whether the template strips historical
      assistant thinking that the TITO prompt buffer keeps.
  """

  token_ids: np.ndarray
  delta_text: str
  template_thinking_preserved: bool = False

  def __post_init__(self) -> None:
    if self.token_ids.ndim != 1 or self.token_ids.dtype != np.int32:
      raise ValueError(
          "DeltaRenderResult.token_ids must be a 1D int32 array, got shape"
          f" {self.token_ids.shape} dtype {self.token_ids.dtype}."
      )
    self.token_ids.flags.writeable = False


@dataclasses.dataclass(frozen=True, kw_only=True)
class HistorySlot:
  """One recorded wire message slot used for RL_SESSION prefix verification."""

  role: CanonicalRole
  message_digest: str
  tool_call_ids: frozenset[str] = frozenset()


@dataclasses.dataclass(frozen=True, kw_only=True)
class PrefixMatchResult:
  """Result of matching incoming wire messages against recorded history."""

  matched: bool
  delta_start_index: int = 0
  rerendered_assistant_count: int = 0
  dropped_assistant_count: int = 0
  mismatch_reason: str | None = None
