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

"""Pure synchronous OpenAI wire types, validation, formatting, and reaping."""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import json
import math
import threading
import time
import types
from typing import Any

from absl import logging
from tunix.rl.rollout import openai_messages
from tunix.rl.rollout import openai_types

NO_RETRY_HEADERS: Mapping[str, str] = types.MappingProxyType({
    "x-should-retry": "false",
})

_MAX_STOP_STRINGS = 4
_DEFAULT_MAX_WARNING_KEYS = 128
_MAX_UNKNOWN_FIELDS_IN_WARNING = 8
_MAX_UNKNOWN_FIELD_NAME_LEN = 64
_SERVER_AUTHORITATIVE_LOGGED_FIELDS: tuple[str, ...] = (
    "top_k",
    "seed",
    "reasoning_effort",
)
_ALWAYS_REJECTED_FIELDS: tuple[str, ...] = (
    "best_of",
    "top_logprobs",
)
_PENALTY_FIELDS: tuple[str, ...] = (
    "presence_penalty",
    "frequency_penalty",
)
_LEGACY_FUNCTION_FIELDS: tuple[str, ...] = (
    "functions",
    "function_call",
)
_KNOWN_REQUEST_FIELDS: frozenset[str] = frozenset({
    "model",
    "messages",
    "tools",
    "tool_choice",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "stream",
    "stream_options",
    "response_format",
    "n",
    "best_of",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "presence_penalty",
    "frequency_penalty",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "reasoning_effort",
    "parallel_tool_calls",
    "user",
    "store",
    "metadata",
    "functions",
    "function_call",
})

_SERVER_POSITIVE_INT_FIELDS: tuple[str, ...] = (
    "max_turns",
    "max_request_bytes",
    "max_invalid_requests_per_session",
    "parser_thread_pool_size",
    "eval_max_pinned_routes",
)
_SERVER_POSITIVE_FLOAT_FIELDS: tuple[str, ...] = (
    "sse_keepalive_interval_s",
    "teardown_timeout_s",
    "eval_route_ttl_s",
)
_SERVER_BOOL_FIELDS: tuple[str, ...] = (
    "runner_provides_reward",
    "allow_dropped_replies",
    "preserve_reasoning_on_stripping_template",
)


# ---------------------------------------------------------------------------
# Shared scalar validators & OpenAI server/wire data contracts
# ---------------------------------------------------------------------------


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int | None = None,
) -> int:
  """Validates that `value` is a non-bool integer within optional bounds."""
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"{name} must be an int (not bool), got {value!r}.")
  if value < min_value:
    raise ValueError(f"{name} must be >= {min_value}, got {value}.")
  if max_value is not None and value > max_value:
    raise ValueError(f"{name} must be <= {max_value}, got {value}.")
  return value


def require_positive_finite_float(value: Any, name: str) -> float:
  """Validates that `value` is a non-bool finite float strictly > 0."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise TypeError(
        f"{name} must be a finite positive float (not bool), got {value!r}."
    )
  coerced = float(value)
  if not math.isfinite(coerced) or coerced <= 0.0:
    raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
  return coerced


def _require_non_empty_str(value: Any, name: str) -> None:
  if not isinstance(value, str):
    raise TypeError(f"{name} must be a str, got {type(value).__name__}.")
  if not value.strip():
    raise ValueError(f"{name} must be a non-empty string.")


class OpenAIServerMode(enum.Enum):
  """Strictly separated worker HTTP operating modes selected at startup."""

  DISABLED = "disabled"
  RL_SESSION = "rl_session"
  STATELESS_EVAL = "stateless_eval"


@dataclasses.dataclass(frozen=True, kw_only=True)
class OpenAIServerConfig:
  """Configuration for RolloutWorker's in-process OpenAI HTTP server.

  In `RL_SESSION` mode, `max_turns` is the default per-session turn cap used
  when `RolloutRequest.max_turns` is `None`; when a request sets a per-request
  `max_turns`, the effective cap is `min(OpenAIServerConfig.max_turns,
  RolloutRequest.max_turns)`.
  """

  mode: OpenAIServerMode = OpenAIServerMode.DISABLED
  bind_host: str = "127.0.0.1"
  bind_port: int = 0
  advertise_host: str | None = None
  served_model_name: str = "tunix-policy"
  runner_name: str = ""
  runner_provides_reward: bool = True
  max_turns: int = 100
  model_profile: str | None = None
  allow_dropped_replies: bool = False
  preserve_reasoning_on_stripping_template: bool = False
  max_request_bytes: int = 32 * 1024 * 1024
  max_invalid_requests_per_session: int = 8
  sse_keepalive_interval_s: float = 15.0
  teardown_timeout_s: float = 30.0
  parser_thread_pool_size: int = 8
  eval_route_ttl_s: float = 600.0
  eval_max_pinned_routes: int = 4096

  def __post_init__(self) -> None:
    if not isinstance(self.mode, OpenAIServerMode):
      raise TypeError(
          "OpenAIServerConfig.mode must be an OpenAIServerMode, got"
          f" {type(self.mode).__name__}."
      )
    _require_non_empty_str(self.bind_host, "OpenAIServerConfig.bind_host")
    require_int(
        self.bind_port,
        "OpenAIServerConfig.bind_port",
        min_value=0,
        max_value=65535,
    )
    _require_non_empty_str(
        self.served_model_name, "OpenAIServerConfig.served_model_name"
    )
    if self.advertise_host is not None:
      _require_non_empty_str(
          self.advertise_host, "OpenAIServerConfig.advertise_host"
      )
      if (
          "://" in self.advertise_host
          or "/" in self.advertise_host
          or any(ch.isspace() for ch in self.advertise_host)
      ):
        raise ValueError(
            "OpenAIServerConfig.advertise_host must be a bare host or IP"
            " without scheme, path, or whitespace, got"
            f" {self.advertise_host!r}."
        )
    if self.model_profile is not None:
      _require_non_empty_str(
          self.model_profile, "OpenAIServerConfig.model_profile"
      )
    if not isinstance(self.runner_name, str):
      raise TypeError("OpenAIServerConfig.runner_name must be a str.")
    if (
        self.mode == OpenAIServerMode.RL_SESSION
        and not self.runner_name.strip()
    ):
      raise ValueError(
          "OpenAIServerConfig.runner_name is required when"
          " mode=OpenAIServerMode.RL_SESSION."
      )
    for field in _SERVER_BOOL_FIELDS:
      if not isinstance(getattr(self, field), bool):
        raise TypeError(f"OpenAIServerConfig.{field} must be a bool.")
    for field in _SERVER_POSITIVE_INT_FIELDS:
      require_int(
          getattr(self, field), f"OpenAIServerConfig.{field}", min_value=1
      )
    for field in _SERVER_POSITIVE_FLOAT_FIELDS:
      require_positive_finite_float(
          getattr(self, field), f"OpenAIServerConfig.{field}"
      )


class SessionTerminalReason(enum.Enum):
  """Read-only session-side terminal seal or abort reason."""

  MAX_CONTEXT_LIMIT_REACHED = "max_context_limit_reached"
  MAX_STEPS_REACHED = "max_steps_reached"
  GENERATION_ENDED = "generation_ended"
  FATAL_PROTOCOL_ERROR = "fatal_protocol_error"
  CANCELLED = "cancelled"


_SEALED_TERMINAL_REASONS: frozenset[SessionTerminalReason] = frozenset({
    SessionTerminalReason.MAX_CONTEXT_LIMIT_REACHED,
    SessionTerminalReason.MAX_STEPS_REACHED,
    SessionTerminalReason.GENERATION_ENDED,
})


@dataclasses.dataclass(frozen=True, kw_only=True)
class ChatCompletionUsage:
  """Token usage counts reported in an OpenAI chat completion response."""

  prompt_tokens: int
  completion_tokens: int

  def __post_init__(self) -> None:
    require_int(
        self.prompt_tokens, "ChatCompletionUsage.prompt_tokens", min_value=0
    )
    require_int(
        self.completion_tokens,
        "ChatCompletionUsage.completion_tokens",
        min_value=0,
    )

  @property
  def total_tokens(self) -> int:
    return self.prompt_tokens + self.completion_tokens

  def to_openai_dict(self) -> dict[str, int]:
    """Serializes usage counts to OpenAI Chat Completions wire format."""
    return {
        "prompt_tokens": self.prompt_tokens,
        "completion_tokens": self.completion_tokens,
        "total_tokens": self.total_tokens,
    }


@dataclasses.dataclass(frozen=True, kw_only=True)
class WireTurnResult:
  """Structured cached turn response replayed on idempotent HTTP retries."""

  completion_id: str
  created: int
  model: str
  completion: openai_types.ParsedCompletion
  usage: ChatCompletionUsage


# ---------------------------------------------------------------------------
# 3-Class HTTP Error Hierarchy
# ---------------------------------------------------------------------------


class OpenAIProtocolError(Exception):
  """Typed HTTP protocol error returned by `OpenAIRolloutServer`."""

  def __init__(
      self,
      message: str,
      *,
      http_status: int,
      error_type: str,
      code: str,
  ) -> None:
    super().__init__(message)
    self.http_status = http_status
    self.error_type = error_type
    self.code = code


class SessionSealedError(OpenAIProtocolError):
  """Class A terminal-gradable error (HTTP 400); session stays sealed."""

  def __init__(
      self,
      message: str,
      *,
      terminal_reason: SessionTerminalReason,
      code: str = "session_sealed",
  ) -> None:
    if terminal_reason not in _SEALED_TERMINAL_REASONS:
      raise ValueError(
          "SessionSealedError requires a sealed terminal_reason, got"
          f" {terminal_reason!r}."
      )
    super().__init__(
        message,
        http_status=400,
        error_type="invalid_request_error",
        code=code,
    )
    self.terminal_reason = terminal_reason


class SessionFatalError(OpenAIProtocolError):
  """Class B fatal session error (HTTP 400 or 422); aborts the session."""

  def __init__(
      self,
      message: str,
      *,
      http_status: int = 400,
      code: str = "session_fatal_error",
  ) -> None:
    if http_status not in (400, 422):
      raise ValueError(
          "SessionFatalError http_status must be 400 or 422, got"
          f" {http_status}."
      )
    super().__init__(
        message,
        http_status=http_status,
        error_type="invalid_request_error",
        code=code,
    )


class SessionRequestError(OpenAIProtocolError):
  """Class C request-only error (HTTP 400 or 413); keeps session `OPEN`."""

  def __init__(
      self,
      message: str,
      *,
      http_status: int = 400,
      code: str = "invalid_request",
  ) -> None:
    if http_status not in (400, 413):
      raise ValueError(
          "SessionRequestError http_status must be 400 or 413, got"
          f" {http_status}."
      )
    super().__init__(
        message,
        http_status=http_status,
        error_type="invalid_request_error",
        code=code,
    )


class SessionGoneError(OpenAIProtocolError):
  """Non-retryable HTTP 410 Gone for unknown, mismatched, or closed sessions."""

  def __init__(self, message: str, *, code: str = "session_gone") -> None:
    super().__init__(
        message,
        http_status=410,
        error_type="invalid_request_error",
        code=code,
    )


# ---------------------------------------------------------------------------
# Deduplicated warning tracker & validated wire request contract
# ---------------------------------------------------------------------------


class OnceWarningTracker:
  """Bounded, thread-safe tracker that logs each keyed warning at most once."""

  def __init__(self, *, max_keys: int = _DEFAULT_MAX_WARNING_KEYS) -> None:
    if (
        isinstance(max_keys, bool)
        or not isinstance(max_keys, int)
        or max_keys < 1
    ):
      raise ValueError(f"max_keys must be a positive int, got {max_keys!r}.")
    self._max_keys = max_keys
    self._lock = threading.Lock()
    self._warned_keys: set[str] = set()

  @property
  def tracked_key_count(self) -> int:
    with self._lock:
      return len(self._warned_keys)

  def warn_once(self, key: str, fmt: str, *args: Any) -> bool:
    """Logs a warning the first time `key` is observed, up to `max_keys`."""
    with self._lock:
      if key in self._warned_keys or len(self._warned_keys) >= self._max_keys:
        return False
      self._warned_keys.add(key)
    logging.warning(fmt, *args)
    return True


@dataclasses.dataclass(frozen=True, kw_only=True)
class ParsedChatCompletionRequest:
  """Validated, normalized OpenAI `/v1/chat/completions` request payload."""

  requested_model: str
  served_model: str
  messages: tuple[Mapping[str, Any], ...]
  tools: tuple[Mapping[str, Any], ...] | None = None
  tools_enabled: bool = False
  max_tokens: int | None = None
  stop: tuple[str, ...] | None = None
  stream: bool = False
  include_usage: bool = False
  temperature: float | None = None
  top_p: float | None = None
  request_digest: str


# ---------------------------------------------------------------------------
# OpenAI request parsing & field-matrix validation
# ---------------------------------------------------------------------------


def _warn_once(
    warnings: OnceWarningTracker | None, key: str, fmt: str, *args: Any
) -> None:
  if warnings is not None:
    warnings.warn_once(key, fmt, *args)
  else:
    logging.warning(fmt, *args)


def _require_positive_int_field(value: Any, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise SessionRequestError(
        f"'{name}' must be a positive integer, got {value!r}.",
        code="invalid_parameter",
    )
  return value


def _require_finite_real_field(value: Any, name: str) -> float:
  """Validates a non-bool finite numeric request parameter."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise SessionRequestError(
        f"'{name}' must be a finite number, got {value!r}.",
        code="invalid_parameter",
    )
  coerced = float(value)
  if not math.isfinite(coerced):
    raise SessionRequestError(
        f"'{name}' must be a finite number, got {value!r}.",
        code="invalid_parameter",
    )
  return coerced


def _validate_messages_field(
    payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
  """Validates and normalizes OpenAI chat `messages`."""
  if "messages" not in payload:
    raise SessionRequestError(
        "Missing required field 'messages'.", code="missing_messages"
    )
  try:
    normalized = openai_messages.normalize_chat_messages(payload["messages"])
  except (TypeError, ValueError, RecursionError) as exc:
    raise SessionRequestError(
        f"Invalid 'messages': {exc}", code="invalid_messages"
    ) from exc
  if not normalized:
    raise SessionRequestError(
        "'messages' must be a non-empty list of chat message objects.",
        code="invalid_messages",
    )
  if normalized[-1]["role"] == "assistant":
    raise SessionRequestError(
        "Assistant prefill is not supported: 'messages' must not end with"
        " role='assistant'.",
        code="assistant_prefill_unsupported",
    )
  if not any(msg["role"] == "user" for msg in normalized):
    raise SessionRequestError(
        "'messages' must contain at least one 'user' message.",
        code="missing_user_message",
    )
  return normalized


def _validate_tool_entry(idx: int, item: Any) -> None:
  """Validates one entry in the OpenAI `tools` list."""
  if not isinstance(item, Mapping):
    raise SessionRequestError(
        "Every entry in 'tools' must be a JSON object.",
        code="invalid_tools",
    )
  if item.get("type") != "function":
    raise SessionRequestError(
        f"tools[{idx}].type must be 'function', got {item.get('type')!r}.",
        code="invalid_tools",
    )
  fn_obj = item.get("function")
  if (
      not isinstance(fn_obj, Mapping)
      or not isinstance(fn_obj.get("name"), str)
      or not fn_obj["name"].strip()
  ):
    raise SessionRequestError(
        f"tools[{idx}].function.name must be a non-empty string.",
        code="invalid_tools",
    )


def _validate_tools_and_choice(
    payload: Mapping[str, Any], *, supports_tool_parsing: bool
) -> tuple[tuple[Mapping[str, Any], ...] | None, bool]:
  """Validates OpenAI `tools` and `tool_choice` fields."""
  raw_tools = payload.get("tools")
  tools: tuple[Mapping[str, Any], ...] | None = None
  if raw_tools is not None:
    if not isinstance(raw_tools, Sequence) or isinstance(
        raw_tools, (str, bytes, bytearray)
    ):
      raise SessionRequestError(
          "'tools' must be a list of tool definition objects.",
          code="invalid_tools",
      )
    for idx, item in enumerate(raw_tools):
      _validate_tool_entry(idx, item)
    if raw_tools and not supports_tool_parsing:
      raise SessionRequestError(
          "Non-empty 'tools' requires a configured tool call parser on the"
          " served model profile.",
          code="tools_unsupported",
      )
    if raw_tools:
      tools = tuple(raw_tools)

  raw_choice = payload.get("tool_choice")
  if raw_choice is None or raw_choice == "auto":
    return tools, bool(tools)
  if raw_choice == "none":
    return tools, False
  raise SessionRequestError(
      "Unsupported 'tool_choice' value; only 'auto' and 'none' are supported"
      f" (got {raw_choice!r}).",
      code="unsupported_tool_choice",
  )


def _validate_limits_and_streaming(
    payload: Mapping[str, Any],
    *,
    mode: OpenAIServerMode,
    warnings: OnceWarningTracker | None,
) -> tuple[int | None, tuple[str, ...] | None, bool, bool]:
  """Validates `max_tokens`, `max_completion_tokens`, `stop`, and `stream`."""
  raw_max = payload.get("max_tokens")
  raw_max_comp = payload.get("max_completion_tokens")
  max_tokens = (
      _require_positive_int_field(raw_max, "max_tokens")
      if raw_max is not None
      else None
  )
  max_comp = (
      _require_positive_int_field(raw_max_comp, "max_completion_tokens")
      if raw_max_comp is not None
      else None
  )
  if max_tokens is not None and max_comp is not None and max_tokens != max_comp:
    raise SessionRequestError(
        "Conflicting 'max_tokens' and 'max_completion_tokens' values:"
        f" {max_tokens} != {max_comp}.",
        code="conflicting_max_tokens",
    )
  resolved_max = max_tokens if max_tokens is not None else max_comp

  stop = _validate_stop_field(payload.get("stop"))
  if stop is not None and mode == OpenAIServerMode.RL_SESSION:
    _warn_once(
        warnings,
        "rl_override:stop",
        "Ignoring client stop=%r in RL_SESSION mode; RolloutConfig is"
        " server-authoritative.",
        stop,
    )
    stop = None
  stream, include_usage = _validate_stream_fields(payload)
  return resolved_max, stop, stream, include_usage


def _validate_stop_field(raw_stop: Any) -> tuple[str, ...] | None:
  """Validates OpenAI `stop` parameter into `tuple[str, ...] | None`."""
  if raw_stop is None:
    return None
  if isinstance(raw_stop, str):
    if not raw_stop:
      raise SessionRequestError(
          "'stop' string must be non-empty.", code="invalid_stop"
      )
    return (raw_stop,)
  if not isinstance(raw_stop, Sequence) or isinstance(
      raw_stop, (bytes, bytearray)
  ):
    raise SessionRequestError(
        "'stop' must be a non-empty string or a list of up to 4 non-empty"
        " strings.",
        code="invalid_stop",
    )
  if not raw_stop:
    return None
  if len(raw_stop) > _MAX_STOP_STRINGS:
    raise SessionRequestError(
        f"'stop' list must contain at most {_MAX_STOP_STRINGS} strings,"
        f" got {len(raw_stop)}.",
        code="invalid_stop",
    )
  if any(not isinstance(item, str) or not item for item in raw_stop):
    raise SessionRequestError(
        "Every entry in 'stop' must be a non-empty string.",
        code="invalid_stop",
    )
  return tuple(raw_stop)


def _validate_stream_fields(payload: Mapping[str, Any]) -> tuple[bool, bool]:
  """Validates `stream` and `stream_options` fields."""
  raw_stream = payload.get("stream", False)
  if raw_stream is None:
    stream = False
  elif isinstance(raw_stream, bool):
    stream = raw_stream
  else:
    raise SessionRequestError(
        f"'stream' must be a boolean, got {raw_stream!r}.",
        code="invalid_stream",
    )

  raw_opts = payload.get("stream_options")
  if raw_opts is None:
    return stream, False
  if not stream:
    raise SessionRequestError(
        "'stream_options' is only allowed when 'stream' is true.",
        code="invalid_stream_options",
    )
  if not isinstance(raw_opts, Mapping):
    raise SessionRequestError(
        "'stream_options' must be a JSON object.", code="invalid_stream_options"
    )
  unknown_keys = sorted(
      set(raw_opts) - {"include_usage", "continuous_usage_stats"}
  )
  if unknown_keys:
    raise SessionRequestError(
        f"Unsupported keys in 'stream_options': {unknown_keys}.",
        code="invalid_stream_options",
    )
  raw_inc = raw_opts.get("include_usage", False)
  if raw_inc is None:
    raw_inc = False
  if not isinstance(raw_inc, bool):
    raise SessionRequestError(
        f"'stream_options.include_usage' must be a boolean, got {raw_inc!r}.",
        code="invalid_stream_options",
    )
  raw_cont = raw_opts.get("continuous_usage_stats")
  if raw_cont is not None and (not isinstance(raw_cont, bool) or raw_cont):
    raise SessionRequestError(
        "'stream_options.continuous_usage_stats' must be false or null, got"
        f" {raw_cont!r}.",
        code="invalid_stream_options",
    )
  return stream, raw_inc


def _validate_unsupported_and_response_format(
    payload: Mapping[str, Any],
) -> None:
  """Rejects unsupported OpenAI parameters with Class C HTTP 400."""
  raw_fmt = payload.get("response_format")
  if raw_fmt is not None and (
      not isinstance(raw_fmt, Mapping) or raw_fmt.get("type") != "text"
  ):
    raise SessionRequestError(
        "Unsupported 'response_format'; only omitted or {'type': 'text'} is"
        " supported.",
        code="unsupported_response_format",
    )

  raw_n = payload.get("n")
  if raw_n is not None and (
      isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n != 1
  ):
    raise SessionRequestError(
        f"Only n=1 is supported, got n={raw_n!r}.",
        code="unsupported_parameter",
    )

  raw_logprobs = payload.get("logprobs")
  if raw_logprobs is not None and (
      not isinstance(raw_logprobs, bool) or raw_logprobs
  ):
    raise SessionRequestError(
        "Client 'logprobs' is not supported; logprobs remain server-side only.",
        code="unsupported_parameter",
    )


def _warn_unknown_top_level_fields(
    payload: Mapping[str, Any], warnings: OnceWarningTracker | None
) -> None:
  """Logs a bounded once-warning for unrecognized top-level request keys."""
  unknown_keys = sorted(str(k) for k in set(payload) - _KNOWN_REQUEST_FIELDS)
  if not unknown_keys:
    return
  sample = [
      (
          f"{k[:_MAX_UNKNOWN_FIELD_NAME_LEN]}..."
          if len(k) > _MAX_UNKNOWN_FIELD_NAME_LEN
          else k
      )
      for k in unknown_keys[:_MAX_UNKNOWN_FIELDS_IN_WARNING]
  ]
  extra = len(unknown_keys) - len(sample)
  suffix = f" (+{extra} more)" if extra > 0 else ""
  _warn_once(
      warnings,
      "unknown_top_level_fields",
      "Ignoring unrecognized chat completion request field(s): %s%s.",
      ", ".join(repr(name) for name in sample),
      suffix,
  )


def _validate_rejected_fields_and_penalties(
    payload: Mapping[str, Any],
    *,
    warnings: OnceWarningTracker | None,
) -> None:
  """Rejects disallowed sampling parameters and warns on unrecognized keys."""
  if any(payload.get(k) is not None for k in _LEGACY_FUNCTION_FIELDS):
    raise SessionRequestError(
        "Legacy 'functions'/'function_call' fields are not supported; use"
        " 'tools'/'tool_choice'.",
        code="legacy_functions_unsupported",
    )

  for field_name in _ALWAYS_REJECTED_FIELDS:
    if payload.get(field_name) is not None:
      raise SessionRequestError(
          f"Parameter '{field_name}' is not supported.",
          code="unsupported_parameter",
      )

  raw_logit_bias = payload.get("logit_bias")
  if raw_logit_bias is not None and not (
      isinstance(raw_logit_bias, Mapping) and not raw_logit_bias
  ):
    raise SessionRequestError(
        "Parameter 'logit_bias' is not supported.",
        code="unsupported_parameter",
    )

  for field_name in _PENALTY_FIELDS:
    val = payload.get(field_name)
    if val is not None and _require_finite_real_field(val, field_name) != 0.0:
      raise SessionRequestError(
          f"Non-zero '{field_name}' is not supported.",
          code="unsupported_parameter",
      )

  _warn_unknown_top_level_fields(payload, warnings)


def _resolve_bounded_sampling_param(
    raw_value: Any,
    *,
    name: str,
    lower_bound: float,
    lower_inclusive: bool,
    upper_bound: float | None,
    mode: OpenAIServerMode,
    warnings: OnceWarningTracker | None,
) -> float | None:
  """Validates a sampling float and enforces `RL_SESSION` server authority."""
  if raw_value is None:
    return None
  parsed = _require_finite_real_field(raw_value, name)
  too_low = parsed < lower_bound if lower_inclusive else parsed <= lower_bound
  too_high = upper_bound is not None and parsed > upper_bound
  if too_low or too_high:
    raise SessionRequestError(
        f"'{name}' is out of valid range, got {raw_value!r}.",
        code="invalid_parameter",
    )
  if mode == OpenAIServerMode.RL_SESSION:
    _warn_once(
        warnings,
        f"rl_override:{name}",
        "Ignoring client %s=%r in RL_SESSION mode; RolloutConfig is"
        " server-authoritative.",
        name,
        raw_value,
    )
    return None
  return 0.0 if parsed == 0.0 else parsed


def _validate_sampling_overrides(
    payload: Mapping[str, Any],
    *,
    mode: OpenAIServerMode,
    warnings: OnceWarningTracker | None,
) -> tuple[float | None, float | None]:
  """Validates `temperature`, `top_p`, and server-authoritative fields."""
  temperature = _resolve_bounded_sampling_param(
      payload.get("temperature"),
      name="temperature",
      lower_bound=0.0,
      lower_inclusive=True,
      upper_bound=None,
      mode=mode,
      warnings=warnings,
  )
  top_p = _resolve_bounded_sampling_param(
      payload.get("top_p"),
      name="top_p",
      lower_bound=0.0,
      lower_inclusive=False,
      upper_bound=1.0,
      mode=mode,
      warnings=warnings,
  )

  for field_name in _SERVER_AUTHORITATIVE_LOGGED_FIELDS:
    val = payload.get(field_name)
    if val is not None:
      _warn_once(
          warnings,
          f"server_authoritative:{field_name}",
          "Ignoring client %s=%r; server defaults are authoritative.",
          field_name,
          val,
      )

  raw_parallel = payload.get("parallel_tool_calls")
  if raw_parallel is not None:
    if not isinstance(raw_parallel, bool):
      raise SessionRequestError(
          f"'parallel_tool_calls' must be a boolean, got {raw_parallel!r}.",
          code="invalid_parameter",
      )
    if not raw_parallel:
      _warn_once(
          warnings,
          "parallel_tool_calls_false",
          "Ignoring parallel_tool_calls=False; parallel tool calls are not"
          " constrained.",
      )

  return temperature, top_p


def parse_chat_completion_request(
    payload: Mapping[str, Any],
    *,
    mode: OpenAIServerMode,
    served_model_name: str,
    supports_tool_parsing: bool,
    warnings: OnceWarningTracker | None = None,
) -> ParsedChatCompletionRequest:
  """Validates an OpenAI `/v1/chat/completions` JSON request object."""
  if mode == OpenAIServerMode.DISABLED:
    raise ValueError("Cannot parse chat completion requests in DISABLED mode.")
  if not isinstance(payload, Mapping):
    raise SessionRequestError(
        "Request body must be a JSON object.", code="invalid_json_object"
    )

  raw_model = payload.get("model")
  if not isinstance(raw_model, str) or not raw_model.strip():
    raise SessionRequestError(
        "Field 'model' must be a non-empty string.", code="invalid_model"
    )
  if raw_model != served_model_name:
    _warn_once(
        warnings,
        "model_mismatch",
        "Requested model %r does not match served_model_name %r; echoing %r.",
        raw_model,
        served_model_name,
        served_model_name,
    )

  normalized_messages = _validate_messages_field(payload)
  tools, tools_enabled = _validate_tools_and_choice(
      payload, supports_tool_parsing=supports_tool_parsing
  )
  max_tokens, stop, stream, include_usage = _validate_limits_and_streaming(
      payload, mode=mode, warnings=warnings
  )
  _validate_unsupported_and_response_format(payload)
  _validate_rejected_fields_and_penalties(payload, warnings=warnings)
  temperature, top_p = _validate_sampling_overrides(
      payload, mode=mode, warnings=warnings
  )
  try:
    request_digest = openai_messages.compute_request_digest(
        normalized_messages, tools
    )
  except (TypeError, ValueError, RecursionError) as exc:
    raise SessionRequestError(
        f"Request contains unencodable values: {exc}",
        code="invalid_request_encoding",
    ) from exc
  return ParsedChatCompletionRequest(
      requested_model=raw_model,
      served_model=served_model_name,
      messages=tuple(normalized_messages),
      tools=tools,
      tools_enabled=tools_enabled,
      max_tokens=max_tokens,
      stop=stop,
      stream=stream,
      include_usage=include_usage,
      temperature=temperature,
      top_p=top_p,
      request_digest=request_digest,
  )


def parse_chat_completion_bytes(
    raw_body: bytes,
    *,
    mode: OpenAIServerMode,
    served_model_name: str,
    supports_tool_parsing: bool,
    warnings: OnceWarningTracker | None = None,
) -> ParsedChatCompletionRequest:
  """Decodes UTF-8 JSON bytes and validates a chat completion request."""
  try:
    decoded = json.loads(raw_body.decode("utf-8"))
  except (ValueError, RecursionError) as exc:
    raise SessionRequestError(
        f"Malformed JSON request body: {exc}", code="invalid_json"
    ) from exc
  if not isinstance(decoded, Mapping):
    raise SessionRequestError(
        "Request body must be a JSON object.", code="invalid_json_object"
    )
  return parse_chat_completion_request(
      decoded,
      mode=mode,
      served_model_name=served_model_name,
      supports_tool_parsing=supports_tool_parsing,
      warnings=warnings,
  )


# ---------------------------------------------------------------------------
# Wire JSON & SSE response serialization
# ---------------------------------------------------------------------------


def format_error_json(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
) -> dict[str, Any]:
  """Formats an OpenAI-compatible JSON error envelope."""
  return {
      "error": {
          "message": message,
          "type": error_type,
          "param": None,
          "code": code,
      }
  }


def format_sse_error_event(
    message: str,
    *,
    error_type: str = "server_error",
    code: str | None = None,
) -> str:
  """Formats an in-band SSE error frame for post-header streaming aborts."""
  payload = format_error_json(message, error_type=error_type, code=code)
  return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def format_models_json(
    served_model_name: str, *, created: int
) -> dict[str, Any]:
  """Formats the OpenAI `GET /v1/models` list response."""
  return {
      "object": "list",
      "data": [{
          "id": served_model_name,
          "object": "model",
          "created": created,
          "owned_by": "tunix",
      }],
  }


def format_chat_completion_json(result: WireTurnResult) -> dict[str, Any]:
  """Serializes a `WireTurnResult` to an OpenAI `chat.completion` JSON dict."""
  completion = result.completion
  message: dict[str, Any] = {
      "role": "assistant",
      "content": completion.content,
  }
  if completion.reasoning_content is not None:
    message["reasoning_content"] = completion.reasoning_content
  if completion.tool_calls:
    message["tool_calls"] = [
        tc.to_openai_dict() for tc in completion.tool_calls
    ]
  return {
      "id": result.completion_id,
      "object": "chat.completion",
      "created": result.created,
      "model": result.model,
      "choices": [{
          "index": 0,
          "message": message,
          "finish_reason": completion.finish_reason,
          "logprobs": None,
      }],
      "usage": result.usage.to_openai_dict(),
  }


def _format_sse_chunk(
    result: WireTurnResult,
    choices: Sequence[Mapping[str, Any]],
    *,
    usage: Mapping[str, int] | None = None,
) -> str:
  """Serializes one OpenAI `chat.completion.chunk` SSE data frame."""
  payload: dict[str, Any] = {
      "id": result.completion_id,
      "object": "chat.completion.chunk",
      "created": result.created,
      "model": result.model,
      "choices": list(choices),
  }
  if usage is not None:
    payload["usage"] = dict(usage)
  return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _sse_delta_frame(
    result: WireTurnResult,
    delta: Mapping[str, Any],
    *,
    finish_reason: str | None = None,
) -> str:
  return _format_sse_chunk(
      result,
      [{
          "index": 0,
          "delta": dict(delta),
          "finish_reason": finish_reason,
          "logprobs": None,
      }],
  )


def format_chat_completion_sse_events(
    result: WireTurnResult,
    *,
    include_usage: bool = False,
) -> tuple[str, ...]:
  """Serializes a `WireTurnResult` to OpenAI `chat.completion.chunk` frames."""
  completion = result.completion
  events: list[str] = [_sse_delta_frame(result, {"role": "assistant"})]
  if completion.reasoning_content:
    events.append(
        _sse_delta_frame(
            result, {"reasoning_content": completion.reasoning_content}
        )
    )
  if completion.content is not None and (
      completion.content or not completion.tool_calls
  ):
    events.append(_sse_delta_frame(result, {"content": completion.content}))
  if completion.tool_calls:
    tool_deltas = [
        {"index": idx, **tc.to_openai_dict()}
        for idx, tc in enumerate(completion.tool_calls)
    ]
    events.append(_sse_delta_frame(result, {"tool_calls": tool_deltas}))
  events.append(
      _sse_delta_frame(result, {}, finish_reason=completion.finish_reason)
  )
  if include_usage:
    events.append(
        _format_sse_chunk(result, [], usage=result.usage.to_openai_dict())
    )
  events.append("data: [DONE]\n\n")
  return tuple(events)


# ---------------------------------------------------------------------------
# Bounded LRU + TTL Sticky DP Route Reaper (STATELESS_EVAL)
# ---------------------------------------------------------------------------


class EvalRouteReaper:
  """Bounded LRU + TTL route tracker for `STATELESS_EVAL` sticky DP routing."""

  def __init__(
      self,
      *,
      max_routes: int,
      ttl_s: float,
      release_route_fn: Callable[[str], None],
      clock_fn: Callable[[], float] = time.monotonic,
  ) -> None:
    self._max_routes = require_int(max_routes, "max_routes", min_value=1)
    self._ttl_s = require_positive_finite_float(ttl_s, "ttl_s")
    self._release_route_fn = release_route_fn
    self._clock_fn = clock_fn
    self._lock = threading.Lock()
    self._routes: collections.OrderedDict[str, float] = (
        collections.OrderedDict()
    )

  @property
  def active_count(self) -> int:
    with self._lock:
      return len(self._routes)

  def touch(self, route_key: str) -> tuple[str, ...]:
    """Refreshes `route_key` and evicts expired and LRU-overflow entries."""
    _require_non_empty_str(route_key, "route_key")
    evicted: list[str] = []
    with self._lock:
      now = self._clock_fn()
      self._routes[route_key] = now
      self._routes.move_to_end(route_key)
      while self._routes:
        oldest_key, oldest_ts = next(iter(self._routes.items()))
        if oldest_key == route_key or now - oldest_ts < self._ttl_s:
          break
        self._routes.popitem(last=False)
        evicted.append(oldest_key)
      while len(self._routes) > self._max_routes:
        evicted_key, _ = self._routes.popitem(last=False)
        evicted.append(evicted_key)
    self._release_keys(evicted)
    return tuple(evicted)

  def reap_expired(self) -> tuple[str, ...]:
    """Evicts and releases all routes whose idle age is `>= ttl_s`."""
    evicted: list[str] = []
    with self._lock:
      now = self._clock_fn()
      while self._routes:
        _, oldest_ts = next(iter(self._routes.items()))
        if now - oldest_ts < self._ttl_s:
          break
        evicted_key, _ = self._routes.popitem(last=False)
        evicted.append(evicted_key)
    self._release_keys(evicted)
    return tuple(evicted)

  def release_all(self) -> tuple[str, ...]:
    """Evicts and releases all currently pinned eval routes."""
    with self._lock:
      evicted = list(self._routes)
      self._routes.clear()
    self._release_keys(evicted)
    return tuple(evicted)

  def _release_keys(self, keys: Sequence[str]) -> None:
    for key in keys:
      try:
        self._release_route_fn(key)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("Failed to release evicted eval route %r", key)
