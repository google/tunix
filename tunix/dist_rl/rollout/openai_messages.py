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

"""Wire-message normalization, SHA-256 digests, and history prefix matching."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any

from tunix.dist_rl.rollout import openai_types

_CANONICAL_ROLES: frozenset[str] = frozenset({
    "system",
    "user",
    "assistant",
    "tool",
})


def _sha256_canonical(payload: Any) -> str:
  serialized = json.dumps(
      payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
  )
  return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _tool_call_wire_dict(
    *, call_id: str, call_type: str, name: str, arguments: str
) -> dict[str, Any]:
  return {
      "id": call_id,
      "type": call_type,
      "function": {
          "name": name,
          "arguments": arguments,
      },
  }


def _extract_text_content(raw_content: Any, *, allow_none: bool) -> str:
  """Extracts text-only content, flattening OpenAI text content-part arrays."""
  if raw_content is None:
    if allow_none:
      return ""
    raise ValueError("Message content must not be None for this role.")
  if isinstance(raw_content, str):
    return raw_content
  if not isinstance(raw_content, Sequence) or isinstance(
      raw_content, (bytes, bytearray)
  ):
    raise TypeError(
        "Message content must be str or a sequence of text parts, got"
        f" {type(raw_content).__name__}."
    )
  parts: list[str] = []
  for idx, part in enumerate(raw_content):
    if not isinstance(part, Mapping):
      raise ValueError(
          f"Content part at index {idx} must be a mapping, got"
          f" {type(part).__name__}."
      )
    part_type = part.get("type")
    if part_type != "text":
      raise ValueError(
          "Only text content parts are supported; got"
          f" type={part_type!r} at index {idx}."
      )
    text = part.get("text")
    if not isinstance(text, str):
      raise ValueError(
          f"Text content part at index {idx} must have str 'text', got"
          f" {type(text).__name__}."
      )
    parts.append(text)
  return "\n".join(parts)


def _normalize_tool_call_entry(raw_entry: Any) -> dict[str, Any]:
  """Normalizes one OpenAI assistant `tool_calls` entry."""
  if not isinstance(raw_entry, Mapping):
    raise ValueError("Each tool_calls entry must be a mapping.")
  call_id = raw_entry.get("id")
  if not isinstance(call_id, str) or not call_id.strip():
    raise ValueError("Each tool_calls entry requires a non-empty string 'id'.")
  call_type = raw_entry.get("type", "function")
  if not isinstance(call_type, str) or not call_type.strip():
    raise ValueError("tool_calls entry 'type' must be a non-empty string.")
  raw_fn = raw_entry.get("function")
  if not isinstance(raw_fn, Mapping):
    raise ValueError("tool_calls entry requires a 'function' mapping.")
  fn_name = raw_fn.get("name")
  if not isinstance(fn_name, str) or not fn_name.strip():
    raise ValueError(
        "tool_calls entry function requires a non-empty string 'name'."
    )
  if "arguments" not in raw_fn:
    raise ValueError(
        "tool_calls entry function is missing required key 'arguments'."
    )
  raw_args = raw_fn["arguments"]
  if isinstance(raw_args, Mapping):
    args_str = json.dumps(
        dict(raw_args),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
  elif isinstance(raw_args, str):
    args_str = raw_args
  else:
    raise ValueError(
        "tool_calls entry function 'arguments' must be a JSON str or mapping,"
        f" got {type(raw_args).__name__}."
    )
  return _tool_call_wire_dict(
      call_id=call_id, call_type=call_type, name=fn_name, arguments=args_str
  )


def _attach_assistant_fields(
    raw_message: Mapping[str, Any], normalized: dict[str, Any]
) -> None:
  """Validates and copies optional assistant reasoning and tool_calls fields."""
  # Like vLLM, `reasoning` wins and `reasoning_content` is the fallback.
  raw_reasoning = raw_message.get("reasoning")
  if raw_reasoning is None:
    raw_reasoning = raw_message.get("reasoning_content")
  if raw_reasoning is not None:
    if not isinstance(raw_reasoning, str):
      raise TypeError(
          "Assistant 'reasoning' and 'reasoning_content' must be str or None,"
          f" got {type(raw_reasoning).__name__}."
      )
    normalized["reasoning_content"] = raw_reasoning
  raw_tcs = raw_message.get("tool_calls")
  if raw_tcs is None:
    return
  if not isinstance(raw_tcs, Sequence) or isinstance(
      raw_tcs, (str, bytes, bytearray)
  ):
    raise TypeError("Assistant 'tool_calls' must be a sequence.")
  if raw_tcs:
    normalized["tool_calls"] = [
        _normalize_tool_call_entry(entry) for entry in raw_tcs
    ]


def _attach_optional_str_field(
    raw_message: Mapping[str, Any], normalized: dict[str, Any], key: str
) -> None:
  """Validates and copies the optional string field `key` when present."""
  val = raw_message.get(key)
  if val is None:
    return
  if not isinstance(val, str):
    raise TypeError(
        f"Chat message {key!r} must be str, got {type(val).__name__}."
    )
  normalized[key] = val


def normalize_chat_message(raw_message: Mapping[str, Any]) -> dict[str, Any]:
  """Normalizes one OpenAI chat message without sanitizing or mutating input."""
  if not isinstance(raw_message, Mapping):
    raise TypeError(
        f"Chat message must be a Mapping, got {type(raw_message).__name__}."
    )
  if "role" not in raw_message:
    raise ValueError("Chat message is missing required key 'role'.")
  raw_role = raw_message["role"]
  if not isinstance(raw_role, str):
    raise TypeError(
        f"Chat message 'role' must be a str, got {type(raw_role).__name__}."
    )
  role = "system" if raw_role == "developer" else raw_role
  if role not in _CANONICAL_ROLES:
    raise ValueError(
        f"Unsupported chat message role {raw_role!r}; expected one of"
        " 'system', 'developer', 'user', 'assistant', 'tool'."
    )
  if "content" not in raw_message and role != "assistant":
    raise ValueError(f"Chat message with role={role!r} requires 'content'.")

  content = _extract_text_content(
      raw_message.get("content"), allow_none=(role == "assistant")
  )
  normalized: dict[str, Any] = {"role": role, "content": content}
  # Like vLLM, keep the optional participant `name` on every role.
  _attach_optional_str_field(raw_message, normalized, "name")
  if role == "tool":
    _attach_optional_str_field(raw_message, normalized, "tool_call_id")
  elif role == "assistant":
    _attach_assistant_fields(raw_message, normalized)
  return normalized


def normalize_chat_messages(
    raw_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
  """Validates and normalizes a sequence of OpenAI chat messages."""
  if not isinstance(raw_messages, Sequence) or isinstance(
      raw_messages, (str, bytes, bytearray)
  ):
    raise TypeError(
        "messages must be a sequence of mappings, got"
        f" {type(raw_messages).__name__}."
    )
  return [normalize_chat_message(msg) for msg in raw_messages]


def compute_request_digest(
    normalized_messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> str:
  """Computes the raw-message wire digest over canonical `(messages, tools)`."""
  return _sha256_canonical({
      "messages": list(normalized_messages),
      "tools": list(tools) if tools else [],
  })


def _canonical_assistant_payload(
    *,
    content: str | None,
    reasoning_content: str | None,
    tool_calls: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
  """Builds the canonical assistant payload used for wire-digest comparison."""
  payload: dict[str, Any] = {
      "role": "assistant",
      "content": content or "",
  }
  if reasoning_content is not None:
    payload["reasoning_content"] = reasoning_content
  if tool_calls:
    payload["tool_calls"] = [
        _tool_call_wire_dict(
            call_id=tc["id"],
            call_type=tc["type"],
            name=tc["function"]["name"],
            arguments=tc["function"]["arguments"],
        )
        for tc in tool_calls
    ]
  return payload


def _extract_tool_call_ids(message: Mapping[str, Any]) -> frozenset[str]:
  raw_tcs = message.get("tool_calls")
  if not raw_tcs:
    return frozenset()
  return frozenset(tc["id"] for tc in raw_tcs)


def compute_message_digest(normalized_message: Mapping[str, Any]) -> str:
  """Computes a SHA-256 hex digest for one canonical normalized message."""
  if normalized_message["role"] == "assistant":
    payload = _canonical_assistant_payload(
        content=normalized_message.get("content"),
        reasoning_content=normalized_message.get("reasoning_content"),
        tool_calls=normalized_message.get("tool_calls") or (),
    )
    return _sha256_canonical(payload)
  return _sha256_canonical(dict(normalized_message))


def build_assistant_history_slot(
    completion: openai_types.ParsedCompletion,
) -> openai_types.HistorySlot:
  """Constructs the recorded `HistorySlot` for a committed assistant turn."""
  tool_call_dicts = [tc.to_openai_dict() for tc in completion.tool_calls]
  payload = _canonical_assistant_payload(
      content=completion.content,
      reasoning_content=completion.reasoning_content,
      tool_calls=tool_call_dicts,
  )
  return openai_types.HistorySlot(
      role="assistant",
      message_digest=_sha256_canonical(payload),
      tool_call_ids=frozenset(tc.id for tc in completion.tool_calls),
  )


def append_history_slots(
    existing_slots: Sequence[openai_types.HistorySlot],
    normalized_messages: Sequence[Mapping[str, Any]],
) -> tuple[openai_types.HistorySlot, ...]:
  """Appends `HistorySlot` entries for `normalized_messages`."""
  result = list(existing_slots)
  for msg in normalized_messages:
    role: openai_types.CanonicalRole = msg["role"]
    digest = compute_message_digest(msg)
    tool_call_ids = (
        _extract_tool_call_ids(msg) if role == "assistant" else frozenset()
    )
    result.append(
        openai_types.HistorySlot(
            role=role,
            message_digest=digest,
            tool_call_ids=tool_call_ids,
        )
    )
  return tuple(result)


def _match_assistant_slot(
    slot_idx: int,
    slot: openai_types.HistorySlot,
    msg: Mapping[str, Any],
    *,
    allow_dropped_replies: bool,
) -> tuple[bool, bool, bool, str | None]:
  """Returns `(advance_incoming, was_rerendered, was_dropped, mismatch_reason)`."""
  role = msg["role"]
  if role != "assistant":
    # A `tool` message can never stand in for a dropped assistant reply: it
    # would be orphaned from the tool call it answers.
    if allow_dropped_replies and role != "tool":
      return False, False, True, None
    return (
        False,
        False,
        False,
        f"Role mismatch at slot {slot_idx}: expected 'assistant',"
        f" got {role!r}.",
    )
  incoming_ids = _extract_tool_call_ids(msg)
  if incoming_ids != slot.tool_call_ids:
    return (
        False,
        False,
        False,
        f"Assistant tool_call_id mismatch at slot {slot_idx}: expected"
        f" {sorted(slot.tool_call_ids)}, got {sorted(incoming_ids)}.",
    )
  rerendered = compute_message_digest(msg) != slot.message_digest
  return True, rerendered, False, None


def match_history_prefix(
    expected_history: Sequence[openai_types.HistorySlot],
    normalized_messages: Sequence[Mapping[str, Any]],
    *,
    allow_dropped_replies: bool = False,
) -> openai_types.PrefixMatchResult:
  """Matches `normalize_chat_messages(...)` output against recorded history."""
  in_idx = 0
  rerendered = 0
  dropped = 0
  num_incoming = len(normalized_messages)

  for slot_idx, slot in enumerate(expected_history):
    if in_idx >= num_incoming:
      return openai_types.PrefixMatchResult(
          matched=False,
          mismatch_reason=(
              f"Incoming history ended early at slot {slot_idx}; expected"
              f" role={slot.role!r}."
          ),
      )
    msg = normalized_messages[in_idx]
    if slot.role == "assistant":
      advance, is_rerendered, is_dropped, err = _match_assistant_slot(
          slot_idx, slot, msg, allow_dropped_replies=allow_dropped_replies
      )
      if err is not None:
        return openai_types.PrefixMatchResult(
            matched=False, mismatch_reason=err
        )
      rerendered += int(is_rerendered)
      dropped += int(is_dropped)
      in_idx += int(advance)
      continue

    role = msg["role"]
    if role != slot.role:
      return openai_types.PrefixMatchResult(
          matched=False,
          mismatch_reason=(
              f"Role mismatch at slot {slot_idx}: expected {slot.role!r}, got"
              f" {role!r}."
          ),
      )
    if compute_message_digest(msg) != slot.message_digest:
      return openai_types.PrefixMatchResult(
          matched=False,
          mismatch_reason=(
              f"Non-assistant message diverged at slot {slot_idx}"
              f" (role={slot.role!r})."
          ),
      )
    in_idx += 1

  return openai_types.PrefixMatchResult(
      matched=True,
      delta_start_index=in_idx,
      rerendered_assistant_count=rerendered,
      dropped_assistant_count=dropped,
  )
