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

"""Utility functions for agentic models."""

import asyncio
import threading
from typing import Any, Optional

from absl import logging
import numpy as np
import tunix.generate.tokenizer_adapter as tok_adapter
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_template_parser
from tunix.rl.common import packing


def left_pad(x, length, pad, dtype=np.int32):
  x = np.asarray(x, dtype=dtype)
  if x.size >= length:
    return x[-length:]
  pad_part = np.full(length - x.size, pad, dtype)
  return np.concatenate([pad_part, x], axis=0)


def right_pad(x, length, pad, dtype=np.int32):
  x = np.asarray(x, dtype=dtype)
  if x.size >= length:
    return x[:length]
  pad_part = np.full(length - x.size, pad, dtype)
  return np.concatenate([x, pad_part], axis=0)


def pad_prompt_and_completion(
    prompt_tokens: list[int],
    completion_tokens: list[int],
    max_prompt_length: int,
    max_generation_steps: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Pads prompt tokens to the left and completion tokens to the right."""
  left_padded_prompt_tokens = left_pad(prompt_tokens, max_prompt_length, pad_id)
  right_padded_completion_tokens = right_pad(
      completion_tokens, max_generation_steps, pad_id
  )
  tokens = np.concatenate(
      [left_padded_prompt_tokens, right_padded_completion_tokens], axis=0
  )

  return left_padded_prompt_tokens, right_padded_completion_tokens, tokens


def get_recent_assistant_message(
    chat_completions_messages: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
  """Extracts the most recent assistant message from a chat completions list."""
  for message in reversed(chat_completions_messages):
    if message.get("role", None) == "assistant":
      return message
  return None


def get_recent_env_messages(
    chat_completions_messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
  """Extracts environment messages (user/tool) after the last assistant message."""
  env_messages = []
  for message in reversed(chat_completions_messages):
    role = message.get("role", None)
    if role == "assistant":
      break
    elif role in ["user", "tool"]:
      env_messages.append(message)
  return list(reversed(env_messages))


def get_recent_assistant_user_messages(
    chat_completions_messages: list[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
  """Extracts the most recent assistant message and environment messages (user/tool) from a chat completions list.

  Args:
      chat_completions_messages (list[dict]): List of message dictionaries from
        chat completions.

  Returns:
      tuple[dict, list[dict]]: A tuple containing:
          - The most recent assistant message (or None if not found)
          - A list of environment messages (user/tool) that occurred after the
          last assistant message, in chronological order.
  """
  return (
      get_recent_assistant_message(chat_completions_messages),
      get_recent_env_messages(chat_completions_messages),
  )


def convert_messages_to_string(
    message: dict[str, Any],
) -> dict[str, str]:
  """Converts non-string message values to strings.

  Specifically, numpy array values are converted to their item representation.
  Raises an error if, after processing, any value is not a string.

  Args:
    message: A dictionary representing a message.

  Returns:
    A new dictionary with all values ensured to be strings.

  Raises:
    ValueError: If any message field is not a string after preprocessing.
  """
  # Parse message to text
  processed_messages = {}
  for k, v in message.items():
    if isinstance(v, np.ndarray):
      processed_messages[k] = v.item()
    elif k == "content" and v is None:
      processed_messages[k] = ""
    else:
      processed_messages[k] = v

    if not isinstance(processed_messages[k], str):
      raise ValueError(
          f"Message field {k} must be a string after preprocessing, got"
          f" {type(processed_messages[k])}."
      )
  return processed_messages


def convert_single_message(
    msg: dict[str, str],
    tokenizer: Any,
    parser: chat_template_parser.BaseChatTemplateParser,
    is_first: bool = False,
    is_generation: bool = False,
) -> tuple[list[int], list[int]]:
  """Converts a single message to tokens and a mask.

  Args:
    msg: The message to convert.
    tokenizer: The tokenizer to use.
    parser: The chat template parser.
    is_first: Whether this is the first message in a sequence.
    is_generation: Whether this message is for generation.

  Returns:
    A tuple containing (tokens, mask).
  """
  processed_messages = convert_messages_to_string(msg)
  msg_text = parser.parse(
      messages=[processed_messages],
      add_generation_prompt=is_generation,
      is_first_msg=is_first,
  )

  # Remove assistant token if present (it's in the prior generation prompt).
  if msg["role"] == "assistant" and hasattr(parser, "assistant_token"):
    assistant_token = parser.assistant_token
    if msg_text.startswith(assistant_token):
      msg_text = msg_text[len(assistant_token) :]

  # Tokenize
  # Some tokenizers (like raw sentencepiece) have an `encode` method that
  # doesn't accept `add_special_tokens`.
  try:
    tokens = tokenizer.encode(msg_text, add_special_tokens=False)
  except TypeError:
    tokens = tokenizer.encode(msg_text)

  # Create mask (1 for assistant, 0 for others)
  mask_value = 1 if msg["role"] == "assistant" else 0
  masks = [mask_value] * len(tokens)

  return tokens, masks


def tokenize_and_generate_masks(
    messages: list[dict[str, str]],
    tokenizer: tok_adapter.TokenizerAdapter,
    parser: chat_template_parser.BaseChatTemplateParser,
    contains_first_msg: bool = False,
    contains_generation_msg: bool = False,
) -> tuple[list[int], list[int]]:
  """Converts multiple messages to tokens and masks.

  Args:
    messages: The messages to convert.
    tokenizer: The tokenizer to use.
    parser: The chat template parser.
    contains_first_msg: Whether the first message in `messages` is the absolute
      first message of the conversation. This is used by the parser to add
      special beginning-of-sequence tokens.
    contains_generation_msg: Whether to add a generation prompt after the last
      message in `messages`. This signals the model to start generating a
      response (e.g., by adding an assistant role token).

  Returns:
    A tuple containing (all_tokens, all_masks).
  """
  # For parsers that require preprocessing (e.g., merging system messages),
  # apply it before iterating message by message.
  if hasattr(parser, "preprocess_messages"):
    messages = parser.preprocess_messages(messages)

  all_tokens = []
  all_masks = []

  # Process each message
  for i, msg in enumerate(messages):
    is_first = contains_first_msg and i == 0
    is_generation = contains_generation_msg and i == len(messages) - 1
    tokens, masks = convert_single_message(
        msg, tokenizer, parser, is_first, is_generation
    )
    all_tokens.extend(tokens)
    all_masks.extend(masks)

  deduped_tokens = tokenizer.dedup_bos_ids(all_tokens)
  n_removed = len(all_tokens) - len(deduped_tokens)
  if n_removed > 0:
    all_masks = all_masks[n_removed:]
  all_tokens = deduped_tokens
  return all_tokens, all_masks


class RolloutSyncLock:
  """A lock object that allows many simultaneous rollouts or one exclusive weight sync.

  Sync preference: Once a weight sync requests the lock, new rollouts will be
  blocked until the sync has acquired and released the lock.
  """

  def __init__(self):
    self._mutex = threading.Lock()
    self._can_rollout = threading.Condition(self._mutex)
    self._can_weight_sync = threading.Condition(self._mutex)
    self._rollouts = 0
    # Number of active weight syncs. This should only be 0 or 1.
    self._weight_syncs = 0
    self._weight_syncs_waiting = 0
    self._async_rollout_waiters: list[
        tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]
    ] = []

  @staticmethod
  def _resolve_waiter(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
      waiter.set_result(None)

  def _notify_waiters_locked(
      self,
  ) -> list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]]:
    """Notifies waiting threads and pops async waiters under `self._mutex`.

    Returns:
      Async rollout waiters to wake after releasing `self._mutex`.
    """
    if self._weight_syncs > 0:
      return []
    if self._weight_syncs_waiting > 0:
      self._can_weight_sync.notify()
      return []
    self._can_rollout.notify_all()
    waiters = self._async_rollout_waiters
    self._async_rollout_waiters = []
    return waiters

  def _wake_async_rollout_waiters(
      self,
      waiters_to_wake: list[
          tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]
      ],
  ) -> None:
    """Wakes pending async rollout waiters outside `self._mutex`."""
    first_error: Optional[RuntimeError] = None
    for loop, waiter in waiters_to_wake:
      try:
        loop.call_soon_threadsafe(self._resolve_waiter, waiter)
      except RuntimeError as exc:
        # Closed loops raise RuntimeError on call_soon_threadsafe; ignore only
        # that race while still waking healthy loops before re-raising others.
        if not loop.is_closed() and first_error is None:
          first_error = exc
    if first_error is not None:
      raise first_error

  def acquire_rollout(self):
    """Acquire a rollout lock."""
    with self._mutex:
      while self._weight_syncs > 0 or self._weight_syncs_waiting > 0:
        self._can_rollout.wait()
      self._rollouts += 1

  async def acquire_rollout_async(self) -> None:
    """Acquire a rollout lock without blocking the running event loop."""
    while True:
      with self._mutex:
        if self._weight_syncs == 0 and self._weight_syncs_waiting == 0:
          self._rollouts += 1
          return
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[None] = loop.create_future()
        entry = (loop, waiter)
        self._async_rollout_waiters.append(entry)
      try:
        await waiter
      except asyncio.CancelledError:
        # Remove only on CancelledError (not GeneratorExit during GC, which
        # could run while a thread already holds the non-reentrant _mutex).
        with self._mutex:
          if entry in self._async_rollout_waiters:
            self._async_rollout_waiters.remove(entry)
        raise

  def release_rollout(self):
    """Release a rollout lock."""
    with self._mutex:
      self._rollouts -= 1
      if self._rollouts == 0 and self._weight_syncs_waiting > 0:
        self._can_weight_sync.notify()

  def acquire_weight_sync(self):
    """Acquire a weight sync lock."""
    waiters_to_wake: list[
        tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]
    ] = []
    try:
      with self._mutex:
        while self._rollouts > 0 or self._weight_syncs > 0:
          self._weight_syncs_waiting += 1
          try:
            self._can_weight_sync.wait()
          except BaseException:
            # An interrupted waiter may have consumed a notify() or been the
            # last sync blocking rollouts; hand off the wakeup before exiting.
            self._weight_syncs_waiting -= 1
            waiters_to_wake = self._notify_waiters_locked()
            raise
          self._weight_syncs_waiting -= 1
        self._weight_syncs += 1
    except BaseException:
      if waiters_to_wake:
        try:
          self._wake_async_rollout_waiters(waiters_to_wake)
        except RuntimeError:
          logging.exception(
              "Failed to wake async rollout waiters after interrupted"
              " acquire_weight_sync."
          )
      raise

  def release_weight_sync(self):
    """Release a weight sync lock."""
    with self._mutex:
      self._weight_syncs -= 1
      waiters_to_wake = self._notify_waiters_locked()
    self._wake_async_rollout_waiters(waiters_to_wake)


def get_or_create_loop():
  """Returns the current event loop or creates a new one if needed."""
  try:
    loop = asyncio.get_event_loop()
  except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
  return loop


# ---- Multi-turn token continuity -------------------------------------------
# A later turn is prompted with the ids the engine actually consumed so far,
# never with re-encoded chat text:
#
#     prompt_k = prompt_0 + sum_{i<k} (assistant_tokens_i + env_tokens_i)
#
# prompt_0 is the row rollout tokenized on the first turn (kept as
# `prompt_tokens[-prompt_length:]`); it is adopted, not re-tokenized.


def assistant_with_suffix(
    sampled_tokens, assistant_tokens, n_append: int
) -> np.ndarray:
  """Returns assistant IDs after checking the parser only appended `n_append`.

  Raises:
    ValueError: the parser changed the sampled prefix or appended a different
      number of tokens than it reported.
  """
  sampled = packing.as_token_ids(sampled_tokens)
  assistant = packing.as_token_ids(assistant_tokens)
  if assistant.size != sampled.size + n_append or not np.array_equal(
      assistant[: sampled.size], sampled
  ):
    raise ValueError("chat parser must only append tokens to the sampled ids")
  return assistant


def continuation_prompt_tokens(trajectory) -> np.ndarray:
  """Builds the later-turn prompt: owned first prompt + every recorded turn."""
  segments = [
      packing.unpad_prompt(
          trajectory.prompt_tokens, trajectory.prompt_length
      )
  ]
  for step in trajectory.steps:
    segments.append(packing.as_token_ids(step.assistant_tokens))
    if step.env_tokens is not None:
      segments.append(packing.as_token_ids(step.env_tokens))
  return np.concatenate(segments)
