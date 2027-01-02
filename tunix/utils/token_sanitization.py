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

"""Safety utilities for RL agents."""

import functools
import re
from typing import Iterable

_CONTROL_TOKENS = [
    '<start_of_turn>',
    '<end_of_turn>',
    '<bos>',
    '<eos>',
    '<|begin_of_text|>',
    '<|end_of_text|>',
    '<|start_header_id|>',
    '<|end_header_id|>',
    '<|eot_id|>',
    '<|im_start|>',
    '<|im_end|>',
]

_CONTROL_TOKENS_RE = re.compile('|'.join(map(re.escape, _CONTROL_TOKENS)))


@functools.lru_cache(maxsize=128)
def _compile_control_tokens_regex(
    extra_tokens: frozenset[str],
    include_default: bool,
) -> re.Pattern[str] | None:
  """Compiles and caches a regex matching the requested control tokens."""
  all_tokens = set(extra_tokens)
  if include_default:
    all_tokens.update(_CONTROL_TOKENS)
  if not all_tokens:
    return None
  return re.compile('|'.join(map(re.escape, sorted(all_tokens))))


def sanitize_control_tokens(
    content: str | bytes,
    extra_tokens: Iterable[str] | None = None,
    include_default: bool = True,
) -> str:
  """Sanitize control tokens from the content.

  Args:
    content: The content to sanitize.
    extra_tokens: Additional tokens to sanitize.
    include_default: Whether to include the default control tokens.

  Returns:
    The sanitized content.
  """
  if isinstance(content, (bytes, bytearray)):
    content = content.decode('utf-8', errors='replace')
  elif isinstance(content, memoryview):
    content = content.tobytes().decode('utf-8', errors='replace')
  elif not isinstance(content, str):
    if hasattr(content, 'decode'):
      try:
        content = content.decode('utf-8', errors='replace')
      except Exception:  # pylint: disable=broad-except
        content = str(content)
    elif content is not None:
      content = str(content)

  if not content:
    return content

  if include_default and not extra_tokens:
    regex = _CONTROL_TOKENS_RE
  else:
    extra_key = (
        frozenset(t for t in extra_tokens if t)
        if extra_tokens
        else frozenset()
    )
    regex = _compile_control_tokens_regex(extra_key, include_default)
    if regex is None:
      return content

  # Strip known model control tokens to prevent prompt injection.
  # We use a loop to handle cases where tokens are nested to bypass sanitization.
  sanitized = content
  while True:
    new_content = regex.sub('', sanitized)
    if new_content == sanitized:
      break
    sanitized = new_content
  return sanitized
