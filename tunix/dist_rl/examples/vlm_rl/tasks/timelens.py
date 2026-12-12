# Copyright 2026 Google LLC
# Parts adapted from Miles (Copyright 2025-2026 RadixArk, Inc.).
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

"""First-span temporal intersection over union as used by Miles TimeLens."""

import math
import re

_ANSWER = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)
_CLOCK = re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)\b")
_SECONDS = re.compile(r"(\d+\.?\d*)\s*(?:-|\bto\b)\s*(\d+\.?\d*)")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def _clock_seconds(value: str) -> float:
  seconds = 0.0
  for unit in value.split(":"):
    seconds = seconds * 60 + float(unit)
  return seconds


def first_span(response: str) -> tuple[float, float] | None:
  """Read the first predicted span, prioritizing the released clock format."""
  answer = _ANSWER.match(response)
  if answer is not None:
    response = answer.group(1)
  clocks = _CLOCK.findall(response)
  if len(clocks) >= 2:
    return _clock_seconds(clocks[0]), _clock_seconds(clocks[1])
  interval = _SECONDS.search(response.lower())
  if interval is not None:
    return float(interval.group(1)), float(interval.group(2))
  numbers = _NUMBER.findall(response)
  if len(numbers) >= 2:
    return float(numbers[0]), float(numbers[1])
  return None


def temporal_reward(
    response: str, span: tuple[float, float], *, truncated: bool = False
) -> float:
  """Score the first predicted span and zero truncated training responses.

  For the TimeLens evaluation metric, omit `truncated` to score regardless of
  the stopping reason, as the reference recipe does.
  """
  if truncated:
    return 0.0
  predicted = first_span(response)
  if (
      predicted is None
      or not all(map(math.isfinite, predicted))
      or predicted[0] >= predicted[1]
  ):
    return 0.0
  start, end = span
  if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
    raise ValueError("Expected a valid ground-truth time span.")
  overlap = max(0.0, min(end, predicted[1]) - max(start, predicted[0]))
  union = max(end, predicted[1]) - min(start, predicted[0])
  return overlap / union
