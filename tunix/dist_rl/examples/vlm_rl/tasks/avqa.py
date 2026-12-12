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

"""AVQA Audio RL task loader and GPQA multiple-choice grader matching Miles."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import dataclasses
import json
from pathlib import Path
import re
import string
from typing import Any
import wave

import numpy as np

DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:8])

# Thinking-block extractors supporting both `<think>...</think>` (Qwen / Miles)
# and Gemma 4 `<|channel>thought\n...<channel|>` reasoning tags.
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_GEMMA4_CHANNEL_CLOSE = re.compile(r"<channel\|>")

_LETTER = r"\(?([A-Z])\)?(?![A-Za-z0-9])"
_FILLER = r"(?:(?!(?:not|never|no)\b)[a-z]+\s+)?"
_LETTER_PATTERNS = (
    r"(?i:final\s*(?:answer|option))\b\s*(?i:is)?\s*[:\-]?\s*"
    + _FILLER
    + _LETTER,
    r"(?i:answer|option|choice)\b\s*(?i:is)?\s*[:\-]?\s*"
    + _FILLER
    + _LETTER,
    r"\b([A-Z])\)?\s*(?i:is\s*(?:the\s*)?correct)",
)
_LEADING_LABEL = r"\s*\(?([A-Z])(?:[.:]|\))\s+(?!\(?[A-Z](?:[.:)\s]|$))\S.*"
_TRAILING_LETTER = r"(?:^|[^\w(])\(?([A-Z])\)?[.!]?\s*$"
_NOT_COMMITTED_TAIL = (
    r"(?:\b[A-Z]\)?\s*(?:[,./;]|\bor\b|\band\b)?|(?i:\b(?:not|never|no)))\s*\(?$"
)


@dataclasses.dataclass(frozen=True)
class AudioTask:
  task_id: str
  prompt: str
  label: str
  audio_paths: tuple[Path, ...]
  choices: tuple[str, ...] = ()
  metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


def extract_visible_answer(response: str) -> str:
  """Strips reasoning blocks so letters inside thinking are never graded."""
  if not response:
    return ""
  for pattern in (_GEMMA4_CHANNEL_CLOSE, _THINK_CLOSE):
    matches = list(pattern.finditer(response))
    if matches:
      return response[matches[-1].end() :].strip()
  return response


def _normalize_text(text: str) -> str:
  return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _unwrap_markup(text: str) -> str:
  previous = None
  while previous != text:
    previous = text
    text = re.sub(
        r"\\(?:boxed|text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", text
    )
  return re.sub(r"\\[()\[\]]|[*_`$]", "", text)


def _extract_letter(
    response: str, valid_letters: Iterable[str]
) -> str | None:
  if not response:
    return None
  text = _unwrap_markup(extract_visible_answer(response)).strip()
  valid = {letter.upper() for letter in valid_letters}
  for pattern in _LETTER_PATTERNS:
    match = re.search(pattern, text)
    if match and match.group(1) in valid:
      return match.group(1)
  last_line = text.splitlines()[-1] if text else ""
  match = re.search(_TRAILING_LETTER, last_line)
  if (
      match
      and match.group(1) in valid
      and not re.search(_NOT_COMMITTED_TAIL, last_line[: match.start(1)])
  ):
    return match.group(1)
  match = re.fullmatch(_LEADING_LABEL, text) if "\n" not in text else None
  if match and match.group(1) in valid:
    return match.group(1)
  return None


def _unique_choice_letter(
    response: str, choices: list[str], valid_letters: list[str]
) -> str | None:
  remaining = f" {_normalize_text(extract_visible_answer(response))} "
  targets = [
      (f" {_normalize_text(str(choice))} ", letter)
      for letter, choice in zip(valid_letters, choices, strict=False)
  ]
  matched = []
  for target, letter in sorted(
      targets, key=lambda item: len(item[0]), reverse=True
  ):
    if target.strip() and target in remaining:
      matched.append(letter)
      remaining = remaining.replace(target, " | ")
  return matched[0] if len(matched) == 1 else None


def avqa_reward(
    response: str, label: Any, metadata: Mapping[str, Any] | None = None
) -> float:
  """GPQA-style multiple-choice reward after stripping reasoning blocks."""
  if response is None:
    return 0.0
  meta = dict(metadata) if metadata else {}
  choices = meta.get("choices")
  if isinstance(choices, Mapping):
    choices = list(choices.values())
  elif choices is not None:
    choices = list(choices)

  valid_letters = meta.get("valid_letters")
  if valid_letters:
    valid_letters = [str(letter).upper() for letter in valid_letters]
  elif choices:
    valid_letters = list(string.ascii_uppercase[: len(choices)])
  else:
    valid_letters = DEFAULT_VALID_LETTERS

  correct_letter = meta.get("correct_letter")
  if isinstance(correct_letter, str):
    correct_letter = correct_letter.strip().upper()
  else:
    correct_letter = None

  label_text = None
  if isinstance(label, str):
    label_text = label.strip()
    if (
        len(label_text) == 1
        and label_text.upper() in valid_letters
        and not correct_letter
    ):
      correct_letter = label_text.upper()
  elif isinstance(label, (int, float)):
    idx = int(label)
    if 0 <= idx < len(valid_letters):
      correct_letter = valid_letters[idx]

  if not correct_letter and choices and label_text:
    normalized_label = _normalize_text(label_text)
    for idx, choice in enumerate(choices):
      if _normalize_text(str(choice)) == normalized_label:
        correct_letter = valid_letters[idx]
        meta.setdefault("correct_answer", choice)
        break

  extracted = _extract_letter(response, valid_letters)
  if extracted and correct_letter:
    return 1.0 if extracted == correct_letter else 0.0

  if correct_letter and choices:
    return (
        1.0
        if _unique_choice_letter(response, choices, valid_letters)
        == correct_letter
        else 0.0
    )

  candidate_answers = [
      str(meta[key])
      for key in ("correct_answer", "answer_text")
      if meta.get(key)
  ]
  if label_text and not correct_letter:
    candidate_answers.append(label_text)

  normalized_targets = {
      _normalize_text(text)
      for text in candidate_answers
      if text.strip().upper() not in valid_letters
  }
  normalized_response = f" {_normalize_text(extract_visible_answer(response))} "
  for target in normalized_targets:
    if target and f" {target} " in normalized_response:
      return 1.0

  if extracted and not correct_letter and label_text:
    return 1.0 if extracted == label_text.strip().upper() else 0.0
  return 0.0


def load_wav_16khz_mono(
    path: str | Path, *, target_sr: int = 16000
) -> np.ndarray:
  """Loads a PCM WAV clip as a 1D float32 waveform in `[-1.0, 1.0]`."""
  with wave.open(str(path), "rb") as wf:
    channels = wf.getnchannels()
    sampwidth = wf.getsampwidth()
    sr = wf.getframerate()
    frames = wf.readframes(wf.getnframes())
  if sampwidth == 2:
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
  elif sampwidth == 4:
    pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
  elif sampwidth == 1:
    pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
  else:
    raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes.")
  if channels > 1:
    pcm = pcm.reshape(-1, channels).mean(axis=1)
  if sr != target_sr and pcm.size > 0:
    new_len = max(1, int(round(pcm.size * target_sr / sr)))
    xp = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
    x = np.linspace(0.0, 1.0, new_len, endpoint=False)
    pcm = np.interp(x, xp, pcm).astype(np.float32)
  return pcm


def load_avqa_jsonl(
    path: str | Path, *, limit: int | None = None
) -> list[AudioTask]:
  """Loads Miles' `avqa_audio/{train,avqa_heldout}.jsonl` format."""
  p = Path(path).resolve()
  tasks: list[AudioTask] = []
  with p.open(encoding="utf-8") as handle:
    for idx, line in enumerate(handle):
      if limit is not None and len(tasks) >= limit:
        break
      line = line.strip()
      if not line:
        continue
      row = json.loads(line)
      raw_prompt = row.get("prompt", "")
      if isinstance(raw_prompt, list):
        parts = []
        audio_paths: list[Path] = []
        for msg in raw_prompt:
          content = msg.get("content", "")
          if isinstance(content, str):
            parts.append(content)
          elif isinstance(content, list):
            for item in content:
              if item.get("type") == "text":
                parts.append(str(item.get("text", "")))
              elif item.get("type") in ("audio", "audio_url", "input_audio"):
                uri = (
                    item.get("audio")
                    or item.get("path")
                    or (item.get("audio_url") or {}).get("url")
                )
                if uri:
                  audio_paths.append(
                      Path(uri) if Path(uri).is_absolute() else p.parent / uri
                  )
                parts.append("<audio>")
        prompt_text = "\n".join(parts)
      else:
        prompt_text = str(raw_prompt)
        raw_audios = row.get("audios") or row.get("audio") or []
        if isinstance(raw_audios, str):
          raw_audios = [raw_audios]
        audio_paths = [
            Path(a) if Path(a).is_absolute() else p.parent / a
            for a in raw_audios
        ]
      meta = dict(row.get("metadata") or {})
      choices = tuple(str(c) for c in (meta.get("choices") or ()))
      tasks.append(
          AudioTask(
              task_id=f"avqa:{idx}",
              prompt=prompt_text,
              label=str(row["label"]),
              audio_paths=tuple(audio_paths),
              choices=choices,
              metadata=meta,
          )
      )
  return tasks
