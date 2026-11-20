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

"""Asynchronous teacher scoring on the student's original token sequence."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
import http.client
import json
import math
from typing import Protocol
import urllib.parse

import numpy as np
from tunix.dist_rl.common import datatypes

# Scores unbatched, unpacked trajectories under a frozen teacher: returns one
# fp32 logprob vector per payload, aligned to its completion tokens.
TeacherScorer = Callable[
    [Sequence[datatypes.RLTrainerPayload]], Awaitable[Sequence[np.ndarray]]
]


class Tokenizer(Protocol):
  """The tokenizer surface used to check that token IDs mean the same text."""

  @property
  def all_special_ids(self) -> list[int]:
    ...

  def get_vocab(self) -> dict[str, int]:
    ...


def _completion_logps(
    raw: bytes, tokens: list[int], active: np.ndarray
) -> np.ndarray:
  """Extracts completion logprobs from an SGLang `/generate` response.

  `meta_info.input_token_logprobs` holds one `[logprob, token_id, ...]` row per
  input token. Every row must echo the token that was sent, so a shifted or
  truncated response fails instead of training on misaligned scores.

  Args:
    raw: JSON response body.
    tokens: The prompt + completion token IDs that were scored.
    active: Boolean loss mask over the completion tokens.

  Returns:
    Completion-aligned fp32 logprobs, zero where `active` is false.
  """
  result = np.zeros(active.shape, dtype=np.float32)
  try:
    rows = json.loads(raw)["meta_info"]["input_token_logprobs"]
    echoed = [row[1] for row in rows]
  except (KeyError, IndexError, TypeError, ValueError) as exc:
    raise ValueError("Malformed teacher logprob response.") from exc
  if echoed != tokens:
    raise ValueError("Teacher token IDs do not match the scored tokens.")
  first = len(tokens) - active.size
  try:
    result[active] = [rows[first + i][0] for i in np.flatnonzero(active)]
  except (IndexError, TypeError, ValueError) as exc:
    raise ValueError("Malformed teacher logprob response.") from exc
  if not np.all(np.isfinite(result)):
    raise ValueError("Teacher completion logprobs must be finite in fp32.")
  return result


class SGLangTeacherScorer:
  """Scores OPD tokens with a frozen teacher behind SGLang's `/generate`.

  The student's token IDs are sent unchanged (no detokenization or
  retokenization), so both tokenizers must assign the same IDs. Accepts a
  server base URL or a complete `/generate` URL.
  """

  def __init__(
      self,
      teacher_url: str,
      *,
      student_tokenizer: Tokenizer,
      teacher_tokenizer: Tokenizer,
      timeout_seconds: float = 60.0,
      max_concurrency: int = 8,
  ):
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
      raise ValueError("timeout_seconds must be finite and positive.")
    if max_concurrency <= 0:
      raise ValueError("max_concurrency must be positive.")
    parsed = urllib.parse.urlsplit(teacher_url)
    host = parsed.hostname
    if parsed.scheme not in ("http", "https") or not host:
      raise ValueError("teacher_url must be an absolute HTTP or HTTPS URL.")
    path = parsed.path.rstrip("/")
    if not path.endswith("/generate"):
      path += "/generate"
    self.teacher_url = urllib.parse.urlunsplit(parsed._replace(path=path))
    self._connection_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    self._host = host
    self._port = parsed.port  # Raises ValueError for a malformed port.
    self._path = path + (f"?{parsed.query}" if parsed.query else "")

    vocab = student_tokenizer.get_vocab()
    if (
        vocab != teacher_tokenizer.get_vocab()
        or student_tokenizer.all_special_ids
        != teacher_tokenizer.all_special_ids
    ):
      raise ValueError(
          "Student and teacher tokenizers differ; OPD requires the same token"
          " IDs and special tokens."
      )
    self._token_ids = frozenset(vocab.values())
    self._timeout_seconds = float(timeout_seconds)
    self._semaphore = asyncio.Semaphore(max_concurrency)

  def _post(self, body: bytes) -> tuple[int, bytes]:
    """Sends one blocking POST to the teacher; returns `(status, body)`."""
    conn = self._connection_cls(
        self._host, self._port, timeout=self._timeout_seconds
    )
    try:
      conn.request(
          "POST", self._path, body, {"Content-Type": "application/json"}
      )
      response = conn.getresponse()
      return response.status, response.read()
    finally:
      conn.close()

  async def _score_tokens(
      self, tokens: list[int], active: np.ndarray
  ) -> np.ndarray:
    """Scores one prompt + completion sequence against the teacher server."""
    if not tokens:
      return np.zeros(active.shape, dtype=np.float32)
    body = json.dumps({
        "input_ids": tokens,
        "sampling_params": {"temperature": 1.0, "max_new_tokens": 0},
        "return_logprob": True,
        "logprob_start_len": 0,
    }).encode("utf-8")
    try:
      # The deadline includes time spent waiting for a request slot.
      async with asyncio.timeout(self._timeout_seconds):
        async with self._semaphore:
          status, raw = await asyncio.to_thread(self._post, body)
    except (OSError, http.client.HTTPException) as exc:
      raise RuntimeError(f"Teacher scoring request failed: {exc!r}") from exc
    if status != 200:
      raise RuntimeError(f"Teacher scoring failed with HTTP status {status}.")
    return _completion_logps(raw, tokens, active)

  async def score(
      self, payloads: Sequence[datatypes.RLTrainerPayload]
  ) -> Sequence[np.ndarray]:
    """Scores unbatched, unpacked rows; see `TeacherScorer`.

    Rows without loss-bearing tokens (e.g. failed rollouts with placeholder
    IDs) are not sent to the teacher and score zero.

    Args:
      payloads: One unpadded trajectory per payload.

    Returns:
      One completion-aligned fp32 logprob vector per payload.
    """
    rows = []  # All rows are checked before the first request starts.
    for payload in payloads:
      active = np.asarray(payload.completion_mask) > 0
      tokens = []
      if np.any(active):
        tokens = np.concatenate(
            [payload.prompt_ids, payload.completion_ids]
        ).tolist()
        if not self._token_ids.issuperset(tokens):
          raise ValueError(
              "Payload has token IDs outside the tokenizer vocabulary."
          )
      rows.append((tokens, active))
    return await asyncio.gather(*(self._score_tokens(*row) for row in rows))
