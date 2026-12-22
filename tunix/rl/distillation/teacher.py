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
from collections.abc import Awaitable, Callable, Mapping, Sequence
import dataclasses
import http.client
import math
from typing import Protocol
import urllib.parse

from absl import logging
import numpy as np
from tunix.rl.common import datatypes

# Scores unbatched, unpacked trajectories under a frozen teacher: returns one
# fp32 logprob vector per payload, aligned to its completion tokens.
TeacherScorer = Callable[
    [Sequence[datatypes.RLTrainerPayload]], Awaitable[Sequence[np.ndarray]]
]

# A request that fails transiently is sent at most `_MAX_ATTEMPTS` times, and
# the wait before each retry doubles from `_RETRY_BACKOFF_SECONDS`.
_MAX_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 1.0
_MAX_ERROR_BODY_BYTES = 512
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024  # 64 MiB
_READ_CHUNK_BYTES = 64 * 1024  # 64 KiB


class _TransientError(RuntimeError):
  """A teacher request failure that a retry may not hit again."""


class VocabTokenizer(Protocol):
  """The tokenizer surface used to check that token IDs mean the same text."""

  def get_vocab(self) -> Mapping[str, int]:
    ...


@dataclasses.dataclass(frozen=True, kw_only=True)
class TeacherCodec:
  """Wire-format adapter for a frozen HTTP teacher serving engine."""

  name: str
  normalize_path: Callable[[str], str]
  encode_request: Callable[[list[int]], bytes]
  decode_response: Callable[[bytes], tuple[list[int], Sequence[object]]]


def _extract_completion_logps(
    echoed: Sequence[int],
    logprobs: Sequence[object],
    tokens: list[int],
    active: np.ndarray,
) -> np.ndarray:
  """Verifies echoed token IDs and extracts completion logprobs in fp32.

  Every echoed token must match the token that was sent, so a shifted or
  truncated response fails instead of training on misaligned scores.

  Args:
    echoed: Token IDs echoed by the teacher server for the scored sequence.
    logprobs: Per-token logprobs aligned with `echoed`.
    tokens: The prompt + completion token IDs that were scored.
    active: Boolean loss mask over the completion tokens.

  Returns:
    Completion-aligned fp32 logprobs, zero where `active` is false.
  """
  if len(logprobs) != len(echoed):
    raise ValueError(
        "Malformed teacher logprob response:"
        f" {len(echoed)} echoed tokens but {len(logprobs)} logprobs."
    )
  if list(echoed) != tokens:
    mismatch = next(
        (i for i, pair in enumerate(zip(echoed, tokens)) if pair[0] != pair[1]),
        min(len(echoed), len(tokens)),
    )
    raise ValueError(
        f"Teacher token IDs do not match the scored tokens: sent {len(tokens)},"
        f" echoed {len(echoed)}, first mismatch at index {mismatch}."
    )
  first = len(tokens) - active.size
  selected: list[float] = []
  for idx in np.flatnonzero(active):
    lp = logprobs[first + int(idx)]
    if isinstance(lp, bool) or not isinstance(lp, (int, float)):
      raise ValueError("Malformed teacher logprob response.")
    selected.append(float(lp))
  result = np.zeros(active.shape, dtype=np.float32)
  result[active] = selected
  if not np.all(np.isfinite(result)):
    raise ValueError("Teacher completion logprobs must be finite in fp32.")
  return result


def validate_teacher_url(teacher_url: str) -> urllib.parse.SplitResult:
  """Parses the URL of an HTTP teacher server.

  Error messages and tracebacks never quote the URL.

  Args:
    teacher_url: The server URL.

  Returns:
    The parsed URL.

  Raises:
    ValueError: If the URL is not an absolute HTTP(S) URL, or if it embeds a
      username, password, query string, or fragment: teacher requests carry no
      credentials, and the URL is logged.
  """
  if any(
      ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in teacher_url
  ):
    raise ValueError("teacher_url is not a valid URL.")
  try:
    parsed = urllib.parse.urlsplit(teacher_url)
    _ = parsed.port  # Raises ValueError for a malformed port.
  except ValueError:
    # urlsplit() errors can quote the URL, so the cause is dropped.
    raise ValueError("teacher_url is not a valid URL.") from None
  if parsed.scheme not in ("http", "https") or not parsed.hostname:
    raise ValueError("teacher_url must be an absolute HTTP or HTTPS URL.")
  if parsed.username is not None or parsed.password is not None:
    raise ValueError("teacher_url must not embed credentials.")
  if (
      parsed.query
      or parsed.fragment
      or "?" in teacher_url
      or "#" in teacher_url
  ):
    raise ValueError("teacher_url must not include a query string or fragment.")
  return parsed


class TeacherScorerClient:
  """Scores OPD tokens with a frozen remote HTTP teacher server.

  OPD needs the teacher's logprob of every token the student already sampled.
  Engine-specific wire formatting is supplied via `codec`, while this client
  owns URL and tokenizer validation, concurrency bounds, response-size limits,
  retries, and token-ID alignment verification. The rest of the RL stack
  depends only on the `TeacherScorer` callable.

  The student's token IDs are sent unchanged (no detokenization or
  retokenization), so both tokenizers must assign the same IDs. IDs that the
  tokenizers do not define are sent as well: a model's output layer can be
  larger than its tokenizer's vocabulary, and the teacher server decides
  whether an ID is valid.

  At most `max_concurrency` requests are in flight, and `timeout_seconds`
  bounds each socket operation of a request. A request that times out, hits a
  connection error, or gets HTTP 429 or 5xx is retried with exponential
  backoff; any other failure, and a malformed or misaligned response, raises
  at once.
  """

  def __init__(
      self,
      teacher_url: str,
      *,
      codec: TeacherCodec,
      student_tokenizer: VocabTokenizer,
      teacher_tokenizer: VocabTokenizer,
      timeout_seconds: float = 60.0,
      max_concurrency: int = 8,
  ):
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
      raise ValueError("timeout_seconds must be finite and positive.")
    if max_concurrency <= 0:
      raise ValueError("max_concurrency must be positive.")
    parsed = validate_teacher_url(teacher_url)
    host = parsed.hostname
    assert host  # Guaranteed by `validate_teacher_url`.
    path = codec.normalize_path(parsed.path)
    self.codec = codec
    self.teacher_url = urllib.parse.urlunsplit(
        parsed._replace(path=path, query="", fragment="")
    )
    self._connection_cls: type[http.client.HTTPConnection] = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    self._host = host
    self._port = (
        parsed.port
        if parsed.port is not None
        else self._connection_cls.default_port
    )
    self._path = path

    if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
      raise ValueError(
          "Student and teacher tokenizers differ; OPD requires the same token"
          " IDs."
      )
    self._timeout_seconds = float(timeout_seconds)
    self._max_concurrency = max_concurrency
    # An asyncio.Semaphore binds to the event loop that first waits on it, and
    # each `StandardRLProgram.run()` call starts a new loop, so the semaphore
    # that caps in-flight requests is kept per loop and pruned as loops close.
    self._semaphores: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}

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
      if response.status != 200:
        return response.status, response.read(_MAX_ERROR_BODY_BYTES)
      if response.length is not None and response.length > _MAX_RESPONSE_BYTES:
        raise ValueError(
            f"Teacher response exceeded {_MAX_RESPONSE_BYTES} bytes."
        )
      chunks: list[bytes] = []
      total = 0
      while True:
        chunk = response.read(
            min(_READ_CHUNK_BYTES, _MAX_RESPONSE_BYTES + 1 - total)
        )
        if not chunk:
          break
        total += len(chunk)
        if total > _MAX_RESPONSE_BYTES:
          raise ValueError(
              f"Teacher response exceeded {_MAX_RESPONSE_BYTES} bytes."
          )
        chunks.append(chunk)
      if response.length:
        raise http.client.IncompleteRead(b"".join(chunks), response.length)
      return response.status, b"".join(chunks)
    finally:
      conn.close()

  def _semaphore(self) -> asyncio.Semaphore:
    """Returns the running event loop's request semaphore."""
    loop = asyncio.get_running_loop()
    if loop not in self._semaphores:
      self._semaphores = {
          k: v for k, v in self._semaphores.items() if not k.is_closed()
      }
      self._semaphores[loop] = asyncio.Semaphore(self._max_concurrency)
    return self._semaphores[loop]

  async def _request(self, body: bytes) -> bytes:
    """Sends one request; returns the body of a 200 response."""
    # TODO(haoyugao): Abort the connection when this call is cancelled and keep
    # the request's semaphore permit until the worker thread exits. Today the
    # thread stays on the socket until the teacher answers or
    # `timeout_seconds` expires.
    try:
      status, raw = await asyncio.to_thread(self._post, body)
    except (OSError, http.client.HTTPException) as exc:
      raise _TransientError(
          f"Teacher scoring request to {self.teacher_url} failed: {exc!r}"
      ) from exc
    if status == 200:
      return raw
    raw_detail = raw[:_MAX_ERROR_BODY_BYTES].decode("utf-8", errors="replace")
    detail = " ".join(
        "".join(
            " " if ord(ch) < 0x20 or ord(ch) == 0x7F else ch
            for ch in raw_detail
        ).split()
    )
    suffix = f": {detail}" if detail else ""
    error_cls = (
        _TransientError if status == 429 or status >= 500 else RuntimeError
    )
    raise error_cls(
        f"Teacher scoring failed with HTTP status {status}{suffix}"
        f" (teacher {self.teacher_url})."
    )

  def _prepare_row(
      self, payload: datatypes.RLTrainerPayload
  ) -> tuple[list[int], np.ndarray]:
    """Validates one unbatched payload and returns `(tokens, active_mask)`."""
    prompt_ids = np.asarray(payload.prompt_ids)
    completion_ids = np.asarray(payload.completion_ids)
    completion_mask = np.asarray(payload.completion_mask)
    if (
        prompt_ids.ndim != 1
        or completion_ids.ndim != 1
        or completion_mask.ndim != 1
    ):
      raise ValueError(
          "OPD teacher scoring requires 1D unbatched prompt_ids,"
          " completion_ids, and completion_mask."
      )
    if completion_ids.shape != completion_mask.shape:
      raise ValueError(
          "Payload completion_ids and completion_mask shapes differ:"
          f" {completion_ids.shape} != {completion_mask.shape}."
      )
    for name, arr in (
        ("prompt_ids", prompt_ids),
        ("completion_ids", completion_ids),
    ):
      if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"OPD teacher scoring requires integer {name}, got dtype"
            f" {arr.dtype}."
        )
    active = completion_mask > 0
    tokens: list[int] = []
    if np.any(active):
      tokens = [int(tok) for tok in prompt_ids.tolist()] + [
          int(tok) for tok in completion_ids.tolist()
      ]
    return tokens, active

  async def _score_tokens(self, tokens: list[int]) -> bytes:
    """Posts one prompt + completion sequence with bounded transient retries."""
    body = self.codec.encode_request(tokens)
    attempt = 1
    while True:
      try:
        return await self._request(body)
      except _TransientError as exc:
        if attempt == _MAX_ATTEMPTS:
          raise
        delay = _RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1)
        logging.warning(
            "Teacher scoring attempt %d of %d failed, retrying in %.1fs: %s",
            attempt,
            _MAX_ATTEMPTS,
            delay,
            exc,
        )
        await asyncio.sleep(delay)
        attempt += 1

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

    Raises:
      ValueError: If a payload or a teacher response is malformed or
        misaligned.
      RuntimeError: If a request gets a non-retryable HTTP status or still
        fails after the retries.
    """
    rows = [self._prepare_row(payload) for payload in payloads]
    if not rows:
      return []
    failed = False

    async def _run_row(tokens: list[int], active: np.ndarray) -> np.ndarray:
      nonlocal failed
      if not tokens:
        return np.zeros(active.shape, dtype=np.float32)
      async with self._semaphore():
        if failed:
          raise asyncio.CancelledError
        try:
          raw = await self._score_tokens(tokens)
        except Exception:
          failed = True
          raise
      try:
        echoed, raw_logprobs = self.codec.decode_response(raw)
        return _extract_completion_logps(echoed, raw_logprobs, tokens, active)
      except Exception:
        failed = True
        raise

    try:
      async with asyncio.TaskGroup() as group:
        tasks = [
            group.create_task(_run_row(tokens, active))
            for tokens, active in rows
        ]
    except ExceptionGroup as eg:
      exc = eg.exceptions[0]
      raise exc from exc.__cause__
    return [task.result() for task in tasks]
