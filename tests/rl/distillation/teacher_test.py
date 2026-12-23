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

"""Protocol, alignment, retry, and concurrency tests for TeacherScorerClient."""

import asyncio
import dataclasses
import http.client
import http.server
import json
import threading
import time
import traceback
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.rl.common import datatypes
from tunix.rl.distillation import teacher


def _fake_normalize_path(path: str) -> str:
  stripped = path.rstrip("/")
  return stripped if stripped.endswith("/score") else stripped + "/score"


def _fake_decode_response(raw: bytes) -> tuple[list[int], list[object]]:
  try:
    parsed = json.loads(raw)
    echoed, logprobs = parsed["echoed"], parsed["logprobs"]
    if not isinstance(echoed, list) or not isinstance(logprobs, list):
      raise TypeError("echoed and logprobs must be lists.")
  except (KeyError, TypeError, ValueError) as exc:
    raise ValueError("Malformed teacher logprob response.") from exc
  return echoed, logprobs


_FAKE_CODEC = teacher.TeacherCodec(
    name="fake",
    normalize_path=_fake_normalize_path,
    encode_request=lambda tokens: json.dumps({"tokens": tokens}).encode(),
    decode_response=_fake_decode_response,
)


class _Tokenizer:

  def __init__(self, vocab=None):
    self.vocab = vocab or {f"t{i}": i for i in range(64)}

  def get_vocab(self):
    return dict(self.vocab)


def _scorer(url="http://localhost:8000", codec=_FAKE_CODEC, **kwargs):
  kwargs.setdefault("student_tokenizer", _Tokenizer())
  kwargs.setdefault("teacher_tokenizer", _Tokenizer())
  return teacher.TeacherScorerClient(url, codec=codec, **kwargs)


def _payload(prompt=(1, 4), completion=(5, 6), mask=None):
  return datatypes.RLTrainerPayload(
      prompt_ids=np.asarray(prompt, dtype=np.int32),
      prompt_mask=np.ones(len(prompt), dtype=np.float32),
      completion_ids=np.asarray(completion, dtype=np.int32),
      completion_mask=(
          np.ones(len(completion), dtype=np.float32)
          if mask is None
          else np.asarray(mask, dtype=np.float32)
      ),
      advantages=np.zeros(len(completion), dtype=np.float32),
  )


def _fake_response(token_ids, *, echoed=None, logprobs=None):
  return {
      "echoed": list(token_ids) if echoed is None else echoed,
      "logprobs": (
          [None if i == 0 else -tok / 10 for i, tok in enumerate(token_ids)]
          if logprobs is None
          else logprobs
      ),
  }


class _Server(http.server.ThreadingHTTPServer):
  daemon_threads = True

  def __init__(self):
    super().__init__(("127.0.0.1", 0), _Handler)
    self.lock = threading.Lock()
    self.requests = []
    self.active = 0
    self.peak = 0
    self.delay = 0.0
    self.unblock = threading.Event()
    self.unblock.set()
    # Outcomes of the first requests: an HTTP status, or None to drop the
    # connection mid-body. Later requests return 200.
    self.outcomes = []
    self.send_content_length = True
    self.advertised_content_length = None
    self.respond = lambda body: _fake_response(body["tokens"])


class _Handler(http.server.BaseHTTPRequestHandler):

  def log_message(self, *args):
    del args

  def do_POST(self):  # pylint: disable=invalid-name
    server = self.server
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    with server.lock:
      server.requests.append((self.path, body))
      status = server.outcomes.pop(0) if server.outcomes else 200
      server.active += 1
      server.peak = max(server.peak, server.active)
    if server.delay:
      time.sleep(server.delay)
    server.unblock.wait()
    with server.lock:
      server.active -= 1
    if status is None:
      self.send_response(200)
      self.send_header("Content-Length", "64")
      self.end_headers()
      self.wfile.write(b"{")
      return
    try:
      out = server.respond(body)
      content = out if isinstance(out, bytes) else json.dumps(out).encode()
      self.send_response(status)
      self.send_header("Content-Type", "application/json")
      if server.advertised_content_length is not None:
        self.send_header(
            "Content-Length", str(server.advertised_content_length)
        )
      elif server.send_content_length:
        self.send_header("Content-Length", str(len(content)))
      self.end_headers()
      self.wfile.write(content)
    except (BrokenPipeError, ConnectionResetError):
      pass


class TeacherScorerConfigTest(parameterized.TestCase):

  def test_url_normalization(self):
    self.assertEqual(
        _scorer("http://localhost:8000/").teacher_url,
        "http://localhost:8000/score",
    )
    https = _scorer("https://teacher.example:443/prefix")
    self.assertEqual(
        https.teacher_url, "https://teacher.example:443/prefix/score"
    )
    self.assertIs(https._connection_cls, http.client.HTTPSConnection)
    ipv6 = _scorer("http://[::1]")
    self.assertEqual(ipv6.teacher_url, "http://[::1]/score")
    self.assertEqual((ipv6._host, ipv6._port), ("::1", 80))

  @parameterized.named_parameters(
      ("non_http_scheme", {"url": "ftp://localhost:8000"}, "HTTP or HTTPS"),
      ("malformed_port", {"url": "http://localhost:abc"}, "not a valid URL"),
      ("newline", {"url": "http://localhost:8000\n"}, "not a valid URL"),
      (
          "embedded_credentials",
          {"url": "http://user:secret@localhost:8000"},
          "must not embed credentials",
      ),
      (
          "query_string",
          {"url": "http://localhost:8000/score?k=v"},
          "query string or fragment",
      ),
      (
          "fragment",
          {"url": "http://localhost:8000#frag"},
          "query string or fragment",
      ),
      (
          "mismatched_vocab",
          {
              "teacher_tokenizer": _Tokenizer(
                  vocab={f"t{i}": 63 - i for i in range(64)}
              )
          },
          "tokenizers differ",
      ),
      ("zero_timeout", {"timeout_seconds": 0.0}, "timeout_seconds"),
      ("zero_concurrency", {"max_concurrency": 0}, "max_concurrency"),
  )
  def test_rejects_invalid_config(self, kwargs, expected_error):
    with self.assertRaisesRegex(ValueError, expected_error):
      _scorer(**kwargs)

  @parameterized.named_parameters(
      ("credentials", "http://user:secret@localhost:8000"),
      ("query", "http://localhost:8000?token=secret"),
      # urlsplit() rejects this netloc with an error that quotes it.
      ("invalid_netloc", "http://user:secret@teacher\u2100.example"),
  )
  def test_teacher_url_errors_do_not_echo_the_url(self, url):
    with self.assertRaisesRegex(ValueError, "teacher_url") as cm:
      teacher.validate_teacher_url(url)
    self.assertNotIn(
        "secret", "".join(traceback.format_exception(cm.exception))
    )


class TeacherHttpTest(parameterized.TestCase, unittest.IsolatedAsyncioTestCase):

  async def asyncSetUp(self):
    self.server = _Server()
    self.thread = threading.Thread(
        target=lambda: self.server.serve_forever(poll_interval=0.01),
        daemon=True,
    )
    self.thread.start()
    self.base_url = f"http://127.0.0.1:{self.server.server_port}"

  async def asyncTearDown(self):
    await asyncio.to_thread(self.server.shutdown)
    self.server.server_close()
    self.thread.join(timeout=1.0)

  async def test_scores_student_tokens_and_skips_masked_rows(self):
    scorer = _scorer(f"{self.base_url}/prefix")
    results = await scorer.score([
        _payload(mask=(0, 1)),
        _payload(prompt=(), completion=(-1, -1), mask=(0, 0)),
    ])
    np.testing.assert_allclose(results[0], [0.0, -0.6])
    self.assertEqual(results[0].dtype, np.float32)
    np.testing.assert_array_equal(results[1], [0.0, 0.0])
    self.assertEqual(
        self.server.requests, [("/prefix/score", {"tokens": [1, 4, 5, 6]})]
    )

  async def test_empty_default_float_prompt_serializes_integer_ids(self):
    # `np.array([])` defaults to float64; it must not upcast token IDs.
    payload = dataclasses.replace(
        _payload(mask=(0, 1)), prompt_ids=np.array([]), prompt_mask=np.array([])
    )
    results = await _scorer(self.base_url).score([payload])
    np.testing.assert_allclose(results[0], [0.0, -0.6])
    _, body = self.server.requests[0]
    self.assertEqual(body["tokens"], [5, 6])
    self.assertTrue(
        all(
            isinstance(tok, int) and not isinstance(tok, bool)
            for tok in body["tokens"]
        )
    )

  async def test_scores_token_ids_the_tokenizer_does_not_define(self):
    # A model's output layer can be larger than its tokenizer's vocabulary
    # (e.g. Qwen3), so a student can sample IDs missing from `get_vocab()`.
    # The teacher server decides whether an ID is valid.
    payload = _payload(completion=(99, 6))
    results = await _scorer(self.base_url).score([payload])
    np.testing.assert_allclose(results[0], [-9.9, -0.6])

  @parameterized.named_parameters(
      ("mismatched_mask_shape", _payload(mask=(1,)), "shapes differ"),
      (
          "float_ids",
          dataclasses.replace(_payload(), completion_ids=np.array([5.0, 6.0])),
          "integer completion_ids",
      ),
      (
          "bool_ids",
          dataclasses.replace(_payload(), prompt_ids=np.array([True, False])),
          "integer prompt_ids",
      ),
      (
          "non_1d_ids",
          dataclasses.replace(
              _payload(), prompt_ids=np.array([[1, 4]], dtype=np.int32)
          ),
          "1D unbatched",
      ),
  )
  async def test_rejects_bad_input_before_http(self, bad, expected_error):
    with self.assertRaisesRegex(ValueError, expected_error):
      await _scorer(self.base_url).score([_payload(), bad])
    self.assertEqual(self.server.requests, [])

  @parameterized.named_parameters(
      ("malformed_json", {}, "Malformed"),
      (
          "mismatched_length",
          _fake_response([1, 4, 5, 6], logprobs=[None, -0.4, -0.5]),
          "4 echoed tokens but 3 logprobs",
      ),
      (
          "wrong_token_id",
          _fake_response([1, 4, 5, 6], echoed=[1, 4, 5, 7]),
          "sent 4, echoed 4, first mismatch at index 3",
      ),
      (
          "bool_logprob",
          _fake_response([1, 4, 5, 6], logprobs=[None, -0.4, -0.5, True]),
          "Malformed",
      ),
      (
          "fp32_overflow_logprob",
          _fake_response([1, 4, 5, 6], logprobs=[None, -0.4, -0.5, -1e308]),
          "finite",
      ),
  )
  async def test_rejects_bad_response(self, resp, expected_error):
    self.server.respond = lambda body: resp
    with self.assertRaisesRegex(ValueError, expected_error):
      await _scorer(self.base_url).score([_payload()])
    self.assertLen(self.server.requests, 1)  # Not retried.

  async def test_client_error_sanitizes_and_caps_body_without_retry(self):
    self.server.outcomes = [400]
    self.server.advertised_content_length = 2048
    self.server.respond = lambda body: b"bad\r\nreq\x1b[31m " + b"e" * 512
    with self.assertRaisesRegex(
        RuntimeError, r"HTTP status 400: bad req \[31m e+"
    ) as cm:
      await _scorer(self.base_url).score([_payload()])
    self.assertNotIn("\n", str(cm.exception))
    self.assertNotIn("\x1b", str(cm.exception))
    self.assertNotIn("e" * 512, str(cm.exception))
    # The error names the teacher: several teachers can score at once.
    self.assertIn(f"(teacher {self.base_url}/score)", str(cm.exception))
    self.assertLen(self.server.requests, 1)

  @parameterized.named_parameters(
      ("with_content_length", True),
      ("without_content_length", False),
  )
  async def test_oversized_200_response_fails_without_retry(
      self, send_content_length
  ):
    self.server.send_content_length = send_content_length
    if send_content_length:
      self.server.advertised_content_length = 64
      self.server.respond = lambda body: b""
    with (
        mock.patch.object(teacher, "_MAX_RESPONSE_BYTES", 32),
        mock.patch.object(teacher, "_READ_CHUNK_BYTES", 16),
    ):
      with self.assertRaisesRegex(ValueError, "exceeded 32 bytes"):
        await _scorer(self.base_url).score([_payload()])
    self.assertLen(self.server.requests, 1)

  async def test_reads_200_response_across_multiple_bounded_chunks(self):
    self.server.send_content_length = False
    with mock.patch.object(teacher, "_READ_CHUNK_BYTES", 16):
      results = await _scorer(self.base_url).score([_payload()])
    np.testing.assert_allclose(results[0], [-0.5, -0.6])

  @parameterized.named_parameters(
      ("http_429", 429, "HTTP status 429"),
      ("http_500", 500, "HTTP status 500"),
      ("truncated_body", None, "IncompleteRead"),
  )
  async def test_retries_transient_failure_with_backoff(
      self, outcome, expected_warning
  ):
    self.server.outcomes = [outcome, outcome]
    with (
        mock.patch.object(asyncio, "sleep", autospec=True) as sleep,
        self.assertLogs(level="WARNING") as logs,
    ):
      results = await _scorer(self.base_url).score([_payload()])
    np.testing.assert_allclose(results[0], [-0.5, -0.6])
    self.assertLen(self.server.requests, 3)
    self.assertEqual(sleep.await_args_list, [mock.call(1.0), mock.call(2.0)])
    self.assertIn(expected_warning, logs.output[0])

  async def test_retrying_row_holds_semaphore_and_fails_fast(self):
    self.server.outcomes = [500, 500]
    scorer = _scorer(self.base_url, max_concurrency=1)
    payloads = [
        _payload(completion=(5, 6)),
        _payload(completion=(7, 8)),
        _payload(completion=(9, 10)),
    ]
    with mock.patch.object(asyncio, "sleep", autospec=True):
      results = await scorer.score(payloads)
    self.assertLen(results, 3)
    self.assertEqual(
        [body["tokens"][-2:] for _, body in self.server.requests],
        [[5, 6], [5, 6], [5, 6], [7, 8], [9, 10]],
    )
    # Permanent failure cancels queued rows after _MAX_ATTEMPTS.
    self.server.requests.clear()
    self.server.outcomes = [500] * 12
    with mock.patch.object(asyncio, "sleep", autospec=True):
      with self.assertRaisesRegex(RuntimeError, "HTTP status 500"):
        await scorer.score(payloads)
    self.assertLen(self.server.requests, teacher._MAX_ATTEMPTS)

  async def test_socket_timeout_fails_after_max_attempts(self):
    self.server.unblock.clear()
    self.addCleanup(self.server.unblock.set)
    scorer = _scorer(self.base_url, timeout_seconds=0.05)
    with mock.patch.object(asyncio, "sleep", autospec=True) as sleep:
      with self.assertRaisesRegex(RuntimeError, "TimeoutError"):
        await scorer.score([_payload()])
    self.assertEqual(sleep.await_args_list, [mock.call(1.0), mock.call(2.0)])

  async def test_bounds_in_flight_requests_across_calls(self):
    self.server.delay = 0.05
    scorer = _scorer(self.base_url, max_concurrency=1)
    results = await asyncio.gather(
        scorer.score([_payload()] * 2), scorer.score([_payload()] * 2)
    )
    self.assertEqual([len(result) for result in results], [2, 2])
    self.assertEqual(self.server.peak, 1)

  def test_scorer_is_reusable_across_event_loops(self):
    scorer = _scorer(self.base_url, max_concurrency=1)
    self.assertLen(asyncio.run(scorer.score([_payload()] * 2)), 2)
    self.assertLen(asyncio.run(scorer.score([_payload()] * 2)), 2)
    self.assertLen(scorer._semaphores, 1)


if __name__ == "__main__":
  absltest.main()
