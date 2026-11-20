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

"""HTTP protocol, alignment, and scheduling tests for the OPD teacher scorer."""

import asyncio
import copy
import http.server
import json
import threading
import time
import unittest

from absl.testing import absltest
import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.distillation import teacher


class _Tokenizer:

  def __init__(self, vocab=None, all_special_ids=(0, 1, 2)):
    self.vocab = vocab or {f"token_{index}": index for index in range(64)}
    self.all_special_ids = list(all_special_ids)

  def get_vocab(self):
    return dict(self.vocab)


def _scorer(url="http://localhost:30000", **kwargs):
  kwargs.setdefault("student_tokenizer", _Tokenizer())
  kwargs.setdefault("teacher_tokenizer", _Tokenizer())
  return teacher.SGLangTeacherScorer(url, **kwargs)


def _payload(prompt=(1, 4), completion=(5, 6), mask=None):
  return datatypes.RLTrainerPayload(
      prompt_ids=np.asarray(prompt, dtype=np.int32),
      prompt_mask=np.ones(len(prompt), dtype=np.float32),
      completion_ids=np.asarray(completion, dtype=np.int32),
      completion_mask=np.ones(len(completion), dtype=np.float32)
      if mask is None
      else np.asarray(mask, dtype=np.float32),
      advantages=np.zeros(len(completion), dtype=np.float32),
  )


def _rows(token_ids):
  # SGLang reports no logprob for the first input token.
  return [
      [None if position == 0 else -token_id / 10, token_id, "ignored"]
      for position, token_id in enumerate(token_ids)
  ]


def _response(rows):
  return {"meta_info": {"input_token_logprobs": rows}}


class _Server(http.server.ThreadingHTTPServer):
  daemon_threads = True

  def __init__(self):
    super().__init__(("127.0.0.1", 0), _Handler)
    self.lock = threading.Lock()
    self.requests = []
    self.active = 0
    self.peak = 0
    self.delay = 0.0
    self.status = 200
    self.respond = lambda body: _response(_rows(body["input_ids"]))


class _Handler(http.server.BaseHTTPRequestHandler):

  def log_message(self, *args):
    del args

  def do_POST(self):  # pylint: disable=invalid-name
    server = self.server
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    with server.lock:
      server.requests.append((self.path, body))
      server.active += 1
      server.peak = max(server.peak, server.active)
    time.sleep(server.delay)
    # Leave before responding: the client may reuse its request slot at once.
    with server.lock:
      server.active -= 1
    try:
      content = json.dumps(server.respond(body)).encode("utf-8")
      self.send_response(server.status)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(content)))
      self.end_headers()
      self.wfile.write(content)
    except (BrokenPipeError, ConnectionResetError):
      pass


class TeacherScorerConfigTest(absltest.TestCase):

  def test_base_and_generate_urls_resolve_to_generate(self):
    for url in ("http://localhost:30000", "http://localhost:30000/generate/"):
      with self.subTest(url=url):
        self.assertEqual(
            _scorer(url).teacher_url, "http://localhost:30000/generate"
        )

  def test_rejects_different_token_semantics(self):
    swapped = {f"token_{index}": 63 - index for index in range(64)}
    for tokenizer in (
        _Tokenizer(vocab=swapped),
        _Tokenizer(all_special_ids=(0, 1, 3)),
    ):
      with self.subTest(tokenizer=tokenizer.all_special_ids):
        with self.assertRaisesRegex(ValueError, "tokenizers differ"):
          _scorer(teacher_tokenizer=tokenizer)

  def test_rejects_invalid_request_settings(self):
    for kwargs in (
        {"url": "localhost:30000"},
        {"url": "http://:30000"},
        {"url": "http://localhost:port"},
        {"timeout_seconds": 0.0},
        {"timeout_seconds": float("inf")},
        {"max_concurrency": 0},
    ):
      with self.subTest(kwargs=kwargs):
        with self.assertRaises(ValueError):
          _scorer(**kwargs)


class TeacherHttpTest(unittest.IsolatedAsyncioTestCase):

  async def asyncSetUp(self):
    self.server = _Server()
    self.thread = threading.Thread(
        target=lambda: self.server.serve_forever(poll_interval=0.01),
        daemon=True,
    )
    self.thread.start()
    self.url = f"http://127.0.0.1:{self.server.server_port}/generate"

  async def asyncTearDown(self):
    await asyncio.to_thread(self.server.shutdown)
    self.server.server_close()
    self.thread.join(timeout=1.0)

  async def test_request_uses_original_tokens_and_returns_completion_only(self):
    result = await _scorer(self.url).score(
        [_payload(), _payload(completion=(7,))]
    )

    np.testing.assert_allclose(result[0], [-0.5, -0.6])
    np.testing.assert_allclose(result[1], [-0.7])
    self.assertEqual(result[0].dtype, np.float32)
    path, body = next(
        request
        for request in self.server.requests
        if len(request[1]["input_ids"]) == 4
    )
    self.assertEqual(path, "/generate")
    self.assertEqual(body["input_ids"], [1, 4, 5, 6])
    self.assertEqual(body["logprob_start_len"], 0)
    self.assertTrue(body["return_logprob"])
    self.assertEqual(
        body["sampling_params"], {"max_new_tokens": 0, "temperature": 1.0}
    )

  async def test_masked_rows_and_positions_need_no_teacher_score(self):
    # A failed rollout may carry placeholder IDs; it must not fail its peers.
    result = await _scorer(self.url).score([
        _payload(mask=(0, 0)),
        _payload(prompt=(), completion=(-1, -1), mask=(0, 0)),
        _payload(completion=(), mask=()),
    ])
    np.testing.assert_array_equal(result[0], [0, 0])
    np.testing.assert_array_equal(result[1], [0, 0])
    self.assertEqual(result[2].shape, (0,))
    self.assertEqual(self.server.requests, [])

    def respond(body):
      rows = _rows(body["input_ids"])
      rows[1][0] = rows[2][0] = float("nan")  # A prompt and a masked token.
      return _response(rows)

    self.server.respond = respond
    result = await _scorer(self.url).score([_payload(mask=(0, 1))])
    np.testing.assert_allclose(result[0], [0.0, -0.6])

  async def test_unknown_token_ids_are_rejected_before_any_request(self):
    with self.assertRaisesRegex(ValueError, "outside the tokenizer vocab"):
      await _scorer(self.url).score([_payload(), _payload(completion=(99, 6))])
    self.assertEqual(self.server.requests, [])

  async def test_misaligned_or_malformed_responses_fail(self):
    rows = _rows([1, 4, 5, 6])

    def edited(row, column, value):
      result = copy.deepcopy(rows)
      result[row][column] = value
      return _response(result)

    bad_responses = [
        ({}, ValueError, "Malformed"),
        ({"meta_info": {}}, ValueError, "Malformed"),
        (_response(rows[:-1]), ValueError, "do not match"),  # Truncated.
        (_response(rows[:2] + [None] + rows[3:]), ValueError, "Malformed"),
        (_response(rows[:2] + [[-0.5]] + rows[3:]), ValueError, "Malformed"),
    ]
    # Token IDs are checked everywhere, including prompt positions.
    bad_responses += [
        (edited(row, 1, 10), ValueError, "do not match") for row in range(4)
    ]
    bad_responses += [
        (edited(3, 0, value), ValueError, "finite")
        for value in (None, float("nan"), float("inf"))
    ]
    for response, exc_type, pattern in bad_responses:
      with self.subTest(response=response):
        self.server.respond = lambda body, response=response: response
        with self.assertRaisesRegex(exc_type, pattern):
          await _scorer(self.url).score([_payload()])

  async def test_http_failures_and_timeouts_propagate(self):
    for status in (204, 503):
      self.server.status = status
      with self.assertRaisesRegex(RuntimeError, f"HTTP status {status}"):
        await _scorer(self.url).score([_payload()])
    self.server.status = 200
    self.server.delay = 0.2
    with self.assertRaisesRegex(RuntimeError, "TimeoutError"):
      await _scorer(self.url, timeout_seconds=0.02).score([_payload()])

  async def test_concurrency_is_bounded_across_score_calls(self):
    self.server.delay = 0.02
    scorer = _scorer(self.url, max_concurrency=2)
    results = await asyncio.gather(
        scorer.score([_payload()] * 3), scorer.score([_payload()] * 3)
    )
    self.assertEqual([len(result) for result in results], [3, 3])
    self.assertEqual(len(self.server.requests), 6)
    self.assertEqual(self.server.peak, 2)


if __name__ == "__main__":
  absltest.main()
