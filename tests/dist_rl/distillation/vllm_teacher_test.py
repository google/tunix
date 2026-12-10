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

"""Wire-format and end-to-end HTTP tests for the vLLM OPD teacher codec."""

import asyncio
import http.server
import json
import threading
import unittest

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from tunix.dist_rl.common import datatypes
from tunix.dist_rl.distillation import teacher
from tunix.dist_rl.distillation import vllm_teacher


def _vllm_response(token_ids, *, tokens=None, token_logprobs=None):
  return {
      "choices": [{
          "index": 0,
          "text": "",
          "logprobs": {
              "tokens": (
                  [f"token_id:{tok}" for tok in token_ids]
                  if tokens is None
                  else tokens
              ),
              "token_logprobs": (
                  [None if i == 0 else -t / 10 for i, t in enumerate(token_ids)]
                  if token_logprobs is None
                  else token_logprobs
              ),
          },
      }]
  }


class _VllmServer(http.server.ThreadingHTTPServer):
  daemon_threads = True

  def __init__(self):
    super().__init__(("127.0.0.1", 0), _VllmHandler)
    self.requests = []


class _VllmHandler(http.server.BaseHTTPRequestHandler):

  def log_message(self, *args):
    del args

  def do_POST(self):  # pylint: disable=invalid-name
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    self.server.requests.append((self.path, body))
    content = json.dumps(_vllm_response(body["prompt"])).encode("utf-8")
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(content)))
    self.end_headers()
    self.wfile.write(content)


class VllmTeacherCodecTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("root", "", "/v1/completions"),
      ("v1", "/v1/", "/v1/completions"),
      ("full", "/v1/completions", "/v1/completions"),
      ("prefix_v1", "/proxy/v1", "/proxy/v1/completions"),
  )
  def test_normalizes_paths(self, path, expected):
    self.assertEqual(vllm_teacher.VLLM_CODEC.normalize_path(path), expected)

  def test_encodes_token_id_request_options(self):
    body = json.loads(vllm_teacher.VLLM_CODEC.encode_request([1, 4, 5, 6]))
    self.assertEqual(
        body,
        {
            "prompt": [1, 4, 5, 6],
            "max_tokens": 0,
            "echo": True,
            "logprobs": 0,
            "temperature": 1.0,
            "top_p": 1.0,
            "stream": False,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        },
    )
    for key in (
        "echo",
        "stream",
        "return_token_ids",
        "return_tokens_as_token_ids",
    ):
      self.assertIsInstance(body[key], bool)

  @parameterized.named_parameters(
      ("malformed_json", {}),
      ("empty_choices", {"choices": []}),
      ("null_logprobs", {"choices": [{"logprobs": None}]}),
      ("non_list_tokens", _vllm_response([1, 4], tokens={"token_id:1": 0})),
      ("text_tokens", _vllm_response([1, 4], tokens=["a", "b"])),
      ("bare_digit_token", _vllm_response([1, 4], tokens=["1", "4"])),
      (
          "negative_token_id",
          _vllm_response([1, 4], tokens=["token_id:-1", "token_id:4"]),
      ),
      (
          "unicode_digit",
          _vllm_response([1, 4], tokens=["token_id:\u0661", "token_id:4"]),
      ),
  )
  def test_rejects_malformed_response(self, resp):
    raw = json.dumps(resp).encode("utf-8")
    with self.assertRaisesRegex(ValueError, "Malformed"):
      vllm_teacher.VLLM_CODEC.decode_response(raw)


class VllmTeacherHttpTest(absltest.TestCase, unittest.IsolatedAsyncioTestCase):

  async def asyncSetUp(self):
    self.server = _VllmServer()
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

  async def test_scores_over_v1_completions(self):
    class _Tokenizer:

      def get_vocab(self):
        return {f"t{i}": i for i in range(16)}

    scorer = teacher.TeacherScorerClient(
        f"{self.base_url}/prefix/v1",
        codec=vllm_teacher.VLLM_CODEC,
        student_tokenizer=_Tokenizer(),
        teacher_tokenizer=_Tokenizer(),
    )
    payload = datatypes.RLTrainerPayload(
        prompt_ids=np.array([1, 4], dtype=np.int32),
        prompt_mask=np.ones(2, dtype=np.float32),
        completion_ids=np.array([5, 6], dtype=np.int32),
        completion_mask=np.array([0.0, 1.0], dtype=np.float32),
        advantages=np.zeros(2, dtype=np.float32),
    )
    results = await scorer.score([payload])
    np.testing.assert_allclose(results[0], [0.0, -0.6])
    self.assertLen(self.server.requests, 1)
    path, body = self.server.requests[0]
    self.assertEqual(path, "/prefix/v1/completions")
    self.assertEqual(body["prompt"], [1, 4, 5, 6])
    self.assertTrue(body["return_token_ids"])
    self.assertTrue(body["return_tokens_as_token_ids"])


if __name__ == "__main__":
  absltest.main()
