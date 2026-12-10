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

"""vLLM `/v1/completions` wire codec for OPD teacher scoring."""

from __future__ import annotations

import json
from typing import Final

from tunix.dist_rl.distillation import teacher

_TOKEN_ID_PREFIX: Final[str] = "token_id:"


def _normalize_path(path: str) -> str:
  stripped = path.rstrip("/")
  if stripped.endswith("/v1/completions"):
    return stripped
  if stripped.endswith("/v1"):
    return stripped + "/completions"
  return stripped + "/v1/completions"


def _encode_request(tokens: list[int]) -> bytes:
  return json.dumps({
      "prompt": tokens,
      "max_tokens": 0,
      "echo": True,
      "logprobs": 0,
      "temperature": 1.0,
      "top_p": 1.0,
      "stream": False,
      # `return_token_ids` skips server-side prompt detokenization under
      # `echo=True`, while `return_tokens_as_token_ids` formats the echoed
      # logprob token list as `"token_id:<id>"` for exact ID verification.
      "return_token_ids": True,
      "return_tokens_as_token_ids": True,
  }).encode("utf-8")


def _parse_token_id(token: object) -> int:
  """Parses one vLLM `return_tokens_as_token_ids` entry (`token_id:<id>`)."""
  if not isinstance(token, str) or not token.startswith(_TOKEN_ID_PREFIX):
    raise ValueError("Expected vLLM token_id:<id> entry.")
  raw_id = token.removeprefix(_TOKEN_ID_PREFIX)
  if not raw_id.isascii() or not raw_id.isdigit():
    raise ValueError("Expected non-negative ASCII integer token ID.")
  return int(raw_id)


def _decode_response(raw: bytes) -> tuple[list[int], list[object]]:
  """Decodes vLLM's `/v1/completions` echoed logprobs into `(ids, logprobs)`."""
  try:
    choices = json.loads(raw)["choices"]
    if not isinstance(choices, list) or len(choices) != 1:
      raise ValueError("Expected exactly one completion choice.")
    logprobs_obj = choices[0]["logprobs"]
    raw_tokens = logprobs_obj["tokens"]
    raw_logprobs = logprobs_obj["token_logprobs"]
    if not isinstance(raw_tokens, list) or not isinstance(raw_logprobs, list):
      raise TypeError(
          "logprobs.tokens and logprobs.token_logprobs must be lists."
      )
    echoed = [_parse_token_id(tok) for tok in raw_tokens]
  except (KeyError, IndexError, TypeError, ValueError) as exc:
    raise ValueError("Malformed teacher logprob response.") from exc
  return echoed, raw_logprobs


VLLM_CODEC: Final[teacher.TeacherCodec] = teacher.TeacherCodec(
    name="vllm",
    normalize_path=_normalize_path,
    encode_request=_encode_request,
    decode_response=_decode_response,
)
