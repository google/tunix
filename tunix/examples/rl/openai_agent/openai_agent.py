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

"""Built-in OpenAI-compatible tool-calling agent example for Tunix RL.

Demonstrates an end-to-end `RL_SESSION` agent harness using Tunix's in-process
OpenAI `/v1/chat/completions` endpoint:

* The orchestrator calls `create_dataset(**data_config)` (`data_module`) to
  generate deterministic multi-step arithmetic tasks.
* The rollout node imports this module (`registry_module`), registering
  `ToolAgentSessionRunner` under `RUNNER_NAME` (`"openai_tool_agent"`).
* Each episode streams multi-turn chat completions (`stream=True`) over HTTP,
  executes native `calculate` tool calls locally, calls
  `endpoint.end_generation()` before grading to release inference concurrency
  early, handles sealed-session HTTP 400 (`MAX_CONTEXT_LIMIT_REACHED` /
  `MAX_STEPS_REACHED`), and surfaces transport/server failures as
  `RunnerExitReason.INFRA_ERROR` rather than silent zero rewards.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import importlib
import json
import math
import operator
import random
import re
from typing import Any, Final

import grain
from tunix.rl.common import datatypes
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import session_runner

RUNNER_NAME: Final[str] = "openai_tool_agent"
TOOL_NAME: Final[str] = "calculate"

SYSTEM_PROMPT: Final[str] = (
    "You are a careful math assistant. Use the `calculate` tool to evaluate"
    " arithmetic expressions whenever helpful. Once you have the final integer"
    " result, reply with `#### <integer>`."
)

CALCULATE_TOOL_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Evaluates a basic arithmetic expression supporting +, -, *, /,"
            " //, %, and parentheses."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "Arithmetic expression, e.g. '(14 * 23) - 7'."
                    ),
                },
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

_MAX_EXPRESSION_CHARS: Final[int] = 128
_MAX_EXPRESSION_NODES: Final[int] = 64
_MAX_ERROR_BODY_CHARS: Final[int] = 256
_FINAL_ANSWER_RE: Final[re.Pattern[str]] = re.compile(r"####\s*([+-]?\d+)")

_BINARY_OPS: Final[
    Mapping[
        type[ast.operator], Callable[[int | float, int | float], int | float]
    ]
] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS: Final[
    Mapping[type[ast.unaryop], Callable[[int | float], int | float]]
] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SEALED_GRADABLE_REASONS: Final[
    frozenset[openai_wire.SessionTerminalReason]
] = frozenset({
    openai_wire.SessionTerminalReason.MAX_CONTEXT_LIMIT_REACHED,
    openai_wire.SessionTerminalReason.MAX_STEPS_REACHED,
})
_SPLIT_SEED_OFFSET: Final[Mapping[str, int]] = {
    "train": 0,
    "test": 1_000_003,
}


class _SseTurnError(Exception):
  """Raised when an SSE stream emits an in-band error or truncates early."""

  def __init__(self, message: str, *, code: str | None = None) -> None:
    super().__init__(message)
    self.code = code


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ParsedSseTurn:
  """Assembled assistant turn parsed from an OpenAI SSE chunk stream."""

  content: str
  reasoning_content: str | None
  tool_calls: tuple[dict[str, Any], ...]
  finish_reason: str | None


def _eval_ast_node(node: ast.AST) -> int | float:
  """Evaluates a restricted arithmetic AST node safely."""
  if isinstance(node, ast.Constant):
    val = node.value
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
    ):
      raise ValueError(f"Unsupported literal: {val!r}.")
    return val
  if isinstance(node, ast.UnaryOp):
    unary_fn = _UNARY_OPS.get(type(node.op))
    if unary_fn is None:
      raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}.")
    return unary_fn(_eval_ast_node(node.operand))
  if not isinstance(node, ast.BinOp):
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}.")
  bin_fn = _BINARY_OPS.get(type(node.op))
  if bin_fn is None:
    raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}.")
  try:
    result = bin_fn(_eval_ast_node(node.left), _eval_ast_node(node.right))
  except ZeroDivisionError as exc:
    raise ValueError("Division by zero.") from exc
  if isinstance(result, float) and not math.isfinite(result):
    raise ValueError("Arithmetic result is not finite.")
  return result


def evaluate_expression(expression: str) -> int | float:
  """Safely evaluates an arithmetic expression using a restricted AST."""
  if not isinstance(expression, str):
    raise ValueError(
        f"Expression must be a string, got {type(expression).__name__}."
    )
  stripped = expression.strip()
  if not stripped:
    raise ValueError("Expression must be non-empty.")
  if len(stripped) > _MAX_EXPRESSION_CHARS:
    raise ValueError(f"Expression exceeds {_MAX_EXPRESSION_CHARS} characters.")
  try:
    tree = ast.parse(stripped, mode="eval")
  except SyntaxError as exc:
    raise ValueError(f"Invalid arithmetic syntax: {exc.msg}.") from exc
  if sum(1 for _ in ast.walk(tree)) > _MAX_EXPRESSION_NODES:
    raise ValueError(f"Expression exceeds {_MAX_EXPRESSION_NODES} AST nodes.")
  return _eval_ast_node(tree.body)


def score_final_answer(
    final_text: str, gold_answer: str
) -> tuple[float, str | None]:
  """Scores the final assistant reply against `gold_answer`.

  Args:
    final_text: Final assistant reply text to parse for `#### <integer>`.
    gold_answer: Ground-truth integer answer formatted as a string.

  Returns:
    `(reward, extracted_answer)` where `reward` is `1.0` for an exact integer
    match, `0.1` when the `#### <integer>` format matched with a wrong value,
    and `0.0` when no formatted answer was found.
  """
  if not isinstance(gold_answer, str) or not gold_answer.strip():
    raise ValueError("gold_answer must be a non-empty integer string.")
  target = str(int(gold_answer.strip()))
  matches = _FINAL_ANSWER_RE.findall(final_text)
  if not matches:
    return 0.0, None
  extracted = str(int(matches[-1]))
  return (1.0 if extracted == target else 0.1), extracted


def create_dataset(
    *,
    split: str = "train",
    num_examples: int = 128,
    seed: int = 42,
    shuffle: bool = False,
) -> grain.MapDataset:
  """Builds deterministic multi-step integer arithmetic task records."""
  if split not in _SPLIT_SEED_OFFSET:
    raise ValueError(
        f"split must be one of {sorted(_SPLIT_SEED_OFFSET)}, got {split!r}."
    )
  count = openai_wire.require_int(num_examples, "num_examples", min_value=1)
  base_seed = openai_wire.require_int(seed, "seed", min_value=0)
  if not isinstance(shuffle, bool):
    raise TypeError(f"shuffle must be a bool, got {type(shuffle).__name__}.")

  rng = random.Random(base_seed + _SPLIT_SEED_OFFSET[split])
  records: list[dict[str, Any]] = []
  for _ in range(count):
    a = rng.randint(12, 99)
    b = rng.randint(12, 99)
    c = rng.randint(11, 89)
    d = rng.randint(11, 89)
    e = rng.randint(5, 95)
    answer = (a * b) + (c * d) - e
    prompt = (
        f"Compute (({a} * {b}) + ({c} * {d})) - {e}. "
        "Use the calculate tool as needed and end your final answer with "
        "#### <integer>."
    )
    records.append({
        "prompt": prompt,
        "metadata": {
            "question": prompt,
            "gold_answer": str(answer),
            "split": split,
        },
    })

  dataset = grain.MapDataset.source(records)
  if shuffle:
    dataset = dataset.seed(base_seed).shuffle()
  return dataset


def _decode_sse_frame(payload_str: str) -> Mapping[str, Any]:
  """Decodes one SSE `data:` JSON object and raises on in-band error frames."""
  try:
    chunk = json.loads(payload_str)
  except ValueError as exc:
    raise _SseTurnError(f"Malformed SSE JSON frame: {exc}") from exc
  if not isinstance(chunk, Mapping):
    raise _SseTurnError("SSE data frame must be a JSON object.")
  if "error" not in chunk:
    return chunk
  err = chunk["error"]
  if isinstance(err, Mapping):
    msg = str(err.get("message") or "SSE stream error.")
    code = err.get("code")
    raise _SseTurnError(msg, code=str(code) if code is not None else None)
  raise _SseTurnError(str(err))


def _merge_tool_call_deltas(
    tool_calls_by_index: dict[int, dict[str, Any]],
    tool_deltas: Sequence[Mapping[str, Any]],
) -> None:
  """Merges streamed OpenAI `delta.tool_calls` fragments by index."""
  for tc_delta in tool_deltas:
    idx = int(tc_delta.get("index", 0))
    entry = tool_calls_by_index.setdefault(
        idx,
        {
            "id": "",
            "type": "function",
            "function": {"name": "", "arguments": ""},
        },
    )
    for key in ("id", "type"):
      val = tc_delta.get(key)
      if isinstance(val, str) and val:
        entry[key] = val
    fn_delta = tc_delta.get("function") or {}
    for key in ("name", "arguments"):
      val = fn_delta.get(key)
      if isinstance(val, str):
        entry["function"][key] += val


async def _consume_sse_turn(response: Any) -> _ParsedSseTurn:
  """Parses an OpenAI `text/event-stream` response into `_ParsedSseTurn`."""
  content_parts: list[str] = []
  reasoning_parts: list[str] = []
  tool_calls_by_index: dict[int, dict[str, Any]] = {}
  finish_reason: str | None = None
  saw_done = False

  async for raw_line in response.content:
    line = raw_line.decode("utf-8").strip()
    if not line.startswith("data:"):
      continue
    payload_str = line[5:].strip()
    if payload_str == "[DONE]":
      saw_done = True
      break
    chunk = _decode_sse_frame(payload_str)
    choices = chunk.get("choices")
    if not choices:
      continue
    choice = choices[0]
    if choice.get("finish_reason") is not None:
      finish_reason = str(choice["finish_reason"])
    delta = choice.get("delta") or {}
    if isinstance(delta.get("content"), str):
      content_parts.append(delta["content"])
    if isinstance(delta.get("reasoning_content"), str):
      reasoning_parts.append(delta["reasoning_content"])
    _merge_tool_call_deltas(tool_calls_by_index, delta.get("tool_calls") or ())

  if not saw_done:
    raise _SseTurnError(
        "SSE stream closed before receiving [DONE].", code="truncated_sse"
    )
  ordered_tool_calls = tuple(
      tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index)
  )
  return _ParsedSseTurn(
      content="".join(content_parts),
      reasoning_content="".join(reasoning_parts) if reasoning_parts else None,
      tool_calls=ordered_tool_calls,
      finish_reason=finish_reason,
  )


def _extract_gold_answer(
    metadata: Mapping[str, Any],
) -> tuple[str | None, session_runner.SessionOutcome | None]:
  """Extracts canonical integer `gold_answer` or returns a verifier error."""
  raw_gold = metadata.get("gold_answer")
  if not isinstance(raw_gold, str) or not raw_gold.strip():
    return None, session_runner.SessionOutcome(
        exit_reason=session_runner.RunnerExitReason.VERIFIER_ERROR,
        diagnostics={"error": "Missing or invalid metadata['gold_answer']."},
    )
  try:
    return str(int(raw_gold.strip())), None
  except ValueError as exc:
    return None, session_runner.SessionOutcome(
        exit_reason=session_runner.RunnerExitReason.VERIFIER_ERROR,
        diagnostics={"error": f"Invalid gold_answer {raw_gold!r}: {exc}"},
    )


def _classify_http_error(
    status: int,
    body: str,
    endpoint: session_runner.SessionEndpoint,
) -> session_runner.SessionOutcome | None:
  """Maps a non-200 HTTP status to an outcome, or `None` on a gradable seal."""
  if status == 400:
    if endpoint.get_terminal_reason() in _SEALED_GRADABLE_REASONS:
      return None
    return session_runner.SessionOutcome(
        exit_reason=session_runner.RunnerExitReason.HARNESS_ERROR,
        diagnostics={"http_status": 400, "error": body},
    )
  return session_runner.SessionOutcome(
      exit_reason=session_runner.RunnerExitReason.INFRA_ERROR,
      diagnostics={"http_status": status, "error": body},
  )


def _parse_calculate_expression(tool_call: Mapping[str, Any]) -> str:
  """Validates a `calculate` tool call and extracts its `expression` string."""
  fn_name = str(tool_call["function"]["name"])
  if fn_name != TOOL_NAME:
    raise ValueError(f"Unknown tool: {fn_name!r}.")
  parsed_args = json.loads(tool_call["function"]["arguments"])
  if not isinstance(parsed_args, Mapping):
    raise ValueError("Tool arguments must be a JSON object.")
  if "expression" not in parsed_args:
    raise ValueError("Missing required argument 'expression'.")
  return parsed_args["expression"]


def _build_assistant_message(turn: _ParsedSseTurn) -> dict[str, Any]:
  """Constructs an OpenAI assistant message preserving reasoning & tools."""
  msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
  if turn.reasoning_content is not None:
    msg["reasoning_content"] = turn.reasoning_content
  if turn.tool_calls:
    msg["tool_calls"] = list(turn.tool_calls)
  return msg


@session_runner.register_session_runner(RUNNER_NAME)
class ToolAgentSessionRunner:
  """Multi-turn streaming OpenAI tool-calling runner for `RL_SESSION`."""

  def __init__(
      self,
      *,
      max_tool_calls: int = 6,
      request_timeout_s: float = 120.0,
  ) -> None:
    self._max_tool_calls = openai_wire.require_int(
        max_tool_calls, "max_tool_calls", min_value=0
    )
    self._request_timeout_s = openai_wire.require_positive_finite_float(
        request_timeout_s, "request_timeout_s"
    )

  async def run(
      self,
      *,
      request: datatypes.RolloutRequest,
      endpoint: session_runner.SessionEndpoint,
      episode_timeout_s: float,
      teardown_timeout_s: float,
  ) -> session_runner.SessionOutcome:
    """Streams chat completions, runs `calculate` tool calls, and grades."""
    del teardown_timeout_s
    gold_answer, verifier_error = _extract_gold_answer(request.metadata)
    if verifier_error is not None:
      return verifier_error
    assert gold_answer is not None

    # Import aiohttp lazily so orchestrator imports of `data_module` and
    # `DISABLED`-mode workers never pull in HTTP client/server libraries.
    aiohttp = importlib.import_module("aiohttp")

    url = f"{endpoint.base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {endpoint.api_key}"}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": str(request.prompt)},
    ]

    model_turns = 0
    tool_calls_executed = 0
    tool_errors = 0
    sealed_stop = False
    last_assistant_text = ""

    timeout = aiohttp.ClientTimeout(
        total=min(self._request_timeout_s, episode_timeout_s)
    )
    async with aiohttp.ClientSession(timeout=timeout) as http_session:
      while True:
        payload = {
            "model": endpoint.model,
            "messages": messages,
            "tools": [CALCULATE_TOOL_SCHEMA],
            "stream": True,
        }
        try:
          async with http_session.post(
              url, json=payload, headers=headers
          ) as resp:
            if resp.status != 200:
              body = (await resp.text())[:_MAX_ERROR_BODY_CHARS]
              failure = _classify_http_error(resp.status, body, endpoint)
              if failure is not None:
                return failure
              sealed_stop = True
              break
            turn = await _consume_sse_turn(resp)
        except (aiohttp.ClientError, TimeoutError, _SseTurnError) as exc:
          return session_runner.SessionOutcome(
              exit_reason=session_runner.RunnerExitReason.INFRA_ERROR,
              diagnostics={"error": f"{type(exc).__name__}: {exc}"},
          )

        model_turns += 1
        messages.append(_build_assistant_message(turn))
        last_assistant_text = turn.content or last_assistant_text
        if not turn.tool_calls or tool_calls_executed >= self._max_tool_calls:
          break

        for tc in turn.tool_calls:
          result_payload, failed = self._eval_one_tool_call(
              tc, budget_exhausted=(tool_calls_executed >= self._max_tool_calls)
          )
          tool_calls_executed += 1
          tool_errors += int(failed)
          messages.append({
              "role": "tool",
              "tool_call_id": str(tc["id"]),
              "name": str(tc["function"]["name"]),
              "content": json.dumps(result_payload, ensure_ascii=False),
          })

    # Release DP routing and the worker's inference concurrency slot before
    # running post-generation verification/grading.
    endpoint.end_generation()

    reward, extracted = score_final_answer(last_assistant_text, gold_answer)
    return session_runner.SessionOutcome(
        exit_reason=session_runner.RunnerExitReason.COMPLETED,
        reward=reward,
        metrics={
            "model_turns": float(model_turns),
            "tool_calls": float(tool_calls_executed),
            "tool_errors": float(tool_errors),
            "format_valid": float(extracted is not None),
            "exact_match": float(reward == 1.0),
        },
        diagnostics={
            "gold_answer": gold_answer,
            "extracted_answer": extracted or "",
            "sealed_stop": sealed_stop,
        },
    )

  def _eval_one_tool_call(
      self,
      tool_call: Mapping[str, Any],
      *,
      budget_exhausted: bool,
  ) -> tuple[dict[str, Any], bool]:
    """Executes one tool call and returns `(json_payload, failed)`."""
    if budget_exhausted:
      return (
          {
              "error": (
                  "Tool call budget exhausted; provide your final answer as"
                  " #### <integer>."
              )
          },
          True,
      )
    try:
      expr = _parse_calculate_expression(tool_call)
      return {"result": evaluate_expression(expr)}, False
    except (ValueError, TypeError) as exc:
      return {"error": str(exc)}, True
