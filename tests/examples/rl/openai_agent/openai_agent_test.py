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

"""Unit and live-HTTP end-to-end tests for the OpenAI tool-agent example."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import functools
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Any, cast
import unittest
from unittest import mock

if os.environ.get("_OPENAI_AGENT_LAZY_SUBPROCESS") == "1":
  # pylint: disable=g-import-not-at-top
  from tunix.examples.rl.openai_agent import openai_agent as _probe_mod
  # pylint: enable=g-import-not-at-top

  _ds = _probe_mod.create_dataset(split="train", num_examples=2, seed=7)
  assert len(_ds) == 2
  _leaked = [
      mod
      for mod in sys.modules
      if mod == "aiohttp" or mod.startswith("aiohttp.")
  ]
  if _leaked:
    raise AssertionError(f"Unexpected eager aiohttp import: {_leaked}")
  sys.exit(0)

# pylint: disable=g-import-not-at-top
from absl.testing import absltest
import numpy as np
from tunix.deployment.launch import resolve_config
from tunix.deployment.nodes import orchestrator
from tunix.examples.rl.openai_agent import openai_agent
from tunix.rl.common import datatypes
from tunix.rl.infra.worker import rollout_worker
from tunix.rl.rollout import openai_renderer
from tunix.rl.rollout import openai_types
from tunix.rl.rollout import openai_wire
from tunix.rl.rollout import sampler as sampler_lib
from tunix.rl.rollout import session_runner
from tunix.tests.rl import openai_chat_testing
from tunix.tests.rl import test_utils

# pylint: enable=g-import-not-at-top

_EXAMPLE_YAML = pathlib.Path(openai_agent.__file__).parent / "openai_agent.yaml"
_EXAMPLE_MODULE = "tunix.examples.rl.openai_agent.openai_agent"
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _parse_qwen3_reasoning(text: str) -> tuple[str | None, str]:
  """Lightweight Qwen3 `<think>` parser for CPU tests without `vllm`."""
  match = _THINK_RE.match(text)
  if match is None:
    return None, text
  return match.group(1), text[match.end() :]


def _parse_qwen3_tool_calls(
    text: str,
) -> tuple[str | None, tuple[openai_types.WireToolCall, ...]]:
  """Lightweight Qwen3 `<tool_call>` parser for CPU tests without `vllm`."""
  calls: list[openai_types.WireToolCall] = []
  for match in _TOOL_CALL_RE.finditer(text):
    parsed = json.loads(match.group(1))
    args = parsed["arguments"]
    args_str = (
        args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    )
    calls.append(
        openai_types.WireToolCall(
            id="tmp", name=parsed["name"], arguments=args_str
        )
    )
  remainder = _TOOL_CALL_RE.sub("", text).strip()
  return (remainder or None), tuple(calls)


class _ScriptedSampler(test_utils.MockBaseSamplerImpl):
  """Deterministic async sampler emitting scripted Qwen3 token replies."""

  def __init__(
      self,
      tokenizer: openai_chat_testing.FakeJinjaTokenizer,
      *,
      reply_fn: Callable[[sampler_lib.SamplingRequest, int], list[int]],
      on_sample_start: (
          Callable[[sampler_lib.SamplingRequest, int], Any] | None
      ) = None,
  ) -> None:
    super().__init__(default_delay=0.0)
    self._tokenizer = tokenizer
    self._reply_fn = reply_fn
    self._on_sample_start = on_sample_start
    self.prompts_seen: list[str] = []

  async def sample(
      self,
      sampling_requests: (
          sampler_lib.SamplingRequest | Sequence[sampler_lib.SamplingRequest]
      ),
  ) -> sampler_lib.SamplingResponse | list[sampler_lib.SamplingResponse]:
    if isinstance(sampling_requests, sampler_lib.SamplingRequest):
      return await self._sample_one(sampling_requests)
    return [await self._sample_one(req) for req in sampling_requests]

  async def _sample_one(
      self, req: sampler_lib.SamplingRequest
  ) -> sampler_lib.SamplingResponse:
    call_idx = len(self.prompts_seen)
    prompt_ids = np.asarray(req.prompt, dtype=np.int32)
    self.prompts_seen.append(self._tokenizer.decode(prompt_ids.tolist()))
    if self._on_sample_start is not None:
      hook = self._on_sample_start(req, call_idx)
      if asyncio.iscoroutine(hook):
        await hook
    gen_ids = np.asarray(self._reply_fn(req, call_idx), dtype=np.int32)
    return sampler_lib.SamplingResponse(
        text=self._tokenizer.decode(gen_ids.tolist()),
        prompt_token_ids=prompt_ids,
        token_ids=gen_ids,
        logprobs=np.full(gen_ids.shape, -0.2, dtype=np.float32),
        finish_reason="stop",
    )


class OpenAIAgentUnitTest(absltest.TestCase):
  """Unit, config, and dataset schema tests for `openai_agent`."""

  def test_importing_module_does_not_eagerly_import_aiohttp(self):
    env = {**os.environ, "_OPENAI_AGENT_LAZY_SUBPROCESS": "1"}
    if sys.executable and not sys.argv[0].endswith(".par"):
      path_entries = [p for p in sys.path if p]
      if env.get("PYTHONPATH"):
        path_entries.append(env["PYTHONPATH"])
      env["PYTHONPATH"] = os.pathsep.join(path_entries)
      cmd = [sys.executable, __file__]
    else:
      cmd = [sys.argv[0]]
    proc = subprocess.run(
        cmd, env=env, check=False, capture_output=True, text=True
    )
    self.assertEqual(
        proc.returncode,
        0,
        msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
    )

  def test_runner_registration_and_validation(self):
    self.assertIs(
        session_runner.get_session_runner(openai_agent.RUNNER_NAME),
        openai_agent.ToolAgentSessionRunner,
    )
    with self.assertRaises(ValueError):
      openai_agent.ToolAgentSessionRunner(max_tool_calls=-1)
    with self.assertRaises(TypeError):
      openai_agent.ToolAgentSessionRunner(max_tool_calls=True)
    with self.assertRaises(ValueError):
      openai_agent.ToolAgentSessionRunner(request_timeout_s=0.0)
    with self.assertRaises(ValueError):
      openai_agent.ToolAgentSessionRunner(request_timeout_s=float("nan"))

  def test_evaluate_expression_valid_and_rejected(self):
    self.assertEqual(openai_agent.evaluate_expression("14 * 23 - 7"), 315)
    self.assertEqual(openai_agent.evaluate_expression("-(3 + 4) * 2"), -14)
    self.assertEqual(openai_agent.evaluate_expression("17 // 5 + 17 % 5"), 5)
    self.assertAlmostEqual(openai_agent.evaluate_expression("9 / 4"), 2.25)

    for bad_expr in (
        "",
        "   ",
        "1 / 0",
        "10 // 0",
        "10 % 0",
        "2 ** 10000",
        "__import__('os').system('echo hi')",
        "abs(-1)",
        "x + 1",
        "1 +",
        "1 + " * 80 + "1",
    ):
      with self.subTest(expr=bad_expr):
        with self.assertRaises(ValueError):
          openai_agent.evaluate_expression(bad_expr)

  def test_score_final_answer(self):
    self.assertEqual(
        openai_agent.score_final_answer("Step 1. #### 315", "315"),
        (1.0, "315"),
    )
    self.assertEqual(
        openai_agent.score_final_answer("Draft #### 100\nFinal #### -07", "-7"),
        (1.0, "-7"),
    )
    self.assertEqual(
        openai_agent.score_final_answer("Result #### 314", "315"),
        (0.1, "314"),
    )
    self.assertEqual(
        openai_agent.score_final_answer("The answer is 315.", "315"),
        (0.0, None),
    )

  def test_dataset_and_config_integrate_with_orchestrator(self):
    train_a = openai_agent.create_dataset(
        split="train", num_examples=4, seed=42
    )
    train_b = openai_agent.create_dataset(
        split="train", num_examples=4, seed=42
    )
    test_ds = openai_agent.create_dataset(split="test", num_examples=4, seed=42)
    self.assertEqual(list(train_a), list(train_b))
    self.assertNotEqual(
        [r["prompt"] for r in train_a], [r["prompt"] for r in test_ds]
    )

    hp = resolve_config.initialize([f"override_config_file={_EXAMPLE_YAML}"])
    cfg = hp.config
    self.assertEqual(cfg["data_module"], _EXAMPLE_MODULE)
    self.assertEqual(cfg["registry_module"], _EXAMPLE_MODULE)
    self.assertEqual(cfg["task_name"], openai_agent.RUNNER_NAME)
    self.assertEqual(cfg["agent_kwargs"], {"max_tool_calls": 6})
    self.assertEqual(cfg["openai_server_config"]["mode"], "rl_session")
    self.assertEqual(
        cfg["openai_server_config"]["runner_name"], openai_agent.RUNNER_NAME
    )
    self.assertEqual(
        resolve_config.build_openai_server_config(hp).model_profile, "qwen3"
    )
    self.assertTrue(cfg["weight_sync_config"]["in_flight_weight_updates"])

    prompt_items = orchestrator.load_prompt_items(hp)
    first = prompt_items[0]
    assert first is not None
    self.assertEqual(first["task_name"], openai_agent.RUNNER_NAME)
    self.assertIsNone(first["max_turns"])
    metadata = cast(dict[str, Any], first["metadata"])
    self.assertIn("gold_answer", metadata)
    self.assertEqual(metadata["split"], "train")


class OpenAIAgentLiveHttpTest(unittest.IsolatedAsyncioTestCase):
  """Live-HTTP E2E tests through `RolloutWorker` + `OpenAIRolloutServer`."""

  def _make_worker(
      self,
      *,
      worker_id: str,
      sampler: sampler_lib.Sampler,
      tokenizer: openai_chat_testing.FakeJinjaTokenizer,
      max_turns: int = 8,
      max_tool_calls: int = 6,
  ) -> rollout_worker.RolloutWorker:
    orig_renderer_cls = openai_renderer.HfJinjaChatRenderer
    patched_renderer = functools.partial(
        orig_renderer_cls,
        reasoning_parser_fn=_parse_qwen3_reasoning,
        tool_parser_fn=_parse_qwen3_tool_calls,
    )
    with mock.patch.object(
        openai_renderer, "HfJinjaChatRenderer", new=patched_renderer
    ):
      return rollout_worker.RolloutWorker(
          worker_id=worker_id,
          sampler=sampler,
          tokenizer=tokenizer,
          chat_parser=None,
          env_name="",
          agent_name="",
          agent_config={"max_tool_calls": max_tool_calls},
          max_concurrency=4,
          config=rollout_worker.RolloutConfig(
              partial_rollout=True,
              max_prompt_length=1024,
              max_response_length=1024,
              max_tokens_to_generate=256,
              kv_cache_size=2048,
              eos_tokens=[151645, 151643],
              return_logprobs=True,
              openai_server_config=openai_wire.OpenAIServerConfig(
                  mode=openai_wire.OpenAIServerMode.RL_SESSION,
                  bind_host="127.0.0.1",
                  bind_port=0,
                  runner_name=openai_agent.RUNNER_NAME,
                  model_profile="qwen3",
                  max_turns=max_turns,
              ),
          ),
      )

  async def test_e2e_multi_turn_tool_calling_and_tito_prefix_hits(self):
    tok = openai_chat_testing.make_qwen3_tokenizer()
    scripted_replies = [
        (
            "<think>\nMultiply 14 by 23.\n</think>\n\n"
            '<tool_call>\n{"name": "calculate", "arguments": '
            '{"expression": "14 * 23"}}\n</tool_call><|im_end|>'
        ),
        (
            "<think>\nNow subtract 7 from 322.\n</think>\n\n"
            '<tool_call>\n{"name": "calculate", "arguments": '
            '{"expression": "322 - 7"}}\n</tool_call><|im_end|>'
        ),
        "Therefore the final value is #### 315<|im_end|>",
    ]
    sampler = _ScriptedSampler(
        tok,
        reply_fn=lambda req, idx: tok.encode(
            scripted_replies[idx], add_special_tokens=False
        ),
    )
    worker = self._make_worker(
        worker_id="rollout-agent-e2e", sampler=sampler, tokenizer=tok
    )
    try:
      await worker.start()
      req = datatypes.RolloutRequest(
          request_id="req-arith-1",
          prompt="Compute (14 * 23) - 7.",
          prompt_id="p-arith-1",
          group_index=0,
          max_turns=None,
          metadata={"gold_answer": "315"},
      )
      resp = cast(
          datatypes.RolloutResponse,
          await asyncio.wait_for(worker.generate(req), timeout=10.0),
      )
      self.assertEqual(resp.status, "COMPLETED")
      item = resp.payload
      self.assertIsInstance(item, datatypes.TrajectoryItem)
      assert isinstance(item, datatypes.TrajectoryItem)
      self.assertEqual(item.traj["status"], "SUCCEEDED")
      self.assertEqual(item.traj["trajectory_reward"], 1.0)
      self.assertEqual(len(item.traj["assistant_turn_lengths"]), 3)
      metrics = item.traj["session_metrics"]
      self.assertEqual(metrics["tito_prefix_hit_rate"], 1.0)
      self.assertEqual(metrics["model_turns"], 3.0)
      self.assertEqual(metrics["tool_calls"], 2.0)
      self.assertEqual(metrics["tool_errors"], 0.0)
      self.assertEqual(metrics["exact_match"], 1.0)
      self.assertEqual(
          len(item.traj["conversation_tokens"]),
          len(item.traj["conversation_masks"]),
      )
      self.assertGreater(sum(item.traj["conversation_masks"]), 0)
      # Verify tool outputs reached subsequent turns verbatim.
      self.assertIn('{"result": 322}', sampler.prompts_seen[1])
      self.assertIn('{"result": 315}', sampler.prompts_seen[2])
    finally:
      worker.stop()
      await worker.stop_openai_server()

  async def test_e2e_tool_error_recovery_and_sealed_max_turns_grading(self):
    tok = openai_chat_testing.make_qwen3_tokenizer()
    # Episode 1: invalid division-by-zero tool call, followed by self-repair.
    repair_replies = [
        (
            '<tool_call>\n{"name": "calculate", "arguments": '
            '{"expression": "10 / 0"}}\n</tool_call><|im_end|>'
        ),
        (
            '<tool_call>\n{"name": "calculate", "arguments": '
            '{"expression": "10 // 2"}}\n</tool_call><|im_end|>'
        ),
        "Fixed result: #### 5<|im_end|>",
    ]
    repair_sampler = _ScriptedSampler(
        tok,
        reply_fn=lambda req, idx: tok.encode(
            repair_replies[idx], add_special_tokens=False
        ),
    )
    worker = self._make_worker(
        worker_id="rollout-agent-repair", sampler=repair_sampler, tokenizer=tok
    )
    try:
      await worker.start()
      resp = cast(
          datatypes.RolloutResponse,
          await asyncio.wait_for(
              worker.generate(
                  datatypes.RolloutRequest(
                      request_id="req-repair",
                      prompt="Compute 10 // 2.",
                      prompt_id="p-repair",
                      group_index=0,
                      max_turns=None,
                      metadata={"gold_answer": "5"},
                  )
              ),
              timeout=10.0,
          ),
      )
      self.assertEqual(resp.status, "COMPLETED")
      item = cast(datatypes.TrajectoryItem, resp.payload)
      self.assertEqual(item.traj["status"], "SUCCEEDED")
      self.assertEqual(item.traj["trajectory_reward"], 1.0)
      self.assertEqual(item.traj["session_metrics"]["tool_errors"], 1.0)
      self.assertIn("Division by zero", repair_sampler.prompts_seen[1])
    finally:
      worker.stop()
      await worker.stop_openai_server()

    # Episode 2: server seals at max_turns=2 -> HTTP 400 on turn 3; runner
    # inspects `endpoint.get_terminal_reason()` and still grades turn 2's text.
    sealed_replies = [
        (
            '<tool_call>\n{"name": "calculate", "arguments": '
            '{"expression": "20 + 22"}}\n</tool_call><|im_end|>'
        ),
        (
            "Intermediate answer #### 42\n"
            '<tool_call>\n{"name": "calculate", "arguments": '
            '{"expression": "42 + 0"}}\n</tool_call><|im_end|>'
        ),
    ]
    sealed_sampler = _ScriptedSampler(
        tok,
        reply_fn=lambda req, idx: tok.encode(
            sealed_replies[idx], add_special_tokens=False
        ),
    )
    sealed_worker = self._make_worker(
        worker_id="rollout-agent-sealed",
        sampler=sealed_sampler,
        tokenizer=tok,
        max_turns=2,
    )
    try:
      await sealed_worker.start()
      resp = cast(
          datatypes.RolloutResponse,
          await asyncio.wait_for(
              sealed_worker.generate(
                  datatypes.RolloutRequest(
                      request_id="req-sealed",
                      prompt="Compute 20 + 22.",
                      prompt_id="p-sealed",
                      group_index=0,
                      max_turns=None,
                      metadata={"gold_answer": "42"},
                  )
              ),
              timeout=10.0,
          ),
      )
      self.assertEqual(resp.status, "COMPLETED")
      item = cast(datatypes.TrajectoryItem, resp.payload)
      self.assertEqual(item.traj["status"], "MAX_STEPS_REACHED")
      self.assertEqual(item.traj["trajectory_reward"], 1.0)
    finally:
      sealed_worker.stop()
      await sealed_worker.stop_openai_server()

  async def test_verifier_error_infra_error_and_cancellation(self):
    tok = openai_chat_testing.make_qwen3_tokenizer()
    in_turn = asyncio.Event()

    async def _hang_in_sampler(
        req: sampler_lib.SamplingRequest, call_idx: int
    ) -> None:
      del req, call_idx
      in_turn.set()
      await asyncio.sleep(60.0)

    sampler = _ScriptedSampler(
        tok,
        reply_fn=lambda req, idx: [151645],
        on_sample_start=_hang_in_sampler,
    )
    worker = self._make_worker(
        worker_id="rollout-agent-errors", sampler=sampler, tokenizer=tok
    )
    try:
      await worker.start()
      # Missing gold_answer fails fast as `RunnerVerifierError`, never 0.0.
      bad_resp = cast(
          datatypes.RolloutResponse,
          await asyncio.wait_for(
              worker.generate(
                  datatypes.RolloutRequest(
                      request_id="req-no-gold",
                      prompt="Compute 1 + 1.",
                      prompt_id="p-no-gold",
                      group_index=0,
                      max_turns=None,
                      metadata={},
                  )
              ),
              timeout=10.0,
          ),
      )
      self.assertEqual(bad_resp.status, "ERROR")
      self.assertIsNone(bad_resp.payload)
      self.assertIsNotNone(bad_resp.error)
      assert bad_resp.error is not None
      self.assertEqual(bad_resp.error.error_type, "TrajectoryError")
      self.assertIn("verifier_error", bad_resp.error.message)

      # Mid-turn cancellation propagates `asyncio.CancelledError` cleanly.
      runner = openai_agent.ToolAgentSessionRunner()
      assert worker.openai_base_url is not None
      endpoint = session_runner.SessionEndpoint(
          base_url=f"{worker.openai_base_url}/v1",
          model="tunix-policy",
          api_key="unused",
          session_id="s-infra",
          get_terminal_reason=lambda: None,
          end_generation=lambda: None,
      )
      # Posting to a missing session path yields HTTP 404 -> INFRA_ERROR.
      infra_outcome = await runner.run(
          request=datatypes.RolloutRequest(
              request_id="req-infra",
              prompt="Compute 1 + 1.",
              prompt_id="p-infra",
              group_index=0,
              metadata={"gold_answer": "2"},
          ),
          endpoint=endpoint,
          episode_timeout_s=10.0,
          teardown_timeout_s=5.0,
      )
      self.assertEqual(
          infra_outcome.exit_reason, session_runner.RunnerExitReason.INFRA_ERROR
      )
      self.assertIsNone(infra_outcome.reward)

      # Active worker episode cancelled via `worker.stop()` propagates
      # `asyncio.CancelledError` cleanly instead of hanging or scoring 0.0.
      gen_task = asyncio.create_task(
          worker.generate(
              datatypes.RolloutRequest(
                  request_id="req-cancel",
                  prompt="Wait forever.",
                  prompt_id="p-cancel",
                  group_index=0,
                  max_turns=None,
                  metadata={"gold_answer": "1"},
              )
          )
      )
      await asyncio.wait_for(in_turn.wait(), timeout=5.0)
      worker.stop()
      with self.assertRaises(asyncio.CancelledError):
        await asyncio.wait_for(gen_task, timeout=5.0)
    finally:
      worker.stop()
      await worker.stop_openai_server()


if __name__ == "__main__":
  absltest.main()
