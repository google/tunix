# Copyright 2026 Google LLC
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for R2Orch, PARL v4, and Recipe 4 paper-alignment extensions."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import types

from examples.swarm_parl import retrieval as parl_retrieval
from examples.swarm_parl import tasks as parl_tasks
from examples.swarm_parl import workflow as parl_wf
from examples.swarm_r2orch import paper_eval
from examples.swarm_r2orch import paper_serving
from examples.swarm_repair import deepswe_adapter


def test_split_qwen3_reasoning_handles_all_formats():
  r, c = paper_serving.split_qwen3_reasoning("<think>step 1\nstep 2</think>\n\\boxed{42}")
  assert r == "step 1\nstep 2"
  assert c == "\\boxed{42}"

  # Template-prefilled opening <think> where completion only contains </think>.
  r2, c2 = paper_serving.split_qwen3_reasoning("implicit reasoning</think>\nfinal")
  assert r2 == "implicit reasoning"
  assert c2 == "final"

  # Truncated think block with no closing tag.
  r3, c3 = paper_serving.split_qwen3_reasoning("<think>truncated derivation")
  assert r3 == "truncated derivation"
  assert c3 == ""

  # Non-thinking plain answer.
  r4, c4 = paper_serving.split_qwen3_reasoning("plain answer")
  assert r4 is None
  assert c4 == "plain answer"


def test_select_best_heldout_checkpoint(tmp_path: Path):
  for cyc, acc, ver in ((24, 44.37, 50), (49, 45.97, 100), (199, 40.17, 401)):
    hdir = tmp_path / "heldout_evals" / f"cycle-{cyc:04d}"
    hdir.mkdir(parents=True)
    (hdir / "eval_summary.json").write_text(
        json.dumps({"mean_acc": acc, "served_director": f"r2orch-director-v{ver:04d}"}),
        encoding="utf-8",
    )
    (tmp_path / "checkpoints" / "director" / f"step-{ver:08d}").mkdir(parents=True)
  ckpt, cyc, acc = paper_eval.select_best_heldout_checkpoint(tmp_path)
  assert ckpt == tmp_path / "checkpoints" / "director" / "step-00000100"
  assert cyc == 49
  assert acc == 45.97


def test_parl_v4_tools_and_widesearch_loader(tmp_path: Path):
  cmd_py = parl_wf.parse_director_action("<python_exec>print(6 * 7)</python_exec>")
  assert cmd_py.is_valid and cmd_py.action_kind == "python_exec"
  assert parl_wf.run_python_sandbox(cmd_py.query) == "42"

  cmd_find = parl_wf.parse_director_action("<find_in_doc>doc42 | Nobel Prize</find_in_doc>")
  assert cmd_find.is_valid and cmd_find.action_kind == "find_in_doc"
  assert cmd_find.docid == "doc42" and cmd_find.query == "Nobel Prize"

  ws_path = tmp_path / "widesearch.jsonl"
  ws_path.write_text(
      json.dumps({
          "instance_id": "ws-1",
          "query": "List capitals of France and Japan",
          "rows": [{"country": "France", "capital": "Paris"}, {"country": "Japan", "capital": "Tokyo"}],
      }) + "\n",
      encoding="utf-8",
  )
  pub, priv = parl_tasks.load_widesearch_tasks(ws_path)
  assert len(pub) == 1 and pub[0]["public"]["kind"] == "widesearch"
  assert len(priv["ws-1"]["sub_answers"]) == 2


def test_deepswe_collective_adapter_roundtrip():
  class _FakeSweEnv:
    def __init__(self):
      self.actions: list[str] = []
      self.closed = False
      self.final_reward_fn = lambda: 1.0

    def reset(self):
      return "Fix bug in foo.py"

    def step(self, action_str: str):
      self.actions.append(action_str)
      return types.SimpleNamespace(observation="pytest: 1 passed", done=False)

    def close(self):
      self.closed = True

  fake = _FakeSweEnv()
  adapter = deepswe_adapter.DeepSweCollectiveEnvironment(fake)

  async def _run():
    prompt = await adapter.initialize()
    assert "foo.py" in prompt
    res = await adapter.step("agent-1", "execute_bash", {"cmd": "pytest"})
    assert "1 passed" in res.observation
    assert "<function=execute_bash>" in fake.actions[0]
    reward = await adapter.settle("fixed")
    assert reward == 1.0
    await adapter.close()
    assert fake.closed

  asyncio.run(_run())
