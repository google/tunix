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

"""Unit tests for Stage 1 / 3a / 3b attempt recovery helpers."""

from __future__ import annotations

import asyncio
from concurrent import futures
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
import numpy as np
from tunix.rl.agentic.agents import agent_types
from tunix.rl.agentic.agents import base_agent
from tunix.rl.agentic.environments import base_environment
from tunix.rl.agentic.trajectory import rehydration
from tunix.rl.agentic.trajectory import tito_stream
from tunix.rl.common import datatypes
from tunix.rl.rollout import attempt_recovery
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout import episode_runner as episode_runner_lib
from tunix.rl.rollout import trajectory_collect_engine
from tunix.tests.rl import test_utils
from tunix.trajectory import base_store as store_lib
from tunix.trajectory import converter as converter_lib
from tunix.trajectory import in_memory_store
from tunix.trajectory import trajectory as trajectory_lib
from tunix.trajectory import trajectory_types


def _make_request(
    *,
    prompt_id: str = "p1",
    group_index: int = 0,
    orch_epoch: int = 0,
    rollout_attempt: int = 1,
    resume: bool = True,
) -> datatypes.RolloutRequest:
  return datatypes.RolloutRequest(
      request_id=(
          f"req_{prompt_id}_g{group_index}_o{orch_epoch}_a{rollout_attempt}"
      ),
      prompt="Solve",
      prompt_id=prompt_id,
      group_index=group_index,
      orch_epoch=orch_epoch,
      rollout_attempt=rollout_attempt,
      resume=resume,
  )


def _seed_store_attempt(
    store: in_memory_store.InMemoryTrajectoryStore[Any],
    traj_id: str,
    *,
    attempt: int = 1,
    status: str = "RUNNING",
    policy_version: int = 5,
    include_logprobs: bool = True,
    include_routed: bool = False,
    trailing_unpaired_agent: bool = False,
    final_reward: float | None = None,
    env_handle: dict[str, Any] | None = None,
) -> None:
  meta = trajectory_types.TunixTrajectoryMetadata(
      trajectory_id=traj_id,
      attempt=attempt,
      agent=trajectory_lib.Agent(name="a", version="1"),
      status=status,
      total_reward=1.0 + (final_reward or 0.0)
      if status == "SUCCEEDED"
      else None,
      final_reward=final_reward,
      env_handle=env_handle,
  )
  prefill = np.ones((3, 1, 2), dtype=np.int16) if include_routed else None
  store.add_step(
      trajectory_types.TunixEnvStep(
          step_id=0,
          source=trajectory_lib.Source.USER,
          message="Solve",
          env_tokens=np.array([10, 11], dtype=np.int32),
      ),
      meta,
  )
  store.add_step(
      trajectory_types.TunixAgentStep(
          step_id=1,
          source=trajectory_lib.Source.AGENT,
          message="a0",
          assistant_tokens=np.array([20, 21], dtype=np.int32),
          assistant_masks=np.array([1, 1], dtype=np.int32),
          logprobs=(
              np.array([-0.1, -0.2], dtype=np.float32)
              if include_logprobs
              else None
          ),
          policy_version=policy_version,
          prefill_routed_experts=prefill,
          prefill_start=0 if include_routed else None,
          prefill_num_context=2 if include_routed else None,
      ),
      meta,
  )
  store.add_step(
      trajectory_types.TunixEnvStep(
          step_id=2,
          source=trajectory_lib.Source.SYSTEM,
          message="o0",
          reward=1.0,
          done=(status == "SUCCEEDED"),
          env_tokens=(
              None
              if status == "SUCCEEDED"
              else np.array([30, 31], dtype=np.int32)
          ),
          env_masks=(
              None
              if status == "SUCCEEDED"
              else np.array([0, 0], dtype=np.int32)
          ),
      ),
      meta,
  )
  if trailing_unpaired_agent:
    store.add_step(
        trajectory_types.TunixAgentStep(
            step_id=3,
            source=trajectory_lib.Source.AGENT,
            message="a1_unpaired",
            assistant_tokens=np.array([22], dtype=np.int32),
            assistant_masks=np.array([1], dtype=np.int32),
            logprobs=np.array([-0.3], dtype=np.float32),
            policy_version=policy_version,
        ),
        meta,
    )


class _DummyEnv(base_environment.BaseTaskEnv):

  def __init__(self, max_steps: int = 3):
    super().__init__(task={"prompts": ["Solve"]}, max_steps=max_steps)
    self.closed = False
    self.swept_with: list[tuple[int, dict[str, Any] | None]] = []

  def _initial_observation(self):
    return "init"

  def _step_impl(self, action):
    del action
    return base_environment.EnvStepResult(
        observation=f"obs_{self.step_count}",
        reward=1.0,
        done=(self.step_count >= self.max_steps),
        info={},
    )

  def close(self):
    self.closed = True

  def sweep_stale_sandboxes(self, *, own_attempt, own_env_handle):
    self.swept_with.append((own_attempt, own_env_handle))
    return 1


class AttemptRecoveryTest(absltest.TestCase):

  def test_completed_rehydration_fresh_stale_and_missing_arrays(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(rollout_attempt=1)
    _seed_store_attempt(
        store,
        req.traj_id,
        attempt=1,
        status="SUCCEEDED",
        policy_version=5,
        final_reward=0.5,
    )

    # Fresh + all arrays -> Stage 1/3a 0-sandbox rehydration with final_reward.
    dec = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=4,
    )
    self.assertIsNone(dec.fenced)
    self.assertIsNotNone(dec.rehydrated_token_dict)
    assert dec.rehydrated_token_dict is not None
    self.assertEqual(dec.rehydrated_token_dict["trajectory_reward"], 1.5)

    # Stale policy version -> clean reset (rehydrated_token_dict is None).
    dec_stale = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=6,
    )
    self.assertIsNone(dec_stale.fenced)
    self.assertIsNone(dec_stale.rehydrated_token_dict)
    self.assertIsNone(dec_stale.parent_attempt)

    # Missing routed_experts when required -> clean reset.
    dec_missing = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=True,
        min_policy_version=4,
    )
    self.assertIsNone(dec_missing.rehydrated_token_dict)
    self.assertIsNone(dec_missing.parent_attempt)

    # Missing top-k arrays when required -> clean reset (no rehydration).
    dec_missing_topk = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=False,
        require_routed_experts=False,
        require_topk=True,
        min_policy_version=4,
    )
    self.assertIsNone(dec_missing_topk.fenced)
    self.assertIsNone(dec_missing_topk.rehydrated_token_dict)
    self.assertIsNone(dec_missing_topk.parent_attempt)
    self.assertEmpty(dec_missing_topk.prefix_steps)

  def test_running_prefix_clean_resets_when_topk_required_and_absent(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(rollout_attempt=1)
    _seed_store_attempt(
        store,
        req.traj_id,
        attempt=1,
        status="RUNNING",
        policy_version=5,
        include_logprobs=True,
        env_handle={"claim_uid": "u1"},
    )
    # Without top-k required, Stage 3a prefix resumption proceeds.
    dec_keep = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        require_topk=False,
        min_policy_version=5,
    )
    self.assertEqual(dec_keep.parent_attempt, 1)
    self.assertLen(dec_keep.prefix_steps, 3)

    # With require_topk=True and no stored top-k arrays, clean-reset instead
    # of inheriting turns with topk=None into TitoTokenStream.
    dec_reset = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=False,
        require_routed_experts=False,
        require_topk=True,
        min_policy_version=5,
    )
    self.assertIsNone(dec_reset.fenced)
    self.assertIsNone(dec_reset.rehydrated_token_dict)
    self.assertIsNone(dec_reset.parent_attempt)
    self.assertEmpty(dec_reset.prefix_steps)
    self.assertIsNone(dec_reset.stored_metadata)
    self.assertIsNone(dec_reset.prev_env_handle)

  def test_invalid_and_unknown_statuses_not_rehydrated_as_completed(self):
    for bad_status in ("TIMEOUT", "ENV_TIMEOUT", "COMPLETED"):
      with self.subTest(status=bad_status):
        store = in_memory_store.InMemoryTrajectoryStore()
        req = _make_request(prompt_id=f"p_bad_{bad_status}", rollout_attempt=1)
        _seed_store_attempt(
            store,
            req.traj_id,
            attempt=1,
            status=bad_status,
            policy_version=5,
            include_logprobs=True,
        )
        dec = attempt_recovery.evaluate_resume_preflight(
            store,
            req,
            overlong_filter=False,
            require_logprobs=True,
            require_routed_experts=False,
            min_policy_version=4,
            max_policy_version=5,
        )
        self.assertIsNone(dec.fenced)
        self.assertIsNone(dec.rehydrated_token_dict)
        if bad_status == "TIMEOUT":
          self.assertIsNone(dec.parent_attempt)
          self.assertEmpty(dec.prefix_steps)
        else:
          self.assertEqual(dec.parent_attempt, 1)
          self.assertLen(dec.prefix_steps, 3)

  def test_fencing_checks_max_attempt_including_collision_and_superseded(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req2 = _make_request(rollout_attempt=1)
    _seed_store_attempt(store, req2.traj_id, attempt=2, status="RUNNING")
    dec_col = attempt_recovery.evaluate_resume_preflight(
        store,
        req2,
        overlong_filter=False,
        require_logprobs=False,
        require_routed_experts=False,
    )
    self.assertEqual(dec_col.fenced, datatypes.RolloutStatus.ATTEMPT_COLLISION)

    _seed_store_attempt(store, req2.traj_id, attempt=3, status="RUNNING")
    dec_sup = attempt_recovery.evaluate_resume_preflight(
        store,
        req2,
        overlong_filter=False,
        require_logprobs=False,
        require_routed_experts=False,
    )
    self.assertEqual(dec_sup.fenced, datatypes.RolloutStatus.SUPERSEDED)

  def test_partial_trim_unpaired_agent_and_k1_clean_reset(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(rollout_attempt=1)
    _seed_store_attempt(
        store,
        req.traj_id,
        attempt=1,
        status="RUNNING",
        policy_version=5,
        trailing_unpaired_agent=True,
        env_handle={"claim_uid": "u1"},
    )
    dec = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=5,
    )
    self.assertIsNone(dec.fenced)
    self.assertIsNone(dec.rehydrated_token_dict)
    self.assertEqual(dec.parent_attempt, 1)
    self.assertLen(dec.prefix_steps, 3)
    self.assertEqual(dec.prev_env_handle, {"claim_uid": "u1"})

    # k=1 (prompt-only) clean-resets.
    req_k1 = _make_request(prompt_id="p_k1", rollout_attempt=1)
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=req_k1.traj_id,
        attempt=1,
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="RUNNING",
    )
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="hi",
            env_tokens=np.array([10], dtype=np.int32),
        ),
        meta,
    )
    dec_k1 = attempt_recovery.evaluate_resume_preflight(
        store,
        req_k1,
        overlong_filter=False,
        require_logprobs=False,
        require_routed_experts=False,
    )
    self.assertIsNone(dec_k1.parent_attempt)
    self.assertEmpty(dec_k1.prefix_steps)

  def test_stage3b_post_acquire_recheck_destroys_sandbox_and_sweeps(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(rollout_attempt=2)
    _seed_store_attempt(store, req.traj_id, attempt=1, status="RUNNING")

    # Happy path: commits Stage 3b and sweeps older sandboxes.
    env_ok = _DummyEnv()
    meta3 = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=req.traj_id,
        attempt=3,
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="RUNNING",
    )
    status = attempt_recovery.commit_stage3b_and_sweep(
        store,
        env_ok,
        meta3,
        own_attempt=3,
        parent_attempt=1,
        keep_steps=3,
        env_handle={"claim_uid": "u3"},
    )
    self.assertIsNone(status)
    self.assertFalse(env_ok.closed)
    self.assertEqual(env_ok.swept_with, [(3, {"claim_uid": "u3"})])
    self.assertEqual(store.get_attempt_caps(req.traj_id, 3), [(1, 3)])
    self.assertEqual(
        store.get_trajectories_metadata([req.traj_id])[req.traj_id].env_handle,
        {"claim_uid": "u3"},
    )

    # Late attempt 2 arrives after 3 committed -> closes sandbox, SUPERSEDED.
    env_late = _DummyEnv()
    meta2 = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=req.traj_id,
        attempt=2,
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="RUNNING",
    )
    status_late = attempt_recovery.commit_stage3b_and_sweep(
        store,
        env_late,
        meta2,
        own_attempt=2,
        parent_attempt=1,
        keep_steps=3,
        env_handle={"claim_uid": "u2"},
    )
    self.assertEqual(status_late, datatypes.RolloutStatus.SUPERSEDED)
    self.assertTrue(env_late.closed)
    self.assertEmpty(env_late.swept_with)
    self.assertNotIn(2, store.get_attempt_ids(req.traj_id))

    # Missing metadata fails loudly instead of silently skipping fencing.
    with self.assertRaisesRegex(RuntimeError, "without initialized"):
      attempt_recovery.commit_stage3b_and_sweep(
          store,
          _DummyEnv(),
          None,
          own_attempt=4,
          parent_attempt=None,
          keep_steps=0,
          env_handle=None,
      )

    # Partial resume against a store without resume_attempt closes env & raises.
    class _UnfencedStore(in_memory_store.InMemoryTrajectoryStore[Any]):

      def resume_attempt(self, metadata, *, parent_attempt=None, keep_steps=0):
        del metadata, parent_attempt, keep_steps
        raise NotImplementedError("flat store")

    env_unfenced = _DummyEnv()
    with self.assertRaisesRegex(
        RuntimeError, "does not support resume_attempt"
    ):
      attempt_recovery.commit_stage3b_and_sweep(
          _UnfencedStore(),
          env_unfenced,
          trajectory_types.TunixTrajectoryMetadata(
              trajectory_id="t_unfenced",
              attempt=2,
              agent=trajectory_lib.Agent(name="a", version="1"),
              status="RUNNING",
          ),
          own_attempt=2,
          parent_attempt=1,
          keep_steps=3,
          env_handle={"claim_uid": "u_unfenced"},
      )
    self.assertTrue(env_unfenced.closed)
    self.assertEmpty(env_unfenced.swept_with)

  def test_resumed_collect_engine_respects_total_max_steps_and_no_step_upserts(
      self,
  ):
    class _CurStepAgent(base_agent.ConversationAgentBase):
      """ConversationAgentBase subclass that requires cur_step & step sync."""

      def __init__(self):
        super().__init__(system_prompt="You are a coder.")
        self.cur_step: agent_types.Step | None = None

      def reset(self) -> None:
        super().reset()
        self.cur_step = None

      def update_from_env(self, observation, reward, done, info=None, **kwargs):
        del kwargs
        super().update_from_env(observation, reward, done, info)
        self.cur_step = agent_types.Step(observation=observation)

      def hydrate_from_trajectory(self, resume, messages):
        super().hydrate_from_trajectory(resume, messages)
        last_obs = resume.steps[-1].observation if resume.steps else None
        self.cur_step = agent_types.Step(observation=last_obs)

      def update_from_model(self, response: str, **kwargs):
        del kwargs
        assert self.cur_step is not None, "cur_step must be hydrated first"
        step = self.cur_step
        step.model_response = response
        self._trajectory.steps.append(step)
        self._messages.append({"role": "assistant", "content": response})
        self.step += 1
        return agent_types.Action(action="act")

    for tracked in (True, False):
      mode = "Token" if tracked else "Conversation"
      with self.subTest(tracked=tracked, mode=mode):
        store = in_memory_store.InMemoryTrajectoryStore()
        traj_id = f"traj_resume_max_steps_{mode}"
        _seed_store_attempt(store, traj_id, attempt=1, status="RUNNING")
        stored1 = store.get_trajectories([traj_id], strict=False)[traj_id]
        resume_tunix = converter_lib.to_tunix_trajectory(stored1)

        meta2 = trajectory_types.TunixTrajectoryMetadata(
            trajectory_id=traj_id,
            attempt=2,
            agent=trajectory_lib.Agent(name="a", version="1"),
            status="RUNNING",
        )
        store.resume_attempt(meta2, parent_attempt=1, keep_steps=3)

        env = _DummyEnv(max_steps=2)
        agent = _CurStepAgent()
        seen_chat_inputs: list[list[dict[str, Any]] | None] = []

        def _make_model_call(sink: list[list[dict[str, Any]] | None]):
          def _model_call(
              chat_input,
              env_arg,
              max_generation_steps=None,
              **kwargs,
          ):
            del env_arg, max_generation_steps
            sink.append(
                [dict(m) for m in chat_input]
                if chat_input is not None
                else None
            )
            prompt_ids = kwargs.get("prompt_token_ids")
            if prompt_ids is None:
              prompt_ids = [10, 11, 20, 21, 30, 31]
            return base_rollout.RolloutOutput(
                text=["a1"],
                logits=None,
                tokens=[np.array([40, 41], dtype=np.int32)],
                left_padded_prompt_tokens=np.asarray(
                    prompt_ids, dtype=np.int32
                ).reshape(1, -1),
                prompt_lengths=np.array([len(prompt_ids)], dtype=np.int32),
                logprobs=[np.array([-0.4, -0.5], dtype=np.float32)],
            )

          return _model_call

        engine = trajectory_collect_engine.TrajectoryCollectEngine(
            agent=agent,
            env=env,
            model_call=_make_model_call(seen_chat_inputs),
            tokenizer=test_utils.MockTokenizer() if tracked else None,
            chat_parser=test_utils.MockChatParser() if tracked else None,
            trajectory_store=store,
            metadata=meta2,
            policy_version=6,
            resume_trajectory=resume_tunix,
        )
        res = asyncio.run(engine.collect(mode=mode))
        # Leading system prompt and prior turns preserved in BOTH modes.
        self.assertEqual(
            agent.chat_completions[0],
            {"role": "system", "content": "You are a coder."},
        )
        self.assertEqual(agent.chat_completions[1]["role"], "user")
        if not tracked:
          self.assertLen(seen_chat_inputs, 1)
          assert seen_chat_inputs[0] is not None
          self.assertEqual(
              seen_chat_inputs[0][0],
              {"role": "system", "content": "You are a coder."},
          )
          self.assertEqual(seen_chat_inputs[0][1]["role"], "user")
        self.assertEqual(agent.step, 2)
        if tracked:
          # Inherited 1 turn + 1 new turn == max_steps (2).
          self.assertEqual(res["assistant_turn_lengths"], [2, 2])
          self.assertEqual(res["policy_versions"], [5, 6])
        stitched = store.get_trajectories([traj_id])[traj_id]
        self.assertEqual(stitched.attempt, 2)
        self.assertLen(stitched.steps, 5)
        self.assertEqual([s.step_id for s in stitched.steps], [0, 1, 2, 3, 4])

  def test_tito_stream_seed_prefix_is_atomic_on_validation_error(self):
    stream = tito_stream.TitoTokenStream()
    bad_resume = agent_types.Trajectory(
        prompt_tokens=np.array([10, 11], dtype=np.int32),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([20, 21], dtype=np.int32),
                assistant_masks=np.array([1], dtype=np.int32),
            )
        ],
    )
    with self.assertRaisesRegex(
        ValueError, "assistant_masks length 1 != assistant_tokens length 2"
    ):
      stream.seed_prefix(bad_resume)
    self.assertIsNone(stream.prompt_tokens)
    self.assertEqual(stream.num_turns, 0)

    bad_env_resume = agent_types.Trajectory(
        prompt_tokens=np.array([10, 11], dtype=np.int32),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([20, 21], dtype=np.int32),
                assistant_masks=np.array([1, 1], dtype=np.int32),
                env_tokens=np.array([30], dtype=np.int32),
                env_masks=None,
            )
        ],
    )
    with self.assertRaisesRegex(ValueError, "env_masks"):
      stream.seed_prefix(bad_env_resume)
    self.assertIsNone(stream.prompt_tokens)
    self.assertEqual(stream.num_turns, 0)

    nonzero_env_mask = agent_types.Trajectory(
        prompt_tokens=np.array([10, 11], dtype=np.int32),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([20, 21], dtype=np.int32),
                assistant_masks=np.array([1, 1], dtype=np.int32),
                env_tokens=np.array([30, 31], dtype=np.int32),
                env_masks=np.array([0, 1], dtype=np.int32),
            )
        ],
    )
    with self.assertRaisesRegex(ValueError, "only zeros"):
      stream.seed_prefix(nonzero_env_mask)
    self.assertIsNone(stream.prompt_tokens)

    noncontiguous_asst = agent_types.Trajectory(
        prompt_tokens=np.array([10, 11], dtype=np.int32),
        steps=[
            agent_types.Step(
                assistant_tokens=np.array([20, 21, 22], dtype=np.int32),
                assistant_masks=np.array([1, 0, 1], dtype=np.int32),
            )
        ],
    )
    with self.assertRaisesRegex(ValueError, "contiguous prefix"):
      stream.seed_prefix(noncontiguous_asst)
    self.assertIsNone(stream.prompt_tokens)

    for bad_plen in (0, 3):
      with self.subTest(prompt_length=bad_plen):
        bad_len_traj = agent_types.Trajectory(
            prompt_tokens=np.array([10, 11], dtype=np.int32),
            prompt_length=bad_plen,
            steps=[],
        )
        with self.assertRaisesRegex(ValueError, "prompt_length"):
          stream.seed_prefix(bad_len_traj)
        self.assertIsNone(stream.prompt_tokens)

    # Empty-steps seed marks the stream as seeded and blocks double-seeding.
    empty_steps_traj = agent_types.Trajectory(
        prompt_tokens=np.array([10, 11], dtype=np.int32),
        prompt_length=2,
        steps=[],
    )
    stream.seed_prefix(empty_steps_traj)
    with self.assertRaisesRegex(ValueError, "non-empty TitoTokenStream"):
      stream.seed_prefix(empty_steps_traj)

  def test_max_policy_version_rejects_post_rollback_future_trajectories(self):
    # 1. Post-rollback future policy_version (pv=5 > max_policy_version=3,
    #    min_policy_version=2) is rejected for COMPLETED, RUNNING, and FAILED.
    for status in ("SUCCEEDED", "RUNNING", "FAILED"):
      with self.subTest(future_status=status):
        store = in_memory_store.InMemoryTrajectoryStore()
        req = _make_request(prompt_id=f"p_future_{status}", rollout_attempt=1)
        _seed_store_attempt(
            store,
            req.traj_id,
            attempt=1,
            status=status,
            policy_version=5,
            env_handle={"claim_uid": "u1"},
        )
        dec = attempt_recovery.evaluate_resume_preflight(
            store,
            req,
            overlong_filter=False,
            require_logprobs=True,
            require_routed_experts=False,
            min_policy_version=2,
            max_policy_version=3,
        )
        self.assertIsNone(dec.fenced)
        self.assertIsNone(dec.rehydrated_token_dict)
        self.assertIsNone(dec.parent_attempt)
        self.assertEmpty(dec.prefix_steps)
        self.assertIsNone(dec.stored_metadata)
        self.assertIsNone(dec.prev_env_handle)

        # 3. max_policy_version=None preserves lower-bound-only behavior.
        dec_unbounded = attempt_recovery.evaluate_resume_preflight(
            store,
            req,
            overlong_filter=False,
            require_logprobs=True,
            require_routed_experts=False,
            min_policy_version=2,
            max_policy_version=None,
        )
        self.assertIsNone(dec_unbounded.fenced)
        if status == "SUCCEEDED":
          self.assertIsNotNone(dec_unbounded.rehydrated_token_dict)
        else:
          self.assertEqual(dec_unbounded.parent_attempt, 1)
          self.assertLen(dec_unbounded.prefix_steps, 3)

    # 2. Boundary pv == max_policy_version (3 == 3) is accepted for both
    #    COMPLETED and RUNNING.
    for status in ("SUCCEEDED", "RUNNING"):
      with self.subTest(boundary_status=status):
        store = in_memory_store.InMemoryTrajectoryStore()
        req = _make_request(prompt_id=f"p_bound_{status}", rollout_attempt=1)
        _seed_store_attempt(
            store,
            req.traj_id,
            attempt=1,
            status=status,
            policy_version=3,
            env_handle={"claim_uid": "u1"},
        )
        dec = attempt_recovery.evaluate_resume_preflight(
            store,
            req,
            overlong_filter=False,
            require_logprobs=True,
            require_routed_experts=False,
            min_policy_version=2,
            max_policy_version=3,
        )
        self.assertIsNone(dec.fenced)
        if status == "SUCCEEDED":
          self.assertIsNotNone(dec.rehydrated_token_dict)
        else:
          self.assertEqual(dec.parent_attempt, 1)
          self.assertLen(dec.prefix_steps, 3)

    # 4. Fail-closed when max_policy_version is set and stored step omits pv.
    store_missing_pv = in_memory_store.InMemoryTrajectoryStore()
    req_no_min = _make_request(prompt_id="p_missing_pv", rollout_attempt=1)
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=req_no_min.traj_id,
        attempt=1,
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="SUCCEEDED",
    )
    store_missing_pv.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="Solve",
            env_tokens=np.array([10, 11], dtype=np.int32),
        ),
        meta,
    )
    store_missing_pv.add_step(
        trajectory_types.TunixAgentStep(
            step_id=1,
            source=trajectory_lib.Source.AGENT,
            message="a0",
            assistant_tokens=np.array([20, 21], dtype=np.int32),
            assistant_masks=np.array([1, 1], dtype=np.int32),
            logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            policy_version=None,
        ),
        meta,
    )
    store_missing_pv.add_step(
        trajectory_types.TunixEnvStep(
            step_id=2,
            source=trajectory_lib.Source.SYSTEM,
            message="o0",
            reward=1.0,
            done=True,
        ),
        meta,
    )
    dec_missing_pv = attempt_recovery.evaluate_resume_preflight(
        store_missing_pv,
        req_no_min,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        max_policy_version=3,
    )
    self.assertIsNone(dec_missing_pv.rehydrated_token_dict)
    self.assertIsNone(dec_missing_pv.parent_attempt)

  def test_per_turn_rollback_truncation_keeps_valid_turns_and_blocks_rung_a(
      self,
  ):
    for status in ("SUCCEEDED", "RUNNING"):
      with self.subTest(status=status):
        store = in_memory_store.InMemoryTrajectoryStore()
        req = _make_request(
            prompt_id=f"p_mix_{status}", orch_epoch=1, rollout_attempt=0
        )
        meta = trajectory_types.TunixTrajectoryMetadata(
            trajectory_id=req.traj_id,
            attempt=store_lib.encode_attempt(0, 0),
            agent=trajectory_lib.Agent(name="a", version="1"),
            status=status,
            total_reward=3.5 if status == "SUCCEEDED" else None,
            final_reward=0.5 if status == "SUCCEEDED" else None,
            env_handle={"claim_uid": "live_pod_1", "lease_expires_at": 9e9},
        )
        store.add_step(
            trajectory_types.TunixEnvStep(
                step_id=0,
                source=trajectory_lib.Source.USER,
                message="Solve",
                env_tokens=np.array([10, 11], dtype=np.int32),
            ),
            meta,
        )
        # Mixed policy versions [pv=2, pv=3, pv=4] across 3 turns.
        for turn_idx, pv in enumerate((2, 3, 4)):
          store.add_step(
              trajectory_types.TunixAgentStep(
                  step_id=1 + 2 * turn_idx,
                  source=trajectory_lib.Source.AGENT,
                  message=f"a{turn_idx}",
                  assistant_tokens=np.array([20 + turn_idx], dtype=np.int32),
                  assistant_masks=np.array([1], dtype=np.int32),
                  logprobs=np.array([-0.1], dtype=np.float32),
                  policy_version=pv,
              ),
              meta,
          )
          is_last = turn_idx == 2 and status == "SUCCEEDED"
          store.add_step(
              trajectory_types.TunixEnvStep(
                  step_id=2 + 2 * turn_idx,
                  source=trajectory_lib.Source.SYSTEM,
                  message=f"o{turn_idx}",
                  reward=1.0,
                  done=is_last,
                  env_tokens=(
                      None
                      if is_last
                      else np.array([30 + turn_idx], dtype=np.int32)
                  ),
                  env_masks=None if is_last else np.array([0], dtype=np.int32),
              ),
              meta,
          )

        # Rollback to cur_policy_version=3 keeps turns pv=2, pv=3 (5 steps),
        # truncates pv=4, forces is_completed=False, and clears prev_env_handle
        # so Rung A Live Takeover is strictly blocked.
        dec = attempt_recovery.evaluate_resume_preflight(
            store,
            req,
            overlong_filter=False,
            require_logprobs=True,
            require_routed_experts=False,
            min_policy_version=2,
            max_policy_version=3,
        )
        self.assertIsNone(dec.fenced)
        self.assertIsNone(dec.rehydrated_token_dict)
        self.assertEqual(dec.parent_attempt, 1)
        self.assertLen(dec.prefix_steps, 5)
        self.assertEqual([s.step_id for s in dec.prefix_steps], [0, 1, 2, 3, 4])
        self.assertIsNone(dec.prev_env_handle)
        assert dec.stored_metadata is not None
        self.assertEqual(dec.stored_metadata.status, "RUNNING")
        self.assertIsNone(dec.stored_metadata.final_reward)
        self.assertIsNone(dec.stored_metadata.total_reward)

  def test_expired_env_handle_cleared_while_fresh_handle_preserved(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(prompt_id="p_ttl", rollout_attempt=1)
    _seed_store_attempt(
        store,
        req.traj_id,
        attempt=1,
        status="RUNNING",
        policy_version=3,
        env_handle={"claim_uid": "pod_ttl", "lease_expires_at": 1000.0},
    )
    dec_fresh = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=2,
        max_policy_version=3,
        now_s=999.0,
    )
    self.assertEqual(
        dec_fresh.prev_env_handle,
        {"claim_uid": "pod_ttl", "lease_expires_at": 1000.0},
    )
    dec_expired = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=2,
        max_policy_version=3,
        now_s=1000.0,
    )
    self.assertIsNone(dec_expired.prev_env_handle)
    self.assertEqual(dec_expired.parent_attempt, 1)
    self.assertLen(dec_expired.prefix_steps, 3)

  def test_episode_runner_recover_timeout_falls_back_to_clean_reset(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(prompt_id="p_timeout", rollout_attempt=1)
    _seed_store_attempt(
        store,
        req.traj_id,
        attempt=1,
        status="RUNNING",
        policy_version=3,
        env_handle={"claim_uid": "hung_pod"},
    )
    preflight = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
    )
    release_recover = threading.Event()
    replacement_envs: list[_DummyEnv] = []

    class _BlockedRecoverEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        release_recover.wait(timeout=5.0)
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.RECOVERED,
            keep_steps=3,
            rung="live_takeover",
        )

    def _fresh_env() -> _DummyEnv:
      env = _DummyEnv()
      replacement_envs.append(env)
      return env

    timed_out_env = _BlockedRecoverEnv()
    runner = episode_runner_lib.EpisodeRunner(
        traj_id=req.traj_id,
        request=req,
        sampler=mock.MagicMock(),
        env_client=timed_out_env,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
        preflight=preflight,
        recover_timeout_s=0.02,
        env_reset_factory=_fresh_env,
    )

    async def _run_timeout() -> tuple[Any, Any, Any]:
      res = await runner._prepare_resume_state()
      release_recover.set()
      # Wait briefly for deferred close callback to close timed_out_env.
      for _ in range(50):
        if timed_out_env.closed:
          break
        await asyncio.sleep(0.01)
      return res

    resume_traj, initial_reset, early_resp = asyncio.run(_run_timeout())
    self.assertIsNone(resume_traj)
    self.assertIsNotNone(initial_reset)
    self.assertIsNone(early_resp)
    self.assertLen(replacement_envs, 1)
    self.assertIs(runner.env, replacement_envs[0])
    self.assertTrue(timed_out_env.closed)
    self.assertEqual(store.get_attempt_caps(req.traj_id, 2), [])

  def test_extract_env_handle_ignores_empty_dicts(self):
    env = _DummyEnv()
    env.env_handle = {"claim_uid": "from_attr"}
    self.assertEqual(
        rehydration.extract_env_handle(env, {"env_handle": {}}),
        {"claim_uid": "from_attr"},
    )
    env.env_handle = {}
    self.assertIsNone(rehydration.extract_env_handle(env, {"env_handle": {}}))

  def test_prepare_resume_state_clean_reset_handle_and_error_cleanup(self):
    # 1. CLEAN_RESET with initial_observation skips env.reset() yet extracts
    #    handle from initial_info["env_handle"] for Stage 3b commit & sweep.
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(prompt_id="p_obs_reset", rollout_attempt=1)
    _seed_store_attempt(store, req.traj_id, attempt=1, status="RUNNING")
    reset_calls = 0
    swept_handles: list[Any] = []

    class _ObsCleanResetEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
            keep_steps=0,
            rung="clean_with_obs",
            initial_observation="pre_obs",
            initial_info={"env_handle": {"claim_uid": "obs_pod"}},
        )

      def reset(self):
        nonlocal reset_calls
        reset_calls += 1
        return "unexpected_reset", {}

      def sweep_stale_sandboxes(self, *, own_attempt, own_env_handle=None):
        del own_attempt
        swept_handles.append(own_env_handle)

    runner = episode_runner_lib.EpisodeRunner(
        traj_id=req.traj_id,
        request=req,
        sampler=mock.MagicMock(),
        env_client=_ObsCleanResetEnv(),
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
    )
    resume_traj, initial_reset, early_resp = asyncio.run(
        runner._prepare_resume_state()
    )
    self.assertIsNone(resume_traj)
    self.assertIsNone(early_resp)
    self.assertEqual(reset_calls, 0)
    self.assertIsNotNone(initial_reset)
    assert initial_reset is not None
    self.assertEqual(initial_reset[0], "pre_obs")
    self.assertEqual(swept_handles, [{"claim_uid": "obs_pod"}])

    # 2. CLEAN_RESET with pre-allocated env_handle and initial_observation=None
    #    still runs env.reset() before Stage 3b and commits reset-time handle.
    req2 = _make_request(prompt_id="p_prealloc_reset", rollout_attempt=1)
    _seed_store_attempt(store, req2.traj_id, attempt=1, status="RUNNING")
    reset_calls_2 = 0
    swept_handles_2: list[Any] = []

    class _PreallocCleanResetEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
            keep_steps=0,
            rung="prealloc",
            env_handle={"claim_uid": "prealloc_pod"},
        )

      def reset(self):
        nonlocal reset_calls_2
        reset_calls_2 += 1
        self.env_handle = {"claim_uid": "reset_updated_pod"}
        return "fresh_obs", {"env_handle": {}}

      def sweep_stale_sandboxes(self, *, own_attempt, own_env_handle=None):
        del own_attempt
        swept_handles_2.append(own_env_handle)

    runner2 = episode_runner_lib.EpisodeRunner(
        traj_id=req2.traj_id,
        request=req2,
        sampler=mock.MagicMock(),
        env_client=_PreallocCleanResetEnv(),
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
    )
    resume_traj2, initial_reset2, early_resp2 = asyncio.run(
        runner2._prepare_resume_state()
    )
    self.assertIsNone(resume_traj2)
    self.assertIsNone(early_resp2)
    self.assertEqual(reset_calls_2, 1)
    self.assertIsNotNone(initial_reset2)
    assert initial_reset2 is not None
    self.assertEqual(initial_reset2[0], "fresh_obs")
    self.assertGreaterEqual(initial_reset2[2], 0.0)
    self.assertEqual(swept_handles_2, [{"claim_uid": "reset_updated_pod"}])

    # 3. Synchronous exception in env.recover() closes self.env immediately.
    req3 = _make_request(prompt_id="p_recover_err", rollout_attempt=1)
    _seed_store_attempt(store, req3.traj_id, attempt=1, status="RUNNING")

    class _RaisingRecoverEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        raise RuntimeError("recover boom")

    raising_env = _RaisingRecoverEnv()
    runner3 = episode_runner_lib.EpisodeRunner(
        traj_id=req3.traj_id,
        request=req3,
        sampler=mock.MagicMock(),
        env_client=raising_env,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
    )
    with self.assertRaisesRegex(RuntimeError, "recover boom"):
      asyncio.run(runner3._prepare_resume_state())
    self.assertTrue(raising_env.closed)

    # 4. Cancellation while env.recover() is blocked defers env.close() until
    #    recover() exits and retrieves any exception without loop warnings.
    req4 = _make_request(prompt_id="p_cancel_rec", rollout_attempt=1)
    _seed_store_attempt(store, req4.traj_id, attempt=1, status="RUNNING")
    entered = threading.Event()
    release = threading.Event()
    cancel_closed = threading.Event()

    class _CancelRecoverEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        entered.set()
        release.wait(timeout=5.0)
        raise RuntimeError("late recover failure after cancel")

      def close(self):
        super().close()
        cancel_closed.set()

    cancel_env = _CancelRecoverEnv()
    runner4 = episode_runner_lib.EpisodeRunner(
        traj_id=req4.traj_id,
        request=req4,
        sampler=mock.MagicMock(),
        env_client=cancel_env,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
    )
    loop_exceptions: list[dict[str, Any]] = []

    async def _run_cancel() -> None:
      loop = asyncio.get_running_loop()
      loop.set_exception_handler(lambda _, ctx: loop_exceptions.append(ctx))
      task = asyncio.create_task(runner4._prepare_resume_state())
      await asyncio.to_thread(entered.wait, 5.0)
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task
      # Env must not be closed while recover() is still running.
      self.assertFalse(cancel_env.closed)
      release.set()
      self.assertTrue(await asyncio.to_thread(cancel_closed.wait, 5.0))

    asyncio.run(_run_cancel())
    self.assertTrue(cancel_env.closed)
    self.assertEqual(loop_exceptions, [])

  def _assert_post_recover_stale_fallback(
      self,
      label: str,
      prefix_pv: int,
      live_bounds: tuple[int, int],
  ) -> None:
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(
        prompt_id=f"p_ec1_{label}",
        rollout_attempt=1,
    )
    req.target_policy_version = prefix_pv
    _seed_store_attempt(
        store,
        req.traj_id,
        attempt=1,
        status="RUNNING",
        policy_version=prefix_pv,
        env_handle={"claim_uid": f"stale_pod_{label}"},
    )
    # Stage 2 preflight passes with the pre-sync bounds.
    preflight = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=0,
        max_policy_version=prefix_pv,
    )
    self.assertLen(preflight.prefix_steps, 3)

    bounds = [0, prefix_pv]
    fresh_reset_calls = 0
    swept_handles: list[Any] = []

    class _RecoveredEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, own_attempt
        # Simulate concurrent post_weight_sync updating bounds mid-recover.
        bounds[0], bounds[1] = live_bounds
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.RECOVERED,
            keep_steps=len(steps_prefix),
            env_handle={"claim_uid": f"dirty_recovered_{label}"},
            rung="live_takeover",
        )

    class _FreshResetEnv(_DummyEnv):

      def reset(self):
        nonlocal fresh_reset_calls
        fresh_reset_calls += 1
        self.env_handle = {"claim_uid": f"fresh_clean_{label}"}
        return "fresh_obs", {"env_handle": self.env_handle}

      def sweep_stale_sandboxes(self, *, own_attempt, own_env_handle=None):
        del own_attempt
        swept_handles.append(own_env_handle)

    recovered_env = _RecoveredEnv()
    fresh_env = _FreshResetEnv()
    runner = episode_runner_lib.EpisodeRunner(
        traj_id=req.traj_id,
        request=req,
        sampler=mock.MagicMock(),
        env_client=recovered_env,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        policy_version_bounds_fn=lambda: (bounds[0], bounds[1]),
        trajectory_store=store,
        preflight=preflight,
        env_reset_factory=lambda: fresh_env,
    )
    resume_traj, initial_reset, early_resp = asyncio.run(
        runner._prepare_resume_state()
    )
    self.assertIsNone(early_resp)
    self.assertIsNone(resume_traj)
    self.assertTrue(recovered_env.closed)
    self.assertIs(runner.env, fresh_env)
    self.assertEqual(fresh_reset_calls, 1)
    self.assertIsNotNone(initial_reset)
    assert initial_reset is not None
    self.assertEqual(initial_reset[0], "fresh_obs")
    self.assertEqual(
        swept_handles, [{"claim_uid": f"fresh_clean_{label}"}]
    )
    # Attempt 2 committed with 0 inherited prefix steps (clean reset).
    stitched = store.get_trajectories([req.traj_id], strict=False)[req.traj_id]
    self.assertEqual(stitched.attempt, 2)
    self.assertEmpty(stitched.steps)

  def test_post_recover_stale_floor_bump_discards_prefix_and_resets_cleanly(
      self,
  ):
    for label, prefix_pv, live_bounds in (
        ("forward_floor_bump", 1, (2, 3)),
        ("rollback_upper_bound", 4, (1, 3)),
    ):
      with self.subTest(case=label):
        self._assert_post_recover_stale_fallback(label, prefix_pv, live_bounds)

  def test_deferred_env_close_survives_event_loop_shutdown(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(prompt_id="p_shutdown_close", rollout_attempt=1)
    _seed_store_attempt(store, req.traj_id, attempt=1, status="RUNNING")
    entered = threading.Event()
    release = threading.Event()
    closed_evt = threading.Event()

    class _BlockedEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        entered.set()
        release.wait(timeout=5.0)
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
            keep_steps=0,
            rung="late_unblock",
        )

      def close(self):
        super().close()
        closed_evt.set()

    blocked_env = _BlockedEnv()
    runner = episode_runner_lib.EpisodeRunner(
        traj_id=req.traj_id,
        request=req,
        sampler=mock.MagicMock(),
        env_client=blocked_env,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
        recover_timeout_s=0.2,
        env_reset_factory=_DummyEnv,
    )
    # Run on an explicit loop and close it while blocked_env.recover() is hung
    # (without waiting on shutdown_default_executor).
    loop = asyncio.new_event_loop()
    try:
      resume_traj, _, early_resp = loop.run_until_complete(
          runner._prepare_resume_state()
      )
    finally:
      loop.close()
    self.assertIsNone(resume_traj)
    self.assertIsNone(early_resp)
    self.assertTrue(entered.is_set())
    self.assertFalse(blocked_env.closed)
    # Release AFTER event loop closed; thread finally must still close old env.
    release.set()
    self.assertTrue(closed_evt.wait(timeout=5.0))
    self.assertTrue(blocked_env.closed)

  def test_non_monotonic_policy_versions_rejected_in_preflight_and_rehydrate(
      self,
  ):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(prompt_id="p_non_mono", rollout_attempt=1)
    meta = trajectory_types.TunixTrajectoryMetadata(
        trajectory_id=req.traj_id,
        attempt=1,
        agent=trajectory_lib.Agent(name="a", version="1"),
        status="RUNNING",
        env_handle={"claim_uid": "u_non_mono"},
    )
    store.update_metadata(meta)
    store.add_step(
        trajectory_types.TunixEnvStep(
            step_id=0,
            source=trajectory_lib.Source.USER,
            message="Solve",
            env_tokens=np.array([10, 11], dtype=np.int32),
        ),
        meta,
    )
    # Turn 1 @ pv=3 followed by Turn 2 @ pv=2 (non-monotonic).
    for turn_idx, pv in ((0, 3), (1, 2)):
      store.add_step(
          trajectory_types.TunixAgentStep(
              step_id=2 * turn_idx + 1,
              source=trajectory_lib.Source.AGENT,
              message=f"act_{turn_idx}",
              assistant_tokens=np.array([20, 21], dtype=np.int32),
              assistant_masks=np.array([1, 1], dtype=np.int32),
              logprobs=np.array([-0.1, -0.2], dtype=np.float32),
              policy_version=pv,
          ),
          meta,
      )
      store.add_step(
          trajectory_types.TunixEnvStep(
              step_id=2 * turn_idx + 2,
              source=trajectory_lib.Source.SYSTEM,
              message=f"obs_{turn_idx}",
              reward=1.0,
              done=False,
              env_tokens=np.array([30, 31], dtype=np.int32),
              env_masks=np.array([0, 0], dtype=np.int32),
          ),
          meta,
      )
    dec = attempt_recovery.evaluate_resume_preflight(
        store,
        req,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=1,
        max_policy_version=5,
    )
    self.assertIsNone(dec.fenced)
    self.assertIsNone(dec.parent_attempt)
    self.assertEmpty(dec.prefix_steps)
    self.assertFalse(
        attempt_recovery.is_rehydrated_dict_fresh(
            {"policy_versions": [3, 2]},
            min_policy_version=1,
            max_policy_version=5,
        )
    )
    self.assertTrue(
        attempt_recovery.is_rehydrated_dict_fresh(
            {"policy_versions": [2, 3]},
            min_policy_version=2,
            max_policy_version=3,
        )
    )

  def test_guarded_recover_abandon_before_start_and_after_done(self):
    # 1. Abandon before executor picks up _run -> env.recover() is skipped and
    #    env.close() still runs once the worker thread processes the queued job.
    blocker_entered = threading.Event()
    blocker_release = threading.Event()
    closed_before_start = threading.Event()
    recover_calls = 0

    class _TrackedEnv(_DummyEnv):

      def __init__(self, close_evt: threading.Event):
        super().__init__()
        self._close_evt = close_evt

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        nonlocal recover_calls
        del env_handle, steps_prefix, own_attempt
        recover_calls += 1
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
            keep_steps=0,
            rung="ran",
        )

      def close(self):
        super().close()
        self._close_evt.set()

    env_queued = _TrackedEnv(closed_before_start)

    async def _run_before_start() -> None:
      loop = asyncio.get_running_loop()
      pool = futures.ThreadPoolExecutor(max_workers=1)
      loop.set_default_executor(pool)
      try:
        blocker_fut = loop.run_in_executor(
            None,
            lambda: (blocker_entered.set(), blocker_release.wait(timeout=5.0)),
        )
        # Wait on a dedicated thread outside the 1-worker pool.
        self.assertTrue(blocker_entered.wait(timeout=5.0))
        fut, abandon = attempt_recovery.start_guarded_recover(
            loop, env_queued, attempt_recovery.PreflightDecision(), 2
        )
        abandon()
        blocker_release.set()
        res = await fut
        await blocker_fut
        self.assertEqual(res.rung, "abandoned_before_start")
      finally:
        blocker_release.set()
        pool.shutdown(wait=True)

    asyncio.run(_run_before_start())
    self.assertEqual(recover_calls, 0)
    self.assertTrue(closed_before_start.wait(timeout=5.0))
    self.assertTrue(env_queued.closed)

    # 2. Abandon AFTER _run already completed -> abandon() closes env once.
    closed_after_done = threading.Event()
    env_done = _TrackedEnv(closed_after_done)

    async def _run_after_done() -> None:
      loop = asyncio.get_running_loop()
      fut, abandon = attempt_recovery.start_guarded_recover(
          loop, env_done, attempt_recovery.PreflightDecision(), 3
      )
      res = await fut
      self.assertEqual(res.rung, "ran")
      self.assertFalse(env_done.closed)
      abandon()
      self.assertTrue(await asyncio.to_thread(closed_after_done.wait, 5.0))

    asyncio.run(_run_after_done())
    self.assertEqual(recover_calls, 1)
    self.assertTrue(env_done.closed)

  def test_internal_timeout_propagates_and_missing_factory_fails_closed(self):
    store = in_memory_store.InMemoryTrajectoryStore()

    # 1. TimeoutError raised INSIDE env.recover() propagates instead of being
    #    masked as recover_timeout_clean_reset, and closes the env (even when
    #    the env is unhashable via custom __eq__).
    req1 = _make_request(prompt_id="p_inner_timeout", rollout_attempt=1)
    _seed_store_attempt(store, req1.traj_id, attempt=1, status="RUNNING")

    class _UnhashableTimeoutEnv(_DummyEnv):

      def __eq__(self, other: object) -> bool:
        return self is other

      __hash__ = None  # type: ignore[assignment]

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        raise TimeoutError("sandbox rpc deadline")

    env1 = _UnhashableTimeoutEnv()
    runner1 = episode_runner_lib.EpisodeRunner(
        traj_id=req1.traj_id,
        request=req1,
        sampler=mock.MagicMock(),
        env_client=env1,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
        env_reset_factory=_DummyEnv,
    )
    with self.assertRaisesRegex(TimeoutError, "sandbox rpc deadline"):
      asyncio.run(runner1._prepare_resume_state())
    self.assertTrue(env1.closed)

    # 2. Rejected RECOVERED prefix with env_reset_factory=None closes the dirty
    #    env and raises RuntimeError without calling reset() on a closed env.
    req2 = _make_request(prompt_id="p_no_factory", rollout_attempt=1)
    req2.target_policy_version = 1
    _seed_store_attempt(
        store, req2.traj_id, attempt=1, status="RUNNING", policy_version=1
    )
    preflight2 = attempt_recovery.evaluate_resume_preflight(
        store,
        req2,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
        min_policy_version=0,
        max_policy_version=1,
    )
    reset_called = False
    close_count = 0

    class _DirtyRecoveredEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, own_attempt
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.RECOVERED,
            keep_steps=len(steps_prefix),
            rung="live_takeover",
        )

      def reset(self):
        nonlocal reset_called
        reset_called = True
        return super().reset()

      def close(self):
        nonlocal close_count
        close_count += 1
        super().close()

    env2 = _DirtyRecoveredEnv()
    runner2 = episode_runner_lib.EpisodeRunner(
        traj_id=req2.traj_id,
        request=req2,
        sampler=mock.MagicMock(),
        env_client=env2,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
        preflight=preflight2,
        env_reset_factory=None,
        policy_version_bounds_fn=lambda: (2, 3),
    )
    with self.assertRaisesRegex(RuntimeError, "env_reset_factory"):
      asyncio.run(runner2._prepare_resume_state())
    self.assertFalse(reset_called)
    self.assertEqual(close_count, 1)

  def test_prepare_resume_state_env_handle_precedence(self):
    store = in_memory_store.InMemoryTrajectoryStore()

    # 1. CLEAN_RESET + initial_observation: initial_info["env_handle"] overrides
    #    a different RecoverResult.env_handle.
    req1 = _make_request(prompt_id="p_prec_obs", rollout_attempt=1)
    _seed_store_attempt(store, req1.traj_id, attempt=1, status="RUNNING")
    swept_1: list[Any] = []

    class _ObsPrecedenceEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
            keep_steps=0,
            rung="clean_with_obs",
            env_handle={"claim_uid": "from_recover"},
            initial_observation="pre_obs",
            initial_info={"env_handle": {"claim_uid": "from_initial_info"}},
        )

      def sweep_stale_sandboxes(self, *, own_attempt, own_env_handle=None):
        del own_attempt
        swept_1.append(own_env_handle)

    runner1 = episode_runner_lib.EpisodeRunner(
        traj_id=req1.traj_id,
        request=req1,
        sampler=mock.MagicMock(),
        env_client=_ObsPrecedenceEnv(),
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
    )
    asyncio.run(runner1._prepare_resume_state())
    self.assertEqual(swept_1, [{"claim_uid": "from_initial_info"}])
    assert runner1.metadata is not None
    self.assertEqual(
        runner1.metadata.env_handle, {"claim_uid": "from_initial_info"}
    )

    # 2. RECOVERED with recover_res.env_handle=None falls back to env attribute.
    req2 = _make_request(prompt_id="p_prec_rec_fallback", rollout_attempt=1)
    _seed_store_attempt(store, req2.traj_id, attempt=1, status="RUNNING")
    preflight2 = attempt_recovery.evaluate_resume_preflight(
        store,
        req2,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
    )
    swept_2: list[Any] = []

    class _RecoveredFallbackHandleEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, own_attempt
        self.env_handle = {"claim_uid": "from_env_attr"}
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.RECOVERED,
            keep_steps=len(steps_prefix),
            env_handle=None,
            rung="live_takeover",
        )

      def sweep_stale_sandboxes(self, *, own_attempt, own_env_handle=None):
        del own_attempt
        swept_2.append(own_env_handle)

    runner2 = episode_runner_lib.EpisodeRunner(
        traj_id=req2.traj_id,
        request=req2,
        sampler=mock.MagicMock(),
        env_client=_RecoveredFallbackHandleEnv(),
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
        preflight=preflight2,
    )
    resume2, _, _ = asyncio.run(runner2._prepare_resume_state())
    self.assertIsNotNone(resume2)
    self.assertEqual(swept_2, [{"claim_uid": "from_env_attr"}])
    assert runner2.metadata is not None
    self.assertEqual(
        runner2.metadata.env_handle, {"claim_uid": "from_env_attr"}
    )

    # 3. RECOVERED with explicit recover_res.env_handle prefers it over
    #    env.env_handle.
    req3 = _make_request(prompt_id="p_prec_rec_explicit", rollout_attempt=1)
    _seed_store_attempt(store, req3.traj_id, attempt=1, status="RUNNING")
    preflight3 = attempt_recovery.evaluate_resume_preflight(
        store,
        req3,
        overlong_filter=False,
        require_logprobs=True,
        require_routed_experts=False,
    )
    swept_3: list[Any] = []

    class _RecoveredExplicitHandleEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, own_attempt
        self.env_handle = {"claim_uid": "stale_attr"}
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.RECOVERED,
            keep_steps=len(steps_prefix),
            env_handle={"claim_uid": "explicit_recover"},
            rung="live_takeover",
        )

      def sweep_stale_sandboxes(self, *, own_attempt, own_env_handle=None):
        del own_attempt
        swept_3.append(own_env_handle)

    runner3 = episode_runner_lib.EpisodeRunner(
        traj_id=req3.traj_id,
        request=req3,
        sampler=mock.MagicMock(),
        env_client=_RecoveredExplicitHandleEnv(),
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
        preflight=preflight3,
    )
    resume3, _, _ = asyncio.run(runner3._prepare_resume_state())
    self.assertIsNotNone(resume3)
    self.assertEqual(swept_3, [{"claim_uid": "explicit_recover"}])
    assert runner3.metadata is not None
    self.assertEqual(
        runner3.metadata.env_handle, {"claim_uid": "explicit_recover"}
    )

  def test_recover_timeout_without_reset_factory_raises_and_defers_close(self):
    store = in_memory_store.InMemoryTrajectoryStore()
    req = _make_request(prompt_id="p_timeout_no_factory", rollout_attempt=1)
    _seed_store_attempt(store, req.traj_id, attempt=1, status="RUNNING")
    entered = threading.Event()
    release = threading.Event()
    closed_evt = threading.Event()
    close_count = 0

    class _HungNoFactoryEnv(_DummyEnv):

      def recover(self, *, env_handle, steps_prefix, own_attempt):
        del env_handle, steps_prefix, own_attempt
        entered.set()
        release.wait(timeout=5.0)
        return base_environment.RecoverResult(
            outcome=base_environment.RecoveryOutcome.CLEAN_RESET,
            keep_steps=0,
            rung="late_return",
        )

      def close(self):
        nonlocal close_count
        close_count += 1
        super().close()
        closed_evt.set()

    hung_env = _HungNoFactoryEnv()
    runner = episode_runner_lib.EpisodeRunner(
        traj_id=req.traj_id,
        request=req,
        sampler=mock.MagicMock(),
        env_client=hung_env,
        agent=test_utils.MockAgent(),
        tokenizer=test_utils.MockTokenizer(),
        chat_parser=test_utils.MockChatParser(),
        config=base_rollout.RolloutConfig(),
        trajectory_store=store,
        recover_timeout_s=0.05,
        env_reset_factory=None,
    )
    loop_exceptions: list[dict[str, Any]] = []

    async def _run() -> None:
      loop = asyncio.get_running_loop()
      loop.set_exception_handler(lambda _, ctx: loop_exceptions.append(ctx))
      await asyncio.to_thread(lambda: None)
      with self.assertRaisesRegex(TimeoutError, "env_reset_factory"):
        await runner._prepare_resume_state()
      if entered.is_set():
        self.assertFalse(hung_env.closed)
      release.set()
      self.assertTrue(await asyncio.to_thread(closed_evt.wait, 5.0))

    asyncio.run(_run())
    self.assertEqual(close_count, 1)
    self.assertEqual(loop_exceptions, [])


if __name__ == "__main__":
  absltest.main()
