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

"""OPD through `StandardRLProgram`: its stages, and CPU training end to end.

`OPDTrainingTest` trains through HTTP teacher scoring, the program stages, the
native loss and the optimizer. Its in-process engine replaces RPC/Raiden with a
queue and an explicit NNX state copy, and its seeded rollout samples the synced
policy's full categorical distribution. The HTTP server implements vLLM's
`/v1/completions` scoring response with an independent NumPy teacher; it is not
a running vLLM inference engine.
"""

import asyncio
import http.server
import json
import threading
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from tunix.rl import rl_program
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.distillation import on_policy
from tunix.rl.distillation import teacher
from tunix.rl.distillation import vllm_teacher
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import rl_engine_interface
from tunix.rl.infra.worker import trainer_worker
from tunix.rl.train import peft_trainer_v2

_VOCAB = 6
_GROUP_SIZE = 8
_LEARNING_RATE = 0.2
_OPD = on_policy.OnPolicyDistillationConfig


def _grpo(**options):
  return algorithm_config.GRPOConfig(**{
      "num_generations": 2,
      "beta": 0.0,
      "use_rollout_logps": True,
      "reward_mode": "env",
      **options,
  })


def _group(rewards=(0.0, 0.0), prompt_id="p0", metadata=None):
  """Two responses; the first has a non-assistant (tool) token."""
  return [
      datatypes.TrajectoryItem(
          prompt_id=prompt_id,
          group_index=index,
          metadata=metadata,
          traj={
              "prompt_tokens": np.array([1, 2], dtype=np.int32),
              "conversation_tokens": np.array(tokens, dtype=np.int32),
              "conversation_masks": np.array(mask, dtype=np.float32),
              "old_logprobs": np.array(old_logps, dtype=np.float32),
              "trajectory_reward": rewards[index],
              "status": datatypes.TrajectoryStatus.SUCCEEDED,
              "conversation_text": [
                  {"role": "user", "content": "question"},
                  {"role": "assistant", "content": "answer"},
              ],
              "policy_versions": [0],
          },
      )
      for index, (tokens, mask, old_logps) in enumerate((
          ([11, 12, 13], [1, 0, 1], [-1.0, -2.0, -3.0]),
          ([21, 22], [1, 1], [-2.0, -3.0]),
      ))
  ]


# Teacher minus student logprobs of `_group` under `_GroupTeacher`.
_GROUP_SIGNAL = (np.array([0.5, 0.0, -1.0]), np.array([-1.0, 1.0]))


class _GroupTeacher:
  """Async teacher with known scores for `_group` and no model or network."""

  def __init__(self):
    self.calls = []

  async def __call__(self, payloads):
    self.calls.append(tuple(payloads))
    return [
        np.array([-0.5, -100.0, -4.0], dtype=np.float32),
        np.array([-3.0, -2.0], dtype=np.float32),
    ]


class _ProgramTestCase(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def _program(self, algo_config=None, **kwargs):
    """Builds a `StandardRLProgram` on a padded assembler."""
    algo_config = algo_config or _grpo()
    arguments = dict(
        algo_config=algo_config,
        assembler=batch_assembly.PaddedBatchAssembler(
            batch_size=2,
            num_generations=algo_config.num_generations,
            mini_batch_size=1,
            max_prompt_length=3,
            max_response_length=4,
            pad_id=0,
        ),
        batch_config=batch_assembly.BatchConfig(
            pad_id=0,
            mini_batch_size=1,
            train_micro_batch_size=2,
            max_response_length=4,
        ),
        rollout_temperature=1.0,
        rollout_returns_routed_experts=False,
        metrics_logging_options=None,
    )
    program = rl_program.StandardRLProgram(**{**arguments, **kwargs})
    self.addCleanup(program.close)
    return program


class OPDProgramTest(_ProgramTestCase):

  async def _enqueue(self, program, group):
    program.engine = mock.create_autospec(
        rl_engine_interface.AbstractRLEngine, instance=True
    )
    for item in group:
      await program.raw_q.put(item)
    await program.raw_q.close()

  async def _critique(self, program, group):
    await self._enqueue(program, group)
    await program.critique_stage()
    scored = await program.scored_q.get()
    self.assertIsNone(await program.scored_q.get())
    return scored

  async def test_teacher_and_task_advantages_are_combined_after_grpo(self):
    baseline = await self._critique(self._program(), _group((3.0, 9.0)))
    scorer = _GroupTeacher()
    program = self._program(
        opd_config=_OPD(coefficient=0.5, task_reward_coefficient=0.25),
        teacher_scorers={"default": scorer},
    )
    scored = await self._critique(program, _group((3.0, 9.0)))
    self.assertEqual(scored.rewards, baseline.rewards)
    self.assertLen(scorer.calls, 1)
    self.assertNotEmpty(baseline.reward_log_metrics)
    self.assertContainsSubset(
        baseline.reward_log_metrics.keys(), scored.reward_log_metrics.keys()
    )
    self.assertIn("opd/reverse_kl", scored.reward_log_metrics)
    for actual, original, signal in zip(
        scored.payloads, baseline.payloads, _GROUP_SIGNAL
    ):
      mask = np.asarray(original.completion_mask, dtype=bool)
      expected = 0.25 * np.asarray(original.advantages) + 0.5 * signal
      np.testing.assert_allclose(
          actual.advantages, np.where(mask, expected, 0.0), atol=1e-6
      )

  async def test_teacher_failure_drops_group_and_closes_scored_queue(self):
    program = self._program(
        opd_config=_OPD(),
        teacher_scorers={
            "default": mock.AsyncMock(side_effect=RuntimeError("offline"))
        },
    )
    await self._enqueue(program, _group())
    with mock.patch.object(
        program,
        "_on_scored_group_dropped",
        wraps=program._on_scored_group_dropped,
    ) as dropped:
      with self.assertRaisesRegex(RuntimeError, "offline"):
        await program.critique_stage()
    dropped.assert_called_once()
    self.assertIsNone(await program.scored_q.get())

  async def test_critique_stage_scores_multiple_groups_concurrently(self):
    # Both groups must enter the teacher scorer concurrently before either
    # returns; sequential group scoring would hit the wait_for timeout.
    both_entered = asyncio.Event()
    active = 0
    peak = 0

    async def _barrier_teacher(payloads):
      nonlocal active, peak
      active += 1
      peak = max(peak, active)
      if active == 2:
        both_entered.set()
      await asyncio.wait_for(both_entered.wait(), timeout=2.0)
      active -= 1
      return [
          np.zeros(len(p.completion_ids), dtype=np.float32) for p in payloads
      ]

    program = self._program(
        assembler=batch_assembly.PaddedBatchAssembler(
            batch_size=2,
            num_generations=2,
            mini_batch_size=2,
            max_prompt_length=3,
            max_response_length=4,
            pad_id=0,
        ),
        batch_config=batch_assembly.BatchConfig(
            pad_id=0,
            mini_batch_size=2,
            train_micro_batch_size=2,
            max_response_length=4,
        ),
        batch_size=2,
        opd_config=_OPD(),
        teacher_scorers={"default": _barrier_teacher},
    )
    program.engine = mock.create_autospec(
        rl_engine_interface.AbstractRLEngine, instance=True
    )
    for item in [*_group(prompt_id="p0"), *_group(prompt_id="p1")]:
      await program.raw_q.put(item)
    await program.raw_q.close()

    await program.critique_stage()
    scored = [await program.scored_q.get(), await program.scored_q.get()]
    self.assertIsNone(await program.scored_q.get())
    self.assertEqual(peak, 2)
    self.assertCountEqual([g.items[0].prompt_id for g in scored], ["p0", "p1"])

  async def test_concurrent_group_failure_cancels_and_drops_in_flight_sibling(
      self,
  ):
    first_started = asyncio.Event()
    calls = 0

    async def _failing_second_teacher(payloads):
      del payloads
      nonlocal calls
      calls += 1
      if calls == 1:
        first_started.set()
        await asyncio.wait_for(
            asyncio.Event().wait(), timeout=2.0
        )  # Blocks until cancelled by TaskGroup.
      await asyncio.wait_for(first_started.wait(), timeout=2.0)
      raise RuntimeError("offline")

    program = self._program(
        assembler=batch_assembly.PaddedBatchAssembler(
            batch_size=2,
            num_generations=2,
            mini_batch_size=2,
            max_prompt_length=3,
            max_response_length=4,
            pad_id=0,
        ),
        batch_config=batch_assembly.BatchConfig(
            pad_id=0,
            mini_batch_size=2,
            train_micro_batch_size=2,
            max_response_length=4,
        ),
        batch_size=2,
        opd_config=_OPD(),
        teacher_scorers={"default": _failing_second_teacher},
    )
    program.engine = mock.create_autospec(
        rl_engine_interface.AbstractRLEngine, instance=True
    )
    for item in [*_group(prompt_id="p0"), *_group(prompt_id="p1")]:
      await program.raw_q.put(item)
    await program.raw_q.close()

    with mock.patch.object(
        program,
        "_on_scored_group_dropped",
        wraps=program._on_scored_group_dropped,
    ) as dropped:
      with self.assertRaisesRegex(RuntimeError, "offline"):
        await program.critique_stage()
    self.assertEqual(dropped.call_count, 2)
    self.assertIsNone(await program.scored_q.get())

  async def test_groups_are_scored_by_the_teacher_their_record_names(self):
    default, math, code = _GroupTeacher(), _GroupTeacher(), _GroupTeacher()
    program = self._program(
        opd_config=_OPD(),
        teacher_scorers={"default": default, "math": math, "code": code},
    )
    items = []
    for token, name in ((3, "math"), (4, "code"), (5, None)):
      group = _group(
          prompt_id=f"p{token}",
          metadata=None if name is None else {"opd_teacher": name},
      )
      for item in group:
        item.traj["prompt_tokens"] = np.array([1, token], dtype=np.int32)
      items.extend(group)
    await self._enqueue(program, items)
    await program.critique_stage()
    self.assertEqual(
        [
            [int(c[0].prompt_ids[-1]) for c in s.calls]
            for s in (math, code, default)
        ],
        [[3], [4], [5]],
    )
    # Named teachers also work with no `"default"` teacher.
    solo = _GroupTeacher()
    await self._critique(
        self._program(opd_config=_OPD(), teacher_scorers={"math": solo}),
        _group(metadata={"opd_teacher": "math"}),
    )
    self.assertLen(solo.calls, 1)

  @parameterized.named_parameters(
      ("unknown_name", {"opd_teacher": "physics"}, True, "'physics'"),
      ("unnamed_without_default", None, False, "'p0' names no teacher"),
  )
  async def test_unroutable_group_is_dropped_and_fails_the_stage(
      self, metadata, has_default, message
  ):
    default, math = _GroupTeacher(), _GroupTeacher()
    program = self._program(
        opd_config=_OPD(),
        teacher_scorers=(
            {"default": default, "math": math}
            if has_default
            else {"math": math}
        ),
    )
    await self._enqueue(program, _group(metadata=metadata))
    with mock.patch.object(
        program,
        "_on_scored_group_dropped",
        wraps=program._on_scored_group_dropped,
    ) as dropped:
      with self.assertRaisesRegex(ValueError, message):
        await program.critique_stage()
    dropped.assert_called_once()
    self.assertIsNone(await program.scored_q.get())
    self.assertEmpty(default.calls + math.calls)

  async def test_zero_coefficient_routes_to_no_teacher(self):
    default, math = _GroupTeacher(), _GroupTeacher()
    program = self._program(
        opd_config=_OPD(coefficient=0.0, task_reward_coefficient=1.0),
        teacher_scorers={"default": default, "math": math},
    )
    await self._critique(
        program, _group((3.0, 9.0), metadata={"opd_teacher": "physics"})
    )
    self.assertEmpty(default.calls + math.calls)

  async def test_zero_coefficient_tied_rewards_zeroes_masks_and_advantages(
      self,
  ):
    default, math = _GroupTeacher(), _GroupTeacher()
    program = self._program(
        opd_config=_OPD(coefficient=0.0, task_reward_coefficient=1.0),
        teacher_scorers={"default": default, "math": math},
    )
    scored = await self._critique(program, _group((1.0, 1.0)))
    self.assertEmpty(default.calls + math.calls)
    for payload in scored.payloads:
      np.testing.assert_array_equal(payload.completion_mask, 0)
      np.testing.assert_array_equal(payload.advantages, 0)

  @parameterized.named_parameters(
      ("prompt", {"prompt_tokens": np.arange(4, dtype=np.int32)}),
      (
          "response",
          {
              "conversation_tokens": np.arange(5, dtype=np.int32),
              "conversation_masks": np.ones(5, dtype=np.float32),
              "old_logprobs": np.zeros(5, dtype=np.float32),
          },
      ),
  )
  async def test_overlong_trajectory_is_masked_and_not_scored(self, overlong):
    # The padded assembler of `_program` truncates at 3 prompt and 4 response
    # tokens; its `batch_config` sets no prompt budget.
    scorer = _GroupTeacher()
    program = self._program(
        opd_config=_OPD(), teacher_scorers={"default": scorer}
    )
    group = _group()
    group[0].traj.update(overlong)
    scored = await self._critique(program, group)

    skipped, kept = scored.payloads
    np.testing.assert_array_equal(skipped.completion_mask, 0)
    np.testing.assert_array_equal(skipped.advantages, 0)
    np.testing.assert_allclose(kept.advantages, _GROUP_SIGNAL[1], atol=1e-6)
    self.assertLen(scorer.calls, 1)
    np.testing.assert_array_equal(scorer.calls[0][0].completion_mask, 0)
    self.assertEqual(
        scored.reward_log_metrics["opd/skipped_trajectories"][0], 1
    )

  async def test_sequence_packing_skips_no_trajectory(self):
    # Sequence packing never truncates, so the 4-token prompt trains although
    # `batch_config.max_prompt_length` is 3.
    scorer = _GroupTeacher()
    program = self._program(
        assembler=batch_assembly.SequencePackedBatchAssembler(
            batch_size=1,
            num_generations=2,
            mini_batch_size=1,
            max_packed_len=16,
            pad_id=0,
        ),
        batch_config=batch_assembly.BatchConfig(
            pad_id=0,
            mini_batch_size=1,
            train_micro_batch_size=2,
            max_prompt_length=3,
            max_response_length=4,
        ),
        opd_config=_OPD(),
        teacher_scorers={"default": scorer},
    )
    group = _group()
    group[0].traj["prompt_tokens"] = np.arange(4, dtype=np.int32)
    scored = await self._critique(program, group)

    self.assertEqual(
        scored.reward_log_metrics["opd/skipped_trajectories"][0], 0
    )
    for payload, signal in zip(scored.payloads, _GROUP_SIGNAL):
      np.testing.assert_allclose(payload.advantages, signal, atol=1e-6)

  @parameterized.named_parameters(
      ("temperature", {"rollout_temperature": 0.7}, "rollout_temperature=1.0"),
      ("loss_fn", {"loss_fn": "ppo"}, "policy_loss_fn='grpo'"),
      (
          "gspo_loss_algo",
          {"algo_config": _grpo(loss_algo="gspo-token")},
          "loss_algo='grpo'",
      ),
      (
          "score_centering",
          {"algo_config": _grpo(score_centering=True)},
          "score_centering=False",
      ),
      ("eval_mode", {"mode": rl_program.Mode.EVAL}, "Mode.TRAIN"),
      ("batch_size", {"batch_size": 2}, "mini_batch_size"),
      ("max_staleness", {"max_staleness": 1}, "max_staleness=0"),
      ("no_sync_weights", {"sync_weights": False}, "sync_weights=True"),
      ("scorer_without_opd", {"opd_config": None}, "requires an OPD config"),
  )
  def test_rejects_invalid_program_wiring(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      self._program(**{
          "opd_config": _OPD(),
          "teacher_scorers": {"default": _GroupTeacher()},
          **overrides,
      })

  async def test_reference_and_actor_scoring_keep_real_tokens_in_context(self):
    # beta > 0 issues a reference request for every padded microbatch. It, the
    # trained payload and the actor re-scoring request must keep the masked
    # tool token and the real zero IDs in context while excluding padding.
    program = self._program(
        _grpo(beta=0.04),
        opd_config=_OPD(),
        teacher_scorers={"default": _GroupTeacher()},
    )
    program.max_steps = 1
    group = _group()
    group[0].traj["prompt_tokens"] = np.array([1, 0], dtype=np.int32)
    group[0].traj["conversation_tokens"] = np.array([11, 0, 13], dtype=np.int32)
    await self._enqueue(program, group)
    await program.critique_stage()
    program.engine.per_token_logps.side_effect = (
        lambda role, items: datatypes.LogprobsResponse(
            per_token_logps=np.full(np.shape(items.completion_tokens), -1.0)
        )
    )
    program.engine.train_step.return_value = {"train_step": 1}
    program.engine.sync_weights.return_value = 1
    await program.train_stage()

    # Masked-advantage mean excludes the zeroed tool token:
    # mean([mean([0.5, -1.0]), mean([-1.0, 1.0])]) = -0.125 (not -1/12).
    self.assertIsNotNone(program.last_step_result)
    self.assertAlmostEqual(
        program.last_step_result.advantage_mean, -0.125, places=6
    )
    self.assertAlmostEqual(
        program.metrics_logger.get_metric(
            "rewards", "advantage/mean", program.mode
        ),
        -0.125,
        places=6,
    )
    self.assertAlmostEqual(
        program.metrics_logger.get_metric("opd", "reverse_kl", program.mode),
        0.125,
        places=6,
    )
    self.assertEqual(
        program.metrics_logger.get_metric("opd", "token_count", program.mode),
        4.0,
    )

    trained = program.engine.train_step.call_args.args[0]
    np.testing.assert_array_equal(
        trained.completion_attention_mask, [[1, 1, 1, 0], [1, 1, 0, 0]]
    )
    np.testing.assert_array_equal(trained.ref_per_token_logps, -1.0)
    # This program fuses the actor agreement check into the loss; a program
    # with several mini-batches per step sends this request instead.
    await program._apply_sampler_trainer_agreement(trained, {})
    calls = program.engine.per_token_logps.call_args_list
    self.assertEqual(
        [call.args[0] for call in calls],
        [datatypes.Role.REFERENCE, datatypes.Role.ACTOR],
    )
    for call in calls:
      np.testing.assert_array_equal(
          call.kwargs["items"].token_mask,
          [[0, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 0]],
      )


def _log_softmax(values):
  """NumPy oracle independent of the production scoring/loss helpers."""
  values = np.asarray(values, dtype=np.float64)
  shifted = values - values.max(axis=-1, keepdims=True)
  return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class _Tokenizer:

  def get_vocab(self):
    return {"[EOS]": 0, "[BOS]": 1, "a": 2, "b": 3, "c": 4, "d": 5}


class _PositionPolicy(nnx.Module):
  """Trainable logits keyed by previous token and absolute-position parity."""

  def __init__(self, logits, *, mesh=None):
    array = jnp.asarray(logits, dtype=np.float32)
    if mesh is not None:
      array = jax.device_put(
          array, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
      )
    self.logits = nnx.Param(array)

  def __call__(
      self, tokens, positions, cache=None, attention_mask=None, segment_ids=None
  ):
    del attention_mask, segment_ids
    return self.logits[tokens, positions % 2], cache


class _TeacherServer(http.server.ThreadingHTTPServer):
  daemon_threads = True

  def __init__(self, logits):
    super().__init__(("127.0.0.1", 0), _TeacherHandler)
    self.logits = logits
    self.requests = 0
    self.lock = threading.Lock()


class _TeacherHandler(http.server.BaseHTTPRequestHandler):
  """Scores token IDs under the server's fixed NumPy teacher logits."""

  def log_message(self, *args):
    del args

  def do_POST(self):  # pylint: disable=invalid-name
    if self.path != "/v1/completions":
      self.send_error(404)
      return
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    log_probs = _log_softmax(self.server.logits)
    expected_options = {
        "max_tokens": 0,
        "echo": True,
        "logprobs": 0,
        "temperature": 1.0,
        "top_p": 1.0,
        "stream": False,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    options = {k: v for k, v in body.items() if k != "prompt"}
    bool_keys = (
        "echo",
        "stream",
        "return_token_ids",
        "return_tokens_as_token_ids",
    )
    if options != expected_options or not all(
        isinstance(body[key], bool) for key in bool_keys
    ):
      self.send_error(400, f"Unexpected vLLM request options: {options!r}")
      return
    ids = body["prompt"]
    scores = [
        float(log_probs[ids[i - 1], (i - 1) % 2, ids[i]])
        for i in range(1, len(ids))
    ]
    payload = {
        "choices": [{
            "index": 0,
            "text": "",
            "logprobs": {
                "tokens": [f"token_id:{tok}" for tok in ids],
                "token_logprobs": [None] + scores,
            },
        }]
    }
    with self.server.lock:
      self.server.requests += 1
    response = json.dumps(payload).encode()
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(response)))
    self.end_headers()
    self.wfile.write(response)


class _CpuEngine:
  """Local transport adapter around a real native trainer and worker."""

  def __init__(self, initial, mesh):
    self.trainer = peft_trainer_v2.PeftTrainer(
        _PositionPolicy(initial, mesh=mesh),
        optax.sgd(_LEARNING_RATE),
        peft_trainer_v2.TrainingConfig(
            eval_every_n_steps=100,
            max_steps=2,
            gradient_accumulation_steps=_GROUP_SIZE // 2,
            resume_from_checkpoint_on_init=False,
        ),
        sampler_type="vanilla",
    )
    # The program, not the trainer, owns the training loop.
    self.trainer.is_managed_externally = True
    self.fwd_bwd_trace_count = 0
    orig_fwd_bwd = self.trainer._fwd_bwd_step

    def _traced_fwd_bwd(*args, **kwargs):
      self.fwd_bwd_trace_count += 1
      return orig_fwd_bwd(*args, **kwargs)

    self.trainer._fwd_bwd_step = _traced_fwd_bwd
    self.worker = trainer_worker.TrainerWorker(
        lambda: self.trainer, execution_context=mesh
    )
    self.worker.initialize()
    self.rollout = _PositionPolicy(initial, mesh=mesh)
    self.pending = asyncio.Queue()
    self.version = 0
    self.trainer_setup = None
    self.rollout_logits = []  # The rollout policy at each dispatch.
    self.batches = []  # (policy version, trained microbatch).
    self.before_updates = []
    self.after_updates = []
    self.restored_checkpoint_metadata = None

  async def resume_from_checkpoint(self, **kwargs):
    del kwargs
    return 0

  def bring_up(self, setup):
    """Configures and optionally precompiles the actor, like bring-up does.

    `ClusterOrchestrator.bring_up_workers` applies `program.trainer_setup()`
    before `run_async`.

    Args:
      setup: The program's actor `TrainerSetup`.
    """
    self._configure(setup)
    if setup.compile_dummy is not None:
      self.worker.compile(setup.compile_dummy)

  def _configure(self, setup):
    self.worker.configure(
        setup.algo_config,
        loss_fn=setup.loss_fn,
        pad_id=setup.pad_id,
        eos_id=setup.eos_id,
    )
    self.trainer_setup = setup

  def configure_worker(self, role, *, algo_config, assembler, **kwargs):
    # Like `DistributedRLEngine`, skips an unchanged setup so that run_async
    # keeps the precompiled step.
    del role, assembler
    setup = rl_engine_interface.TrainerSetup(algo_config=algo_config, **kwargs)
    if setup != self.trainer_setup:
      self._configure(setup)

  async def prepare_rollout_policy(self, **kwargs):
    del kwargs
    nnx.update(self.rollout, nnx.state(self.trainer.model))
    return self.version

  async def dispatch_rollouts(
      self, prompts, *, num_generations, policy_version, **kwargs
  ):
    if policy_version != self.version:
      raise AssertionError("Rollout was dispatched against a stale policy.")
    del kwargs
    logits = np.asarray(self.rollout.logits[...]).copy()
    self.rollout_logits.append(logits)
    log_probs = _log_softmax(logits)
    rng = np.random.default_rng(7 + self.version)
    items = []
    for prompt in prompts:
      for group_index in range(num_generations):
        # A real ID-0 token occurs in the prompt even though pad=eos=0.
        prefix = [1, 0]
        completion, mask, scores = [], [], []
        for step in range(3):
          distribution = log_probs[prefix[-1], (len(prefix) - 1) % 2]
          token = int(rng.choice(_VOCAB, p=np.exp(distribution)))
          completion.append(token)
          mask.append(1.0)
          scores.append(float(distribution[token]))
          prefix.append(token)
          if token == 0:
            break
          if step == 0 and group_index % 2:
            # Simulated tool observation: no policy loss, but valid context.
            completion.append(0)
            mask.append(0.0)
            scores.append(0.0)
            prefix.append(0)
        items.append(
            datatypes.TrajectoryItem(
                prompt_id=prompt["prompt_id"],
                group_index=group_index,
                metadata={**prompt["metadata"], "policy_version": self.version},
                traj={
                    "prompt_tokens": np.asarray([1, 0], dtype=np.int32),
                    "conversation_tokens": np.asarray(completion, np.int32),
                    "conversation_masks": np.asarray(mask, dtype=np.float32),
                    "old_logprobs": np.asarray(scores, dtype=np.float32),
                    "trajectory_reward": 1.0,
                    "conversation_text": [
                        {"role": "user", "content": "fixed context"},
                        {"role": "assistant", "content": "sampled response"},
                    ],
                    "status": datatypes.TrajectoryStatus.SUCCEEDED,
                    "policy_versions": [self.version],
                },
            )
        )
    await self.pending.put(items)
    return [f"{item.prompt_id}-{item.group_index}" for item in items]

  async def poll_rollouts(self):
    try:
      return await asyncio.wait_for(self.pending.get(), timeout=0.02)
    except TimeoutError:
      return []

  async def train_step(self, payload, *, apply_optimizer, **kwargs):
    del kwargs
    if not self.batches or self.batches[-1][0] != self.version:
      self.before_updates.append(
          np.asarray(self.trainer.model.logits[...]).copy()
      )
    self.batches.append((self.version, payload))
    self.worker.fwd_bwd(datatypes.TrainRequest(payload=payload))
    if apply_optimizer:
      step, metrics = self.worker.update()
      self.after_updates.append(
          np.asarray(self.trainer.model.logits[...]).copy()
      )
      return {"train_step": step, "metrics": metrics}
    return None

  async def save_checkpoint(self, **kwargs):
    del kwargs  # Disk checkpoints are outside this test.

  async def sync_weights(self, **kwargs):
    del kwargs
    nnx.update(self.rollout, nnx.state(self.trainer.model))
    self.version += 1
    return self.version


class OPDTrainingTest(_ProgramTestCase):

  async def asyncSetUp(self):
    rng = np.random.default_rng(7)
    self.initial = rng.normal(0, 0.25, (_VOCAB, 2, _VOCAB)).astype(np.float32)
    target = self.initial.astype(np.float64)
    target[:, 0, 3] += 1.0
    target[:, 1, 4] += 1.4
    self.server = _TeacherServer(target)
    self.thread = threading.Thread(
        target=lambda: self.server.serve_forever(poll_interval=0.01),
        daemon=True,
    )
    self.thread.start()

  async def asyncTearDown(self):
    await asyncio.to_thread(self.server.shutdown)
    self.server.server_close()
    self.thread.join(timeout=2.0)

  async def _train(self, steps, *, precompile=False):
    """Runs pure OPD for `steps` optimizer steps; returns the engine."""
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("fsdp",))
    with mesh, jax.default_device(jax.devices("cpu")[0]):
      cpu_engine = _CpuEngine(self.initial, mesh)
      scorer = teacher.TeacherScorerClient(
          f"http://127.0.0.1:{self.server.server_port}",
          codec=vllm_teacher.VLLM_CODEC,
          student_tokenizer=_Tokenizer(),
          teacher_tokenizer=_Tokenizer(),
          timeout_seconds=5.0,
          max_concurrency=3,
      )
      program = self._program(
          _grpo(num_generations=_GROUP_SIZE, loss_agg_mode="token-mean"),
          dataset=[
              {"prompt_id": f"p{step}", "prompt": "fixed"}
              for step in range(steps)
          ],
          max_steps=steps,
          batch_size=1,
          precompile_trainer=precompile,
          opd_config=_OPD(),
          teacher_scorers={"default": scorer.score},
      )
      cpu_engine.bring_up(program.trainer_setup())
      try:
        await asyncio.wait_for(program.run_async(cpu_engine), timeout=120.0)
      finally:
        cpu_engine.worker.stop()
    return cpu_engine

  def _expected_after_update(self, engine, version):
    """Applies an independent NumPy policy-gradient step for one version."""
    teacher_scores = _log_softmax(self.server.logits)
    before = engine.before_updates[version]
    student_scores = _log_softmax(before)
    gradient = np.zeros_like(before, dtype=np.float64)
    count = 0
    for batch_version, batch in engine.batches:
      if batch_version != version:
        continue
      attention = np.asarray(batch.completion_attention_mask, dtype=bool)
      for row in range(len(batch.prompt_ids)):
        prefix = list(batch.prompt_ids[row][batch.prompt_mask[row] > 0])
        for index in np.flatnonzero(attention[row]):
          token = batch.completion_ids[row, index]
          context, parity = prefix[-1], (len(prefix) - 1) % 2
          prefix.append(token)
          if batch.completion_mask[row, index] == 0:
            self.assertEqual(batch.advantages[row, index], 0.0)
            continue
          log_p = student_scores[context, parity]
          advantage = teacher_scores[context, parity, token] - log_p[token]
          np.testing.assert_allclose(
              batch.old_per_token_logps[row, index], log_p[token], atol=2e-6
          )
          np.testing.assert_allclose(
              batch.advantages[row, index], advantage, atol=2e-6
          )
          term = np.exp(log_p)
          term[token] -= 1.0
          gradient[context, parity] += advantage * term
          count += 1
    return before - _LEARNING_RATE * gradient / count

  async def test_http_pure_opd_trains_and_syncs_two_real_optimizer_steps(self):
    engine = await self._train(steps=2)

    self.assertEqual(engine.version, 2)
    self.assertEqual(self.server.requests, 2 * _GROUP_SIZE)
    # The fixture must cover a sampled EOS action, a masked tool token with the
    # pad/EOS ID, and padding, which only attention validity tells apart.
    tokens, action, attention = (
        np.concatenate([getattr(b, name).ravel() for _, b in engine.batches])
        for name in (
            "completion_ids",
            "completion_mask",
            "completion_attention_mask",
        )
    )
    for case in (action > 0, (action == 0) & (attention > 0)):
      self.assertTrue(np.any(case & (tokens == 0)))
    self.assertTrue(np.any(attention == 0))
    for version, after in enumerate(engine.after_updates):
      np.testing.assert_allclose(
          after,
          self._expected_after_update(engine, version),
          atol=2e-6,
          rtol=2e-6,
      )
    # The second rollout samples the synced, updated policy.
    np.testing.assert_array_equal(
        engine.rollout_logits[1], engine.after_updates[0]
    )
    np.testing.assert_array_equal(
        engine.before_updates[1], engine.after_updates[0]
    )

  async def test_precompiled_trainer_serves_opd_steps_from_jit_cache(self):
    engine = await self._train(steps=1, precompile=True)
    # One trace for `compile()` and zero recompilations on real microbatches.
    self.assertEqual(engine.fwd_bwd_trace_count, 1)
    np.testing.assert_allclose(
        engine.after_updates[0],
        self._expected_after_update(engine, 0),
        atol=2e-6,
        rtol=2e-6,
    )


if __name__ == "__main__":
  absltest.main()
