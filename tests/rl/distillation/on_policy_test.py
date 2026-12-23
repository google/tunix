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

"""Core OPD advantage, validation, and gradient oracle tests."""

import asyncio
import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.distillation import on_policy
from tunix.rl.infra.orchestrator import batch_assembly

_OPD = on_policy.OnPolicyDistillationConfig
_COUNTS = np.array([[6, 3, 1], [2, 5, 3], [1, 2, 7]], dtype=np.int32)
_STUDENT = _COUNTS.astype(np.float32) / 10
_TEACHER = np.array(
    [[0.15, 0.70, 0.15], [0.70, 0.20, 0.10], [0.30, 0.60, 0.10]],
    dtype=np.float32,
)
_REWARDS = np.array(
    [[-1.0, 0.25, 2.0], [2.0, -1.0, 0.25], [0.25, 2.0, -1.0]],
    dtype=np.float32,
)
_TASK_ADVANTAGES = _REWARDS - np.sum(
    _STUDENT * _REWARDS, axis=-1, keepdims=True
)


def _payload(**kwargs):
  values = dict(
      prompt_ids=np.array([1], dtype=np.int32),
      prompt_mask=np.array([1], dtype=np.float32),
      completion_ids=np.array([0, 1], dtype=np.int32),
      completion_mask=np.array([1, 1], dtype=np.float32),
      advantages=np.array([0, 0], dtype=np.float32),
      old_per_token_logps=np.log(np.array([0.5, 0.5], dtype=np.float32)),
  )
  values.update(kwargs)
  return datatypes.RLTrainerPayload(**values)


def _padded_assembler(**kwargs):
  return batch_assembly.PaddedBatchAssembler(**{
      "batch_size": 2,
      "num_generations": 2,
      "mini_batch_size": 1,
      "max_prompt_length": 3,
      "max_response_length": 4,
      "pad_id": 0,
      **kwargs,
  })


def _packed_assembler(**kwargs):
  return batch_assembly.SequencePackedBatchAssembler(**{
      "batch_size": 1,
      "num_generations": 2,
      "mini_batch_size": 1,
      "max_packed_len": 6,
      "pad_id": 0,
      **kwargs,
  })


def _grpo(**kwargs):
  return algorithm_config.GRPOConfig(**{
      "num_generations": 2,
      "beta": 0.0,
      "use_rollout_logps": True,
      "reward_mode": "env",
      **kwargs,
  })


def _item(metadata=None, *, is_valid=True):
  return datatypes.TrajectoryItem(
      prompt_id="p0", metadata=metadata, is_valid=is_valid
  )


class _Teacher:

  def __init__(self, scores):
    self.scores = scores
    self.calls = 0

  async def __call__(self, payloads):
    del payloads
    self.calls += 1
    return self.scores


class _TransitionPolicy(nnx.Module):
  """Causal policy honoring attention validity on padded inputs."""

  def __init__(self):
    self.logits = nnx.Param(jnp.log(_STUDENT))

  def __call__(
      self, tokens, *, positions, cache, attention_mask, segment_ids=None
  ):
    del positions, segment_ids
    logits = self.logits[...][tokens]
    if attention_mask is not None:
      valid = jnp.diagonal(attention_mask, axis1=-2, axis2=-1)[..., None]
      logits = jnp.where(valid, logits, 0.0)
    return logits, cache


def _enumerated_payloads():
  payloads, teacher_scores = [], []
  for context, counts in enumerate(_COUNTS):
    for action, count in enumerate(counts):
      for _ in range(count):
        payloads.append(
            _payload(
                prompt_ids=np.array([context], dtype=np.int32),
                completion_ids=np.array([action], dtype=np.int32),
                completion_mask=np.ones(1, dtype=np.float32),
                old_per_token_logps=np.log(
                    _STUDENT[context, action : action + 1]
                ),
                advantages=_TASK_ADVANTAGES[context, action : action + 1],
            )
        )
        teacher_scores.append(np.log(_TEACHER[context, action : action + 1]))
  return payloads, teacher_scores


class OnPolicyTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("padded_hybrid", False, 0.4, 0.7),
      ("packed_pure_opd", True, 1.0, 0.0),
      ("padded_task_only", False, 0.0, 0.7),
  )
  def test_gradient_matches_dense_objective(
      self, packed, coefficient, task_scale
  ):
    payloads, teacher_scores = _enumerated_payloads()
    config = algorithm_config.GRPOConfig(beta=0, use_rollout_logps=True)
    config.temperature = 1.0
    if packed:
      assembler = _packed_assembler(
          num_generations=10, mini_batch_size=3, max_packed_len=64
      )
    else:
      assembler = _padded_assembler(
          batch_size=30,
          num_generations=10,
          mini_batch_size=3,
          max_prompt_length=2,
          max_response_length=2,
      )
    opd_config = _OPD(
        coefficient=coefficient, task_reward_coefficient=task_scale
    )
    scorer = _Teacher(teacher_scores) if coefficient else None
    shaped, _ = asyncio.run(
        on_policy.score_and_apply_opd(
            payloads,
            opd_config=opd_config,
            teacher_scorer=scorer,
        )
    )
    (assembled,) = [*assembler.feed(shaped), *assembler.flush()]
    batch = assembled.payload

    def actual_loss(model):
      return algo_core.grpo_loss_fn(
          model, batch, config, pad_id=0, eos_id=0
      ).primary_loss.compute()

    def oracle(logits):
      logp = jax.nn.log_softmax(logits, axis=-1)
      p = jnp.exp(logp)
      kl = jnp.sum(p * (logp - jnp.log(_TEACHER)), axis=-1)
      task = -jnp.sum(p * _TASK_ADVANTAGES, axis=-1)
      return jnp.mean(coefficient * kl + task_scale * task)

    _, grads = nnx.value_and_grad(actual_loss)(_TransitionPolicy())
    actual = grads["logits"][...]
    np.testing.assert_allclose(
        actual, jax.grad(oracle)(jnp.log(_STUDENT)), rtol=1e-5, atol=1e-6
    )

  def test_gradient_matches_dense_objective_with_token_sampler_is(self):
    # `base_dist_config.yaml` defaults to `sampler_is="token"`; at the
    # on-policy point (`p_trainer == q_rollout`) TIS leaves the exact OPD
    # gradient unchanged.
    payloads, teacher_scores = _enumerated_payloads()
    config = algorithm_config.GRPOConfig(
        beta=0, use_rollout_logps=True, sampler_is="token"
    )
    config.temperature = 1.0
    assembler = _padded_assembler(
        batch_size=30,
        num_generations=10,
        mini_batch_size=3,
        max_prompt_length=2,
        max_response_length=2,
    )
    shaped, _ = asyncio.run(
        on_policy.score_and_apply_opd(
            payloads,
            opd_config=_OPD(coefficient=1.0, task_reward_coefficient=0.0),
            teacher_scorer=_Teacher(teacher_scores),
        )
    )
    (assembled,) = [*assembler.feed(shaped), *assembler.flush()]
    batch = assembled.payload

    def actual_loss(model):
      return algo_core.grpo_loss_fn(
          model, batch, config, pad_id=0, eos_id=0
      ).primary_loss.compute()

    def oracle(logits):
      logp = jax.nn.log_softmax(logits, axis=-1)
      p = jnp.exp(logp)
      return jnp.mean(jnp.sum(p * (logp - jnp.log(_TEACHER)), axis=-1))

    _, grads = nnx.value_and_grad(actual_loss)(_TransitionPolicy())
    np.testing.assert_allclose(
        grads["logits"][...],
        jax.grad(oracle)(jnp.log(_STUDENT)),
        rtol=1e-5,
        atol=1e-6,
    )

  def test_multi_token_sequence_mean_keeps_real_pad_valued_token(self):
    # Row 0 fills max_response_length=2 and contains a real token equal to
    # pad_id=0; row 1 has length 1.
    log_s, log_t = np.log(_STUDENT), np.log(_TEACHER)
    payloads = [
        _payload(
            prompt_ids=np.array([1], dtype=np.int32),
            completion_ids=np.array([0, 2], dtype=np.int32),
            completion_mask=np.array([1, 1], dtype=np.float32),
            old_per_token_logps=np.array(
                [log_s[1, 0], log_s[0, 2]], dtype=np.float32
            ),
        ),
        _payload(
            prompt_ids=np.array([2], dtype=np.int32),
            completion_ids=np.array([1], dtype=np.int32),
            completion_mask=np.array([1], dtype=np.float32),
            advantages=np.zeros(1, dtype=np.float32),
            old_per_token_logps=np.array([log_s[2, 1]], dtype=np.float32),
        ),
    ]
    teacher_scores = [
        np.array([log_t[1, 0], log_t[0, 2]], dtype=np.float32),
        np.array([log_t[2, 1]], dtype=np.float32),
    ]
    assembler = _padded_assembler(max_prompt_length=2, max_response_length=2)
    shaped, _ = asyncio.run(
        on_policy.score_and_apply_opd(
            payloads,
            opd_config=_OPD(),
            teacher_scorer=_Teacher(teacher_scores),
        )
    )
    (assembled,) = [*assembler.feed(shaped), *assembler.flush()]
    config = algorithm_config.GRPOConfig(
        beta=0.0,
        use_rollout_logps=True,
        loss_agg_mode="sequence-mean-token-mean",
    )
    config.temperature = 1.0

    def grad_on(batch):
      return nnx.value_and_grad(
          lambda m: algo_core.grpo_loss_fn(
              m, batch, config, pad_id=0, eos_id=0
          ).primary_loss.compute()
      )(_TransitionPolicy())[1]["logits"][...]

    def oracle(logits):
      lp = jax.nn.log_softmax(logits, axis=-1)
      seq0 = -0.5 * (
          float(log_t[1, 0] - log_s[1, 0]) * lp[1, 0]
          + float(log_t[0, 2] - log_s[0, 2]) * lp[0, 2]
      )
      seq1 = -(float(log_t[2, 1] - log_s[2, 1]) * lp[2, 1])
      return 0.5 * (seq0 + seq1)

    expected = jax.grad(oracle)(jnp.log(_STUDENT))
    np.testing.assert_allclose(
        grad_on(assembled.payload), expected, rtol=1e-5, atol=1e-6
    )
    # Inferring validity from token IDs would drop the real pad-valued token.
    id_derived = dataclasses.replace(
        assembled.payload, completion_attention_mask=None
    )
    self.assertFalse(np.allclose(grad_on(id_derived)[0], expected[0]))

  def test_score_and_apply_opd_masking_and_metrics(self):
    # Partially masked [1, 0, 1] trajectory must still be scored by the teacher
    # while ignoring masked positions (including NaN values) without mutation.
    payload = _payload(
        completion_ids=np.array([0, 1, 2], dtype=np.int32),
        completion_mask=np.array([1, 0, 1], dtype=np.float32),
        advantages=np.array([2, np.nan, 4], dtype=np.float32),
        old_per_token_logps=np.array([-1, np.nan, -3], dtype=np.float32),
    )
    scorer = _Teacher([np.array([-2, np.nan, -5], dtype=np.float32)])
    updated, metrics = asyncio.run(
        on_policy.score_and_apply_opd(
            [payload],
            opd_config=_OPD(coefficient=1.0, task_reward_coefficient=0.25),
            teacher_scorer=scorer,
        )
    )
    self.assertEqual(scorer.calls, 1)
    np.testing.assert_array_equal(updated[0].advantages, [-0.5, 0.0, -1.0])
    self.assertTrue(np.isnan(payload.advantages[1]))
    self.assertEqual(metrics["opd/token_count"][0], 2.0)
    self.assertEqual(metrics["opd/skipped_trajectories"][0], 0)

    kl_vals, reduce_fn = metrics["opd/reverse_kl"]
    self.assertAlmostEqual(reduce_fn(kl_vals), 1.5, places=5)
    # Combining a 2-token group (sum=3) and a 1-token group (sum=6) weights by
    # token count: (3 + 6) / 3 = 3.0, not the unweighted group mean 3.75.
    self.assertAlmostEqual(
        reduce_fn(np.concatenate([kl_vals, [[6.0, 1.0]]])), 3.0, places=5
    )
    t_vals, t_reduce = metrics["opd/teacher_logprob"]
    s_vals, s_reduce = metrics["opd/student_logprob"]
    self.assertAlmostEqual(t_reduce(t_vals), -3.5, places=5)
    self.assertAlmostEqual(s_reduce(s_vals), -2.0, places=5)
    self.assertEqual(on_policy.token_mean(np.array([[0.0, 0.0]])), 0.0)

  @parameterized.named_parameters(
      (
          "zero_coefficient",
          _payload(old_per_token_logps=None),
          _OPD(coefficient=0.0),
          None,
      ),
      (
          "all_masked",
          _payload(
              completion_mask=np.zeros(2, dtype=np.float32),
              old_per_token_logps=None,
          ),
          _OPD(),
          None,
      ),
      ("all_overlong", _payload(), _OPD(), 1),
  )
  def test_skips_teacher_when_disabled_or_all_masked(
      self, payload, opd_config, max_response_length
  ):
    out, metrics = asyncio.run(
        on_policy.score_and_apply_opd(
            [payload],
            opd_config=opd_config,
            teacher_scorer=None,
            max_response_length=max_response_length,
        )
    )
    np.testing.assert_array_equal(out[0].advantages, [0, 0])
    self.assertEqual(metrics["opd/token_count"][0], 0)

  def test_overlong_trajectories_are_masked_and_not_scored(self):
    # Budgets of 2 prompt and 2 response tokens; the first payload fills both.
    in_budget = _payload(
        prompt_ids=np.array([1, 2], dtype=np.int32),
        prompt_mask=np.ones(2, dtype=np.float32),
    )
    long_prompt = _payload(
        prompt_ids=np.array([1, 2, 3], dtype=np.int32),
        prompt_mask=np.ones(3, dtype=np.float32),
    )
    long_response = _payload(
        completion_ids=np.array([0, 1, 2], dtype=np.int32),
        completion_mask=np.ones(3, dtype=np.float32),
        advantages=np.zeros(3, dtype=np.float32),
        old_per_token_logps=np.full(3, np.log(0.5), dtype=np.float32),
    )
    scored = []

    async def _scorer(payloads):
      scored.extend(payloads)
      return [
          np.full(len(p.completion_ids), -1.0, dtype=np.float32)
          for p in payloads
      ]

    updated, metrics = asyncio.run(
        on_policy.score_and_apply_opd(
            [in_budget, long_prompt, long_response],
            opd_config=_OPD(),
            teacher_scorer=_scorer,
            max_prompt_length=2,
            max_response_length=2,
        )
    )
    # The scorer sees a skipped trajectory without loss-bearing tokens, which
    # `TeacherScorerClient` does not send to the teacher.
    self.assertEqual(
        [p.completion_mask.tolist() for p in scored],
        [[1, 1], [0, 0], [0, 0, 0]],
    )
    np.testing.assert_allclose(
        updated[0].advantages, np.full(2, -1.0 - np.log(0.5)), rtol=1e-6
    )
    for skipped in updated[1:]:
      np.testing.assert_array_equal(skipped.completion_mask, 0)
      np.testing.assert_array_equal(skipped.advantages, 0)
    self.assertEqual(metrics["opd/skipped_trajectories"][0], 2)
    self.assertEqual(metrics["opd/token_count"][0], 2)
    np.testing.assert_array_equal(long_prompt.completion_mask, [1, 1])

  def test_score_and_apply_opd_requires_teacher_scorer(self):
    with self.assertRaisesRegex(ValueError, "teacher_scorer"):
      asyncio.run(
          on_policy.score_and_apply_opd(
              [_payload()],
              opd_config=_OPD(),
              teacher_scorer=None,
          )
      )

  @parameterized.named_parameters(
      ("negative_coef", {"coefficient": -0.1}),
      ("inf_coef", {"coefficient": float("inf")}),
      ("nan_task_coef", {"task_reward_coefficient": float("nan")}),
      ("inf_task_coef", {"task_reward_coefficient": float("inf")}),
  )
  def test_config_rejects_invalid_coefficients(self, kwargs):
    with self.assertRaisesRegex(ValueError, "finite and non-negative"):
      _OPD(**kwargs)

  @parameterized.named_parameters(
      ("bool_coef", {"coefficient": True}),
      ("str_task_coef", {"task_reward_coefficient": "0.5"}),
  )
  def test_config_rejects_non_numeric_coefficients(self, kwargs):
    with self.assertRaisesRegex(TypeError, "must be a number"):
      _OPD(**kwargs)

  @parameterized.named_parameters(
      ("missing_scores", _payload(), None, "student and teacher logprobs"),
      ("wrong_count", _payload(), [], "result count"),
      ("wrong_shape", _payload(), [np.zeros(1)], "completion shape"),
      ("nan_teacher_logp", _payload(), [np.array([0.0, np.nan])], "not finite"),
      (
          "inf_student_logp",
          _payload(
              old_per_token_logps=np.array([-np.inf, -1.0], dtype=np.float32)
          ),
          [np.array([-1.0, -1.0], dtype=np.float32)],
          "not finite",
      ),
  )
  def test_apply_opd_rejects_bad_inputs(self, payload, scores, pattern):
    with self.assertRaisesRegex(ValueError, pattern):
      on_policy.apply_opd_to_payloads([payload], scores, _OPD())

  def test_apply_opd_rejects_task_advantages_of_another_shape(self):
    payload = _payload(advantages=np.array([0.5], dtype=np.float32))
    with self.assertRaisesRegex(ValueError, "task advantages"):
      on_policy.apply_opd_to_payloads(
          [payload], None, _OPD(coefficient=0.0, task_reward_coefficient=1.0)
      )

  @parameterized.named_parameters(
      (
          "non_grpo",
          {"algo_config": algorithm_config.PPOConfig(reward_mode="env")},
          "GRPOConfig only",
      ),
      (
          "non_grpo_loss",
          {"algo_config": _grpo(policy_loss_fn="ppo")},
          "policy_loss_fn='grpo'",
      ),
      ("loss_fn_override", {"loss_fn": "ppo"}, "policy_loss_fn='grpo'"),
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
      ("temperature", {"rollout_temperature": 0.7}, "rollout_temperature=1.0"),
      (
          "bool_temperature",
          {"rollout_temperature": True},
          "rollout_temperature=1.0",
      ),
      (
          "rollout_logps",
          {"algo_config": _grpo(use_rollout_logps=False)},
          "use_rollout_logps=True",
      ),
      ("staleness", {"max_staleness": 1}, "max_staleness=0"),
      (
          "iterations",
          {"algo_config": _grpo(num_iterations=2)},
          "num_iterations=1",
      ),
      (
          "mini_batch",
          {"batch_size": 4, "mini_batch_size": 2},
          "mini_batch_size",
      ),
      ("no_teacher", {"teacher_scorers": {}}, "teacher_scorer"),
      ("no_sync", {"sync_weights": False}, "sync_weights=True"),
      (
          "drop_zero_var",
          {"algo_config": _grpo(drop_zero_variance_groups=True)},
          "drop_zero_variance_groups=False",
      ),
  )
  def test_validate_opd_program_rejections(self, overrides, pattern):
    base = dict(
        algo_config=_grpo(),
        rollout_temperature=1.0,
        teacher_scorers={"default": _Teacher([])},
        sync_weights=True,
        max_staleness=0,
        batch_size=2,
        mini_batch_size=2,
    )
    on_policy.validate_opd_program(_OPD(coefficient=1.0), **base)
    # Named teachers without `"default"` also meet the teacher requirement.
    on_policy.validate_opd_program(
        _OPD(coefficient=1.0),
        **{**base, "teacher_scorers": {"math": _Teacher([])}},
    )
    on_policy.validate_opd_program(
        _OPD(coefficient=0.0),
        **{
            **base,
            "teacher_scorers": {},
            "sync_weights": False,
            "algo_config": _grpo(drop_zero_variance_groups=True),
        },
    )
    with self.assertRaisesRegex(ValueError, pattern):
      on_policy.validate_opd_program(
          _OPD(coefficient=1.0), **{**base, **overrides}
      )

  def test_resolve_teacher_scorer(self):
    default, math, code = _Teacher([]), _Teacher([]), _Teacher([])
    scorers = {"default": default, "math": math, "code": code}
    no_default = {"math": math, "code": code}
    resolve = on_policy.resolve_teacher_scorer
    self.assertIs(resolve([_item({"a": 1})], scorers), default)
    # A group without valid rollouts has nothing to score.
    self.assertIsNone(
        resolve([_item({"opd_teacher": "physics"}, is_valid=False)], scorers)
    )
    self.assertIs(
        resolve(
            [
                _item({"opd_teacher": "math"}),
                _item({"opd_teacher": 3}, is_valid=False),
            ],
            scorers,
        ),
        math,
    )
    self.assertIs(resolve([_item({"opd_teacher": "code"})], no_default), code)
    for group, pattern in (
        (
            [_item({"opd_teacher": "math"}), _item({"opd_teacher": "code"})],
            "'code', 'math'",
        ),
        ([_item({"opd_teacher": "math"}), _item({})], "'math', None"),
        ([_item({"opd_teacher": 3})], "non-empty string"),
        ([_item({"opd_teacher": ""})], "non-empty string"),
        (
            [_item({"opd_teacher": "physics"})],
            r"'physics'.*\['default', 'math'\]",
        ),
    ):
      with self.assertRaisesRegex(ValueError, pattern):
        resolve(group, {"default": default, "math": math})
    with self.assertRaisesRegex(ValueError, "'p0' names no teacher"):
      resolve([_item({})], no_default)


if __name__ == "__main__":
  absltest.main()
