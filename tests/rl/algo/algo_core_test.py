# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry
from tunix.rl.common import train_common as common
from tunix.sft import metrics_logger
from tunix.sft import utils as sft_utils


class AlgoCoreTest(absltest.TestCase):

  def test_compute_rloo_advantages(self):
    rewards = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    advantages = algo_core.compute_rloo_advantages(rewards, num_generations=3)
    expected_value = jnp.array([-1.5, 0.0, 1.5, -1.5, 0.0, 1.5])
    np.testing.assert_allclose(advantages, expected_value)

  def test_compute_rloo_advantages_low_generations(self):
    rewards = jnp.array([1.0, 2.0])
    advantages = algo_core.compute_rloo_advantages(rewards, num_generations=1)
    np.testing.assert_allclose(advantages, jnp.zeros_like(rewards))

  def test_grpo_compute_advantages(self):
    prev_val = jax.config.jax_threefry_partitionable
    self.addCleanup(jax.config.update, 'jax_threefry_partitionable', prev_val)
    jax.config.update('jax_threefry_partitionable', False)
    self.assertFalse(jax.config.jax_threefry_partitionable)

    rng = jax.random.PRNGKey(0)
    rewards = jax.random.uniform(rng, shape=(1, 6))
    advantages = algo_core.compute_advantages(rewards, num_generations=3)
    expected_value = jnp.array(
        [[0.307498, -1.117636, 0.810138, 1.094526, -0.228671, -0.865855]]
    )
    np.testing.assert_allclose(advantages, expected_value, rtol=1e-3, atol=1e-3)

  def test_compute_advantages_valid_mask_all_valid_matches_legacy(self):
    rewards = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    np.testing.assert_allclose(
        algo_core.compute_advantages(
            rewards, num_generations=4, valid_mask=np.ones(4, dtype=bool)
        ),
        algo_core.compute_advantages(rewards, num_generations=4),
        rtol=1e-5,
    )

  def test_compute_advantages_valid_mask_excludes_masked(self):
    # The 4th trajectory was masked out, so its artificial 0.0 reward must not
    # drag the group baseline down: mean/std come from [1, 2, 3] only.
    rewards = np.array([1.0, 2.0, 3.0, 0.0], dtype=np.float32)
    valid_mask = np.array([True, True, True, False])

    advantages = algo_core.compute_advantages(
        rewards, num_generations=4, valid_mask=valid_mask
    )

    np.testing.assert_allclose(
        advantages, [-1.0, 0.0, 1.0, 0.0], rtol=1e-4, atol=1e-4
    )
    # The legacy (unmasked) baseline would have been mean=1.5, so the third
    # trajectory must not look as good as it does without the mask.
    legacy = algo_core.compute_advantages(rewards, num_generations=4)
    self.assertLess(advantages[2], legacy[2])

  def test_compute_advantages_valid_mask_degenerate_group_is_zeroed(self):
    # A sample std (ddof=1) is undefined for a single valid trajectory.
    rewards = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for valid_mask in (
        np.array([True, False, False, False]),
        np.zeros(4, dtype=bool),
    ):
      with self.subTest(num_valid=int(np.sum(valid_mask))):
        advantages = algo_core.compute_advantages(
            rewards, num_generations=4, valid_mask=valid_mask
        )
        np.testing.assert_array_equal(advantages, np.zeros(4, dtype=np.float32))

  def test_compute_rloo_advantages_valid_mask(self):
    # Leave-one-out baseline of the first trajectory averages its valid peers
    # ([2, 3] -> 2.5) rather than all peers ([2, 3, 0] -> 5/3).
    rewards = jnp.array([1.0, 2.0, 3.0, 0.0])
    valid_mask = np.array([True, True, True, False])

    advantages = algo_core.compute_rloo_advantages(
        rewards, num_generations=4, valid_mask=valid_mask
    )

    np.testing.assert_allclose(
        advantages, [-1.5, 0.0, 1.5, 0.0], rtol=1e-4, atol=1e-4
    )

  def test_compute_rloo_advantages_valid_mask_degenerate_group_is_zeroed(self):
    rewards = jnp.array([1.0, 2.0, 3.0, 4.0])
    advantages = algo_core.compute_rloo_advantages(
        rewards,
        num_generations=4,
        valid_mask=np.array([True, False, False, False]),
    )
    np.testing.assert_array_equal(advantages, jnp.zeros(4))

  def test_compute_drgrpo_advantages_valid_mask(self):
    rewards = jnp.array([1.0, 2.0, 3.0, 0.0])
    valid_mask = np.array([True, True, True, False])

    advantages = algo_core.compute_drgrpo_advantages(
        rewards, num_generations=4, valid_mask=valid_mask
    )

    # Valid-only mean is 2.0; DrGRPO skips the std normalization.
    np.testing.assert_allclose(
        advantages, [-1.0, 0.0, 1.0, 0.0], rtol=1e-4, atol=1e-4
    )

  def test_compute_drgrpo_advantages_valid_mask_single_valid_is_zero(self):
    # DrGRPO needs no peer variance, but a lone survivor still sits exactly on
    # its own mean, so the advantage is 0.0 either way.
    rewards = jnp.array([1.0, 2.0, 3.0, 4.0])
    advantages = algo_core.compute_drgrpo_advantages(
        rewards,
        num_generations=4,
        valid_mask=np.array([True, False, False, False]),
    )
    np.testing.assert_allclose(advantages, jnp.zeros(4), atol=1e-6)

  def test_valid_mask_estimators_are_finite_for_empty_group(self):
    rewards = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    valid_mask = np.zeros(4, dtype=bool)
    for estimator in (
        algo_core.compute_advantages,
        algo_core.compute_rloo_advantages,
        algo_core.compute_drgrpo_advantages,
    ):
      with self.subTest(estimator=estimator.__name__):
        advantages = estimator(
            jnp.asarray(rewards), num_generations=4, valid_mask=valid_mask
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(jnp.asarray(advantages)))))
        np.testing.assert_array_equal(advantages, np.zeros(4, dtype=np.float32))

  def test_valid_mask_matches_subslice_unmasked_computation(self):
    # Fundamental invariant: for any subset of k >= 2 valid trajectories in a
    # group of G, estimator(rewards, G, valid_mask=mask)[mask] must exactly
    # equal calling the unmasked estimator(rewards[mask], k, valid_mask=None),
    # regardless of extreme values in the masked-out slots.
    rewards = np.array([1.25, -1e6, 3.5, 1e6, -0.75, 2.0], dtype=np.float32)
    masks = [
        np.array([True, False, True, False, False, False]),  # k = 2
        np.array([True, False, True, False, True, False]),   # k = 3
        np.array([True, False, True, False, True, True]),    # k = 4
        np.array([True, True, True, False, True, True]),     # k = 5
    ]
    for estimator in (
        algo_core.compute_advantages,
        algo_core.compute_rloo_advantages,
        algo_core.compute_drgrpo_advantages,
    ):
      for mask in masks:
        k = int(np.sum(mask))
        with self.subTest(estimator=estimator.__name__, k=k):
          masked_adv = np.asarray(
              estimator(
                  jnp.asarray(rewards), num_generations=6, valid_mask=mask
              )
          )
          subslice_adv = np.asarray(
              estimator(
                  jnp.asarray(rewards[mask]), num_generations=k, valid_mask=None
              )
          )
          np.testing.assert_allclose(
              masked_adv[mask], subslice_adv, rtol=1e-5, atol=1e-5
          )
          np.testing.assert_array_equal(
              masked_adv[~mask], np.zeros(6 - k, dtype=np.float32)
          )

  def test_valid_mask_multi_group_heterogeneous_batch(self):
    # 4 groups of G=4 in one batch:
    # - Group 0: 4/4 valid ([1, 2, 3, 4], mean=2.5, sample std=sqrt(5/3))
    # - Group 1: 2/4 valid ([10, _, 20, _], mean=15.0, sample std=sqrt(50))
    # - Group 2: 1/4 valid (degenerate -> all 0.0)
    # - Group 3: 0/4 valid (empty -> all 0.0)
    rewards = np.array(
        [
            1.0, 2.0, 3.0, 4.0,
            10.0, -999.0, 20.0, 999.0,
            5.0, 1.0, 2.0, 3.0,
            1.0, 2.0, 3.0, 4.0,
        ],
        dtype=np.float32,
    )
    valid_mask = np.array([
        True, True, True, True,
        True, False, True, False,
        True, False, False, False,
        False, False, False, False,
    ])
    s0 = np.sqrt(5.0 / 3.0)
    s1 = np.sqrt(50.0)
    expected_by_estimator = [
        (
            algo_core.compute_advantages,
            np.array(
                [
                    -1.5 / s0, -0.5 / s0, 0.5 / s0, 1.5 / s0,
                    -5.0 / s1, 0.0, 5.0 / s1, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ],
                dtype=np.float32,
            ),
        ),
        (
            algo_core.compute_rloo_advantages,
            np.array(
                [
                    -2.0, -2.0 / 3.0, 2.0 / 3.0, 2.0,
                    -10.0, 0.0, 10.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ],
                dtype=np.float32,
            ),
        ),
        (
            algo_core.compute_drgrpo_advantages,
            np.array(
                [
                    -1.5, -0.5, 0.5, 1.5,
                    -5.0, 0.0, 5.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ],
                dtype=np.float32,
            ),
        ),
        (
            algo_core.compute_grpo_loo_advantages,
            np.array(
                [
                    -2.0 / s0, -0.5 * (4.0 / 3.0) / s0, 0.5 * (4.0 / 3.0) / s0, 2.0 / s0,
                    -10.0 / s1, 0.0, 10.0 / s1, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ],
                dtype=np.float32,
            ),
        ),
    ]
    for estimator, expected in expected_by_estimator:
      with self.subTest(estimator=estimator.__name__):
        batch_adv = np.asarray(
            estimator(
                jnp.asarray(rewards), num_generations=4, valid_mask=valid_mask
            )
        )
        np.testing.assert_allclose(batch_adv, expected, rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(batch_adv[8:16], np.zeros(8))
        for g in range(4):
          sl = slice(g * 4, (g + 1) * 4)
          single_adv = np.asarray(
              estimator(
                  jnp.asarray(rewards[sl]),
                  num_generations=4,
                  valid_mask=valid_mask[sl],
              )
          )
          np.testing.assert_allclose(
              batch_adv[sl], single_adv, rtol=1e-5, atol=1e-5
          )

  def test_valid_mask_constant_valid_rewards_ignores_invalid_variance(self):
    # All 3 valid peers scored 1.0, while 1 invalid peer got 0.0.
    # Without valid_mask, the 0.0 creates fake variance and positive advantages
    # for the 1.0 trajectories. With valid_mask, valid variance is 0 -> all 0.0.
    rewards = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    valid_mask = np.array([True, True, True, False])
    for estimator in (
        algo_core.compute_advantages,
        algo_core.compute_rloo_advantages,
        algo_core.compute_drgrpo_advantages,
        algo_core.compute_grpo_loo_advantages,
    ):
      with self.subTest(estimator=estimator.__name__):
        adv = np.asarray(
            estimator(
                jnp.asarray(rewards), num_generations=4, valid_mask=valid_mask
            )
        )
        np.testing.assert_allclose(
            adv, np.zeros(4, dtype=np.float32), atol=1e-6
        )

  def test_grpo_loo_removes_self_inclusion_attenuation_and_matches_relation_to_grpo(
      self,
  ):
    """Verify A_i^{grpo-loo} = (r_i - mean_{-i}) / (std + 1e-6) = (k/(k-1)) * A_i^{grpo}."""
    # k=2 binary rewards [1, 0]:
    #   loo_mean = [0, 1], r - loo_mean = [1, -1]
    #   sample std (ddof=1) of [1, 0] = sqrt((0.25 + 0.25) / 1) = sqrt(0.5)
    #   Plain GRPO gives (r - 0.5) / sqrt(0.5) = [1/sqrt(2), -1/sqrt(2)] (~0.7071),
    #   attenuated by (k-1)/k = 1/2 relative to the LOO residual.
    #   GRPO-LOO gives [1 / sqrt(0.5), -1 / sqrt(0.5)] = [sqrt(2), -sqrt(2)].
    rewards_k2 = np.array([1.0, 0.0], dtype=np.float32)
    adv_loo_k2 = algo_core.compute_grpo_loo_advantages(
        rewards_k2, num_generations=2
    )
    adv_grpo_k2 = algo_core.compute_advantages(rewards_k2, num_generations=2)
    expected_k2 = np.array(
        [1.0 / (np.sqrt(0.5) + 1e-6), -1.0 / (np.sqrt(0.5) + 1e-6)],
        dtype=np.float32,
    )
    np.testing.assert_allclose(adv_loo_k2, expected_k2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        adv_loo_k2, 2.0 * adv_grpo_k2, rtol=1e-5, atol=1e-5
    )

    # k=4 arbitrary rewards: verify exact LOO formula and (k/(k-1)) = 4/3 ratio.
    rewards_k4 = np.array([1.0, 2.0, 4.0, 9.0, -3.0, 0.0, 3.0, 12.0], np.float32)
    adv_loo_k4 = algo_core.compute_grpo_loo_advantages(
        rewards_k4, num_generations=4
    )
    adv_grpo_k4 = algo_core.compute_advantages(rewards_k4, num_generations=4)
    np.testing.assert_allclose(
        adv_loo_k4, (4.0 / 3.0) * adv_grpo_k4, rtol=1e-5, atol=1e-5
    )
    # Sum of advantages within each group is zero.
    np.testing.assert_allclose(
        adv_loo_k4.reshape(2, 4).sum(axis=-1), [0.0, 0.0], atol=1e-5
    )

  def test_grpo_loo_valid_mask_excludes_invalid_from_loo_mean_and_std(self):
    """Invalid trajectories must not enter peer LOO means or group std."""
    # Group of G=4 with 2 valid peers (rewards 10.0 and 20.0) and 2 invalid
    # peers carrying extreme garbage. The k=2 valid slice must match running
    # compute_grpo_loo_advantages on [10.0, 20.0] with G=2.
    rewards_4 = np.array([10.0, -999.0, 20.0, 1e6], dtype=np.float32)
    valid_mask_4 = np.array([True, False, True, False])
    adv_4 = algo_core.compute_grpo_loo_advantages(
        rewards_4, num_generations=4, valid_mask=valid_mask_4
    )
    adv_2 = algo_core.compute_grpo_loo_advantages(
        np.array([10.0, 20.0], dtype=np.float32), num_generations=2
    )
    self.assertEqual(float(adv_4[1]), 0.0)
    self.assertEqual(float(adv_4[3]), 0.0)
    np.testing.assert_allclose(
        [adv_4[0], adv_4[2]], adv_2, rtol=1e-5, atol=1e-5
    )
    # And for k_valid=3 out of G=4, ratio to masked GRPO is 3/2 (not 4/3).
    rewards_3v = np.array([1.0, 2.0, 6.0, -500.0], dtype=np.float32)
    mask_3v = np.array([True, True, True, False])
    adv_loo_3v = algo_core.compute_grpo_loo_advantages(
        rewards_3v, num_generations=4, valid_mask=mask_3v
    )
    adv_grpo_3v = algo_core.compute_advantages(
        rewards_3v, num_generations=4, valid_mask=mask_3v
    )
    np.testing.assert_allclose(
        adv_loo_3v, (3.0 / 2.0) * adv_grpo_3v, rtol=1e-5, atol=1e-5
    )
    self.assertEqual(float(adv_loo_3v[3]), 0.0)

  def test_grpo_loo_degenerate_groups_and_zero_variance(self):
    # num_generations < 2 -> all zeros.
    adv_g1 = algo_core.compute_grpo_loo_advantages(
        np.array([5.0, -2.0], dtype=np.float32), num_generations=1
    )
    np.testing.assert_array_equal(adv_g1, np.zeros(2, dtype=np.float32))

    # 1 valid and 0 valid in G=4 -> all zeros, no NaN/Inf.
    rewards = np.array([42.0, 1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 10.0], np.float32)
    mask = np.array([True, False, False, False, False, False, False, False])
    adv = algo_core.compute_grpo_loo_advantages(
        rewards, num_generations=4, valid_mask=mask
    )
    self.assertTrue(np.all(np.isfinite(adv)))
    np.testing.assert_array_equal(adv, np.zeros(8, dtype=np.float32))

  def test_grpo_loo_registered_in_function_registry(self):

    fn = function_registry.get_advantage_estimator('grpo-loo')
    self.assertIs(fn, algo_core.compute_grpo_loo_advantages)

  def test_grpo_loss_fn_packed_equals_unpacked(self):
    # P3.4 gate: grpo_loss_fn gives the SAME primary loss whether two sequences
    # are packed into one row (segment_ids set) or one-per-row (segment_ids
    # None). Proves segment_ids/num_segments are threaded into the loss
    # aggregation and the gspo-token per-segment pooling. old_per_token_logps is
    # None (is_ratio == 1), so the model output cancels and this isolates the
    # aggregation wiring: sequence-mean-token-mean over A (adv 1.5, 3 tokens) and
    # B (adv 3.0, 1 token) = (-1.5 + -3.0) / 2 = -2.25; a broken per-row
    # aggregation would instead give -1.875.
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top
    from flax import nnx  # pylint: disable=g-import-not-at-top

    class _SegAwareToy(nnx.Module):
      """Tiny model whose attention is confined to same-segment positions."""

      def __init__(self, *, vocab, dim, rngs):
        self.emb = nnx.Embed(vocab, dim, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(
            num_heads=2,
            in_features=dim,
            qkv_features=dim,
            use_bias=False,
            decode=False,
            rngs=rngs,
        )
        self.head = nnx.Linear(dim, vocab, rngs=rngs)

      def __call__(
          self,
          x,
          segment_ids=None,
          positions=None,
          cache=None,
          attention_mask=None,
      ):
        h = self.emb(x)
        if segment_ids is not None:
          same_seg = segment_ids[:, :, None] == segment_ids[:, None, :]
          h = self.attn(h, mask=same_seg[:, None, :, :]) + h
        else:
          h = self.attn(h) + h
        return self.head(h), cache

    model = _SegAwareToy(vocab=16, dim=8, rngs=nnx.Rngs(0))
    packed = common.TrainExample(
        prompt_ids=jnp.zeros((1, 0), jnp.int32),
        prompt_mask=jnp.zeros((1, 0), jnp.int32),
        completion_ids=jnp.array([[3, 4, 5, 6]], jnp.int32),
        completion_mask=jnp.array([[1, 1, 1, 1]], jnp.float32),
        advantages=jnp.array([[1.5, 1.5, 1.5, 3.0]], jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=None,
        segment_ids=jnp.array([[1, 1, 1, 2]], jnp.int32),
        segment_positions=jnp.array([[0, 1, 2, 0]], jnp.int32),
        num_segments=3,
    )
    unpacked = common.TrainExample(
        prompt_ids=jnp.array([[7], [7]], jnp.int32),
        prompt_mask=jnp.array([[1], [1]], jnp.int32),
        completion_ids=jnp.array([[3, 4, 5], [6, 0, 0]], jnp.int32),
        completion_mask=jnp.array([[1, 1, 1], [1, 0, 0]], jnp.float32),
        advantages=jnp.array([1.5, 3.0], jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=None,
        segment_ids=None,
        segment_positions=None,
        num_segments=None,
    )
    for loss_algo in ('grpo', 'gspo-token'):
      cfg = SimpleNamespace(
          beta=0.0,
          epsilon=0.2,
          epsilon_high=0.2,
          epsilon_c=None,
          loss_algo=loss_algo,
          loss_agg_mode='sequence-mean-token-mean',
          temperature=1.0,
          kl_loss_mode='low_var_kl',
          kl_clamp_value=None,
          force_compute_kl=False,
          sampler_is=None,
          sampler_is_threshold=2.0,
          sampler_rs=None,
          sampler_rs_min=None,
          sampler_rs_max=None,
          seq_logprob_error_threshold=None,
          use_rollout_logps=True,
          score_centering=False,
      )
      lp = float(
          algo_core.grpo_loss_fn(
              model, packed, cfg, pad_id=0, eos_id=-1
          ).primary_loss.compute()
      )
      lu = float(
          algo_core.grpo_loss_fn(
              model, unpacked, cfg, pad_id=0, eos_id=-1
          ).primary_loss.compute()
      )
      with self.subTest(loss_algo=loss_algo):
        np.testing.assert_allclose(lp, lu, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(lp, -2.25, rtol=1e-4, atol=1e-4)

  def test_fused_sampler_trainer_agreement_matches_two_pass_reference(self):
    """Fused in-loss agreement/IS/RS/masking produces identical loss, grads, and metrics to 2-pass."""
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top
    from flax import nnx  # pylint: disable=g-import-not-at-top

    class _ToyModel(nnx.Module):

      def __init__(self, *, vocab_size, rngs):
        self.emb = nnx.Embed(vocab_size, 8, rngs=rngs)
        self.head = nnx.Linear(8, vocab_size, rngs=rngs)

      def __call__(
          self,
          x,
          segment_ids=None,
          positions=None,
          cache=None,
          attention_mask=None,
      ):
        del segment_ids, positions, attention_mask
        return self.head(self.emb(x)), cache

    model = _ToyModel(vocab_size=16, rngs=nnx.Rngs(42))
    prompt_ids = jnp.array([[1, 2], [3, 4]], jnp.int32)
    prompt_mask = jnp.ones_like(prompt_ids, jnp.int32)
    completion_ids = jnp.array([[5, 6, 7], [8, 9, 10]], jnp.int32)
    completion_mask = jnp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], jnp.float32)
    advantages = jnp.array([1.2, -0.8], jnp.float32)
    rollout_logps = jnp.array(
        [[-1.5, -2.0, -1.8], [-5.0, -4.5, 0.0]], jnp.float32
    )

    graphdef, state = nnx.split(model)
    trainer_logps = common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens=prompt_ids,
        completion_tokens=completion_ids,
        pad_id=0,
        eos_id=-1,
        stop_gradient=True,
        return_entropy=False,
    )

    for sampler_is, is_thresh, sampler_rs, seq_err_thresh in [
        (None, 2.0, None, None),
        ('token', 2.0, None, None),
        ('token', None, 'geometric', None),
        ('token', 2.0, 'geometric', None),
        (None, 2.0, 'geometric', None),
        ('token', None, 'token', None),
        (None, 2.0, None, 2.0),
        ('token', 2.0, None, 2.0),
    ]:
      rs_min = 0.5 if sampler_rs is not None else None
      rs_max = 2.0 if sampler_rs is not None else None
      with self.subTest(
          sampler_is=sampler_is,
          is_thresh=is_thresh,
          sampler_rs=sampler_rs,
          seq_err_thresh=seq_err_thresh,
      ):
        cfg = SimpleNamespace(
            beta=0.0,
            epsilon=0.2,
            epsilon_high=0.2,
            epsilon_c=None,
            loss_algo='grpo',
            loss_agg_mode='token-mean',
            temperature=1.0,
            kl_loss_mode='low_var_kl',
            kl_clamp_value=None,
            force_compute_kl=False,
            use_rollout_logps=True,
            sampler_is=sampler_is,
            sampler_is_threshold=is_thresh,
            sampler_rs=sampler_rs,
            sampler_rs_min=rs_min,
            sampler_rs_max=rs_max,
            seq_logprob_error_threshold=seq_err_thresh,
            score_centering=False,
        )
        # 1. Fused single-pass example (raw rollout_logps)
        ex_fused = common.TrainExample(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            advantages=advantages,
            ref_per_token_logps=None,
            old_per_token_logps=rollout_logps,
        )
        # 2. Two-pass precomputed reference example
        ref_metrics, ref_is_weights, ref_filtered_mask = (
            common.sampler_trainer_agreement(
                rollout_logps,
                trainer_logps,
                completion_mask,
                sampler_is=sampler_is,
                sampler_is_threshold=is_thresh,
                sampler_rs=sampler_rs,
                sampler_rs_min=rs_min,
                sampler_rs_max=rs_max,
                seq_logprob_error_threshold=seq_err_thresh,
            )
        )
        ref_old_logps = (
            trainer_logps
            if (
                sampler_is is not None
                or sampler_rs is not None
                or seq_err_thresh is not None
            )
            else rollout_logps
        )
        ex_ref = common.TrainExample(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            completion_mask=ref_filtered_mask,
            advantages=advantages,
            ref_per_token_logps=None,
            old_per_token_logps=ref_old_logps,
            sampler_is_weights=ref_is_weights,
            sampler_agreement_applied=True,
        )

        def _loss_and_aux(m, ex):
          out = algo_core.grpo_loss_fn(m, ex, cfg, pad_id=0, eos_id=-1)
          return out.primary_loss.compute(), out.aux_metrics

        (loss_fused, aux_fused), grads_fused = nnx.value_and_grad(
            _loss_and_aux, has_aux=True
        )(model, ex_fused)
        (loss_ref, aux_ref), grads_ref = nnx.value_and_grad(
            _loss_and_aux, has_aux=True
        )(model, ex_ref)

        np.testing.assert_allclose(loss_fused, loss_ref, rtol=1e-6, atol=1e-6)
        for g_f, g_r in zip(
            jax.tree_util.tree_leaves(grads_fused),
            jax.tree_util.tree_leaves(grads_ref),
        ):
          np.testing.assert_allclose(g_f, g_r, rtol=1e-6, atol=1e-6)
        for k, (val, _) in ref_metrics.items():
          self.assertIn(k, aux_fused)
          fused_val = getattr(aux_fused[k], 'compute', lambda: aux_fused[k])()
          ref_val = getattr(val, 'compute', lambda: val)()
          np.testing.assert_allclose(
              float(np.asarray(fused_val)),
              float(np.asarray(ref_val)),
              rtol=1e-5,
              atol=1e-5,
          )
        for k in ('reduced_pg_loss', 'is_ratio/mean', 'ppo_kl'):
          np.testing.assert_allclose(
              float(np.asarray(getattr(aux_fused[k], 'compute', lambda: aux_fused[k])())),
              float(np.asarray(getattr(aux_ref[k], 'compute', lambda: aux_ref[k])())),
              rtol=1e-6,
              atol=1e-6,
          )


class GrpoLossSequenceLevelControlsTest(absltest.TestCase):
  """Tests for seq logp error gate and orthogonal sampler_is + sampler_rs."""

  def setUp(self):
    super().setUp()
    from flax import nnx  # pylint: disable=g-import-not-at-top

    class _ZeroLogitModel(nnx.Module):
      """Model whose logits are identically 0 -> logp = -log(vocab) everywhere."""

      def __init__(self, vocab: int, rngs: nnx.Rngs):
        self.vocab = vocab
        self.bias = nnx.Param(jnp.zeros((vocab,), dtype=jnp.float32))

      def compute_final_logits(self, h):
        return h

      def __call__(
          self,
          x,
          segment_ids=None,
          positions=None,
          cache=None,
          attention_mask=None,
          skip_lm_head=False,
      ):
        del segment_ids, positions, attention_mask, skip_lm_head
        logits = jnp.broadcast_to(self.bias[...], x.shape + (self.vocab,))
        return logits, cache

    self.vocab = 8
    self.trainer_logp = float(-np.log(self.vocab))  # -log(8) ~= -2.0794415
    self.model = _ZeroLogitModel(self.vocab, nnx.Rngs(0))

  def _config(self, **overrides):
    from types import SimpleNamespace  # pylint: disable=g-import-not-at-top

    defaults = dict(
        beta=0.0,
        epsilon=0.2,
        epsilon_low=0.2,
        epsilon_high=0.2,
        epsilon_c=None,
        entropy_coef=0.0,
        loss_algo='grpo',
        loss_agg_mode='sequence-mean-token-mean',
        temperature=1.0,
        kl_loss_mode='low_var_kl',
        kl_clamp_value=None,
        force_compute_kl=False,
        sampler_is=None,
        sampler_is_threshold=2.0,
        sampler_rs=None,
        sampler_rs_min=None,
        sampler_rs_max=None,
        seq_logprob_error_threshold=None,
        use_rollout_logps=True,
        score_centering=False,
        score_centering_eps=1e-6,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)

  def _example(self, **overrides):
    defaults = dict(
        prompt_ids=jnp.array([[1, 2], [1, 2]], jnp.int32),
        prompt_mask=jnp.array([[1, 1], [1, 1]], jnp.int32),
        completion_ids=jnp.array([[3, 4, 5], [6, 7, 3]], jnp.int32),
        completion_mask=jnp.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], jnp.float32),
        advantages=jnp.array([2.0, 4.0], jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=None,
    )
    defaults.update(overrides)
    return algo_core.common.TrainExample(**defaults)

  def test_score_centering_requires_sampler_topk_and_fused_agreement(self):
    topk_ids = jnp.zeros((2, 3, 2), jnp.int32)
    topk_logps = jnp.zeros((2, 3, 2), jnp.float32)
    for ex in (self._example(), self._example(old_topk_token_ids=topk_ids)):
      with self.assertRaisesRegex(ValueError, 'top-k logprobs'):
        algo_core.grpo_loss_fn(
            self.model, ex, self._config(score_centering=True), 0, -1
        )
    for bad_ids, bad_logps in (
        (jnp.zeros((2, 3, 4), jnp.int32), topk_logps),
        (jnp.zeros((2, 2, 2), jnp.int32), jnp.zeros((2, 2, 2), jnp.float32)),
        (jnp.zeros((2, 3), jnp.int32), jnp.zeros((2, 3), jnp.float32)),
    ):
      with self.assertRaisesRegex(ValueError, 'matching \\[B, C, K\\]'):
        algo_core.grpo_loss_fn(
            self.model,
            self._example(old_topk_token_ids=bad_ids, old_topk_logps=bad_logps),
            self._config(score_centering=True),
            0,
            -1,
        )
    ex_old = self._example(
        old_per_token_logps=jnp.zeros((2, 3), jnp.float32),
        old_topk_token_ids=topk_ids,
        old_topk_logps=topk_logps,
    )
    for ex_bad, cfg_bad in (
        (
            ex_old.replace(sampler_agreement_applied=True),
            self._config(score_centering=True),
        ),
        (ex_old, self._config(score_centering=True, use_rollout_logps=False)),
    ):
      with self.assertRaisesRegex(ValueError, 'fused single-step'):
        algo_core.grpo_loss_fn(self.model, ex_bad, cfg_bad, 0, -1)

  def test_score_centering_on_policy_ratio_and_gradient(self):
    from flax import nnx  # pylint: disable=g-import-not-at-top

    q = np.array([0.05, 0.65], dtype=np.float32)
    topk_ids = jnp.broadcast_to(jnp.array([1, 2], jnp.int32), (2, 3, 2))
    topk_logps = jnp.broadcast_to(jnp.log(q), (2, 3, 2)).at[1, 2].set(-jnp.inf)

    # 1. Even with drifted rollout logps and sampler_is=None, Score Centering
    # keeps the PPO ratio on-policy and matches chunked logp computation.
    drifted_ex = self._example(
        old_per_token_logps=jnp.full((2, 3), np.log(0.05), jnp.float32),
        old_topk_token_ids=topk_ids,
        old_topk_logps=topk_logps,
    )
    sc_cfg = self._config(score_centering=True)
    out = algo_core.grpo_loss_fn(self.model, drifted_ex, sc_cfg, 0, -1)
    chunked = algo_core.grpo_loss_fn(
        self.model, drifted_ex, sc_cfg, 0, -1, compute_logps_chunk_size=2
    )
    self.assertAlmostEqual(float(out.aux_metrics['is_ratio/mean']), 1.0)
    self.assertAlmostEqual(float(out.aux_metrics['ppo_kl'].compute()), 0.0)
    self.assertGreater(
        float(
            out.aux_metrics[
                'rollout_corr/score_centering/abs_coeff_sum_mean'
            ].compute()
        ),
        0.0,
    )
    for key in (
        'rollout_corr/score_centering/head_mass_q_mean',
        'rollout_corr/score_centering/tail_ratio_rho_mean',
        'rollout_corr/score_centering/abs_coeff_sum_mean',
    ):
      self.assertIn(key, out.aux_metrics)
    self.assertAlmostEqual(
        float(out.primary_loss.compute()), float(chunked.primary_loss.compute())
    )
    np.testing.assert_allclose(
        nnx.grad(
            lambda m: algo_core.grpo_loss_fn(
                m, drifted_ex, sc_cfg, 0, -1, compute_logps_chunk_size=2
            ).primary_loss.compute()
        )(self.model).bias[...],
        nnx.grad(
            lambda m: algo_core.grpo_loss_fn(
                m, drifted_ex, sc_cfg, 0, -1
            ).primary_loss.compute()
        )(self.model).bias[...],
        rtol=1e-5,
        atol=1e-6,
    )

    # 2. Value is unchanged and gradient adds exact expected score under q_hat.
    p = np.full(self.vocab, 1.0 / self.vocab, dtype=np.float32)
    p_head = p[1:3]
    rho = (1.0 - q.sum()) / (1.0 - p_head.sum())
    ex = self._example(
        old_per_token_logps=jnp.full((2, 3), self.trainer_logp, jnp.float32),
        old_topk_token_ids=topk_ids,
        old_topk_logps=topk_logps,
    )
    def loss_fn(m, sc, sis):
      return algo_core.grpo_loss_fn(
          m,
          ex,
          self._config(
              loss_agg_mode='token-mean',
              sampler_is=sis,
              sampler_is_threshold=2.0,
              score_centering=sc,
          ),
          0,
          -1,
      ).primary_loss.compute()

    for sampler_is in (None, 'token'):
      with self.subTest(sampler_is=sampler_is):
        self.assertAlmostEqual(
            float(loss_fn(self.model, True, sampler_is)),
            float(loss_fn(self.model, False, sampler_is)),
        )
        grad_diff = (
            nnx.grad(lambda m, sis=sampler_is: loss_fn(m, True, sis))(
                self.model
            ).bias[...]
            - nnx.grad(lambda m, sis=sampler_is: loss_fn(m, False, sis))(
                self.model
            ).bias[...]
        )
        coeff = (
            q * np.minimum(p_head / q, 2.0) - min(1.0, 2.0 * rho) * p_head
            if sampler_is == 'token'
            else q - rho * p_head
        )
        # 5 active tokens: 3 with advantage 2.0 and 2 with advantage 4.0 -> 2.8.
        np.testing.assert_allclose(
            grad_diff,
            2.8 * (coeff @ (np.eye(self.vocab)[1:3] - p)),
            rtol=1e-5,
            atol=1e-6,
        )

  def test_seq_logprob_error_threshold_masks_drifted_sequence_in_loss(self):
    lp = self.trainer_logp
    rollout = jnp.array(
        [
            [lp, lp, lp],
            [lp - 2.0, lp - 2.0, lp],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(old_per_token_logps=rollout)
    out = algo_core.grpo_loss_fn(
        self.model,
        ex,
        self._config(seq_logprob_error_threshold=2.0),
        pad_id=0,
        eos_id=-1,
    )
    np.testing.assert_allclose(
        float(out.primary_loss.compute()), -2.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        float(out.aux_metrics['rollout_corr/seq_error_masked_frac'].compute()),
        0.5,
        rtol=1e-5,
    )
    self.assertEqual(
        float(out.aux_metrics['rollout_corr/seq_error_masked_count']),
        1.0,
    )

  def test_uncapped_token_is_with_geometric_rs(self):
    lp = self.trainer_logp
    delta0 = float(np.log(1.5))
    delta1 = float(np.log(3.0))
    rollout = jnp.array(
        [
            [lp - delta0, lp - delta0, lp - delta0],
            [lp - delta1, lp - delta1, lp],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(old_per_token_logps=rollout)
    cfg = self._config(
        sampler_is='token',
        sampler_is_threshold=None,
        sampler_rs='geometric',
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
    )
    out = algo_core.grpo_loss_fn(self.model, ex, cfg, pad_id=0, eos_id=-1)
    # Seq 0 has geo_ratio=1.5 (in [0.5, 2.0]), adv=2.0 -> per-token loss = -2.0 * 1.5 = -3.0.
    # Seq 1 has geo_ratio=3.0 (> 2.0) -> rejected (weights=0.0, completion_mask unchanged).
    # sequence-mean-token-mean over 2 active sequences: (-3.0 + 0.0) / 2 = -1.5.
    np.testing.assert_allclose(
        float(out.primary_loss.compute()), -1.5, rtol=1e-5
    )
    np.testing.assert_allclose(
        float(out.aux_metrics['rollout_corr/rs_rejected_frac'].compute()),
        0.5,
        rtol=1e-5,
    )

  def test_capped_token_is_with_geometric_rs(self):
    lp = self.trainer_logp
    delta0 = float(np.log(1.5))
    delta1 = float(np.log(3.0))
    rollout = jnp.array(
        [
            [lp - delta0, lp - delta0, lp - delta0],
            [lp - delta1, lp - delta1, lp],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(old_per_token_logps=rollout)
    cfg = self._config(
        sampler_is='token',
        sampler_is_threshold=1.2,
        sampler_rs='geometric',
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
    )
    out = algo_core.grpo_loss_fn(self.model, ex, cfg, pad_id=0, eos_id=-1)
    # Seq 0 has geo_ratio=1.5 (in [0.5, 2.0]), token weight capped at 1.2 -> -2.0 * 1.2 = -2.4.
    # Seq 1 is rejected (weights=0.0). Mean over 2 sequences = -1.2.
    np.testing.assert_allclose(
        float(out.primary_loss.compute()), -1.2, rtol=1e-5
    )

  def test_pure_geometric_rs_without_is(self):
    lp = self.trainer_logp
    delta0 = float(np.log(1.5))
    delta1 = float(np.log(3.0))
    rollout = jnp.array(
        [
            [lp - delta0, lp - delta0, lp - delta0],
            [lp - delta1, lp - delta1, lp],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(old_per_token_logps=rollout)
    cfg = self._config(
        sampler_is=None,
        sampler_rs='geometric',
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
    )
    out = algo_core.grpo_loss_fn(self.model, ex, cfg, pad_id=0, eos_id=-1)
    # Seq 0 has geo_ratio=1.5 (in [0.5, 2.0]), weight=1.0 -> -2.0 * 1.0 = -2.0.
    # Seq 1 is rejected (weights=0.0). Mean over 2 sequences = -1.0.
    np.testing.assert_allclose(
        float(out.primary_loss.compute()), -1.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        float(out.aux_metrics['rollout_corr/rs_rejected_frac'].compute()),
        0.5,
        rtol=1e-5,
    )

  def test_token_rs_with_token_is(self):
    lp = self.trainer_logp
    d_in = float(np.log(1.5))
    d_out = float(np.log(3.0))
    rollout = jnp.array(
        [
            [lp - d_in, lp - d_out, lp - d_in],
            [lp - d_in, lp - d_in, 0.0],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(old_per_token_logps=rollout)
    cfg = self._config(
        sampler_is='token',
        sampler_is_threshold=None,
        sampler_rs='token',
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
    )
    out = algo_core.grpo_loss_fn(self.model, ex, cfg, pad_id=0, eos_id=-1)
    # Seq 0 has 3 valid tokens: weights [1.5, 0.0, 1.5], adv=2.0 -> token mean = (-3.0 + 0 + -3.0) / 3 = -2.0.
    # Seq 1 has 2 valid tokens: weights [1.5, 1.5], adv=4.0 -> token mean = -6.0.
    # Sequence mean = (-2.0 + -6.0) / 2 = -4.0.
    np.testing.assert_allclose(
        float(out.primary_loss.compute()), -4.0, rtol=1e-5
    )
    # 1 out of 5 valid tokens was rejected -> 0.2
    np.testing.assert_allclose(
        float(out.aux_metrics['rollout_corr/rs_rejected_frac'].compute()),
        0.2,
        rtol=1e-5,
    )

  def test_sequence_is_metrics(self):
    lp = self.trainer_logp
    rollout = jnp.array(
        [
            [lp + 0.1, lp + 0.1, lp + 0.1],
            [lp + 0.3, lp + 0.3, 0.0],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(old_per_token_logps=rollout)
    cfg = self._config()
    out = algo_core.grpo_loss_fn(self.model, ex, cfg, pad_id=0, eos_id=-1)
    aux = out.aux_metrics
    np.testing.assert_allclose(
        float(aux['rollout_corr/seq_kl_mean'].compute()), 0.2, rtol=1e-5
    )
    expected_geo_mean = 0.5 * (np.exp(-0.1) + np.exp(-0.3))
    np.testing.assert_allclose(
        float(aux['rollout_corr/seq_geo_ratio_mean'].compute()),
        expected_geo_mean,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        float(aux['rollout_corr/seq_geo_ratio_max']),
        float(np.exp(-0.1)),
        rtol=1e-5,
    )

  def test_non_finite_rollout_logps_zeroed_in_is_weights_and_dropped_by_error_gate(
      self,
  ):
    lp = self.trainer_logp
    delta0 = float(np.log(1.5))
    # Seq 0 has 2 finite tokens (ratio 1.5) and 1 -inf token on a scored slot.
    # Seq 1 has 2 finite tokens (ratio 1.0) and -inf only on a padded slot.
    rollout = jnp.array(
        [
            [lp - delta0, lp - delta0, -jnp.inf],
            [lp, lp, -jnp.inf],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(old_per_token_logps=rollout)
    # 1. Under seq-mask-tis equivalent (sampler_is='token', sampler_rs='geometric'):
    # Seq 0 log_ratio is [log(1.5), log(1.5), 0.0] -> geo_ratio = exp(2/3 * log(1.5)) ~= 1.31037 (in [0.5, 2.0]).
    # Its token weights are [1.5, 1.5, 0.0] (non-finite token gets 0.0, NOT 1.0!).
    # With adv=2.0 and 3 scored tokens in completion_mask, Seq 0 mean token loss is (-3.0 + -3.0 + 0.0) / 3 = -2.0.
    # Seq 1 has token weights [1.0, 1.0], adv=4.0 -> mean token loss = -4.0.
    # Overall loss across 2 sequences = (-2.0 + -4.0) / 2 = -3.0.
    cfg_is_rs = self._config(
        sampler_is='token',
        sampler_is_threshold=None,
        sampler_rs='geometric',
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
    )
    out_is_rs = algo_core.grpo_loss_fn(
        self.model, ex, cfg_is_rs, pad_id=0, eos_id=-1
    )
    np.testing.assert_allclose(
        float(out_is_rs.primary_loss.compute()), -3.0, rtol=1e-5
    )

    # 2. Under seq_logprob_error_threshold:
    # Seq 0 has a non-finite scored token and must be dropped (masked_count=1),
    # leaving only Seq 1 (adv=4.0 -> loss=-4.0), while
    # rollout_corr/mult_prob_error_mean stays finite.
    cfg_err = self._config(seq_logprob_error_threshold=2.0)
    out_err = algo_core.grpo_loss_fn(
        self.model, ex, cfg_err, pad_id=0, eos_id=-1
    )
    np.testing.assert_allclose(
        float(out_err.primary_loss.compute()), -4.0, rtol=1e-5
    )
    self.assertEqual(
        float(out_err.aux_metrics['rollout_corr/seq_error_masked_count']),
        1.0,
    )
    self.assertTrue(
        np.isfinite(
            float(
                out_err.aux_metrics[
                    'rollout_corr/mult_prob_error_mean'
                ].compute()
            )
        )
    )

  def test_sampler_agreement_handles_non_finite_logps_on_masked_tokens(self):
    mask = jnp.array([[1.0, 1.0, 0.0, 0.0]], dtype=jnp.float32)
    per_token_logps = jnp.array(
        [[-1.0, -1.0, -jnp.inf, jnp.nan]], dtype=jnp.float32
    )
    rollout_logps = jnp.array(
        [[-1.0, -21.0, -jnp.inf, jnp.nan]], dtype=jnp.float32
    )
    metrics, weights, _ = common.compute_sampler_trainer_agreement_jax(
        rollout_logps,
        per_token_logps,
        mask,
        sampler_is='token',
        sampler_is_threshold=None,
        sampler_rs='geometric',
        sampler_rs_min=0.0,
        sampler_rs_max=1e12,
        segment_ids=None,
        num_segments=None,
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(weights))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(jnp.square(weights)))))
    self.assertAlmostEqual(float(weights[0, 0]), 1.0, places=5)
    self.assertAlmostEqual(float(weights[0, 1]), float(jnp.exp(20.0)), places=1)
    self.assertEqual(float(weights[0, 2]), 0.0)
    self.assertEqual(float(weights[0, 3]), 0.0)
    self.assertEqual(
        float(metrics['rollout_corr/rs_rejected_frac'][0].compute()),
        0.0,
    )

    # Fused agreement / IS / RS path in grpo_loss_fn with non-finite logps on
    # masked padding positions must also stay finite.
    lp = self.trainer_logp
    ex_masked_nan = self._example(
        old_per_token_logps=jnp.array(
            [[lp, lp, lp], [lp, lp, -jnp.inf]], dtype=jnp.float32
        ),
    )
    cfg_fused = self._config(
        sampler_is='token',
        sampler_is_threshold=None,
        sampler_rs='geometric',
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
        seq_logprob_error_threshold=2.0,
    )
    out_fused = algo_core.grpo_loss_fn(
        self.model, ex_masked_nan, cfg_fused, pad_id=0, eos_id=-1
    )
    self.assertTrue(bool(jnp.isfinite(out_fused.primary_loss.compute())))
    for k, v in out_fused.aux_metrics.items():
      self.assertTrue(
          bool(jnp.all(jnp.isfinite(common._metric_scalar(v)))),
          msg=f'Metric {k} is non-finite',
      )

  def test_rollout_corr_metrics_registry_matches_emitted_keys_and_reducers(
      self,
  ):
    lp = self.trainer_logp
    # Validate both configurations through production `AlgorithmConfig`
    # (`score_centering` and `sampler_rs` are mutually exclusive in production).
    is_rs_kwargs = dict(
        sampler_is='token',
        sampler_is_threshold=2.0,
        sampler_rs='geometric',
        sampler_rs_min=0.8,
        sampler_rs_max=1.5,
        seq_logprob_error_threshold=2.0,
    )
    sc_kwargs = dict(
        sampler_is='token',
        sampler_is_threshold=2.0,
        score_centering=True,
    )
    algorithm_config.AlgorithmConfig(**is_rs_kwargs)
    algorithm_config.AlgorithmConfig(**sc_kwargs)

    # 3 drifted sequences so every filter/IS/diff/seq metric is non-degenerate:
    # - Seq 0: |diff|=1.2 -> exp(1.2)>2.0 (masked by seq_logprob_error_threshold
    #   so seq_error_masked_count == 1.0 and 2*count != count).
    # - Seq 1: diff=-0.5 -> seq_geo_ratio=0.606 < 0.8 (rejected by sampler_rs).
    # - Seq 2: token 0 ratio=exp(0.8)>2.0 (clipped), token 1 ratio=exp(-0.2),
    #   seq_geo_ratio=exp(0.3)=1.35 in [0.8, 1.5] (kept).
    ex_is_rs = self._example(
        prompt_ids=jnp.array([[1, 2], [1, 2], [1, 2]], jnp.int32),
        prompt_mask=jnp.array([[1, 1], [1, 1], [1, 1]], jnp.int32),
        completion_ids=jnp.array([[3, 4, 5], [6, 7, 3], [4, 5, 6]], jnp.int32),
        completion_mask=jnp.array(
            [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], jnp.float32
        ),
        advantages=jnp.array([1.0, 2.0, 3.0], jnp.float32),
        old_per_token_logps=jnp.array(
            [
                [lp - 1.2, lp - 1.2, lp - 1.2],
                [lp + 0.5, lp + 0.5, lp],
                [lp - 0.8, lp + 0.2, lp],
            ],
            jnp.float32,
        ),
    )
    topk_ids = jnp.broadcast_to(jnp.array([1, 2], jnp.int32), (2, 3, 2))
    topk_logps = jnp.broadcast_to(
        jnp.log(jnp.array([0.4, 0.3], jnp.float32)), (2, 3, 2)
    )
    ex_sc = self._example(
        old_per_token_logps=jnp.array(
            [[lp - 0.4, lp + 0.2, lp - 0.1], [lp + 0.3, lp - 0.5, lp]],
            jnp.float32,
        ),
        old_topk_token_ids=topk_ids,
        old_topk_logps=topk_logps,
    )

    out_is_rs = algo_core.grpo_loss_fn(
        self.model, ex_is_rs, self._config(**is_rs_kwargs), pad_id=0, eos_id=-1
    )
    out_sc = algo_core.grpo_loss_fn(
        self.model, ex_sc, self._config(**sc_kwargs), pad_id=0, eos_id=-1
    )

    # Confirm non-degenerate count so the np.sum multi-microbatch check is real.
    self.assertEqual(
        float(out_is_rs.aux_metrics['rollout_corr/seq_error_masked_count']),
        1.0,
    )

    emitted: dict[str, object] = {}
    for out in (out_sc, out_is_rs):
      for k, v in out.aux_metrics.items():
        if k.startswith('rollout_corr/'):
          emitted[k] = v
    self.assertEqual(set(emitted), set(common.ROLLOUT_CORR_METRICS))

    for key, reducer in common.ROLLOUT_CORR_METRICS.items():
      with self.subTest(key=key):
        self.assertTrue(
            key.startswith(metrics_logger.TOP_LEVEL_METRIC_PREFIXES),
            msg=f'Missing top-level prefix for {key}',
        )
        val = emitted[key]
        is_weighted = sft_utils.is_weighted_metric(val)
        self.assertEqual(
            is_weighted,
            reducer is common.global_weighted_mean,
            msg=f'WeightedMetric/reducer mismatch for {key}',
        )
        if not is_weighted:
          self.assertIs(
              reducer,
              metrics_logger.default_scalar_reducer(key),
              msg=f'Reducer mismatch for {key}',
          )
        reduced_single = float(reducer([val]))
        reduced_multi = float(reducer([val, val]))
        self.assertTrue(
            np.isfinite(reduced_single),
            msg=f'Non-finite single-microbatch reduction for {key}',
        )
        self.assertTrue(
            np.isfinite(reduced_multi),
            msg=f'Non-finite multi-microbatch reduction for {key}',
        )
        expected_multi = (
            2.0 * reduced_single if reducer is np.sum else reduced_single
        )
        self.assertAlmostEqual(
            reduced_multi,
            expected_multi,
            places=5,
            msg=f'Unexpected multi-microbatch reduction for {key}',
        )

  def test_dropped_sequence_severs_backward_gradient_under_extreme_drift(self):
    from flax import nnx  # pylint: disable=g-import-not-at-top

    example = self._example(
        old_per_token_logps=jnp.array(
            [[-1.0, -1.0, -1.0], [-1e9, -1e9, -1e9]], jnp.float32
        ),
        ref_per_token_logps=jnp.array(
            [[-1.0, -1.0, -1.0], [1e9, 1e9, 1e9]], jnp.float32
        ),
    )
    for loss_algo in ('grpo', 'gspo-token', 'cispo'):
      with self.subTest(loss_algo=loss_algo):
        config = self._config(
            loss_algo=loss_algo,
            beta=0.01,
            seq_logprob_error_threshold=2.0,
        )
        loss_scalar_fn = lambda model, cfg=config: algo_core.grpo_loss_fn(
            model, example, cfg, pad_id=0, eos_id=-1
        ).primary_loss.compute()
        loss_val, grads = nnx.value_and_grad(loss_scalar_fn)(self.model)
        self.assertTrue(bool(jnp.isfinite(loss_val)))
        grad_leaves = jax.tree_util.tree_leaves(grads)
        for g in grad_leaves:
          self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

  def test_grpo_loss_fn_ignores_non_finite_advantages_on_masked_rows(self):
    from flax import nnx  # pylint: disable=g-import-not-at-top

    example = self._example(
        completion_mask=jnp.array(
            [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], jnp.float32
        ),
        advantages=jnp.array([1.5, jnp.nan], jnp.float32),
    )
    config = self._config(beta=0.0)
    out = algo_core.grpo_loss_fn(
        self.model, example, config, pad_id=0, eos_id=-1
    )
    self.assertTrue(bool(jnp.isfinite(out.primary_loss.compute())))
    self.assertTrue(bool(jnp.isfinite(out.aux_metrics['entropy'].compute())))
    loss_scalar_fn = lambda model: algo_core.grpo_loss_fn(
        model, example, config, pad_id=0, eos_id=-1
    ).primary_loss.compute()
    loss_val, grads = nnx.value_and_grad(loss_scalar_fn)(self.model)
    self.assertTrue(bool(jnp.isfinite(loss_val)))
    for g in jax.tree_util.tree_leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

  def test_ppo_policy_loss_fn_1d_advantages_and_non_finite_masks(self):
    import types  # pylint: disable=g-import-not-at-top
    from flax import nnx  # pylint: disable=g-import-not-at-top

    example = self._example(
        advantages=jnp.array([1.5, -2.0], dtype=jnp.float32),  # 1D [B]
        old_per_token_logps=jnp.array(
            [[-2.0, -2.0, -2.0], [-2.0, -2.0, -jnp.inf]], dtype=jnp.float32
        ),
        ref_per_token_logps=jnp.array(
            [[-2.0, -2.0, -2.0], [-2.0, -2.0, jnp.nan]], dtype=jnp.float32
        ),
    )
    config = types.SimpleNamespace(
        epsilon_low=0.2,
        epsilon_high=0.2,
        entropy_coef=0.01,
        kl_coef=0.01,
        kl_loss_mode='kl',
        kl_clamp_value=None,
        temperature=1.0,
    )
    loss_val, grads = nnx.value_and_grad(
        lambda m: algo_core.ppo_policy_loss_fn(
            m, example, config, pad_id=0, eos_id=-1
        ).primary_loss.compute()
    )(self.model)
    self.assertTrue(bool(jnp.isfinite(loss_val)))
    for g in jax.tree_util.tree_leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

  def test_ppo_value_loss_fn_nan_and_inf_safe(self):
    import types  # pylint: disable=g-import-not-at-top
    from flax import nnx  # pylint: disable=g-import-not-at-top

    class _CriticModel(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.w = nnx.Param(jnp.ones((8,), dtype=jnp.float32))

      def __call__(self, x, **kwargs):
        del kwargs
        # Returns [B, T, 1]
        return jnp.ones(x.shape + (1,), dtype=jnp.float32)

    critic = _CriticModel(nnx.Rngs(0))
    example = types.SimpleNamespace(
        prompt_ids=jnp.array([[1, 2], [1, 2]], dtype=jnp.int32),
        completion_ids=jnp.array([[3, 4, 5], [6, 7, 8]], dtype=jnp.int32),
        completion_mask=jnp.array(
            [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=jnp.float32
        ),
        old_values=jnp.array(
            [[1.0, 1.0, 1.0], [1.0, 1.0, jnp.nan]], dtype=jnp.float32
        ),
        returns=jnp.array(
            [[2.0, 2.0, 2.0], [2.0, 2.0, -jnp.inf]], dtype=jnp.float32
        ),
    )
    out = algo_core.ppo_value_loss_fn(
        critic, example, clip_range_value=0.2, pad_id=0, eos_id=-1
    )
    self.assertTrue(bool(jnp.isfinite(out.primary_loss.compute())))
    self.assertTrue(bool(jnp.isfinite(out.aux_metrics['vf_loss'].compute())))
    self.assertTrue(bool(jnp.isfinite(out.aux_metrics['vpred_mean'].compute())))

  def _assert_policy_loss_uses_completion_attention_mask(self, loss_fn):
    import types  # pylint: disable=g-import-not-at-top
    from flax import nnx  # pylint: disable=g-import-not-at-top

    class _PositionLogitModel(nnx.Module):
      """Predicts each token's own position, so logps depend on positions."""

      def __init__(self):
        self.scale = nnx.Param(jnp.array(4.0, dtype=jnp.float32))

      def __call__(self, x, positions=None, cache=None, attention_mask=None):
        del x, attention_mask
        return self.scale[...] * jax.nn.one_hot(positions, 8), cache

    # `pad_id` is 0: the second completion token is a real 0 and the last one
    # is padding. Only `completion_attention_mask` tells them apart.
    fields = dict(
        prompt_ids=jnp.array([[1, 2]], jnp.int32),
        prompt_mask=jnp.array([[1.0, 1.0]], jnp.float32),
        completion_ids=jnp.array([[3, 0, 3, 0]], jnp.int32),
        completion_mask=jnp.array([[1.0, 1.0, 1.0, 0.0]], jnp.float32),
        advantages=jnp.array([1.0], jnp.float32),
        old_per_token_logps=jnp.full((1, 4), -1.0, jnp.float32),
        ref_per_token_logps=None,
        sampler_is_weights=None,
        sampler_agreement_applied=False,
    )
    masked = types.SimpleNamespace(
        completion_attention_mask=jnp.array([[True, True, True, False]]),
        **fields,
    )
    unmasked = types.SimpleNamespace(**fields)
    model = _PositionLogitModel()
    config = self._config()

    def loss(example, pad_id):
      out = loss_fn(model, example, config, pad_id=pad_id, eos_id=-1)
      return float(out.primary_loss.compute())

    # Under a pad ID that no token equals, token IDs alone give the right
    # validity, so that loss is the expected one.
    self.assertAlmostEqual(loss(masked, 0), loss(unmasked, -1), places=5)
    self.assertNotAlmostEqual(loss(masked, 0), loss(unmasked, 0), places=2)

  def test_grpo_loss_keeps_real_pad_valued_tokens_in_context(self):
    self._assert_policy_loss_uses_completion_attention_mask(
        algo_core.grpo_loss_fn
    )

  def test_ppo_policy_loss_keeps_real_pad_valued_tokens_in_context(self):
    self._assert_policy_loss_uses_completion_attention_mask(
        algo_core.ppo_policy_loss_fn
    )

  def test_ppo_value_loss_keeps_real_pad_valued_tokens_in_context(self):
    import types  # pylint: disable=g-import-not-at-top
    from flax import nnx  # pylint: disable=g-import-not-at-top

    class _PositionCritic(nnx.Module):
      """Scores each token with its own position."""

      def __call__(self, x, positions=None, cache=None, attention_mask=None):
        del x, cache, attention_mask
        return positions[..., None].astype(jnp.float32)

    # `pad_id` is 0: the second completion token is a real 0 and the last one
    # is padding. A value is predicted from the previous position, which is 1,
    # 2 and 3 for the three real completion tokens.
    fields = dict(
        prompt_ids=jnp.array([[1, 2]], jnp.int32),
        prompt_mask=jnp.array([[1.0, 1.0]], jnp.float32),
        completion_ids=jnp.array([[3, 0, 3, 0]], jnp.int32),
        completion_mask=jnp.array([[1.0, 1.0, 1.0, 0.0]], jnp.float32),
        old_values=jnp.array([[1.0, 2.0, 3.0, 0.0]], jnp.float32),
        returns=jnp.array([[1.0, 2.0, 3.0, 0.0]], jnp.float32),
    )

    def loss(example):
      out = algo_core.ppo_value_loss_fn(
          _PositionCritic(), example, clip_range_value=None, pad_id=0, eos_id=-1
      )
      return float(out.primary_loss.compute())

    masked = types.SimpleNamespace(
        completion_attention_mask=jnp.array([[True, True, True, False]]),
        **fields,
    )
    self.assertEqual(loss(masked), 0.0)
    self.assertGreater(loss(types.SimpleNamespace(**fields)), 0.0)

  def test_masked_mean_and_var_stability(self):
    x = jnp.array([1.0, 2.0, jnp.nan, -jnp.inf], dtype=jnp.float32)
    mask = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float32)
    m = algo_core.masked_mean(x, mask)
    self.assertAlmostEqual(float(m), 1.5, places=5)
    v = algo_core.masked_var(x, mask)
    self.assertTrue(bool(jnp.isfinite(v)))

    # Test single-token mask (mask_sum == 1) does not divide by zero in Bessel
    # correction.
    single_mask = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    single_v = algo_core.masked_var(x, single_mask)
    self.assertTrue(bool(jnp.isfinite(single_v)))

  def test_grouped_valid_stats_non_finite_rewards(self):
    rewards = np.array([1.0, np.nan, 3.0, 4.0], dtype=np.float32)
    valid_mask = np.array([True, True, True, True], dtype=bool)
    adv = algo_core.compute_grpo_loo_advantages(
        rewards, num_generations=4, valid_mask=valid_mask
    )
    self.assertTrue(bool(np.all(np.isfinite(adv))))
    # The NaN trajectory must receive 0.0 advantage and not poison the valid
    # peers.
    self.assertEqual(float(adv[1]), 0.0)
    self.assertNotEqual(float(adv[0]), 0.0)

  def test_policy_loss_non_finite_logps_excluded_from_loss(self):
    cfg = self._config(use_rollout_logps=True)
    ex = algo_core.common.TrainExample(
        prompt_ids=jnp.array([[1, 2]], dtype=jnp.int32),
        prompt_mask=jnp.array([[1.0, 1.0]], dtype=jnp.float32),
        completion_ids=jnp.array([[3, 4]], dtype=jnp.int32),
        completion_mask=jnp.array([[1.0, 1.0]], dtype=jnp.float32),
        advantages=jnp.array([[1.0, 1.0]], dtype=jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=jnp.array([[-2.0, -jnp.inf]], dtype=jnp.float32),
    )
    out_grpo = algo_core.grpo_loss_fn(self.model, ex, cfg, pad_id=0, eos_id=-1)
    self.assertTrue(bool(jnp.isfinite(out_grpo.primary_loss.compute())))

    out_ppo = algo_core.ppo_policy_loss_fn(
        self.model, ex, cfg, epsilon=0.2, pad_id=0, eos_id=-1
    )
    self.assertTrue(bool(jnp.isfinite(out_ppo.primary_loss.compute())))

  def test_trainer_model_input_builders_and_registry_lookup(self):
    cfg = algorithm_config.GRPOConfig(num_generations=2)
    self.assertIs(
        function_registry.get_policy_loss_fn(cfg.policy_loss_fn),
        algo_core.grpo_loss_fn,
    )

    with self.assertRaisesRegex(
        ValueError, 'Trainer temperature is unset on algo_config'
    ):
      algo_core.build_gen_model_input_fn(cfg, pad_id=0, eos_id=2)

    dummy_batch = object()
    cfg.temperature = 0.8
    gen_fn = algo_core.build_gen_model_input_fn(cfg, pad_id=0, eos_id=2)
    self.assertEqual(
        gen_fn(dummy_batch),
        {
            'train_example': dummy_batch,
            'algo_config': cfg,
            'pad_id': 0,
            'eos_id': 2,
        },
    )

    ppo_cfg = algorithm_config.PPOConfig(clip_range_value=0.3)
    self.assertIs(
        function_registry.get_value_loss_fn(ppo_cfg.value_loss_fn),
        algo_core.ppo_value_loss_fn,
    )
    critic_gen_fn = algo_core.build_critic_model_input_fn(
        ppo_cfg, pad_id=5, eos_id=6
    )
    self.assertEqual(
        critic_gen_fn(dummy_batch),
        {
            'train_example': dummy_batch,
            'clip_range_value': 0.3,
            'pad_id': 5,
            'eos_id': 6,
        },
    )

    estimator = function_registry.get_advantage_estimator(
        cfg.advantage_estimator
    )
    rewards = np.array([1.0, 3.0], dtype=np.float32)
    adv = estimator(rewards, num_generations=cfg.num_generations)
    expected = algo_core.compute_advantages(rewards, num_generations=2)
    np.testing.assert_allclose(adv, expected, rtol=1e-5)

    # Verify valid_mask forwarding through registered advantage estimator.
    rewards_4 = np.array([1.0, 2.0, 3.0, -999.0], dtype=np.float32)
    valid_mask_4 = np.array([True, True, True, False])
    cfg_4 = algorithm_config.GRPOConfig(num_generations=4)
    adv_masked = estimator(
        rewards_4,
        num_generations=cfg_4.num_generations,
        valid_mask=valid_mask_4,
    )
    np.testing.assert_allclose(
        adv_masked,
        np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32),
        rtol=1e-4,
        atol=1e-4,
    )

  def test_grpo_loss_fn_asymmetric_and_dual_clipping(self):
    lp = self.trainer_logp
    # Seq 0: positive advantage (2.0), ratio = exp(1.0) ~= 2.718
    # (> 1 + epsilon_high = 1.5).
    # Seq 1: negative advantage (-2.0), ratio = exp(1.5) ~= 4.481
    # (> epsilon_c = 3.0).
    rollout = jnp.array(
        [
            [lp - 1.0, lp - 1.0, lp - 1.0],
            [lp - 1.5, lp - 1.5, lp - 1.5],
        ],
        dtype=jnp.float32,
    )
    ex = self._example(
        completion_mask=jnp.ones((2, 3), dtype=jnp.float32),
        advantages=jnp.array([2.0, -2.0], dtype=jnp.float32),
        old_per_token_logps=rollout,
    )
    cfg = self._config(
        epsilon=0.2,
        epsilon_high=0.5,
        epsilon_c=3.0,
    )
    out = algo_core.grpo_loss_fn(self.model, ex, cfg, pad_id=0, eos_id=-1)
    # Seq 0 clipped at 1 + epsilon_high = 1.5 -> -2.0 * 1.5 = -3.0
    # Seq 1 dual-clipped at epsilon_c = 3.0 -> -(-2.0) * 3.0 = 6.0
    # Mean over 2 sequences = (-3.0 + 6.0) / 2 = 1.5
    np.testing.assert_allclose(
        float(out.primary_loss.compute()), 1.5, rtol=1e-5
    )
    np.testing.assert_allclose(
        float(out.aux_metrics['pg_clipfrac_lower'].compute()), 0.5, rtol=1e-5
    )

  def test_grpo_default_kl_loss_mode_pulls_toward_reference(self):
    from flax import nnx  # pylint: disable=g-import-not-at-top

    cfg = algorithm_config.GRPOConfig(beta=0.1)
    cfg.temperature = 1.0

    lp = self.trainer_logp
    zero_adv = jnp.zeros((2,), dtype=jnp.float32)

    def kl_grad_bias(ref_logps):
      ex = self._example(
          advantages=zero_adv,
          ref_per_token_logps=ref_logps,
          old_per_token_logps=jnp.full((2, 3), lp, dtype=jnp.float32),
      )
      return nnx.grad(
          lambda m: algo_core.grpo_loss_fn(
              m, ex, cfg, pad_id=0, eos_id=-1
          ).primary_loss.compute()
      )(self.model).bias[...]

    # At policy == reference, the KL penalty gradient must vanish.
    grad_at_ref = kl_grad_bias(jnp.full((2, 3), lp, dtype=jnp.float32))
    np.testing.assert_allclose(
        grad_at_ref, jnp.zeros((self.vocab,), dtype=jnp.float32), atol=1e-6
    )

    # Away from reference, the KL gradient must depend on ref_per_token_logps
    # and pull the policy log-probabilities toward the reference.
    grad_ref_higher = kl_grad_bias(
        jnp.full((2, 3), lp + 1.0, dtype=jnp.float32)
    )
    grad_ref_lower = kl_grad_bias(jnp.full((2, 3), lp - 1.0, dtype=jnp.float32))
    self.assertGreater(float(jnp.linalg.norm(grad_ref_higher)), 1e-3)
    self.assertGreater(float(jnp.linalg.norm(grad_ref_lower)), 1e-3)
    self.assertFalse(np.allclose(grad_ref_higher, grad_ref_lower, atol=1e-4))
    # Active completion tokens are {3, 4, 5, 6, 7}; subtracting grad should
    # increase their logits when ref > logp and decrease them when ref < logp.
    for tok in (3, 4, 5, 6, 7):
      self.assertLess(float(grad_ref_higher[tok]), 0.0)
      self.assertGreater(float(grad_ref_lower[tok]), 0.0)


class _ZeroLogitBiasModel(algo_core.nnx.Module):
  """Toy model with trainable per-vocab bias producing uniform initial logps."""

  def __init__(self, vocab: int, rngs: algo_core.nnx.Rngs):
    del rngs
    self.vocab = vocab
    self.bias = algo_core.nnx.Param(jnp.zeros((vocab,), dtype=jnp.float32))

  def __call__(
      self,
      inputs: jax.Array,
      segment_ids: jax.Array | None = None,
      positions: jax.Array | None = None,
      cache: object = None,
      attention_mask: jax.Array | None = None,
  ) -> tuple[jax.Array, object]:
    del segment_ids, positions, attention_mask
    logits = jnp.broadcast_to(self.bias[...], inputs.shape + (self.vocab,))
    return logits, cache


class CispoLossTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.vocab = 8
    self.trainer_logp = float(-np.log(self.vocab))
    self.model = _ZeroLogitBiasModel(self.vocab, algo_core.nnx.Rngs(0))

  def _config(
      self,
      *,
      loss_algo: str = 'cispo',
      epsilon: float = 0.2,
      epsilon_high: float = 0.28,
      loss_agg_mode: str = 'sequence-mean-token-mean',
  ) -> algorithm_config.GRPOConfig:
    cfg = algorithm_config.GRPOConfig(
        beta=0.0,
        epsilon=epsilon,
        epsilon_high=epsilon_high,
        loss_algo=loss_algo,
        loss_agg_mode=loss_agg_mode,
        use_rollout_logps=True,
    )
    cfg.temperature = 1.0
    return cfg

  def _single_token_example(
      self,
      *,
      token_id: int = 3,
      advantage: float = 2.0,
      log_ratio_delta: float = 0.0,
  ) -> algo_core.common.TrainExample:
    return algo_core.common.TrainExample(
        prompt_ids=jnp.array([[1]], dtype=jnp.int32),
        prompt_mask=jnp.array([[1]], dtype=jnp.int32),
        completion_ids=jnp.array([[token_id]], dtype=jnp.int32),
        completion_mask=jnp.array([[1.0]], dtype=jnp.float32),
        advantages=jnp.array([advantage], dtype=jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=jnp.array(
            [[self.trainer_logp - log_ratio_delta]], dtype=jnp.float32
        ),
    )

  def _value_and_bias_grad(
      self,
      example: algo_core.common.TrainExample,
      cfg: algorithm_config.GRPOConfig,
  ) -> tuple[float, dict[str, object], np.ndarray]:
    def _loss_and_aux(model):
      out = algo_core.grpo_loss_fn(model, example, cfg, pad_id=0, eos_id=-1)
      return out.primary_loss.compute(), out.aux_metrics

    (loss_val, aux), grads = algo_core.nnx.value_and_grad(
        _loss_and_aux, has_aux=True
    )(self.model)
    return float(loss_val), aux, np.asarray(grads.bias[...])

  @parameterized.named_parameters(
      dict(
          testcase_name='unclipped_positive_adv',
          log_ratio_delta=0.05,
          advantage=2.0,
          epsilon=0.2,
          epsilon_high=0.28,
          expected_clipfrac=0.0,
      ),
      dict(
          testcase_name='upper_clipped_positive_adv',
          log_ratio_delta=1.0,
          advantage=2.0,
          epsilon=0.2,
          epsilon_high=0.28,
          expected_clipfrac=1.0,
      ),
      dict(
          testcase_name='lower_clipped_negative_adv',
          log_ratio_delta=-1.0,
          advantage=-1.5,
          epsilon=0.2,
          epsilon_high=0.28,
          expected_clipfrac=1.0,
      ),
      dict(
          testcase_name='unclipped_lower_when_epsilon_is_one',
          log_ratio_delta=-1.0,
          advantage=1.5,
          epsilon=1.0,
          epsilon_high=0.28,
          expected_clipfrac=0.0,
      ),
  )
  def test_cispo_loss_and_gradient_match_analytical_formula(
      self,
      log_ratio_delta: float,
      advantage: float,
      epsilon: float,
      epsilon_high: float,
      expected_clipfrac: float,
  ):
    token_id = 3
    example = self._single_token_example(
        token_id=token_id, advantage=advantage, log_ratio_delta=log_ratio_delta
    )
    loss_val, aux, bias_grad = self._value_and_bias_grad(
        example, self._config(epsilon=epsilon, epsilon_high=epsilon_high)
    )

    clipped_ratio = float(
        np.clip(np.exp(log_ratio_delta), 1.0 - epsilon, 1.0 + epsilon_high)
    )
    expected_logp_grad = np.full((self.vocab,), -1.0 / self.vocab)
    expected_logp_grad[token_id] += 1.0
    np.testing.assert_allclose(
        loss_val, -advantage * clipped_ratio * self.trainer_logp, rtol=1e-5
    )
    np.testing.assert_allclose(
        bias_grad, -advantage * clipped_ratio * expected_logp_grad, rtol=1e-5
    )
    np.testing.assert_allclose(
        float(aux['pg_clipfrac'].compute()), expected_clipfrac, atol=1e-6
    )
    np.testing.assert_allclose(
        float(aux['pg_clipfrac_lower'].compute()), 0.0, atol=1e-6
    )

  def test_cispo_gradient_matches_grpo_inside_clip_band(self):
    example = self._single_token_example(token_id=4, log_ratio_delta=0.05)
    _, _, cispo_grad = self._value_and_bias_grad(
        example, self._config(loss_algo='cispo')
    )
    _, _, grpo_grad = self._value_and_bias_grad(
        example, self._config(loss_algo='grpo')
    )
    np.testing.assert_allclose(cispo_grad, grpo_grad, rtol=1e-5, atol=1e-6)

  def test_cispo_preserves_bounded_gradient_where_grpo_clips_to_zero(self):
    example = self._single_token_example(token_id=4, log_ratio_delta=1.0)
    _, _, cispo_grad = self._value_and_bias_grad(
        example, self._config(loss_algo='cispo')
    )
    _, _, grpo_grad = self._value_and_bias_grad(
        example, self._config(loss_algo='grpo')
    )
    np.testing.assert_allclose(grpo_grad, np.zeros_like(grpo_grad), atol=1e-6)
    self.assertGreater(float(np.linalg.norm(cispo_grad)), 0.1)

  def test_cispo_masked_and_non_finite_positions_contribute_zero(self):
    lp = self.trainer_logp
    example = algo_core.common.TrainExample(
        prompt_ids=jnp.array([[1], [1]], dtype=jnp.int32),
        prompt_mask=jnp.array([[1], [1]], dtype=jnp.int32),
        completion_ids=jnp.array([[2, 3, 4], [5, 6, 7]], dtype=jnp.int32),
        completion_mask=jnp.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float32
        ),
        advantages=jnp.array([1.5, jnp.nan], dtype=jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=jnp.array(
            [[lp, lp - 5.0, -jnp.inf], [lp - 5.0, jnp.nan, lp]],
            dtype=jnp.float32,
        ),
    )
    loss_val, aux, bias_grad = self._value_and_bias_grad(
        example, self._config(loss_agg_mode='token-mean')
    )
    self.assertTrue(np.isfinite(loss_val))
    self.assertTrue(bool(np.all(np.isfinite(bias_grad))))
    np.testing.assert_allclose(loss_val, -1.5 * lp, rtol=1e-5)
    np.testing.assert_allclose(
        float(aux['pg_clipfrac'].compute()), 0.0, atol=1e-6
    )

  def test_cispo_packed_matches_unpacked_loss_and_grads(self):
    lp = self.trainer_logp
    packed = algo_core.common.TrainExample(
        prompt_ids=jnp.zeros((1, 0), dtype=jnp.int32),
        prompt_mask=jnp.zeros((1, 0), dtype=jnp.int32),
        completion_ids=jnp.array([[7, 3, 4, 7, 5]], dtype=jnp.int32),
        completion_mask=jnp.array([[0, 1, 1, 0, 1]], dtype=jnp.float32),
        advantages=jnp.array([[0.0, 1.5, 1.5, 0.0, -2.0]], dtype=jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=jnp.array(
            [[0.0, lp - 0.1, lp - 1.0, 0.0, lp + 1.0]], dtype=jnp.float32
        ),
        segment_ids=jnp.array([[1, 1, 1, 2, 2]], dtype=jnp.int32),
        segment_positions=jnp.array([[0, 1, 2, 0, 1]], dtype=jnp.int32),
        num_segments=3,
    )
    unpacked = algo_core.common.TrainExample(
        prompt_ids=jnp.array([[7], [7]], dtype=jnp.int32),
        prompt_mask=jnp.array([[1], [1]], dtype=jnp.int32),
        completion_ids=jnp.array([[3, 4], [5, 0]], dtype=jnp.int32),
        completion_mask=jnp.array([[1, 1], [1, 0]], dtype=jnp.float32),
        advantages=jnp.array([1.5, -2.0], dtype=jnp.float32),
        ref_per_token_logps=None,
        old_per_token_logps=jnp.array(
            [[lp - 0.1, lp - 1.0], [lp + 1.0, 0.0]], dtype=jnp.float32
        ),
    )
    cfg = self._config()
    packed_loss, _, packed_grad = self._value_and_bias_grad(packed, cfg)
    unpacked_loss, _, unpacked_grad = self._value_and_bias_grad(unpacked, cfg)
    np.testing.assert_allclose(packed_loss, unpacked_loss, rtol=1e-5)
    np.testing.assert_allclose(packed_grad, unpacked_grad, rtol=1e-5, atol=1e-5)

  def test_grpo_loss_fn_rejects_cispo_with_epsilon_c_and_unknown_algo(self):
    example = self._single_token_example()
    cfg_with_dual_clip = self._config()
    cfg_with_dual_clip.epsilon_c = 3.0
    with self.assertRaisesRegex(
        ValueError, "epsilon_c is not supported with loss_algo='cispo'"
    ):
      algo_core.grpo_loss_fn(
          self.model, example, cfg_with_dual_clip, pad_id=0, eos_id=-1
      )
    cfg_with_unknown_algo = self._config()
    cfg_with_unknown_algo.loss_algo = 'unknown'
    with self.assertRaisesRegex(ValueError, 'loss_algo must be one of'):
      algo_core.grpo_loss_fn(
          self.model, example, cfg_with_unknown_algo, pad_id=0, eos_id=-1
      )


if __name__ == '__main__':
  absltest.main()
