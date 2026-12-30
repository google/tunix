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

"""Numerical parity tests between PyTorch GRPO Loss and Tunix algo_core.grpo_loss_fn."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import inspect
import math
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import torch
from tunix.experimental.torchtitan import grpo_loss
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.common import train_common as common


class GRPOLossParityTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    np.random.seed(42)
    torch.manual_seed(42)

  def test_no_item_calls_in_grpo_loss_source(self):
    source = inspect.getsource(grpo_loss)
    self.assertNotIn(
        ".item(",
        source,
        "grpo_loss.py must not contain any .item() calls (pure tensor hot-path"
        " required).",
    )

  def test_compact_left_padded_batch_np_and_static_gather(self):
    batch_size = 3
    completion_len = 4
    pad_id = 99

    prompt_ids = np.array(
        [
            [pad_id, pad_id, pad_id, 10, 11, 12, 13, 14],  # len 5
            [pad_id, pad_id, pad_id, pad_id, pad_id, 20, 21, 22],  # len 3
            [pad_id, 30, 31, 32, 33, 34, 35, 36],  # len 7
        ],
        dtype=np.int32,
    )
    prompt_mask = (prompt_ids != pad_id).astype(np.int32)

    completion_ids = np.array(
        [
            [101, 102, 103, 104],
            [201, 202, 203, 204],
            [301, 302, 303, 304],
        ],
        dtype=np.int32,
    )

    compact_tokens, positions, prompt_lens = (
        grpo_loss.compact_left_padded_batch_np(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            pad_id=pad_id,
            total_length=16,
        )
    )

    np.testing.assert_array_equal(prompt_lens, [5, 3, 7])
    self.assertEqual(compact_tokens.shape, (3, 16))
    self.assertEqual(positions.shape, (3 * 16,))

    # Row 0: 5 prompt + 4 completion = 9 tokens, rest padded
    np.testing.assert_array_equal(
        compact_tokens[0, :9], [10, 11, 12, 13, 14, 101, 102, 103, 104]
    )
    np.testing.assert_array_equal(compact_tokens[0, 9:], [pad_id] * 7)

    # Row 1: 3 prompt + 4 completion = 7 tokens, rest padded
    np.testing.assert_array_equal(
        compact_tokens[1, :7], [20, 21, 22, 201, 202, 203, 204]
    )
    np.testing.assert_array_equal(compact_tokens[1, 7:], [pad_id] * 9)

    # Test static gather extract_completion_logits
    vocab_size = 10
    simulated_logits = torch.randn(batch_size, 16, vocab_size)
    extracted = grpo_loss.extract_completion_logits(
        logits=simulated_logits,
        prompt_lens=torch.from_numpy(prompt_lens),
        completion_width=completion_len,
    )
    self.assertEqual(extracted.shape, (batch_size, completion_len, vocab_size))

    # Verify correctness against explicit slices
    for i, p_i in enumerate(prompt_lens):
      expected_slice = simulated_logits[i, p_i - 1 : p_i - 1 + completion_len]
      torch.testing.assert_close(extracted[i], expected_slice)

  @parameterized.named_parameters(
      dict(
          testcase_name="seq_mean_tok_mean_no_beta",
          loss_agg_mode="sequence-mean-token-mean",
          beta=0.0,
      ),
      dict(
          testcase_name="token_mean_no_beta",
          loss_agg_mode="token-mean",
          beta=0.0,
      ),
      dict(
          testcase_name="seq_mean_tok_mean_with_beta",
          loss_agg_mode="sequence-mean-token-mean",
          beta=0.05,
      ),
      dict(
          testcase_name="token_mean_with_beta",
          loss_agg_mode="token-mean",
          beta=0.05,
      ),
  )
  def test_numerical_parity_against_tunix(
      self, loss_agg_mode: str, beta: float
  ):
    batch_size = 4
    prompt_len = 16
    completion_len = 32
    pad_id = 0
    eos_id = 2

    # Left-padded prompts
    prompt_ids = np.random.randint(
        10, 1000, size=(batch_size, prompt_len), dtype=np.int32
    )
    prompt_mask = np.zeros((batch_size, prompt_len), dtype=np.int32)
    for i in range(batch_size):
      valid_len = np.random.randint(4, prompt_len + 1)
      prompt_mask[i, -valid_len:] = 1
      prompt_ids[i, :-valid_len] = pad_id

    # Right-padded completions with EOS
    completion_ids = np.random.randint(
        10, 1000, size=(batch_size, completion_len), dtype=np.int32
    )
    completion_mask = np.zeros((batch_size, completion_len), dtype=np.int32)
    for i in range(batch_size):
      resp_len = np.random.randint(5, completion_len - 2)
      completion_mask[i, :resp_len] = 1
      completion_ids[i, resp_len] = eos_id
      completion_ids[i, resp_len + 1 :] = pad_id

    # Simulated logps and advantages
    per_token_logps_np = np.random.uniform(
        -4.0, -0.5, size=(batch_size, completion_len)
    ).astype(np.float32)
    old_per_token_logps_np = (
        per_token_logps_np
        + np.random.uniform(-0.2, 0.2, size=(batch_size, completion_len))
    ).astype(np.float32)
    if beta > 0.0:
      ref_per_token_logps_np = (
          per_token_logps_np
          + np.random.uniform(-0.3, 0.3, size=(batch_size, completion_len))
      ).astype(np.float32)
    else:
      ref_per_token_logps_np = None
    advantages_np = np.random.uniform(-2.0, 2.0, size=(batch_size,)).astype(
        np.float32
    )

    # 1. Compute in PyTorch
    torch_logps = torch.tensor(per_token_logps_np, requires_grad=True)
    torch_mask = torch.tensor(completion_mask)
    torch_adv = torch.tensor(advantages_np)
    torch_old_logps = torch.tensor(old_per_token_logps_np)
    torch_ref_logps = (
        torch.tensor(ref_per_token_logps_np)
        if ref_per_token_logps_np is not None
        else None
    )

    algo_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode=loss_agg_mode,
        epsilon=0.2,
        epsilon_high=0.2,
        beta=beta,
        use_rollout_logps=True,
    )
    algo_cfg.temperature = 1.0

    loss_output = grpo_loss.compute_grpo_loss(
        per_token_logps=torch_logps,
        completion_mask=torch_mask,
        advantages=torch_adv,
        old_per_token_logps=torch_old_logps,
        ref_per_token_logps=torch_ref_logps,
        algo_config=algo_cfg,
    )
    torch_loss_mean = loss_output.loss_sum / torch.clamp(
        loss_output.denominator, min=1.0
    )
    torch_loss_mean.backward()
    torch_grad = torch_logps.grad.numpy()

    # 2. Compute in Tunix (JAX)
    jax_logps = jnp.asarray(per_token_logps_np)
    jax_mask = jnp.asarray(completion_mask)
    jax_adv = jnp.asarray(advantages_np)
    jax_old_logps = jnp.asarray(old_per_token_logps_np)
    jax_ref_logps = (
        jnp.asarray(ref_per_token_logps_np)
        if ref_per_token_logps_np is not None
        else None
    )

    class DummyModel:
      pass

    train_example = common.TrainExample(
        prompt_ids=jnp.zeros((batch_size, prompt_len), dtype=jnp.int32),
        prompt_mask=jnp.ones((batch_size, prompt_len), dtype=jnp.int32),
        completion_ids=jnp.asarray(completion_ids),
        completion_mask=jax_mask,
        advantages=jax_adv,
        old_per_token_logps=jax_old_logps,
        ref_per_token_logps=jax_ref_logps,
    )

    def jax_loss_fn(p_logps):
      with mock.patch.object(
          common,
          "compute_per_token_logps",
          return_value=(p_logps, jnp.zeros_like(p_logps)),
      ):
        with mock.patch("flax.nnx.split", return_value=(None, None)):
          loss_output_jax = algo_core.grpo_loss_fn(
              model=DummyModel(),
              train_example=train_example,
              algo_config=algo_cfg,
              pad_id=pad_id,
              eos_id=eos_id,
          )
          total_loss = loss_output_jax.primary_loss
          return total_loss.compute(), total_loss

    jax_val_grad_fn = jax.value_and_grad(jax_loss_fn, has_aux=True)
    (jax_reduced_loss, _), jax_grad = jax_val_grad_fn(jax_logps)

    # 3. Assert parity
    abs_loss_diff = abs(
        float(torch_loss_mean.detach().numpy()) - float(jax_reduced_loss)
    )
    self.assertLess(
        abs_loss_diff,
        1e-5,
        f"Loss mismatch: PyTorch {torch_loss_mean.detach().numpy()} vs JAX"
        f" {float(jax_reduced_loss)}",
    )

    valid_mask = completion_mask > 0
    t_grad_valid = torch_grad[valid_mask]
    j_grad_valid = np.asarray(jax_grad)[valid_mask]

    cos_sim = np.dot(t_grad_valid, j_grad_valid) / (
        np.linalg.norm(t_grad_valid) * np.linalg.norm(j_grad_valid) + 1e-12
    )
    self.assertGreater(
        cos_sim,
        0.99999,
        f"Gradient cosine similarity {cos_sim} < 0.99999",
    )

  def test_low_var_kl_and_clamp_and_force_compute(self):
    batch_size = 2
    completion_len = 8

    per_token_logps_np = np.full(
        (batch_size, completion_len), -1.0, dtype=np.float32
    )
    ref_per_token_logps_np = np.full(
        (batch_size, completion_len), -3.0, dtype=np.float32
    )
    old_per_token_logps_np = np.full(
        (batch_size, completion_len), -1.0, dtype=np.float32
    )
    completion_mask = np.ones((batch_size, completion_len), dtype=np.int32)
    advantages_np = np.ones((batch_size,), dtype=np.float32)

    torch_logps = torch.tensor(per_token_logps_np, requires_grad=True)
    torch_mask = torch.tensor(completion_mask)
    torch_adv = torch.tensor(advantages_np)
    torch_old_logps = torch.tensor(old_per_token_logps_np)
    torch_ref_logps = torch.tensor(ref_per_token_logps_np)

    # beta=0.0 and force_compute_kl=True should compute KL metric
    cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
        epsilon_high=None,
        beta=0.0,
        use_rollout_logps=True,
        kl_loss_mode="low_var_kl",
        kl_clamp_value=1.5,
        force_compute_kl=True,
    )
    # Also verify runtime resilience if epsilon_high is cleared after init.
    cfg.epsilon_high = None
    loss_output = grpo_loss.compute_grpo_loss(
        per_token_logps=torch_logps,
        completion_mask=torch_mask,
        advantages=torch_adv,
        old_per_token_logps=torch_old_logps,
        ref_per_token_logps=torch_ref_logps,
        algo_config=cfg,
    )
    self.assertIn("kl", loss_output.metrics)
    assert loss_output.token_denom is not None
    kl_val = float(
        (loss_output.metrics["kl"] / loss_output.token_denom)
        .detach()
        .numpy()
    )
    # log_ratio = ref - current = -3.0 - (-1.0) = -2.0
    # low_var_kl: exp(-2.0) - 1.0 - (-2.0) = ~1.1353 <= 1.5
    self.assertAlmostEqual(kl_val, 1.135335, places=4)

    # Now with high clamp value where clamping happens
    ref_large_diff = np.full(
        (batch_size, completion_len), -10.0, dtype=np.float32
    )
    torch_ref_large = torch.tensor(ref_large_diff)
    cfg_clamped = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
        epsilon_high=0.2,
        beta=0.0,
        use_rollout_logps=True,
        kl_loss_mode="low_var_kl",
        kl_clamp_value=0.5,
        force_compute_kl=True,
    )
    loss_output_clamped = grpo_loss.compute_grpo_loss(
        per_token_logps=torch_logps,
        completion_mask=torch_mask,
        advantages=torch_adv,
        old_per_token_logps=torch_old_logps,
        ref_per_token_logps=torch_ref_large,
        algo_config=cfg_clamped,
    )
    self.assertIn("kl", loss_output_clamped.metrics)
    assert loss_output_clamped.token_denom is not None
    kl_clamped_val = float(
        (
            loss_output_clamped.metrics["kl"]
            / loss_output_clamped.token_denom
        )
        .detach()
        .numpy()
    )
    self.assertAlmostEqual(kl_clamped_val, 0.5, places=4)

  def test_grpo_config_field_coverage(self):
    grpo_fields = {
        f.name for f in dataclasses.fields(algorithm_config.GRPOConfig)
    }
    self.assertTrue(
        grpo_loss._LOSS_FIELDS_IMPLEMENTED.isdisjoint(
            grpo_loss._FIELDS_IGNORED_BY_LOSS
        )
    )
    self.assertEqual(
        grpo_fields,
        grpo_loss._LOSS_FIELDS_IMPLEMENTED | grpo_loss._FIELDS_IGNORED_BY_LOSS,
    )

  def test_torch_policy_loss_registry_and_decorator(self):
    self.assertIn("grpo", grpo_loss.list_torch_policy_losses())
    default_plugin = grpo_loss.get_torch_policy_loss("grpo")
    self.assertIsInstance(default_plugin, algorithm_config.PolicyLossPlugin)
    self.assertIsInstance(default_plugin, grpo_loss.GRPOPolicyLoss)

    with self.assertRaisesRegex(ValueError, "Unknown PyTorch policy loss"):
      grpo_loss.get_torch_policy_loss("nonexistent_loss_plugin")

    @grpo_loss.register_torch_policy_loss("test_decorated_loss")
    class _DecoratedLoss:

      def validate(
          self,
          algo_config: algorithm_config.AlgorithmConfig,
      ) -> None:
        del algo_config

      def __call__(
          self,
          inputs: algorithm_config.PolicyLossInputs[torch.Tensor],
          algo_config: algorithm_config.AlgorithmConfig,
      ) -> algorithm_config.PolicyLossOutput[torch.Tensor]:
        del algo_config
        loss_sum = -torch.sum(inputs.per_token_logps * inputs.completion_mask)
        denom = torch.sum(inputs.completion_mask).clamp(min=1.0)
        return algorithm_config.PolicyLossOutput(
            loss_sum=loss_sum,
            denominator=denom,
        )

    try:
      self.assertIn("test_decorated_loss", grpo_loss.list_torch_policy_losses())
      resolved = grpo_loss.get_torch_policy_loss("test_decorated_loss")
      self.assertIsInstance(resolved, _DecoratedLoss)

      with self.assertRaisesRegex(ValueError, "already registered"):
        grpo_loss.register_torch_policy_loss(
            "test_decorated_loss", _DecoratedLoss()
        )

      replacement = _DecoratedLoss()
      grpo_loss.register_torch_policy_loss(
          "test_decorated_loss", replacement, overwrite=True
      )
      self.assertIs(
          grpo_loss.get_torch_policy_loss("test_decorated_loss"), replacement
      )
    finally:
      with grpo_loss._REGISTRY_LOCK:
        grpo_loss._TORCH_POLICY_LOSS_REGISTRY.pop("test_decorated_loss", None)

    with self.assertRaisesRegex(TypeError, "TorchPolicyLoss"):
      grpo_loss.register_torch_policy_loss(
          "bad_plugin",
          cast(Any, object()),
      )

  def test_grpo_policy_loss_validate_and_call(self):
    plugin = grpo_loss.GRPOPolicyLoss()
    valid_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
    )
    plugin.validate(valid_cfg)

    with self.assertRaisesRegex(TypeError, "GRPOConfig"):
      plugin.validate(algorithm_config.AlgorithmConfig())

    @dataclasses.dataclass(kw_only=True)
    class _ExtendedGRPOConfig(algorithm_config.GRPOConfig):
      new_unhandled_knob: bool = True

    with self.assertRaisesRegex(ValueError, "new_unhandled_knob"):
      plugin.validate(_ExtendedGRPOConfig())

    with self.assertRaisesRegex(ValueError, "policy_loss_fn='grpo'"):
      plugin.validate(algorithm_config.GRPOConfig(policy_loss_fn="ppo"))

    logps = torch.full((2, 4), -0.5, dtype=torch.float32, requires_grad=True)
    mask = torch.ones((2, 4), dtype=torch.float32)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
    inputs = algorithm_config.PolicyLossInputs(
        per_token_logps=logps,
        completion_mask=mask,
        advantages=adv,
        old_per_token_logps=logps.detach(),
    )
    out = plugin(inputs, valid_cfg)
    raw = grpo_loss.compute_grpo_loss(
        per_token_logps=logps,
        completion_mask=mask,
        advantages=adv,
        old_per_token_logps=logps.detach(),
        ref_per_token_logps=None,
        algo_config=valid_cfg,
    )
    self.assertIsInstance(out, algorithm_config.PolicyLossOutput)
    torch.testing.assert_close(out.loss_sum, raw.loss_sum)
    torch.testing.assert_close(out.denominator, raw.denominator)
    assert out.token_denom is not None
    assert raw.token_denom is not None
    torch.testing.assert_close(out.token_denom, raw.token_denom)
    self.assertEqual(set(out.metrics.keys()), set(raw.metrics.keys()))

    with self.assertRaisesRegex(ValueError, "segment_ids"):
      plugin(
          algorithm_config.PolicyLossInputs(
              per_token_logps=logps,
              completion_mask=mask,
              advantages=adv,
              segment_ids=torch.ones((2, 4), dtype=torch.int32),
          ),
          valid_cfg,
      )

    # Non-None sampler_is_weights and sampler_is="token" are supported.
    is_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    plugin.validate(is_cfg)
    bad_thresh_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        sampler_is="token",
    )
    bad_thresh_cfg.sampler_is_threshold = 0.0
    with self.assertRaisesRegex(ValueError, "sampler_is_threshold"):
      plugin.validate(bad_thresh_cfg)

    is_weights = torch.full((2, 4), 0.5, dtype=torch.float32)
    out_with_is = plugin(
        algorithm_config.PolicyLossInputs(
            per_token_logps=logps,
            completion_mask=mask,
            advantages=adv,
            old_per_token_logps=logps.detach(),
            sampler_is_weights=is_weights,
            sampler_agreement_applied=True,
        ),
        is_cfg,
    )
    torch.testing.assert_close(out_with_is.loss_sum, out.loss_sum * 0.5)

  def test_compute_selective_log_softmax_accepts_int32_target_ids(self):
    logits = torch.randn(2, 4, 11, dtype=torch.bfloat16)
    ids_i32 = torch.tensor([[1, 3, 5, 7], [2, 4, 6, 8]], dtype=torch.int32)
    ids_i64 = ids_i32.to(torch.int64)
    out_i32 = grpo_loss.compute_selective_log_softmax(
        logits=logits, target_ids=ids_i32, temperature=1.0
    )
    out_i64 = grpo_loss.compute_selective_log_softmax(
        logits=logits, target_ids=ids_i64, temperature=1.0
    )
    torch.testing.assert_close(out_i32, out_i64)

  def test_compute_selective_log_softmax_and_entropy_parity(self):
    logits_np = np.random.randn(2, 4, 13).astype(np.float32)
    logits_np[0, 1, 3] = np.nan
    logits_np[1, 2, :] = np.nan
    ids_np = np.array([[1, 3, 5, 7], [2, 4, 6, 8]], dtype=np.int64)
    temperature = 0.7

    logits_t = torch.tensor(logits_np, requires_grad=True)
    ids_t = torch.tensor(ids_np)
    logps_t, entropy_t = grpo_loss.compute_selective_log_softmax_and_entropy(
        logits_t, ids_t, temperature=temperature
    )
    self.assertFalse(entropy_t.requires_grad)

    jax_scaled = jnp.asarray(logits_np) / temperature
    expected_logps = np.asarray(
        common.selective_log_softmax(jax_scaled, jnp.asarray(ids_np))
    )
    expected_entropy = np.asarray(
        common.compute_entropy_from_logits(jax_scaled)
    )
    np.testing.assert_allclose(
        logps_t.detach().numpy(), expected_logps, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        entropy_t.numpy(), expected_entropy, atol=1e-5, rtol=1e-5
    )

    # Entropy is detached, so backprop on logps_t + entropy_t only
    # differentiates logps_t.
    logps_ref = grpo_loss.compute_selective_log_softmax(
        logits_t, ids_t, temperature=temperature
    )
    (logps_t.sum() + entropy_t.sum()).backward()
    grad_with_entropy = logits_t.grad.clone()
    logits_t.grad.zero_()
    logps_ref.sum().backward()
    torch.testing.assert_close(grad_with_entropy, logits_t.grad)

  def test_compact_left_padded_batch_np_tombstone_and_validation(self):
    pad_id = 0
    prompt_ids = np.array([[0, 10, 11], [0, 0, 0], [0, 0, 20]], dtype=np.int32)
    prompt_mask = np.array([[0, 1, 1], [0, 0, 0], [0, 0, 1]], dtype=np.int32)
    completion_ids = np.array(
        [[30, 31, 2], [0, 0, 0], [40, 2, 0]], dtype=np.int32
    )
    completion_mask = np.array(
        [[1, 1, 1], [0, 0, 0], [1, 1, 0]], dtype=np.int32
    )

    compact_tokens, _, prompt_lens = grpo_loss.compact_left_padded_batch_np(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=completion_ids,
        pad_id=pad_id,
        total_length=8,
        completion_mask=completion_mask,
    )
    np.testing.assert_array_equal(prompt_lens, [2, 1, 1])
    np.testing.assert_array_equal(compact_tokens[1], [0] * 8)

    logits = torch.randn(3, 8, 5)
    extracted = grpo_loss.extract_completion_logits(
        logits=logits,
        prompt_lens=torch.from_numpy(prompt_lens),
        completion_width=3,
    )
    torch.testing.assert_close(extracted[1], logits[1, 0:3])

    # Non-zero pad_id keeps tombstone slot 0 at pad_id instead of completion[0].
    nz_pad_id = 7
    nz_completion_ids = np.array(
        [[30, 31, 2], [55, 56, 57], [40, 2, 7]], dtype=np.int32
    )
    nz_tokens, _, nz_prompt_lens = grpo_loss.compact_left_padded_batch_np(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=nz_completion_ids,
        pad_id=nz_pad_id,
        total_length=8,
        completion_mask=completion_mask,
    )
    np.testing.assert_array_equal(nz_prompt_lens, [2, 1, 1])
    self.assertEqual(nz_tokens[1, 0], nz_pad_id)
    np.testing.assert_array_equal(nz_tokens[1, 1:4], [55, 56, 57])
    np.testing.assert_array_equal(nz_tokens[1, 4:], [nz_pad_id] * 4)

    # Zero-width prompts clamp prompt_width to 1 and reject undersized totals.
    empty_p = np.zeros((2, 0), dtype=np.int32)
    empty_pm = np.zeros((2, 0), dtype=np.int32)
    comp_zw = np.full((2, 3), 9, dtype=np.int32)
    comp_zw_mask = np.zeros((2, 3), dtype=np.int32)
    zw_tokens, _, zw_prompt_lens = grpo_loss.compact_left_padded_batch_np(
        prompt_ids=empty_p,
        prompt_mask=empty_pm,
        completion_ids=comp_zw,
        pad_id=nz_pad_id,
        total_length=None,
        completion_mask=comp_zw_mask,
    )
    np.testing.assert_array_equal(zw_prompt_lens, [1, 1])
    self.assertEqual(zw_tokens.shape, (2, 4))
    np.testing.assert_array_equal(zw_tokens[:, 0], [nz_pad_id, nz_pad_id])
    np.testing.assert_array_equal(zw_tokens[:, 1:], comp_zw)

    with self.assertRaisesRegex(ValueError, "exceeds total_length"):
      grpo_loss.compact_left_padded_batch_np(
          prompt_ids=empty_p,
          prompt_mask=empty_pm,
          completion_ids=comp_zw,
          pad_id=nz_pad_id,
          total_length=3,
          completion_mask=comp_zw_mask,
      )

    # Active row with empty prompt (non-zero completion_mask) must fail.
    bad_comp_mask = np.array([[1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=np.int32)
    with self.assertRaisesRegex(ValueError, "prompt_len <= 0"):
      grpo_loss.compact_left_padded_batch_np(
          prompt_ids=prompt_ids,
          prompt_mask=prompt_mask,
          completion_ids=completion_ids,
          pad_id=pad_id,
          completion_mask=bad_comp_mask,
      )

    # completion_mask=None rejects any empty prompt.
    with self.assertRaisesRegex(ValueError, "prompt_len <= 0"):
      grpo_loss.compact_left_padded_batch_np(
          prompt_ids=prompt_ids,
          prompt_mask=prompt_mask,
          completion_ids=completion_ids,
          pad_id=pad_id,
          completion_mask=None,
      )

  def test_merge_pearson_blocks_parity_with_common(self):
    blocks = [
        (0, 0.0, 0.0, 0.0, 0.0, 0.0),  # empty tombstone block
        (3, 0.999001, 0.999002, 1.2e-11, 2.0e-11, 1.8e-11),
        (5, 0.999004, 0.999005, -0.5e-11, 3.0e-11, 2.5e-11),
        (0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ]
    merged = grpo_loss._merge_pearson_blocks(np.array(blocks, dtype=np.float64))
    got = grpo_loss._finalize_pearson_from_block(merged)

    jax_metrics = [
        common.PearsonMetric(
            unreduced_sum=cast(
                jax.Array, np.array([b[3], b[4], b[5]], dtype=np.float64)
            ),
            denominator=cast(
                jax.Array, np.array([b[0], b[1], b[2]], dtype=np.float64)
            ),
            min_denom=1e-12,
        )
        for b in blocks
    ]
    expected = common.PearsonMetric.reduce(jax_metrics)
    self.assertAlmostEqual(got, expected, places=10)

    # Also verify parity against common.make_pearson_metric with float32 blocks.
    f32_blocks = [
        (0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (4, 0.25, 0.30, 0.04, 0.05, 0.06),
        (3, 0.55, 0.50, 0.02, 0.03, 0.04),
    ]
    got_f32 = grpo_loss._finalize_pearson_from_block(
        grpo_loss._merge_pearson_blocks(np.array(f32_blocks, dtype=np.float64))
    )
    expected_f32 = common.PearsonMetric.reduce([
        common.make_pearson_metric(
            c_xy=jnp.array(b[3], dtype=jnp.float32),
            c_xx=jnp.array(b[4], dtype=jnp.float32),
            c_yy=jnp.array(b[5], dtype=jnp.float32),
            count=jnp.array(b[0], dtype=jnp.float32),
            mean_x=jnp.array(b[1], dtype=jnp.float32),
            mean_y=jnp.array(b[2], dtype=jnp.float32),
            min_denom=1e-12,
        )
        for b in f32_blocks
    ])
    self.assertAlmostEqual(got_f32, expected_f32, places=6)

    # All-zero blocks -> 0.0
    zero_merged = grpo_loss._merge_pearson_blocks(
        np.zeros((2, 6), dtype=np.float64)
    )
    self.assertEqual(grpo_loss._finalize_pearson_from_block(zero_merged), 0.0)

  def _assert_pure_scalar_mean_token_metrics(
      self, out_metrics: Mapping[str, torch.Tensor]
  ) -> None:
    allowed_keys = {
        "pg_clipfrac",
        "ppo_kl",
        "kl",
        "rollout_corr/is_weight_mean",
        "rollout_corr/is_clipped_frac",
    }
    self.assertTrue(set(out_metrics.keys()).issubset(allowed_keys))
    self.assertFalse(any(k.startswith("_denom/") for k in out_metrics))
    self.assertNotIn("rollout_corr/is_weight_min", out_metrics)
    for k, v in out_metrics.items():
      self.assertEqual(
          v.ndim, 0, msg=f"PolicyLossOutput.metrics[{k!r}] must be 0D scalar"
      )

  def _reduce_grpo_with_aux(
      self,
      *,
      per_token_logps: torch.Tensor,
      completion_mask: torch.Tensor,
      advantages: torch.Tensor,
      old_per_token_logps: torch.Tensor | None,
      ref_per_token_logps: torch.Tensor | None,
      algo_cfg: algorithm_config.GRPOConfig,
      sampler_is_weights: torch.Tensor | None = None,
      sampler_agreement_applied: bool = False,
  ) -> tuple[
      algorithm_config.PolicyLossOutput[torch.Tensor],
      grpo_loss._AuxMetricStats,
      dict[str, float],
  ]:
    inputs = algorithm_config.PolicyLossInputs(
        per_token_logps=per_token_logps,
        completion_mask=completion_mask,
        advantages=advantages,
        old_per_token_logps=old_per_token_logps,
        ref_per_token_logps=ref_per_token_logps,
        sampler_is_weights=sampler_is_weights,
        sampler_agreement_applied=sampler_agreement_applied,
    )
    out, aux_stats = grpo_loss.GRPOPolicyLoss()._compute_with_aux(
        inputs, algo_cfg
    )
    self._assert_pure_scalar_mean_token_metrics(out.metrics)
    acc = grpo_loss.StepMetricAccumulator()
    acc.add(out, aux_stats=aux_stats)
    _, _, metrics = acc.reduce(device=per_token_logps.device)
    return out, aux_stats, metrics

  def _run_jax_grpo_reference(
      self,
      *,
      per_token_logps_np: np.ndarray,
      completion_mask_np: np.ndarray,
      advantages_np: np.ndarray,
      old_per_token_logps_np: np.ndarray | None,
      ref_per_token_logps_np: np.ndarray | None,
      algo_cfg: algorithm_config.GRPOConfig,
      sampler_is_weights_np: np.ndarray | None = None,
      sampler_agreement_applied: bool = False,
  ) -> tuple[float, np.ndarray, dict[str, float]]:
    batch_size, completion_len = completion_mask_np.shape
    train_example = common.TrainExample(
        prompt_ids=jnp.zeros((batch_size, 2), dtype=jnp.int32),
        prompt_mask=jnp.ones((batch_size, 2), dtype=jnp.int32),
        completion_ids=jnp.ones((batch_size, completion_len), dtype=jnp.int32),
        completion_mask=jnp.asarray(completion_mask_np),
        advantages=jnp.asarray(advantages_np),
        old_per_token_logps=(
            jnp.asarray(old_per_token_logps_np)
            if old_per_token_logps_np is not None
            else None
        ),
        ref_per_token_logps=(
            jnp.asarray(ref_per_token_logps_np)
            if ref_per_token_logps_np is not None
            else None
        ),
        sampler_is_weights=(
            jnp.asarray(sampler_is_weights_np)
            if sampler_is_weights_np is not None
            else None
        ),
        sampler_agreement_applied=sampler_agreement_applied,
    )

    class _DummyModel:
      pass

    def _jax_loss_fn(p_logps):
      with mock.patch.object(
          common,
          "compute_per_token_logps",
          return_value=(p_logps, jnp.zeros_like(p_logps)),
      ):
        with mock.patch("flax.nnx.split", return_value=(None, None)):
          out = algo_core.grpo_loss_fn(
              model=_DummyModel(),
              train_example=train_example,
              algo_config=algo_cfg,
              pad_id=0,
              eos_id=2,
          )
          return out.primary_loss.compute(), out.aux_metrics

    (jax_loss, aux_metrics), jax_grad = jax.value_and_grad(
        _jax_loss_fn, has_aux=True
    )(jnp.asarray(per_token_logps_np))
    reduced_aux: dict[str, float] = {}
    for k, v in aux_metrics.items():
      if isinstance(v, jax.Array):
        reduced_aux[k] = float(v)
      else:
        reduced_aux[k] = float(v.compute())
    return float(jax_loss), np.asarray(jax_grad), reduced_aux

  def test_fused_sampler_is_case1_fused_is_off_with_nonfinite_masked(self):
    mask_np = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=np.int32)
    adv_np = np.array([1.0, -2.0], dtype=np.float32)
    logps_np = np.array(
        [[-1.0, -1.0, -1.0, -5.0], [-2.0, -2.0, -9.0, -9.0]], dtype=np.float32
    )
    old_logps_np = np.array(
        [
            [-1.0 - math.log(1.5)] * 3 + [-1.0],
            [-2.0 - math.log(0.5)] * 2 + [-float("inf"), float("nan")],
        ],
        dtype=np.float32,
    )
    cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        epsilon_high=0.2,
        beta=0.0,
        use_rollout_logps=True,
        sampler_is=None,
    )
    cfg.temperature = 1.0

    t_logps = torch.tensor(logps_np, requires_grad=True)
    out, _, metrics = self._reduce_grpo_with_aux(
        per_token_logps=t_logps,
        completion_mask=torch.tensor(mask_np),
        advantages=torch.tensor(adv_np),
        old_per_token_logps=torch.tensor(old_logps_np),
        ref_per_token_logps=None,
        algo_cfg=cfg,
    )
    loss_val = float(
        (out.loss_sum / torch.clamp(out.denominator, min=1.0)).detach().numpy()
    )
    (out.loss_sum / torch.clamp(out.denominator, min=1.0)).backward()

    self.assertAlmostEqual(loss_val, 0.2, places=6)
    self.assertAlmostEqual(metrics["pg_clipfrac"], 1.0, places=6)
    self.assertAlmostEqual(metrics["ppo_kl"], 0.0339808, places=5)
    self.assertAlmostEqual(
        metrics["rollout_corr/logp_diff_mean"], 0.5205379, places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/logp_diff_max"], math.log(2.0), places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/mult_prob_error_mean"], 1.7, places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/mult_prob_error_max"], 2.0, places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/probs_pearson_corr"], -1.0, places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/seq_kl_mean"], 0.1438410, places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/seq_geo_ratio_mean"], 1.0, places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/seq_geo_ratio_max"], 1.5, places=5
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/is_weight_mean"], 1.0, places=6
    )
    self.assertAlmostEqual(metrics["rollout_corr/is_weight_min"], 1.0, places=6)
    self.assertTrue(np.all(np.isfinite(t_logps.grad.numpy())))

    jax_loss, jax_grad, jax_aux = self._run_jax_grpo_reference(
        per_token_logps_np=logps_np,
        completion_mask_np=mask_np,
        advantages_np=adv_np,
        old_per_token_logps_np=old_logps_np,
        ref_per_token_logps_np=None,
        algo_cfg=cfg,
    )
    self.assertAlmostEqual(loss_val, jax_loss, places=5)
    np.testing.assert_allclose(t_logps.grad.numpy(), jax_grad, atol=1e-5)
    for k, v in metrics.items():
      self.assertAlmostEqual(v, jax_aux[k], places=5, msg=f"metric={k}")

  def test_fused_sampler_is_case2_and_case3_exact_and_jax_parity(self):
    mask_np = np.ones((2, 4), dtype=np.int32)
    adv_np = np.array([2.0, 4.0], dtype=np.float32)
    logps_np = np.full((2, 4), -1.0, dtype=np.float32)
    ref_logps_np = np.full((2, 4), -2.0, dtype=np.float32)
    ratios_np = np.array(
        [[1.5, 3.0, 0.4, 1.0], [4.0, 4.0, 4.0, 1.0]], dtype=np.float32
    )
    old_logps_np = -1.0 - np.log(ratios_np)
    expected_weights = np.array(
        [[1.5, 2.0, 0.4, 1.0], [2.0, 2.0, 2.0, 1.0]], dtype=np.float32
    )
    expected_grad = np.array(
        [
            [-0.3625, -0.4875, -0.0875, -0.2375],
            [-0.9875, -0.9875, -0.9875, -0.4875],
        ],
        dtype=np.float32,
    )

    cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        epsilon_high=0.2,
        beta=0.1,
        kl_loss_mode="kl",
        use_rollout_logps=True,
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    cfg.temperature = 1.0

    # Case 2: Fused sampler_is="token"
    t_logps_c2 = torch.tensor(logps_np, requires_grad=True)
    out_c2, _, metrics_c2 = self._reduce_grpo_with_aux(
        per_token_logps=t_logps_c2,
        completion_mask=torch.tensor(mask_np),
        advantages=torch.tensor(adv_np),
        old_per_token_logps=torch.tensor(old_logps_np),
        ref_per_token_logps=torch.tensor(ref_logps_np),
        algo_cfg=cfg,
    )
    loss_c2 = out_c2.loss_sum / torch.clamp(out_c2.denominator, min=1.0)
    loss_c2.backward()
    grad_c2 = t_logps_c2.grad.numpy()

    self.assertAlmostEqual(float(loss_c2.detach().numpy()), -4.625, places=6)
    self.assertAlmostEqual(metrics_c2["pg_clipfrac"], 0.0, places=6)
    np.testing.assert_allclose(grad_c2, expected_grad, atol=1e-6)
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/is_weight_mean"], 1.4875, places=6
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/is_weight_max"], 2.0, places=6
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/is_weight_min"], 0.4, places=6
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/is_clipped_frac"], 0.5, places=6
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/mult_prob_error_mean"], 2.625, places=5
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/logp_diff_mean"], 0.822406, places=5
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/logp_diff_max"], math.log(4.0), places=5
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/seq_kl_mean"], -0.593334, places=5
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/seq_geo_ratio_mean"], 1.993360, places=5
    )
    self.assertAlmostEqual(
        metrics_c2["rollout_corr/seq_geo_ratio_max"], 2.828427, places=5
    )

    jax_loss_c2, jax_grad_c2, jax_aux_c2 = self._run_jax_grpo_reference(
        per_token_logps_np=logps_np,
        completion_mask_np=mask_np,
        advantages_np=adv_np,
        old_per_token_logps_np=old_logps_np,
        ref_per_token_logps_np=ref_logps_np,
        algo_cfg=cfg,
    )
    self.assertAlmostEqual(
        float(loss_c2.detach().numpy()), jax_loss_c2, places=5
    )
    np.testing.assert_allclose(grad_c2, jax_grad_c2, atol=1e-5)
    for k, v in metrics_c2.items():
      self.assertAlmostEqual(v, jax_aux_c2[k], places=5, msg=f"c2 metric={k}")

    # Case 3: Non-fused path with precomputed sampler_is_weights
    t_logps_c3 = torch.tensor(logps_np, requires_grad=True)
    out_c3, _, metrics_c3 = self._reduce_grpo_with_aux(
        per_token_logps=t_logps_c3,
        completion_mask=torch.tensor(mask_np),
        advantages=torch.tensor(adv_np),
        old_per_token_logps=torch.tensor(logps_np),
        ref_per_token_logps=torch.tensor(ref_logps_np),
        algo_cfg=cfg,
        sampler_is_weights=torch.tensor(expected_weights),
        sampler_agreement_applied=True,
    )
    loss_c3 = out_c3.loss_sum / torch.clamp(out_c3.denominator, min=1.0)
    loss_c3.backward()
    grad_c3 = t_logps_c3.grad.numpy()

    self.assertAlmostEqual(float(loss_c3.detach().numpy()), -4.625, places=6)
    np.testing.assert_allclose(grad_c3, grad_c2, atol=1e-6)
    self.assertAlmostEqual(
        metrics_c3["rollout_corr/is_weight_min"], 0.4, places=6
    )
    self.assertAlmostEqual(
        metrics_c3["rollout_corr/is_weight_mean"], 1.4875, places=6
    )
    for forbidden in (
        "rollout_corr/logp_diff_mean",
        "rollout_corr/logp_diff_max",
        "rollout_corr/mult_prob_error_mean",
        "rollout_corr/mult_prob_error_max",
        "rollout_corr/prob_diff_mean",
        "rollout_corr/prob_diff_max",
        "rollout_corr/probs_pearson_corr",
        "rollout_corr/seq_kl_mean",
        "rollout_corr/seq_geo_ratio_mean",
        "rollout_corr/seq_geo_ratio_max",
        "rollout_corr/is_weight_max",
        "rollout_corr/is_clipped_frac",
    ):
      self.assertNotIn(
          forbidden,
          metrics_c3,
          f"Non-fused path must not emit duplicate {forbidden}",
      )

    jax_loss_c3, jax_grad_c3, jax_aux_c3 = self._run_jax_grpo_reference(
        per_token_logps_np=logps_np,
        completion_mask_np=mask_np,
        advantages_np=adv_np,
        old_per_token_logps_np=logps_np,
        ref_per_token_logps_np=ref_logps_np,
        algo_cfg=cfg,
        sampler_is_weights_np=expected_weights,
        sampler_agreement_applied=True,
    )
    self.assertAlmostEqual(
        float(loss_c3.detach().numpy()), jax_loss_c3, places=5
    )
    np.testing.assert_allclose(grad_c3, jax_grad_c3, atol=1e-5)
    for k, v in metrics_c3.items():
      self.assertAlmostEqual(v, jax_aux_c3[k], places=5, msg=f"c3 metric={k}")

  def test_gspo_token_fused_sampler_is_with_temperature_parity(self):
    mask_np = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.int32)
    adv_np = np.array([1.2, -0.8], dtype=np.float32)
    logps_np = np.random.uniform(-3.0, -0.3, size=(2, 4)).astype(np.float32)
    old_logps_np = (
        logps_np + np.random.uniform(-1.0, 1.0, size=(2, 4))
    ).astype(np.float32)
    ref_logps_np = (
        logps_np + np.random.uniform(-0.5, 0.5, size=(2, 4))
    ).astype(np.float32)

    cfg = algorithm_config.GRPOConfig(
        loss_algo="gspo-token",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        epsilon_high=0.2,
        beta=0.05,
        kl_loss_mode="low_var_kl",
        use_rollout_logps=True,
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    cfg.temperature = 0.7

    t_logps = torch.tensor(logps_np, requires_grad=True)
    out, _, t_metrics = self._reduce_grpo_with_aux(
        per_token_logps=t_logps,
        completion_mask=torch.tensor(mask_np),
        advantages=torch.tensor(adv_np),
        old_per_token_logps=torch.tensor(old_logps_np),
        ref_per_token_logps=torch.tensor(ref_logps_np),
        algo_cfg=cfg,
    )
    t_loss = out.loss_sum / torch.clamp(out.denominator, min=1.0)
    t_loss.backward()

    jax_loss, jax_grad, jax_aux = self._run_jax_grpo_reference(
        per_token_logps_np=logps_np,
        completion_mask_np=mask_np,
        advantages_np=adv_np,
        old_per_token_logps_np=old_logps_np,
        ref_per_token_logps_np=ref_logps_np,
        algo_cfg=cfg,
    )
    self.assertAlmostEqual(float(t_loss.detach().numpy()), jax_loss, places=5)
    np.testing.assert_allclose(t_logps.grad.numpy(), jax_grad, atol=1e-5)
    for k, v in t_metrics.items():
      self.assertAlmostEqual(v, jax_aux[k], places=5, msg=f"gspo metric={k}")

  @parameterized.named_parameters(
      dict(testcase_name="sampler_is_none", sampler_is=None),
      dict(testcase_name="sampler_is_token", sampler_is="token"),
  )
  def test_active_token_nonfinite_old_logps_jax_parity(
      self, sampler_is: str | None
  ):
    mask_np = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=np.int32)
    adv_np = np.array([1.2, -1.8], dtype=np.float32)
    logps_np = np.array(
        [[-1.0, -1.5, -0.8, -5.0], [-2.0, -1.2, -9.0, -9.0]], dtype=np.float32
    )
    old_logps_np = np.array(
        [
            [-1.3, -float("inf"), -0.5, -1.0],
            [-1.7, float("nan"), -9.0, -9.0],
        ],
        dtype=np.float32,
    )
    cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        epsilon_high=0.2,
        beta=0.0,
        use_rollout_logps=True,
        sampler_is=sampler_is,
        sampler_is_threshold=2.0,
    )
    cfg.temperature = 1.0

    t_logps = torch.tensor(logps_np, requires_grad=True)
    out, aux_stats, metrics = self._reduce_grpo_with_aux(
        per_token_logps=t_logps,
        completion_mask=torch.tensor(mask_np),
        advantages=torch.tensor(adv_np),
        old_per_token_logps=torch.tensor(old_logps_np),
        ref_per_token_logps=None,
        algo_cfg=cfg,
    )
    loss_val = float(
        (out.loss_sum / torch.clamp(out.denominator, min=1.0)).detach().numpy()
    )
    (out.loss_sum / torch.clamp(out.denominator, min=1.0)).backward()

    # Active non-finite tokens reduce valid_token_count below token_denom
    # (3 vs 5).
    assert out.token_denom is not None
    assert aux_stats.valid_token_count is not None
    self.assertEqual(float(aux_stats.valid_token_count.numpy()), 3.0)
    self.assertEqual(float(out.token_denom.numpy()), 5.0)
    self.assertTrue(np.all(np.isfinite(t_logps.grad.numpy())))

    if sampler_is == "token":
      _, _, computed_is_weights = grpo_loss._compute_sampler_agreement_torch(
          torch.tensor(old_logps_np),
          t_logps.detach(),
          torch.tensor(mask_np),
          sampler_is="token",
          sampler_is_threshold=2.0,
      )
      assert computed_is_weights is not None
      self.assertEqual(float(computed_is_weights[0, 1].numpy()), 0.0)
      self.assertEqual(float(computed_is_weights[1, 1].numpy()), 0.0)

    jax_loss, jax_grad, jax_aux = self._run_jax_grpo_reference(
        per_token_logps_np=logps_np,
        completion_mask_np=mask_np,
        advantages_np=adv_np,
        old_per_token_logps_np=old_logps_np,
        ref_per_token_logps_np=None,
        algo_cfg=cfg,
    )
    self.assertAlmostEqual(loss_val, jax_loss, places=5)
    np.testing.assert_allclose(t_logps.grad.numpy(), jax_grad, atol=1e-5)
    for k, v in metrics.items():
      self.assertAlmostEqual(v, jax_aux[k], places=5, msg=f"metric={k}")

  def test_unclipped_sampler_is_without_threshold_jax_parity(self):
    mask_np = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.int32)
    adv_np = np.array([1.5, -0.9], dtype=np.float32)
    logps_np = np.full((2, 4), -1.0, dtype=np.float32)
    ratios_np = np.array(
        [[1.5, 3.5, 0.4, 1.0], [4.2, 2.5, 0.8, 1.2]], dtype=np.float32
    )
    old_logps_np = -1.0 - np.log(ratios_np)
    ref_logps_np = np.full((2, 4), -2.0, dtype=np.float32)

    cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="sequence-mean-token-mean",
        epsilon=0.2,
        epsilon_high=0.2,
        beta=0.05,
        kl_loss_mode="kl",
        use_rollout_logps=True,
        sampler_is="token",
        sampler_is_threshold=None,
    )
    cfg.temperature = 1.0

    t_logps = torch.tensor(logps_np, requires_grad=True)
    out, _, metrics = self._reduce_grpo_with_aux(
        per_token_logps=t_logps,
        completion_mask=torch.tensor(mask_np),
        advantages=torch.tensor(adv_np),
        old_per_token_logps=torch.tensor(old_logps_np),
        ref_per_token_logps=torch.tensor(ref_logps_np),
        algo_cfg=cfg,
    )
    loss_val = float(
        (out.loss_sum / torch.clamp(out.denominator, min=1.0)).detach().numpy()
    )
    (out.loss_sum / torch.clamp(out.denominator, min=1.0)).backward()

    self.assertAlmostEqual(metrics["rollout_corr/is_weight_max"], 4.2, places=5)
    self.assertEqual(metrics["rollout_corr/is_clipped_frac"], 0.0)

    jax_loss, jax_grad, jax_aux = self._run_jax_grpo_reference(
        per_token_logps_np=logps_np,
        completion_mask_np=mask_np,
        advantages_np=adv_np,
        old_per_token_logps_np=old_logps_np,
        ref_per_token_logps_np=ref_logps_np,
        algo_cfg=cfg,
    )
    self.assertAlmostEqual(loss_val, jax_loss, places=5)
    np.testing.assert_allclose(t_logps.grad.numpy(), jax_grad, atol=1e-5)
    for k, v in metrics.items():
      self.assertAlmostEqual(v, jax_aux[k], places=5, msg=f"metric={k}")

  def test_shape_mismatch_and_nonfinite_thresholds_rejected(self):
    cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        epsilon=0.2,
    )
    logps = torch.zeros((2, 4), dtype=torch.float32)
    mask = torch.ones((2, 4), dtype=torch.float32)
    adv = torch.ones((2,), dtype=torch.float32)

    with self.assertRaisesRegex(ValueError, "per_token_logps shape"):
      grpo_loss.compute_grpo_loss(
          per_token_logps=torch.zeros((2, 1), dtype=torch.float32),
          completion_mask=mask,
          advantages=adv,
          old_per_token_logps=None,
          ref_per_token_logps=None,
          algo_config=cfg,
      )
    with self.assertRaisesRegex(ValueError, "old_per_token_logps shape"):
      grpo_loss.compute_grpo_loss(
          per_token_logps=logps,
          completion_mask=mask,
          advantages=adv,
          old_per_token_logps=torch.zeros((2, 1), dtype=torch.float32),
          ref_per_token_logps=None,
          algo_config=cfg,
      )
    with self.assertRaisesRegex(ValueError, "sampler_is_weights shape"):
      grpo_loss.compute_grpo_loss(
          per_token_logps=logps,
          completion_mask=mask,
          advantages=adv,
          old_per_token_logps=None,
          ref_per_token_logps=None,
          algo_config=cfg,
          sampler_is_weights=torch.ones((1, 4), dtype=torch.float32),
      )
    with self.assertRaisesRegex(ValueError, "ref_per_token_logps shape"):
      grpo_loss.compute_grpo_loss(
          per_token_logps=logps,
          completion_mask=mask,
          advantages=adv,
          old_per_token_logps=None,
          ref_per_token_logps=torch.zeros((2, 1), dtype=torch.float32),
          algo_config=cfg,
      )

    plugin = grpo_loss.GRPOPolicyLoss()
    for bad_val in (float("nan"), float("inf")):
      bad_is_cfg = algorithm_config.GRPOConfig(
          loss_algo="grpo",
          loss_agg_mode="token-mean",
          sampler_is="token",
      )
      bad_is_cfg.sampler_is_threshold = bad_val
      with self.assertRaisesRegex(ValueError, "sampler_is_threshold"):
        grpo_loss.validate_supported_algo_options(bad_is_cfg)
      with self.assertRaisesRegex(ValueError, "sampler_is_threshold"):
        plugin.validate(bad_is_cfg)

      bad_kl_cfg = algorithm_config.GRPOConfig(
          loss_algo="grpo",
          loss_agg_mode="token-mean",
      )
      bad_kl_cfg.kl_clamp_value = bad_val
      with self.assertRaisesRegex(ValueError, "kl_clamp_value"):
        plugin.validate(bad_kl_cfg)

  def test_aux_metric_stats_requires_explicit_denominators(self):
    with self.assertRaisesRegex(ValueError, "valid_token_count"):
      grpo_loss._AuxMetricStats(
          valid_token_sums={"rollout_corr/logp_diff_mean": torch.tensor(1.0)}
      )

    with self.assertRaisesRegex(ValueError, "active_seq_count"):
      grpo_loss._AuxMetricStats(
          active_seq_sums={"rollout_corr/seq_kl_mean": torch.tensor(1.0)}
      )

    # Empty sums do not require counts.
    empty = grpo_loss._AuxMetricStats()
    self.assertIsNone(empty.valid_token_count)
    self.assertIsNone(empty.active_seq_count)

  def test_step_metric_accumulator_multi_microbatch_and_edge_cases(self):
    acc = grpo_loss.StepMetricAccumulator()
    self.assertTrue(acc.is_empty)
    with self.assertRaisesRegex(RuntimeError, "no accumulated"):
      acc.reduce(device=torch.device("cpu"))

    out1 = algorithm_config.PolicyLossOutput(
        loss_sum=torch.tensor(4.0),
        denominator=torch.tensor(2.0),
        metrics={"pg_clipfrac": torch.tensor(1.0)},
        token_denom=torch.tensor(5.0),
    )
    with self.assertRaisesRegex(ValueError, "entropy_sum and entropy_denom"):
      acc.add(out1, entropy_sum=torch.tensor(1.0), entropy_denom=None)
    with self.assertRaisesRegex(ValueError, "entropy_sum and entropy_denom"):
      acc.add(out1, entropy_sum=None, entropy_denom=torch.tensor(1.0))
    self.assertTrue(acc.is_empty)

    b1 = (4, 0.25, 0.30, 0.04, 0.05, 0.06)
    b2 = (3, 0.55, 0.50, 0.02, 0.03, 0.04)
    aux1 = grpo_loss._AuxMetricStats(
        valid_token_count=torch.tensor(4.0),
        valid_token_sums={"v_mean": torch.tensor(8.0)},
        active_seq_count=torch.tensor(2.0),
        active_seq_sums={"s_mean": torch.tensor(3.0)},
        max_metrics={"mx": torch.tensor(2.0)},
        min_metrics={"mn": torch.tensor(0.9)},
        pearson_blocks={"p": torch.tensor(b1, dtype=torch.float32)},
    )
    out2 = algorithm_config.PolicyLossOutput(
        loss_sum=torch.tensor(6.0),
        denominator=torch.tensor(3.0),
        metrics={"pg_clipfrac": torch.tensor(3.0)},
        token_denom=torch.tensor(3.0),
    )
    aux2 = grpo_loss._AuxMetricStats(
        valid_token_count=torch.tensor(6.0),
        valid_token_sums={"v_mean": torch.tensor(12.0)},
        active_seq_count=torch.tensor(3.0),
        active_seq_sums={"s_mean": torch.tensor(7.0)},
        max_metrics={"mx": torch.tensor(5.0)},
        min_metrics={"mn": torch.tensor(0.4)},
        pearson_blocks={"p": torch.tensor(b2, dtype=torch.bfloat16)},
    )
    # 3rd microbatch tests decreasing max (5 -> 3), increasing min (0.4 ->
    # +inf), mixed dtype/float64 blocks, and NaN/-inf preservation in min.
    out3 = algorithm_config.PolicyLossOutput(
        loss_sum=torch.tensor(0.0),
        denominator=torch.tensor(0.0),
        metrics={"pg_clipfrac": torch.tensor(0.0)},
        token_denom=None,
    )
    aux3 = grpo_loss._AuxMetricStats(
        max_metrics={"mx": torch.tensor(3.0)},
        min_metrics={
            "mn": torch.tensor(float("inf")),
            "nan_min": torch.tensor(float("nan")),
            "neginf_min": torch.tensor(float("-inf")),
        },
        pearson_blocks={"p": torch.zeros((6,), dtype=torch.float64)},
    )

    # Bad shapes fail before mutating empty or populated accumulator state.
    with self.assertRaisesRegex(ValueError, "0D scalar"):
      acc.add(
          algorithm_config.PolicyLossOutput(
              loss_sum=torch.tensor(1.0),
              denominator=torch.tensor(1.0),
              metrics={"bad": torch.zeros((2,))},
          )
      )
    self.assertTrue(acc.is_empty)

    acc.add(
        out1,
        entropy_sum=torch.tensor(6.0),
        entropy_denom=torch.tensor(3.0),
        aux_stats=aux1,
    )
    self.assertFalse(acc.is_empty)
    with self.assertRaisesRegex(ValueError, r"shape \(6,\)"):
      acc.add(
          out2,
          aux_stats=grpo_loss._AuxMetricStats(
              pearson_blocks={"bad_p": torch.zeros((5,))}
          ),
      )

    acc.add(
        out2,
        entropy_sum=torch.tensor(4.0),
        entropy_denom=torch.tensor(2.0),
        aux_stats=aux2,
    )
    acc.add(out3, token_denom=None, aux_stats=aux3)
    loss_sum, denom, metrics = acc.reduce(device=torch.device("cpu"))
    self.assertAlmostEqual(loss_sum, 10.0)
    self.assertAlmostEqual(denom, 5.0)
    # token_denom sum = 5 + 3 + 1 (None fallback) = 9.0.
    self.assertAlmostEqual(metrics["pg_clipfrac"], 4.0 / 9.0)
    self.assertAlmostEqual(metrics["v_mean"], 20.0 / 10.0)
    self.assertAlmostEqual(metrics["s_mean"], 10.0 / 5.0)
    self.assertAlmostEqual(metrics["mx"], 5.0)
    self.assertAlmostEqual(metrics["mn"], 0.4)
    self.assertTrue(math.isnan(metrics["nan_min"]))
    self.assertEqual(metrics["neginf_min"], float("-inf"))
    self.assertAlmostEqual(metrics["entropy"], 10.0 / 5.0)
    b2_bf16 = tuple(
        torch.tensor(b2, dtype=torch.bfloat16).to(torch.float32).tolist()
    )
    expected_pearson = common.PearsonMetric.reduce([
        common.make_pearson_metric(
            c_xy=jnp.array(b[3], dtype=jnp.float32),
            c_xx=jnp.array(b[4], dtype=jnp.float32),
            c_yy=jnp.array(b[5], dtype=jnp.float32),
            count=jnp.array(b[0], dtype=jnp.float32),
            mean_x=jnp.array(b[1], dtype=jnp.float32),
            mean_y=jnp.array(b[2], dtype=jnp.float32),
            min_denom=1e-12,
        )
        for b in (b1, b2_bf16)
    ])
    self.assertAlmostEqual(metrics["p"], expected_pearson, places=5)

    acc.reset()
    self.assertTrue(acc.is_empty)
    with self.assertRaisesRegex(RuntimeError, "no accumulated"):
      acc.reduce(device=torch.device("cpu"))

    # All-+inf min_metrics -> 0.0, and custom "entropy" is preserved via
    # setdefault.
    acc.add(
        algorithm_config.PolicyLossOutput(
            loss_sum=torch.tensor(1.0),
            denominator=torch.tensor(1.0),
            metrics={"entropy": torch.tensor(12.0)},
            token_denom=torch.tensor(4.0),
        ),
        entropy_sum=torch.tensor(2.0),
        entropy_denom=torch.tensor(2.0),
        aux_stats=grpo_loss._AuxMetricStats(
            min_metrics={"empty_min": torch.tensor(float("inf"))}
        ),
    )
    _, _, custom_metrics = acc.reduce(device=torch.device("cpu"))
    self.assertEqual(custom_metrics["empty_min"], 0.0)
    self.assertAlmostEqual(custom_metrics["entropy"], 3.0)

  def test_step_metric_accumulator_custom_scalar_metrics_reduce_by_token_denom(
      self,
  ):
    acc = grpo_loss.StepMetricAccumulator()
    custom_out = algorithm_config.PolicyLossOutput(
        loss_sum=torch.tensor(2.0),
        denominator=torch.tensor(1.0),
        metrics={
            "rollout_corr/logp_diff_mean": torch.tensor(2.0),
            "rollout_corr/probs_pearson_corr": torch.tensor(3.0),
            "rollout_corr/is_weight_max": torch.tensor(8.0),
        },
        token_denom=torch.tensor(4.0),
    )
    acc.add(custom_out)
    _, _, metrics = acc.reduce(device=torch.device("cpu"))
    self.assertAlmostEqual(metrics["rollout_corr/logp_diff_mean"], 0.5)
    self.assertAlmostEqual(metrics["rollout_corr/probs_pearson_corr"], 0.75)
    self.assertAlmostEqual(metrics["rollout_corr/is_weight_max"], 2.0)

  @parameterized.named_parameters(
      dict(testcase_name="zero_batch", batch_size=0, comp_len=4),
      dict(testcase_name="zero_completion", batch_size=2, comp_len=0),
  )
  def test_grpo_loss_zero_element_tensors(
      self, batch_size: int, comp_len: int
  ):
    shape = (batch_size, comp_len)
    logps = torch.zeros(shape, dtype=torch.float32, requires_grad=True)
    mask = torch.zeros(shape, dtype=torch.float32)
    adv = torch.ones((batch_size,), dtype=torch.float32)
    old_logps = torch.zeros(shape, dtype=torch.float32)

    fused_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        use_rollout_logps=True,
        sampler_is="token",
        sampler_is_threshold=2.0,
    )
    fused_cfg.temperature = 1.0
    out, aux_stats, metrics = self._reduce_grpo_with_aux(
        per_token_logps=logps,
        completion_mask=mask,
        advantages=adv,
        old_per_token_logps=old_logps,
        ref_per_token_logps=None,
        algo_cfg=fused_cfg,
    )
    self.assertEqual(float(out.denominator.detach().numpy()), 0.0)
    self.assertEqual(
        float(aux_stats.min_metrics["rollout_corr/is_weight_min"].detach()),
        float("inf"),
    )
    self.assertEqual(metrics["rollout_corr/logp_diff_max"], 0.0)

    standalone_cfg = algorithm_config.GRPOConfig(
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        use_rollout_logps=False,
    )
    _, s_aux, s_metrics = self._reduce_grpo_with_aux(
        per_token_logps=logps,
        completion_mask=mask,
        advantages=adv,
        old_per_token_logps=None,
        ref_per_token_logps=None,
        algo_cfg=standalone_cfg,
        sampler_is_weights=torch.ones(shape, dtype=torch.float32),
    )
    self.assertEqual(
        float(s_aux.min_metrics["rollout_corr/is_weight_min"].detach()),
        float("inf"),
    )
    self.assertTrue(all(math.isfinite(v) for v in s_metrics.values()))

  def test_compute_selective_log_softmax_and_entropy_chunked_parity(self):
    torch.manual_seed(7)
    logits = torch.randn((2, 300, 17), dtype=torch.float32, requires_grad=True)
    ref_logits = logits.detach().clone().requires_grad_(True)
    target_ids = torch.randint(0, 17, (2, 300), dtype=torch.int32)
    temperature = 0.7

    logps, entropy = grpo_loss.compute_selective_log_softmax_and_entropy(
        logits, target_ids, temperature=temperature
    )
    ref_scaled = ref_logits / temperature
    ref_log_probs = torch.nn.functional.log_softmax(ref_scaled, dim=-1)
    ref_logps = torch.gather(
        ref_log_probs, dim=-1, index=target_ids.to(torch.int64).unsqueeze(-1)
    ).squeeze(-1)
    ref_entropy = -torch.sum(torch.exp(ref_log_probs) * ref_log_probs, dim=-1)

    torch.testing.assert_close(logps, ref_logps, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(entropy, ref_entropy, atol=1e-5, rtol=1e-5)
    self.assertFalse(entropy.requires_grad)

    logps.sum().backward()
    ref_logps.sum().backward()
    assert logits.grad is not None and ref_logits.grad is not None
    torch.testing.assert_close(
        logits.grad, ref_logits.grad, atol=1e-5, rtol=1e-5
    )

    empty_logits = torch.randn((2, 0, 17), dtype=torch.float32)
    empty_targets = torch.zeros((2, 0), dtype=torch.int32)
    e_logps, e_ent = grpo_loss.compute_selective_log_softmax_and_entropy(
        empty_logits, empty_targets, temperature=1.0
    )
    self.assertEqual(e_logps.shape, (2, 0))
    self.assertEqual(e_ent.shape, (2, 0))

  def test_compute_kl_divergence_default_matches_tunix_low_var_kl(self):
    logps_np = np.array([[-1.0, -2.0, -0.5]], dtype=np.float32)
    ref_same_np = logps_np.copy()
    ref_diff_np = np.array([[-3.0, -0.2, -4.0]], dtype=np.float32)

    # Default method must match Tunix common.compute_kl_divergence
    # ("low_var_kl").
    torch_kl = grpo_loss.compute_kl_divergence(
        torch.tensor(logps_np), torch.tensor(ref_diff_np)
    )
    jax_kl = common.compute_kl_divergence(
        jnp.asarray(logps_np), jnp.asarray(ref_diff_np)
    )
    np.testing.assert_allclose(
        torch_kl.numpy(), np.asarray(jax_kl), rtol=1e-5, atol=1e-5
    )

    # Default method has zero gradient at logp == ref and ref-dependent
    # non-zero gradient away from ref.
    t_logps_same = torch.tensor(logps_np, requires_grad=True)
    grpo_loss.compute_kl_divergence(
        t_logps_same, torch.tensor(ref_same_np)
    ).sum().backward()
    assert t_logps_same.grad is not None
    np.testing.assert_allclose(
        t_logps_same.grad.numpy(), np.zeros_like(logps_np), atol=1e-6
    )

    t_logps_diff = torch.tensor(logps_np, requires_grad=True)
    grpo_loss.compute_kl_divergence(
        t_logps_diff, torch.tensor(ref_diff_np)
    ).sum().backward()
    assert t_logps_diff.grad is not None
    expected_grad = 1.0 - np.exp(ref_diff_np - logps_np)
    np.testing.assert_allclose(
        t_logps_diff.grad.numpy(), expected_grad, rtol=1e-5, atol=1e-5
    )


if __name__ == "__main__":
  absltest.main()
