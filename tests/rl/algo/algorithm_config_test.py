# Copyright 2025 Google LLC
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
from tunix.rl.algo import algorithm_config
from tunix.rl.algo import function_registry


class AlgorithmConfigTest(parameterized.TestCase):

  def test_defaults_are_valid(self):
    """Ensures the default constructor values pass validation."""
    try:
      config = algorithm_config.AlgorithmConfig()
      self.assertEqual(config.algo_variant, "grpo")
      self.assertEqual(config.advantage_estimator, "grpo")
      self.assertEqual(config.policy_loss_fn, "grpo")
      self.assertEqual(config.reward_mode, "reward_fn")
    except ValueError as e:
      self.fail(f"Default AlgorithmConfig values raised ValueError: {e}")

  @parameterized.named_parameters(
      dict(
          testcase_name="gspo_gae_ppo", algo="gspo-token", adv="gae", loss="ppo"
      ),
      dict(
          testcase_name="grpo_grpo_grpo", algo="grpo", adv="grpo", loss="grpo"
      ),
      dict(testcase_name="ppo_gae_ppo", algo="ppo", adv="gae", loss="ppo"),
      dict(
          testcase_name="gspo_grpo_ppo",
          algo="gspo-token",
          adv="grpo",
          loss="ppo",
      ),
      dict(
          testcase_name="grpo_grpo_loo_grpo",
          algo="grpo",
          adv="grpo-loo",
          loss="grpo",
      ),
  )
  def test_valid_combinations(self, algo: str, adv: str, loss: str):
    """Tests various valid combinations of core algorithm parameters."""
    try:
      config = algorithm_config.AlgorithmConfig(
          algo_variant=algo,
          advantage_estimator=adv,
          policy_loss_fn=loss,
      )
      self.assertEqual(config.algo_variant, algo)
      self.assertEqual(config.advantage_estimator, adv)
      self.assertEqual(config.policy_loss_fn, loss)
    except ValueError as e:
      self.fail(
          f"Valid combination {algo}, {adv}, {loss} raised ValueError: {e}"
      )

  @parameterized.named_parameters(
      dict(testcase_name="invalid_algo_else", value="something_else"),
  )
  def test_invalid_algo_variant(self, value: str):
    """Tests that invalid algo_variant values raise ValueError."""
    with self.assertRaisesRegex(
        ValueError, f"algo_variant must be one of .* Received: {value!r}"
    ):
      algorithm_config.AlgorithmConfig(algo_variant=value)

  @parameterized.named_parameters(
      dict(testcase_name="invalid_adv_other", value="other"),
      dict(testcase_name="invalid_adv_ppo", value="ppo"),
  )
  def test_invalid_advantage_estimator(self, value: str):
    """Tests that invalid advantage_estimator values raise ValueError."""
    with self.assertRaisesRegex(
        ValueError, f"advantage_estimator must be one of .* Received: .*"
    ):
      algorithm_config.AlgorithmConfig(advantage_estimator=value)

  @parameterized.named_parameters(
      dict(testcase_name="invalid_loss_gspo", value="gspo"),
      dict(testcase_name="invalid_loss_mse", value="mse"),
  )
  def test_invalid_policy_loss_fn(self, value: str):
    """Tests that invalid policy_loss_fn values raise ValueError."""
    with self.assertRaisesRegex(
        ValueError,
        "policy_loss_fn must be one of .* Received: .*",
    ):
      algorithm_config.AlgorithmConfig(policy_loss_fn=value)

  @parameterized.named_parameters(
      dict(testcase_name="reward_fn", value="reward_fn"),
      dict(testcase_name="env", value="env"),
  )
  def test_valid_reward_mode(self, value: str):
    config = algorithm_config.AlgorithmConfig(reward_mode=value)
    self.assertEqual(config.reward_mode, value)

  @parameterized.named_parameters(
      dict(testcase_name="unknown", value="invalid_mode"),
      # Legacy keys removed when `reward_manager` was renamed to `reward_mode`.
      dict(testcase_name="legacy_sequence_level", value="sequence-level"),
      dict(
          testcase_name="legacy_agentic_sequence_level",
          value="agentic-sequence-level",
      ),
  )
  def test_invalid_reward_mode(self, value: str):
    with self.assertRaisesRegex(
        ValueError,
        f"reward_mode must be one of .* Received: {value!r}",
    ):
      algorithm_config.AlgorithmConfig(reward_mode=value)

  def test_reward_mode_accepts_custom_registered_manager(self):
    """Verifies `reward_mode` falls back to `function_registry` lookups."""
    function_registry.register_reward_manager("chicken_reward_custom_789")(
        lambda *args, **kwargs: None
    )
    config = algorithm_config.AlgorithmConfig(
        reward_mode="chicken_reward_custom_789"
    )
    self.assertEqual(config.reward_mode, "chicken_reward_custom_789")

  def test_kw_only_enforcement(self):
    """Ensures that positional arguments are not allowed."""
    with self.assertRaises(TypeError):
      # Attempt to initialize with positional arguments
      algorithm_config.AlgorithmConfig("grpo-token", "grpo", "grpo")

    # Check that standard keyword initialization works
    try:
      algorithm_config.AlgorithmConfig(
          algo_variant="gspo-token",
          advantage_estimator="gae",
          policy_loss_fn="ppo",
      )
    except TypeError:
      self.fail("Keyword arguments failed for kw_only dataclass")

  def test_slots_enabled(self):
    """Checks that slots are active, preventing arbitrary attribute assignment."""
    config = algorithm_config.AlgorithmConfig()
    with self.assertRaises(AttributeError):
      config.new_attribute = "test"

  def test_field_assignment(self):
    """Tests that fields can be set after initialization (since frozen=False)."""
    config = algorithm_config.AlgorithmConfig()
    config.algo_variant = "gspo"
    self.assertEqual(config.algo_variant, "gspo")
    # Note: __post_init__ is NOT called again on field assignment,
    # so we can assign invalid values after creation.
    config.algo_variant = "invalid_after_init"
    self.assertEqual(config.algo_variant, "invalid_after_init")

  def test_config_logging(self):
    """Tests that configuration is logged correctly upon initialization."""
    # assertLogs catches logs at the specified level or higher
    with self.assertLogs(level="INFO") as log:
      algorithm_config.AlgorithmConfig(
          algo_variant="gspo-token",
          advantage_estimator="gae",
          policy_loss_fn="ppo",
      )

    # log.output is a list of strings like ['INFO:root:message...']
    full_log_output = "\n".join(log.output)

    self.assertIn("Initializing AlgorithmConfig", full_log_output)
    self.assertIn("algo_variant: gspo", full_log_output)
    self.assertIn("advantage_estimator: gae", full_log_output)
    self.assertIn("policy_loss_fn: ppo", full_log_output)

  def test_kl_clamp_value_default_is_none(self):
    """Default `kl_clamp_value` is None (no clamp, prior behavior)."""
    config = algorithm_config.AlgorithmConfig()
    self.assertIsNone(config.kl_clamp_value)

  @parameterized.named_parameters(
      ("ten_thousand", 10000.0),
      ("one", 1.0),
      ("explicit_none", None),
  )
  def test_kl_clamp_value_round_trips(self, value):
    """`kl_clamp_value` is stored as-set on the config."""
    config = algorithm_config.AlgorithmConfig(kl_clamp_value=value)
    self.assertEqual(config.kl_clamp_value, value)

  def test_grpo_config_defaults(self):
    """Verifies GRPOConfig default values."""
    config = algorithm_config.GRPOConfig()
    self.assertEqual(config.algo_variant, "grpo")
    self.assertEqual(config.num_generations, 2)
    self.assertEqual(config.beta, 0.04)
    self.assertEqual(config.epsilon, 0.2)
    self.assertEqual(config.epsilon_high, 0.2)
    self.assertIsNone(config.epsilon_c)
    self.assertEqual(config.kl_loss_mode, "kl")
    self.assertEqual(config.loss_agg_mode, "sequence-mean-token-mean")
    self.assertIsNone(config.sampler_is)
    self.assertEqual(config.sampler_is_threshold, 2.0)
    self.assertIsNone(config.sampler_rs)
    self.assertIsNone(config.sampler_rs_min)
    self.assertIsNone(config.sampler_rs_max)

  def test_grpo_config_validation(self):
    """Verifies GRPOConfig parameter validation."""
    with self.assertRaisesRegex(
        ValueError, "num_generations must be greater than 1"
    ):
      algorithm_config.GRPOConfig(num_generations=1)

    with self.assertRaisesRegex(ValueError, "loss_algo should be either"):
      algorithm_config.GRPOConfig(loss_algo="invalid_algo")

    with self.assertRaisesRegex(ValueError, "sampler_is should be either"):
      algorithm_config.GRPOConfig(sampler_is="invalid_is")

  def test_grpo_config_sampler_is_and_rs_validation(self):
    """Verifies orthogonal sampler_is and sampler_rs validations."""
    with self.assertRaisesRegex(ValueError, "sampler_is_threshold must be > 0"):
      algorithm_config.GRPOConfig(sampler_is="token", sampler_is_threshold=0.0)
    with self.assertRaisesRegex(ValueError, "must be set together"):
      algorithm_config.GRPOConfig(sampler_rs_min=0.5)
    with self.assertRaisesRegex(ValueError, "sampler_rs_min must be >= 0.0"):
      algorithm_config.GRPOConfig(sampler_rs_min=-0.5, sampler_rs_max=2.0)
    with self.assertRaisesRegex(ValueError, "must not exceed"):
      algorithm_config.GRPOConfig(sampler_rs_min=2.0, sampler_rs_max=1.0)
    with self.assertRaisesRegex(
        ValueError, "sampler_rs should be None, 'geometric', or 'token'"
    ):
      algorithm_config.GRPOConfig(
          sampler_rs="bad", sampler_rs_min=0.5, sampler_rs_max=2.0
      )
    with self.assertRaisesRegex(ValueError, "requires a keep-band"):
      algorithm_config.GRPOConfig(sampler_rs="geometric")

    # Orthogonal combinations: token IS + geometric RS (both capped and unclipped)
    cfg_seq_mask_tis = algorithm_config.GRPOConfig(
        sampler_is="token",
        sampler_is_threshold=None,
        sampler_rs="geometric",
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
    )
    self.assertEqual(cfg_seq_mask_tis.sampler_is, "token")
    self.assertIsNone(cfg_seq_mask_tis.sampler_is_threshold)
    self.assertEqual(cfg_seq_mask_tis.sampler_rs, "geometric")
    self.assertEqual(cfg_seq_mask_tis.sampler_rs_min, 0.5)
    self.assertEqual(cfg_seq_mask_tis.sampler_rs_max, 2.0)

    cfg_capped_seq_mask_tis = algorithm_config.GRPOConfig(
        sampler_is="token",
        sampler_is_threshold=5.0,
        sampler_rs="geometric",
        sampler_rs_min=0.5,
        sampler_rs_max=2.0,
    )
    self.assertEqual(cfg_capped_seq_mask_tis.sampler_is_threshold, 5.0)

  def test_grpo_config_score_centering_validation(self):
    config = algorithm_config.GRPOConfig(
        score_centering=True, sampler_is="token", score_centering_top_k=32
    )
    self.assertTrue(config.score_centering)
    with self.assertRaisesRegex(ValueError, "score_centering_top_k"):
      algorithm_config.GRPOConfig(score_centering_top_k=0)
    with self.assertRaisesRegex(ValueError, "score_centering_eps"):
      algorithm_config.GRPOConfig(score_centering_eps=0.0)
    with self.assertRaisesRegex(ValueError, "'grpo' policy loss"):
      algorithm_config.GRPOConfig(score_centering=True, policy_loss_fn="ppo")
    with self.assertRaisesRegex(ValueError, "num_iterations == 1"):
      algorithm_config.GRPOConfig(score_centering=True, num_iterations=2)
    with self.assertRaisesRegex(ValueError, "does not support sampler_rs"):
      algorithm_config.GRPOConfig(
          score_centering=True,
          sampler_rs="geometric",
          sampler_rs_min=0.999,
          sampler_rs_max=1.002,
      )
    with self.assertRaisesRegex(ValueError, "no-op with unclipped token IS"):
      algorithm_config.GRPOConfig(
          score_centering=True, sampler_is="token", sampler_is_threshold=None
      )

  def test_grpo_config_custom_policy_loss_and_advantage(self):
    """Verifies GRPOConfig supports dynamically registered custom functions."""
    function_registry.register_policy_loss_fn("chicken_loss_custom_123")(
        lambda *args, **kwargs: None
    )
    function_registry.register_advantage_estimator("chicken_adv_custom_456")(
        lambda *args, **kwargs: None
    )
    config = algorithm_config.GRPOConfig(
        policy_loss_fn="chicken_loss_custom_123",
        advantage_estimator="chicken_adv_custom_456",
    )
    self.assertEqual(config.policy_loss_fn, "chicken_loss_custom_123")
    self.assertEqual(config.advantage_estimator, "chicken_adv_custom_456")

  def test_routed_experts_encode_config_validation(self):
    cfg = algorithm_config.GRPOConfig()
    self.assertEqual(cfg.routed_experts_encode_mode, "auto")
    self.assertIsNone(cfg.routed_experts_num_experts)

    cfg_det = algorithm_config.GRPOConfig(
        routed_experts_encode_mode="uint10",
        routed_experts_num_experts=256,
    )
    self.assertEqual(cfg_det.routed_experts_encode_mode, "uint10")
    self.assertEqual(cfg_det.routed_experts_num_experts, 256)

    with self.assertRaisesRegex(
        ValueError, "routed_experts_encode_mode must be one of"
    ):
      algorithm_config.GRPOConfig(routed_experts_encode_mode="bad")

    for bad_num in (0, -4, True, False):
      with self.assertRaisesRegex(
          ValueError, "routed_experts_num_experts must be a positive int"
      ):
        algorithm_config.GRPOConfig(routed_experts_num_experts=bad_num)

  def test_requires_reference_kl(self):
    self.assertFalse(
        algorithm_config.AlgorithmConfig(
            beta=0.0, force_compute_kl=False
        ).requires_reference_kl
    )
    self.assertTrue(
        algorithm_config.AlgorithmConfig(
            beta=0.04, force_compute_kl=False
        ).requires_reference_kl
    )
    self.assertTrue(
        algorithm_config.AlgorithmConfig(
            beta=0.0, force_compute_kl=True
        ).requires_reference_kl
    )

  def test_ppo_config_defaults_and_validation(self):
    cfg = algorithm_config.PPOConfig()
    self.assertEqual(cfg.algo_variant, "ppo")
    self.assertEqual(cfg.advantage_estimator, "gae")
    self.assertEqual(cfg.policy_loss_fn, "ppo")
    self.assertEqual(cfg.value_loss_fn, "ppo")
    self.assertEqual(cfg.epsilon_low, 0.2)
    self.assertEqual(cfg.epsilon_high, 0.2)

    cfg_eps = algorithm_config.PPOConfig(epsilon=0.1)
    self.assertEqual(cfg_eps.epsilon_low, 0.1)
    self.assertEqual(cfg_eps.epsilon_high, 0.1)

    # Explicit 0.0 bounds are honored instead of falling back to `epsilon`.
    cfg_zero = algorithm_config.PPOConfig(
        epsilon=0.2, epsilon_low=0.0, epsilon_high=0.0
    )
    self.assertEqual(cfg_zero.epsilon_low, 0.0)
    self.assertEqual(cfg_zero.epsilon_high, 0.0)

    # Base-class validation now runs for PPOConfig too.
    with self.assertRaisesRegex(ValueError, "reward_mode must be one of"):
      algorithm_config.PPOConfig(reward_mode="bogus")
    with self.assertRaisesRegex(ValueError, "num_generations must be positive"):
      algorithm_config.PPOConfig(num_generations=0)

    with self.assertRaisesRegex(ValueError, "Invalid KL method"):
      algorithm_config.PPOConfig(kl_method="bad_kl")
    with self.assertRaisesRegex(
        ValueError, "`epsilon_c` must be greater than 1"
    ):
      algorithm_config.PPOConfig(epsilon_c=1.0)
    with self.assertRaisesRegex(ValueError, "value_loss_fn must be one of"):
      algorithm_config.PPOConfig(value_loss_fn="bad_value_loss")

  def test_drop_zero_variance_groups_validation(self):
    self.assertFalse(algorithm_config.GRPOConfig().drop_zero_variance_groups)
    cfg = algorithm_config.GRPOConfig(
        drop_zero_variance_groups=True, max_consecutive_filtered_groups=32
    )
    self.assertTrue(cfg.drop_zero_variance_groups)
    self.assertEqual(cfg.max_consecutive_filtered_groups, 32)

    with self.assertRaisesRegex(ValueError, "not 'gae'"):
      algorithm_config.GRPOConfig(
          advantage_estimator="gae", drop_zero_variance_groups=True
      )
    with self.assertRaisesRegex(ValueError, "num_generations >= 2"):
      algorithm_config.AlgorithmConfig(
          num_generations=1, drop_zero_variance_groups=True
      )
    for bad_flag in ("false", 1, None):
      with self.assertRaisesRegex(
          TypeError, "drop_zero_variance_groups must be a bool"
      ):
        algorithm_config.GRPOConfig(
            drop_zero_variance_groups=bad_flag  # pyrefly: ignore[bad-argument-type]
        )
    for bad_limit in (0, True):
      with self.assertRaisesRegex(ValueError, "positive int or None"):
        algorithm_config.GRPOConfig(max_consecutive_filtered_groups=bad_limit)

  def test_policy_loss_dataclasses_and_fn(self):
    inputs = algorithm_config.PolicyLossInputs(
        per_token_logps=[[-0.5, -0.2]],
        completion_mask=[[1.0, 1.0]],
        advantages=[1.0],
    )
    self.assertIsNone(inputs.old_per_token_logps)
    self.assertIsNone(inputs.ref_per_token_logps)
    self.assertIsNone(inputs.sampler_is_weights)
    self.assertIsNone(inputs.segment_ids)
    self.assertIsNone(inputs.num_segments)
    self.assertFalse(inputs.sampler_agreement_applied)

    with self.assertRaises(TypeError):
      algorithm_config.PolicyLossInputs([[-0.5]], [[1.0]], [1.0])  # type: ignore[misc]
    with self.assertRaises(TypeError):
      algorithm_config.PolicyLossOutput(0.7, 2.0)  # type: ignore[misc]

    default_out = algorithm_config.PolicyLossOutput(
        loss_sum=0.7,
        denominator=2.0,
    )
    self.assertEqual(default_out.metrics, {})
    self.assertIsNone(default_out.token_denom)

    class _ValidPlugin:

      def validate(
          self, algo_config: algorithm_config.AlgorithmConfig
      ) -> None:
        del algo_config

      def __call__(
          self,
          loss_inputs: algorithm_config.PolicyLossInputs[list[list[float]]],
          cfg: algorithm_config.AlgorithmConfig,
      ) -> algorithm_config.PolicyLossOutput[float]:
        del cfg
        token_count = sum(sum(row) for row in loss_inputs.completion_mask)
        return algorithm_config.PolicyLossOutput(
            loss_sum=-sum(sum(row) for row in loss_inputs.per_token_logps),
            denominator=float(len(loss_inputs.advantages)),
            metrics={"clipfrac": 0.25},
            token_denom=token_count,
        )

    plugin = _ValidPlugin()
    self.assertIsInstance(plugin, algorithm_config.PolicyLossPlugin)
    self.assertNotIsInstance(object(), algorithm_config.PolicyLossPlugin)

    loss_fn: algorithm_config.PolicyLossFn = plugin
    out = loss_fn(inputs, algorithm_config.GRPOConfig())
    self.assertAlmostEqual(out.loss_sum, 0.7)
    self.assertAlmostEqual(out.denominator, 1.0)
    self.assertEqual(out.metrics, {"clipfrac": 0.25})
    self.assertAlmostEqual(out.token_denom, 2.0)

  def test_dapo_config_defaults_and_validation(self):
    cfg = algorithm_config.DAPOConfig()
    self.assertEqual(cfg.algo_variant, "dapo")
    self.assertEqual(cfg.loss_agg_mode, "token-mean")
    self.assertEqual(cfg.beta, 0.0)
    self.assertTrue(cfg.drop_zero_variance_groups)
    with self.assertRaisesRegex(ValueError, "beta must be 0.0"):
      algorithm_config.DAPOConfig(beta=0.1)

  def test_drgrpo_config_defaults(self):
    cfg = algorithm_config.DrGRPOConfig(num_generations=4, beta=0.05)
    self.assertEqual(cfg.algo_variant, "drgrpo")
    self.assertEqual(cfg.advantage_estimator, "drgrpo")
    self.assertEqual(cfg.loss_agg_mode, "sequence-mean-token-scale")
    self.assertEqual(cfg.num_generations, 4)
    self.assertEqual(cfg.beta, 0.05)

  def test_dapo_config_and_reward_shaping_validation_and_cap(self):
    cfg = algorithm_config.DAPOConfig(epsilon=0.15, epsilon_high=None)
    self.assertEqual(cfg.epsilon_high, 0.15)
    assert cfg.overlong_buffer is not None
    self.assertIs(cfg.overlong_buffer["enable"], True)
    with self.assertRaisesRegex(ValueError, "must specify 'enable'"):
      algorithm_config.DAPOConfig(
          overlong_buffer={
              "overlong_buffer_length": 20,
              "overlong_buffer_penalty": 1.0,
              "max_response_length": 100,
          }
      )
    with self.assertRaisesRegex(ValueError, "must be less than"):
      algorithm_config.DAPOConfig(
          overlong_buffer={
              "enable": True,
              "overlong_buffer_length": 1024,
              "overlong_buffer_penalty": 1.0,
              "max_response_length": 1024,
          }
      )
    scores = algorithm_config.reward_shaping(
        prompts=["p0", "p1", "p2"],
        completions=["long" * 50, "mid", "huge"],
        overlong_buffer={
            "overlong_buffer_length": 20,
            "overlong_buffer_penalty": 2.0,
            "max_response_length": 100,
        },
        completion_token_lengths=[80, 90, 250],
    )
    self.assertSequenceAlmostEqual(scores, [0.0, -1.0, -2.0], places=4)

  def test_reward_shaping_preserves_disabled_flag_and_validates_buffer(self):
    # Explicit `enable=False` returns zero penalties without requiring numeric
    # buffer keys or applying shaping when those keys are present.
    self.assertEqual(
        algorithm_config.reward_shaping(
            prompts=["p0", "p1"],
            completions=["x" * 200, "y" * 200],
            overlong_buffer={"enable": False},
            completion_token_lengths=[90, 150],
        ),
        [0.0, 0.0],
    )
    self.assertEqual(
        algorithm_config.reward_shaping(
            prompts=["p0", "p1"],
            completions=["x" * 200, "y" * 200],
            overlong_buffer={
                "enable": False,
                "overlong_buffer_length": 20,
                "overlong_buffer_penalty": 10.0,
                "max_response_length": 100,
            },
            completion_token_lengths=[90, 150],
        ),
        [0.0, 0.0],
    )
    with self.assertRaisesRegex(TypeError, "must be a mapping or None"):
      algorithm_config.reward_shaping(
          prompts=["p0"],
          completions=["a"],
          overlong_buffer="not_a_mapping",  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(TypeError, "overlong_buffer.enable must be"):
      algorithm_config.reward_shaping(
          prompts=["p0"],
          completions=["a"],
          overlong_buffer={"enable": "yes"},  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(ValueError, "unexpected keys"):
      algorithm_config.reward_shaping(
          prompts=["p0"],
          completions=["a"],
          overlong_buffer={"enable": False, "unknown_key": 1},
      )
    with self.assertRaisesRegex(ValueError, "must be less than"):
      algorithm_config.reward_shaping(
          prompts=["p0"],
          completions=["a"],
          overlong_buffer={
              "overlong_buffer_length": 100,
              "overlong_buffer_penalty": 1.0,
              "max_response_length": 100,
          },
      )


if __name__ == "__main__":
  absltest.main()
