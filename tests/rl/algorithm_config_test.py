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

import collections.abc
import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.rl import algorithm_config
from tunix.rl import function_registry


class _CustomMapping(collections.abc.Mapping):
  """Minimal non-dict Mapping to test generic Mapping coercion."""

  def __init__(self, data: dict[str, object]):
    self._data = data

  def __getitem__(self, key: str) -> object:
    return self._data[key]

  def __iter__(self):
    return iter(self._data)

  def __len__(self) -> int:
    return len(self._data)


_MIMO_NUMERIC_FIELDS = (
    "lp_grace_ratio",
    "lp_max_penalty",
    "lp_pass_rate_threshold",
    "lp_percentile",
    "lp_ramp_exponent",
    "lp_saturation_ratio",
    "gar_lambda_max",
    "gar_rank_quality_discount",
    "span_kappa",
    "span_alpha_max",
    "span_beta_min",
    "span_beta_pos",
)
_MIMO_BOOL_FIELDS = (
    "span_renormalize",
    "std_normalize",
)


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
  def test_mimo_advantage_config_defaults(self):
    """Verifies MimoAdvantageConfig default values and slots/kw_only."""
    mimo_cfg = algorithm_config.MimoAdvantageConfig()
    self.assertEqual(mimo_cfg.lp_pass_rate_threshold, 0.5)
    self.assertEqual(mimo_cfg.lp_percentile, 25.0)
    self.assertEqual(mimo_cfg.lp_max_penalty, 0.4)
    self.assertEqual(mimo_cfg.lp_grace_ratio, 0.2)
    self.assertEqual(mimo_cfg.lp_saturation_ratio, 0.5)
    self.assertEqual(mimo_cfg.lp_ramp_exponent, 1.0)
    self.assertEqual(mimo_cfg.gar_lambda_max, 2.0)
    self.assertEqual(mimo_cfg.gar_rank_quality_discount, 0.5)
    self.assertEqual(mimo_cfg.span_kappa, 1.5)
    self.assertEqual(mimo_cfg.span_alpha_max, 2.0)
    self.assertEqual(mimo_cfg.span_beta_min, 0.5)
    self.assertEqual(mimo_cfg.span_beta_pos, 0.5)
    self.assertTrue(mimo_cfg.span_renormalize)
    self.assertTrue(mimo_cfg.std_normalize)
    self.assertEqual(
        {
            f.name
            for f in dataclasses.fields(algorithm_config.MimoAdvantageConfig)
        },
        set(_MIMO_NUMERIC_FIELDS) | set(_MIMO_BOOL_FIELDS),
    )
    with self.assertRaises(AttributeError):
      mimo_cfg.unknown_field = 123
    with self.assertRaises(TypeError):
      algorithm_config.MimoAdvantageConfig(0.2)

  @parameterized.named_parameters(
      dict(
          testcase_name="lp_pass_rate_threshold_min",
          kwargs={"lp_pass_rate_threshold": 0.0},
      ),
      dict(
          testcase_name="lp_pass_rate_threshold_max",
          kwargs={"lp_pass_rate_threshold": 1.0},
      ),
      dict(
          testcase_name="lp_percentile_min",
          kwargs={"lp_percentile": 0.0},
      ),
      dict(
          testcase_name="lp_percentile_near_max",
          kwargs={"lp_percentile": 99.99},
      ),
      dict(
          testcase_name="lp_max_penalty_zero",
          kwargs={"lp_max_penalty": 0.0},
      ),
      dict(
          testcase_name="lp_max_penalty_one",
          kwargs={"lp_max_penalty": 1.0},
      ),
      dict(
          testcase_name="lp_grace_ratio_zero_default_saturation",
          kwargs={"lp_grace_ratio": 0.0},
      ),
      dict(
          testcase_name="lp_grace_ratio_zero_small_saturation",
          kwargs={"lp_grace_ratio": 0.0, "lp_saturation_ratio": 1e-6},
      ),
      dict(
          testcase_name="lp_ramp_exponent_min",
          kwargs={"lp_ramp_exponent": 1.0},
      ),
      dict(
          testcase_name="lp_ramp_exponent_convex",
          kwargs={"lp_ramp_exponent": 2.0},
      ),
      dict(
          testcase_name="gar_lambda_max_min",
          kwargs={"gar_lambda_max": 1.0},
      ),
      dict(
          testcase_name="gar_rank_quality_discount_min",
          kwargs={"gar_rank_quality_discount": 0.0},
      ),
      dict(
          testcase_name="gar_rank_quality_discount_near_max",
          kwargs={"gar_rank_quality_discount": 0.99},
      ),
      dict(
          testcase_name="span_kappa_min",
          kwargs={"span_kappa": 1.0},
      ),
      dict(
          testcase_name="span_alpha_max_min",
          kwargs={"span_alpha_max": 1.0},
      ),
      dict(
          testcase_name="span_beta_min_small_positive",
          kwargs={"span_beta_min": 0.01},
      ),
      dict(
          testcase_name="span_beta_min_one",
          kwargs={"span_beta_min": 1.0},
      ),
      dict(
          testcase_name="span_beta_pos_zero",
          kwargs={"span_beta_pos": 0.0},
      ),
      dict(
          testcase_name="span_beta_pos_one",
          kwargs={"span_beta_pos": 1.0},
      ),
      dict(
          testcase_name="boolean_flags_false",
          kwargs={"span_renormalize": False, "std_normalize": False},
      ),
      dict(
          testcase_name="integer_numeric_values",
          kwargs={
              "lp_percentile": 25,
              "gar_lambda_max": 2,
              "lp_max_penalty": 0,
          },
      ),
  )
  def test_mimo_advantage_config_valid_boundaries(
      self, kwargs: dict[str, float | bool]
  ):
    """Verifies valid boundary values pass MimoAdvantageConfig validation."""
    mimo_cfg = algorithm_config.MimoAdvantageConfig(**kwargs)
    for field_name, expected_value in kwargs.items():
      self.assertEqual(getattr(mimo_cfg, field_name), expected_value)

  @parameterized.named_parameters(
      dict(
          testcase_name="lp_pass_rate_threshold_below_zero",
          kwargs={"lp_pass_rate_threshold": -0.01},
          expected_regex=r"lp_pass_rate_threshold must be in \[0, 1\]\.",
      ),
      dict(
          testcase_name="lp_pass_rate_threshold_above_one",
          kwargs={"lp_pass_rate_threshold": 1.01},
          expected_regex=r"lp_pass_rate_threshold must be in \[0, 1\]\.",
      ),
      dict(
          testcase_name="lp_percentile_below_zero",
          kwargs={"lp_percentile": -0.1},
          expected_regex=r"lp_percentile must be in \[0, 100\)\.",
      ),
      dict(
          testcase_name="lp_percentile_hundred",
          kwargs={"lp_percentile": 100.0},
          expected_regex=r"lp_percentile must be in \[0, 100\)\.",
      ),
      dict(
          testcase_name="lp_percentile_above_hundred",
          kwargs={"lp_percentile": 100.1},
          expected_regex=r"lp_percentile must be in \[0, 100\)\.",
      ),
      dict(
          testcase_name="lp_max_penalty_negative",
          kwargs={"lp_max_penalty": -0.1},
          expected_regex=r"lp_max_penalty must be >= 0\.",
      ),
      dict(
          testcase_name="lp_grace_ratio_negative",
          kwargs={"lp_grace_ratio": -0.01},
          expected_regex=r"lp_grace_ratio must be >= 0\.0\.",
      ),
      dict(
          testcase_name="lp_grace_ratio_negative_checked_before_saturation",
          kwargs={"lp_grace_ratio": -1.0, "lp_saturation_ratio": -0.5},
          expected_regex=r"lp_grace_ratio must be >= 0\.0\.",
      ),
      dict(
          testcase_name="lp_saturation_equals_grace_zero",
          kwargs={"lp_grace_ratio": 0.0, "lp_saturation_ratio": 0.0},
          expected_regex=r"lp_saturation_ratio must be > lp_grace_ratio\.",
      ),
      dict(
          testcase_name="lp_saturation_equals_grace",
          kwargs={"lp_grace_ratio": 0.5, "lp_saturation_ratio": 0.5},
          expected_regex=r"lp_saturation_ratio must be > lp_grace_ratio\.",
      ),
      dict(
          testcase_name="lp_saturation_below_grace",
          kwargs={"lp_grace_ratio": 0.6, "lp_saturation_ratio": 0.5},
          expected_regex=r"lp_saturation_ratio must be > lp_grace_ratio\.",
      ),
      dict(
          testcase_name="lp_ramp_exponent_below_one",
          kwargs={"lp_ramp_exponent": 0.99},
          expected_regex=r"lp_ramp_exponent must be >= 1\.0\.",
      ),
      dict(
          testcase_name="lp_ramp_exponent_zero",
          kwargs={"lp_ramp_exponent": 0.0},
          expected_regex=r"lp_ramp_exponent must be >= 1\.0\.",
      ),
      dict(
          testcase_name="lp_ramp_exponent_negative",
          kwargs={"lp_ramp_exponent": -1.0},
          expected_regex=r"lp_ramp_exponent must be >= 1\.0\.",
      ),
      dict(
          testcase_name="gar_lambda_max_below_one",
          kwargs={"gar_lambda_max": 0.99},
          expected_regex=r"gar_lambda_max must be >= 1\.0\.",
      ),
      dict(
          testcase_name="gar_rank_quality_discount_below_zero",
          kwargs={"gar_rank_quality_discount": -0.01},
          expected_regex=r"gar_rank_quality_discount must be in \[0, 1\)\.",
      ),
      dict(
          testcase_name="gar_rank_quality_discount_one",
          kwargs={"gar_rank_quality_discount": 1.0},
          expected_regex=r"gar_rank_quality_discount must be in \[0, 1\)\.",
      ),
      dict(
          testcase_name="gar_rank_quality_discount_above_one",
          kwargs={"gar_rank_quality_discount": 1.01},
          expected_regex=r"gar_rank_quality_discount must be in \[0, 1\)\.",
      ),
      dict(
          testcase_name="span_kappa_below_one",
          kwargs={"span_kappa": 0.99},
          expected_regex=r"span_kappa must be >= 1\.0\.",
      ),
      dict(
          testcase_name="span_alpha_max_below_one",
          kwargs={"span_alpha_max": 0.99},
          expected_regex=r"span_alpha_max must be >= 1\.0\.",
      ),
      dict(
          testcase_name="span_beta_min_below_zero",
          kwargs={"span_beta_min": -0.01},
          expected_regex=r"span_beta_min must be in \(0, 1\]\.",
      ),
      dict(
          testcase_name="span_beta_min_zero",
          kwargs={"span_beta_min": 0.0},
          expected_regex=r"span_beta_min must be in \(0, 1\]\.",
      ),
      dict(
          testcase_name="span_beta_min_above_one",
          kwargs={"span_beta_min": 1.01},
          expected_regex=r"span_beta_min must be in \(0, 1\]\.",
      ),
      dict(
          testcase_name="span_beta_pos_below_zero",
          kwargs={"span_beta_pos": -0.01},
          expected_regex=r"span_beta_pos must be in \[0, 1\]\.",
      ),
      dict(
          testcase_name="span_beta_pos_above_one",
          kwargs={"span_beta_pos": 1.01},
          expected_regex=r"span_beta_pos must be in \[0, 1\]\.",
      ),
  )
  def test_mimo_advantage_config_invalid_values(
      self, kwargs: dict[str, float], expected_regex: str
  ):
    """Verifies MimoAdvantageConfig rejects out-of-range field values."""
    with self.assertRaisesRegex(ValueError, expected_regex):
      algorithm_config.MimoAdvantageConfig(**kwargs)

  @parameterized.product(
      field_name=_MIMO_NUMERIC_FIELDS,
      bad_value=(float("nan"), float("inf"), float("-inf")),
  )
  def test_mimo_advantage_config_non_finite_values(
      self, field_name: str, bad_value: float
  ):
    """Verifies MimoAdvantageConfig rejects NaN and +/-inf on numeric fields."""
    with self.assertRaisesRegex(
        ValueError, rf"{field_name} must be finite, got "
    ):
      algorithm_config.MimoAdvantageConfig(**{field_name: bad_value})

  @parameterized.product(
      field_name=_MIMO_NUMERIC_FIELDS,
      bad_value=(True, False, "0.5", None),
  )
  def test_mimo_advantage_config_invalid_numeric_types(
      self, field_name: str, bad_value: object
  ):
    """Verifies MimoAdvantageConfig rejects bool and non-numeric inputs."""
    with self.assertRaisesRegex(
        TypeError, rf"{field_name} must be a real number, got "
    ):
      algorithm_config.MimoAdvantageConfig(
          **{field_name: bad_value}  # pyrefly: ignore[bad-argument-type]
      )

  @parameterized.product(
      field_name=_MIMO_BOOL_FIELDS,
      bad_value=("false", "true", 1, 0, None),
  )
  def test_mimo_advantage_config_invalid_bool_flags(
      self, field_name: str, bad_value: object
  ):
    """Verifies MimoAdvantageConfig rejects non-bool values on boolean flags."""
    with self.assertRaisesRegex(
        TypeError, rf"{field_name} must be a bool, got "
    ):
      algorithm_config.MimoAdvantageConfig(
          **{field_name: bad_value}  # pyrefly: ignore[bad-argument-type]
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="algorithm_config",
          config_cls=algorithm_config.AlgorithmConfig,
      ),
      dict(
          testcase_name="grpo_config",
          config_cls=algorithm_config.GRPOConfig,
      ),
      dict(
          testcase_name="ppo_config",
          config_cls=algorithm_config.PPOConfig,
      ),
  )
  def test_mimo_config_validation_and_coercion(
      self, config_cls: type[algorithm_config.AlgorithmConfig]
  ):
    """Verifies _validate_mimo_config validates inputs and fails while pending."""
    # Standard estimators keep mimo=None.
    cfg_default = config_cls()
    self.assertIsNone(cfg_default.mimo)
    for estimator in ("grpo", "drgrpo", "rloo", "grpo-loo"):
      with self.subTest(estimator=estimator):
        self.assertIsNone(config_cls(advantage_estimator=estimator).mimo)

    # Explicit MimoAdvantageConfig instance fails loudly while pending.
    custom_mimo = algorithm_config.MimoAdvantageConfig(
        gar_lambda_max=1.8, std_normalize=False
    )
    with self.assertRaisesRegex(NotImplementedError, "pending implementation"):
      config_cls(mimo=custom_mimo)

    # Valid plain dict (including empty) and custom Mapping fail loudly while
    # pending.
    for mapping in (
        {},
        {"gar_lambda_max": 1.75, "lp_percentile": 40.0},
        _CustomMapping({"gar_lambda_max": 1.75, "lp_percentile": 40.0}),
    ):
      with self.subTest(mapping=mapping):
        with self.assertRaisesRegex(
            NotImplementedError, "pending implementation"
        ):
          config_cls(mimo=mapping)  # pyrefly: ignore[bad-argument-type]

    # Invalid values inside a mapping raise ValueError.
    with self.assertRaisesRegex(
        ValueError, r"gar_lambda_max must be >= 1\.0\."
    ):
      config_cls(mimo={"gar_lambda_max": 0.5})  # pyrefly: ignore[bad-argument-type]

    # Non-finite values and wrong field types inside a mapping fail fast.
    with self.assertRaisesRegex(ValueError, r"lp_max_penalty must be finite"):
      config_cls(mimo={"lp_max_penalty": float("inf")})  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(
        TypeError, r"gar_lambda_max must be a real number"
    ):
      config_cls(mimo={"gar_lambda_max": True})  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(TypeError, r"span_renormalize must be a bool"):
      config_cls(mimo={"span_renormalize": "false"})  # pyrefly: ignore[bad-argument-type]

    # Unknown keys inside a mapping raise TypeError.
    with self.assertRaises(TypeError):
      config_cls(mimo={"unknown_mimo_field": 1.0})  # pyrefly: ignore[bad-argument-type]

    # Invalid mimo types raise TypeError.
    for bad_mimo in ("mimo", 123):
      with self.subTest(bad_mimo=bad_mimo):
        with self.assertRaisesRegex(
            TypeError,
            "mimo must be a MimoAdvantageConfig, Mapping, or None",
        ):
          config_cls(mimo=bad_mimo)  # pyrefly: ignore[bad-argument-type]

  @parameterized.named_parameters(
      dict(
          testcase_name="algorithm_config",
          config_cls=algorithm_config.AlgorithmConfig,
      ),
      dict(
          testcase_name="grpo_config",
          config_cls=algorithm_config.GRPOConfig,
      ),
      dict(
          testcase_name="ppo_config",
          config_cls=algorithm_config.PPOConfig,
      ),
  )
  def test_mimo_estimator_registration_and_auto_instantiation(
      self, config_cls: type[algorithm_config.AlgorithmConfig]
  ):
    """Verifies unregistered and registered mimo estimator both fail loudly."""
    with mock.patch.object(
        function_registry, "list_advantage_estimators", return_value=[]
    ):
      with self.assertRaisesRegex(
          ValueError, "advantage_estimator must be one of .* Received: mimo"
      ):
        config_cls(advantage_estimator="mimo")

    with mock.patch.object(
        function_registry, "list_advantage_estimators", return_value=["mimo"]
    ):
      with self.assertRaisesRegex(
          NotImplementedError, "pending implementation"
      ):
        config_cls(advantage_estimator="mimo")

      custom_mimo = algorithm_config.MimoAdvantageConfig(lp_max_penalty=0.8)
      with self.assertRaisesRegex(
          NotImplementedError, "pending implementation"
      ):
        config_cls(advantage_estimator="mimo", mimo=custom_mimo)

      with self.assertRaisesRegex(
          NotImplementedError, "pending implementation"
      ):
        config_cls(
            advantage_estimator="mimo",
            mimo={"lp_max_penalty": 0.6},  # pyrefly: ignore[bad-argument-type]
        )

  def test_gspo_turn_rejected(self):
    """Verifies gspo-turn is rejected for algo_variant and loss_algo."""
    with self.assertRaisesRegex(
        ValueError, "algo_variant must be one of .* Received: 'gspo-turn'"
    ):
      algorithm_config.AlgorithmConfig(algo_variant="gspo-turn")
    with self.assertRaisesRegex(
        ValueError, "algo_variant must be one of .* Received: 'gspo-turn'"
    ):
      algorithm_config.GRPOConfig(algo_variant="gspo-turn")
    with self.assertRaisesRegex(
        ValueError,
        "loss_algo should be either grpo or gspo-token. Received: gspo-turn",
    ):
      algorithm_config.GRPOConfig(loss_algo="gspo-turn")


if __name__ == "__main__":
  absltest.main()
