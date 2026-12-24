import ast
import copy
import dataclasses
import inspect
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import optax
from tunix.common import configs
from tunix.common import datatypes


class CacheGeometryTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="zero_num_kv_heads", field="num_kv_heads", value=0),
      dict(testcase_name="zero_head_dim", field="head_dim", value=0),
      dict(testcase_name="zero_window_size", field="window_size", value=0),
      dict(
          testcase_name="negative_window_size", field="window_size", value=-8
      ),
  )
  def test_non_positive_field_raises(self, field, value):
    kwargs = dict(num_kv_heads=2, head_dim=16, window_size=8)
    kwargs[field] = value
    with self.assertRaisesRegex(ValueError, rf"{field} must be positive"):
      datatypes.CacheGeometry(**kwargs)


class ConfigsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.actor_optimizer = optax.adam(learning_rate=0.001)

  def test_valid_rl_training_config(self):
    # Should not raise any errors
    config = configs.RLTrainingConfig(
        eval_every_n_steps=100,
        actor_optimizer=self.actor_optimizer,
        mini_batch_size=16,
        train_micro_batch_size=4,
        rollout_micro_batch_size=8,
    )
    self.assertEqual(config.gradient_accumulation_steps, 4)

  def test_batch_size_config(self):
    cfg = configs.RLTrainingConfig(
        actor_optimizer=self.actor_optimizer,
        critic_optimizer=None,
        mini_batch_size=8,
        train_micro_batch_size=4,
        eval_every_n_steps=1,
    )
    self.assertEqual(cfg.gradient_accumulation_steps, 2)

    cfg = configs.RLTrainingConfig(
        actor_optimizer=self.actor_optimizer,
        eval_every_n_steps=1,
    )
    self.assertIsNone(cfg.gradient_accumulation_steps)

    for mini_batch_size, train_micro_batch_size in zip(
        [8, -8, None], [3, 4, 4]
    ):
      with self.assertRaises(ValueError):
        configs.RLTrainingConfig(
            actor_optimizer=self.actor_optimizer,
            critic_optimizer=None,
            mini_batch_size=mini_batch_size,
            train_micro_batch_size=train_micro_batch_size,
            eval_every_n_steps=1,
        )

  def test_is_positive_integer_validation(self):
    # Test negative integer
    with self.assertRaisesRegex(
        ValueError, "mini_batch_size must be a positive integer. Got: -1"
    ):
      configs.RLTrainingConfig(
          eval_every_n_steps=100,
          actor_optimizer=self.actor_optimizer,
          mini_batch_size=-1,
      )

    # Test float
    with self.assertRaisesRegex(
        ValueError,
        "train_micro_batch_size must be a positive integer. Got: 4.5",
    ):
      configs.RLTrainingConfig(
          eval_every_n_steps=100,
          actor_optimizer=self.actor_optimizer,
          train_micro_batch_size=4.5,
      )

    # Test zero
    with self.assertRaisesRegex(
        ValueError,
        "rollout_micro_batch_size must be a positive integer. Got: 0",
    ):
      configs.RLTrainingConfig(
          eval_every_n_steps=100,
          actor_optimizer=self.actor_optimizer,
          rollout_micro_batch_size=0,
      )

  def test_check_divisibility_validation(self):
    with self.assertRaisesRegex(
        ValueError,
        "self.mini_batch_size=10 must be a multiple of"
        " self.train_micro_batch_size=3.",
    ):
      configs.RLTrainingConfig(
          eval_every_n_steps=100,
          actor_optimizer=self.actor_optimizer,
          mini_batch_size=10,
          train_micro_batch_size=3,
      )

  def test_train_micro_batch_size_requires_mini_batch_size(self):
    with self.assertRaisesRegex(
        ValueError,
        "`mini_batch_size` must be set when `train_micro_batch_size` is set.",
    ):
      configs.RLTrainingConfig(
          eval_every_n_steps=100,
          actor_optimizer=self.actor_optimizer,
          train_micro_batch_size=4,
      )

  def test_gradient_accumulation_steps_must_be_none(self):
    with self.assertRaisesRegex(
        ValueError, "gradient_accumulation_steps should be None"
    ):
      configs.RLTrainingConfig(
          actor_optimizer=self.actor_optimizer,
          eval_every_n_steps=1,
          gradient_accumulation_steps=4,
      )

  def test_sequence_packing_skips_train_micro_batch_size_divisibility(self):
    cfg = configs.RLTrainingConfig(
        eval_every_n_steps=1,
        actor_optimizer=self.actor_optimizer,
        mini_batch_size=6,
        train_micro_batch_size=4,
        max_seq_token_per_tpu=4096,
    )
    self.assertTrue(cfg.sequence_packing_enabled)
    self.assertIsNone(cfg.gradient_accumulation_steps)

  def test_is_sequence_packing_enabled(self):
    cfg_disabled = configs.TrainingConfig(eval_every_n_steps=1)
    self.assertFalse(cfg_disabled.sequence_packing_enabled)
    self.assertFalse(configs.is_sequence_packing_enabled(cfg_disabled))
    self.assertFalse(configs.is_sequence_packing_enabled(object()))

    cfg_zero = configs.TrainingConfig(
        eval_every_n_steps=1, max_seq_tokens_per_device=0
    )
    self.assertFalse(cfg_zero.sequence_packing_enabled)
    self.assertFalse(configs.is_sequence_packing_enabled(cfg_zero))
    self.assertIsNone(cfg_zero.max_seq_tokens_per_device)
    self.assertIsNone(cfg_zero.max_seq_token_per_tpu)

    cfg_device_with_zero_tpu = configs.TrainingConfig(
        eval_every_n_steps=1,
        max_seq_tokens_per_device=2048,
        max_seq_token_per_tpu=0,
    )
    self.assertEqual(cfg_device_with_zero_tpu.max_seq_tokens_per_device, 2048)
    self.assertEqual(cfg_device_with_zero_tpu.max_seq_token_per_tpu, 2048)

    cfg_device = configs.RLTrainingConfig(
        eval_every_n_steps=1,
        actor_optimizer=self.actor_optimizer,
        mini_batch_size=6,
        train_micro_batch_size=4,
        max_seq_tokens_per_device=2048,
    )
    self.assertTrue(cfg_device.sequence_packing_enabled)
    self.assertEqual(cfg_device.max_seq_token_per_tpu, 2048)
    self.assertNotIn(
        "__class__", configs.RLTrainingConfig.__post_init__.__code__.co_freevars
    )
    cfg_copied = copy.deepcopy(cfg_device)
    self.assertEqual(cfg_copied.max_seq_tokens_per_device, 2048)
    self.assertEqual(cfg_copied.max_seq_token_per_tpu, 2048)

    with self.assertRaisesRegex(ValueError, "non-negative integer or None"):
      configs.TrainingConfig(
          eval_every_n_steps=1,
          max_seq_tokens_per_device=-1,
      )

    with self.assertRaisesRegex(ValueError, "must match when both are set"):
      configs.TrainingConfig(
          eval_every_n_steps=1,
          max_seq_tokens_per_device=2048,
          max_seq_token_per_tpu=4096,
      )

  def test_rollout_config_num_logprobs_validation(self):
    self.assertEqual(configs.RolloutConfig().num_logprobs, 1)
    self.assertEqual(configs.RolloutConfig(num_logprobs=32).num_logprobs, 32)
    with self.assertRaisesRegex(ValueError, "num_logprobs must be >= 1"):
      configs.RolloutConfig(num_logprobs=0)

  def test_train_trajectory_micro_batch_size(self):
    mk = lambda **kw: configs.RLTrainingConfig(
        eval_every_n_steps=1, actor_optimizer=self.actor_optimizer, **kw
    )
    self.assertEqual(
        mk(
            mini_batch_size=16,
            train_micro_batch_size=8,
            num_generations=16,
            train_trajectory_micro_batch_size=8,
        ).gradient_accumulation_steps,
        32,
    )
    self.assertEqual(
        mk(
            mini_batch_size=4,
            num_generations=2,
            train_trajectory_micro_batch_size=4,
        ).gradient_accumulation_steps,
        2,
    )
    for kw, msg in (
        (dict(mini_batch_size=4), "requires `num_generations`"),
        (
            dict(
                mini_batch_size=4,
                num_generations=3,
                max_seq_tokens_per_device=64,
            ),
            "not supported with sequence",
        ),
        (
            dict(
                mini_batch_size=4,
                train_micro_batch_size=2,
                num_generations=3,
            ),
            r"train_micro_batch_size \* num_generations=6",
        ),
        (
            dict(mini_batch_size=4, num_generations=3),
            r"mini_batch_size \* num_generations=12",
        ),
    ):
      with self.assertRaisesRegex(ValueError, msg):
        mk(**kw, train_trajectory_micro_batch_size=5)

  def test_rollout_config_vanilla_v2_num_top_logprobs_validation(self):
    self.assertEqual(
        configs.RolloutConfig().rollout_vanilla_v2_num_top_logprobs, 0
    )
    with self.assertRaisesRegex(
        ValueError, "rollout_vanilla_v2_num_top_logprobs must be >= -1"
    ):
      configs.RolloutConfig(rollout_vanilla_v2_num_top_logprobs=-2)

  def test_rl_profile_config_defaults_and_validation(self):
    cfg = configs.RLProfileConfig()
    self.assertEqual(cfg.start_invocation, 2)
    self.assertEqual(cfg.num_invocations, 1)
    self.assertEqual(cfg.timeout_secs, 60.0)

    cfg_custom = configs.RLProfileConfig(timeout_secs=45.0)
    self.assertEqual(cfg_custom.timeout_secs, 45.0)

    with self.assertRaisesRegex(ValueError, "start_invocation must be >= 0"):
      configs.RLProfileConfig(start_invocation=-1)

    with self.assertRaisesRegex(ValueError, "num_invocations must be > 0"):
      configs.RLProfileConfig(num_invocations=0)

    with self.assertRaisesRegex(ValueError, "num_invocations must be > 0"):
      configs.RLProfileConfig(num_invocations=-2)

    with self.assertRaisesRegex(ValueError, "timeout_secs must be > 0"):
      configs.RLProfileConfig(timeout_secs=0)

    with self.assertRaisesRegex(ValueError, "timeout_secs must be > 0"):
      configs.RLProfileConfig(timeout_secs=-5.0)

    with self.assertRaisesRegex(ValueError, "timeout_secs must be > 0"):
      configs.RLProfileConfig(timeout_secs=float("nan"))

  def test_rollout_config_validation(self):
    cfg = configs.RolloutConfig(
        max_response_length=256,
        episode_timeout=120,
        weight_sync_mode="raiden",
    )
    self.assertEqual(cfg.max_response_length, 256)
    self.assertEqual(cfg.episode_timeout, 120.0)
    self.assertIsInstance(cfg.episode_timeout, float)
    self.assertEqual(cfg.weight_sync_mode, "raiden")

    # Positional arguments should be rejected (kw_only=True).
    with self.assertRaises(TypeError):
      configs.RolloutConfig(64)  # pytype: disable=wrong-arg-count

    for bad_max_resp in (0, -1, True, 1.5):
      with self.assertRaisesRegex(
          ValueError, "max_response_length must be a positive integer"
      ):
        configs.RolloutConfig(max_response_length=bad_max_resp)  # pytype: disable=wrong-arg-types

    for bad_timeout in (
        0,
        -1.0,
        True,
        False,
        float("nan"),
        float("inf"),
        "60",
    ):
      with self.assertRaisesRegex(
          ValueError, "episode_timeout must be a positive finite number"
      ):
        configs.RolloutConfig(episode_timeout=bad_timeout)  # pytype: disable=wrong-arg-types

    for valid_mode in (
        "none",
        "noop",
        "raiden",
        "in_memory",
        "fs",
        "nccl",
        "basic",
    ):
      self.assertEqual(
          configs.RolloutConfig(weight_sync_mode=valid_mode).weight_sync_mode,
          valid_mode,
      )
    self.assertEqual(datatypes.WeightSyncMode.BASIC, "basic")

    for bad_mode in ("fallback", "raden", "RAIDEN", "invalid", ""):
      with self.assertRaisesRegex(
          ValueError, "weight_sync_mode must be one of"
      ):
        configs.RolloutConfig(weight_sync_mode=bad_mode)

  def test_rollout_config_auto_h2d_validation(self):
    self.assertTrue(configs.RolloutConfig().weight_sync_auto_h2d)
    self.assertFalse(
        configs.RolloutConfig(
            weight_sync_mode="raiden",
            weight_sync_auto_h2d=False,
        ).weight_sync_auto_h2d
    )
    self.assertFalse(
        configs.RolloutConfig(
            weight_sync_mode=datatypes.WeightSyncMode.RAIDEN,
            weight_sync_auto_h2d=False,
        ).weight_sync_auto_h2d
    )

    for bad_flag in (1, 0, "false", None):
      with self.subTest(bad_flag=bad_flag):
        with self.assertRaisesRegex(
            TypeError, "weight_sync_auto_h2d must be a bool"
        ):
          configs.RolloutConfig(
              weight_sync_mode="raiden",
              weight_sync_auto_h2d=bad_flag,
          )

    for non_raiden_mode in ("none", "noop", "in_memory", "fs", "nccl"):
      with self.subTest(mode=non_raiden_mode):
        with self.assertRaisesRegex(
            ValueError, "weight_sync_auto_h2d=False requires"
        ):
          configs.RolloutConfig(
              weight_sync_mode=non_raiden_mode,
              weight_sync_auto_h2d=False,
          )

  def test_rollout_config_use_hf_mapping_validation(self):
    self.assertFalse(configs.RolloutConfig().weight_sync_use_hf_mapping)
    for valid_mode in ("raiden", "noop", datatypes.WeightSyncMode.RAIDEN):
      with self.subTest(valid_mode=valid_mode):
        self.assertTrue(
            configs.RolloutConfig(
                weight_sync_mode=valid_mode,
                weight_sync_use_hf_mapping=True,
            ).weight_sync_use_hf_mapping
        )

    for bad_flag in (1, 0, "true", None):
      with self.subTest(bad_flag=bad_flag):
        with self.assertRaisesRegex(
            TypeError, "weight_sync_use_hf_mapping must be a bool"
        ):
          configs.RolloutConfig(
              weight_sync_mode="raiden",
              weight_sync_use_hf_mapping=bad_flag,
          )

    for invalid_mode in ("none", "in_memory", "fs", "nccl", "basic"):
      with self.subTest(invalid_mode=invalid_mode):
        with self.assertRaisesRegex(
            ValueError, "weight_sync_use_hf_mapping=True requires"
        ):
          configs.RolloutConfig(
              weight_sync_mode=invalid_mode,
              weight_sync_use_hf_mapping=True,
          )

  def test_rollout_config_validates_sampling_settings(self):
    configs.RolloutConfig(temperature=0.0, top_p=None, top_k=-1)
    configs.RolloutConfig(temperature=1.5, top_p=1.0, top_k=0)
    for bad_temperature in (-0.1, float("nan"), float("inf")):
      with self.assertRaisesRegex(ValueError, "temperature must be"):
        configs.RolloutConfig(temperature=bad_temperature)
    for bad_top_p in (0.0, -0.5, 1.1):
      with self.assertRaisesRegex(ValueError, "top_p must be"):
        configs.RolloutConfig(top_p=bad_top_p)
    with self.assertRaisesRegex(ValueError, "top_k must be"):
      configs.RolloutConfig(top_k=-2)
    for bad_max_tokens in (0, -1, True, 1.5):
      with self.assertRaisesRegex(
          ValueError, "max_tokens_to_generate must be a positive integer"
      ):
        configs.RolloutConfig(max_tokens_to_generate=bad_max_tokens)


class ReplicaSeedTest(parameterized.TestCase):

  @parameterized.parameters(
      (None, 0, None),
      (None, 7, None),
      (0, 0, 0),
      (42, 0, 42),
      (2**32 + 5, 0, 5),
  )
  def test_replica_seed_unseeded_and_replica_zero(
      self, seed, replica_index, expected
  ):
    self.assertEqual(configs.replica_seed(seed, replica_index), expected)

  def test_replica_seed_mixes_across_replicas_and_consecutive_base_seeds(self):
    # Multi-seed sweeps over consecutive base seeds produce disjoint 32-bit
    # streams across all replicas.
    derived = []
    for base_seed in (0, 1, 2):
      for replica_index in range(8):
        derived.append(configs.replica_seed(base_seed, replica_index))
    for s in derived:
      self.assertIsInstance(s, int)
      self.assertGreaterEqual(s, 0)
      self.assertLess(s, 2**32)
    self.assertLen(set(derived), len(derived))
    # Deterministic across repeated calls, including large base seeds.
    self.assertEqual(
        configs.replica_seed(2**32 - 2, 5), configs.replica_seed(2**32 - 2, 5)
    )

  def test_replica_seed_rejects_invalid_inputs(self):
    for seed, idx in ((-1, 0), (42, -1), (None, -1), (True, 0), (42, False)):
      with self.subTest(seed=seed, idx=idx), self.assertRaises(ValueError):
        configs.replica_seed(seed, idx)

  def test_training_config_validates_skip_step_on_nan(self):
    self.assertFalse(configs.TrainingConfig(eval_every_n_steps=1).skip_step_on_nan)
    self.assertTrue(
        configs.TrainingConfig(
            eval_every_n_steps=1, skip_step_on_nan=True
        ).skip_step_on_nan
    )
    for bad_flag in (1, 0, "false", None):
      with self.subTest(bad_flag=bad_flag):
        with self.assertRaisesRegex(
            TypeError, "skip_step_on_nan must be a bool"
        ):
          configs.TrainingConfig(
              eval_every_n_steps=1, skip_step_on_nan=bad_flag
          )


class PackPaddingConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("unset_unit_sam", None, 1, 4096),
      ("unset_sam_64", None, 64, 4096),
      ("unset_non_divisor_sam_96", None, 96, 12288),
      ("sa_512_sam_1", 512, 1, 512),
      ("sa_512_sam_64", 512, 64, 512),
      ("sa_1024_sam_64", 1024, 64, 1024),
      ("sa_4096_sam_64", 4096, 64, 4096),
      ("lcm_non_multiple", 512, 96, 1536),
      ("sam_larger_than_sa", 512, 1024, 1024),
      ("numpy_int_inputs", np.int64(1024), np.int32(64), 1024),
  )
  def test_resolve_pack_pad_align_valid(self, sa_block_kv, sam, expected):
    got = configs.resolve_pack_pad_align(sa_block_kv, sam)
    self.assertIs(type(got), int)
    self.assertEqual(got, expected)

  @parameterized.named_parameters(
      ("zero_sa", 0, 1, "sa_block_kv"),
      ("negative_sa", -1, 1, "sa_block_kv"),
      ("bool_sa", True, 1, "sa_block_kv"),
      ("string_sa", "bad", 1, "sa_block_kv"),
      ("numeric_string_sa", "512", 1, "sa_block_kv"),
      ("float_sa", 512.0, 1, "sa_block_kv"),
      ("zero_sam", 512, 0, "segment_alignment_boundary"),
      ("negative_sam", 512, -64, "segment_alignment_boundary"),
      ("bool_sam", 512, True, "segment_alignment_boundary"),
      ("string_sam", 512, "64", "segment_alignment_boundary"),
  )
  def test_resolve_pack_pad_align_invalid(self, sa_block_kv, sam, regex):
    with self.assertRaisesRegex(ValueError, regex):
      configs.resolve_pack_pad_align(sa_block_kv, sam)

  @parameterized.named_parameters(
      ("end_packing_off", "end", None, 64, None, False, ("end", None)),
      ("end_packing_on", "end", None, 64, 4096, True, ("end", None)),
      ("start_default_align", "start", None, 64, 8192, True, ("start", 4096)),
      (
          "start_default_align_lcm",
          "start",
          None,
          96,
          16384,
          True,
          ("start", 12288),
      ),
      (
          "start_explicit_np_int",
          "start",
          np.int64(128),
          64,
          4096,
          True,
          ("start", 128),
      ),
      ("start_no_budget_cap", "start", 4096, 64, None, True, ("start", 4096)),
      ("start_equal_sam", "start", 64, 64, 1024, True, ("start", 64)),
      ("start_odd_sam", "start", 3, 3, 16, True, ("start", 3)),
  )
  def test_validate_pack_padding_config_valid(
      self, pad_position, pad_align, sam, max_packed_len, packing_enabled, want
  ):
    self.assertEqual(
        configs.validate_pack_padding_config(
            pad_position,
            pad_align,
            segment_alignment_boundary=sam,
            max_packed_len=max_packed_len,
            packing_enabled=packing_enabled,
        ),
        want,
    )

  @parameterized.named_parameters(
      ("unknown_position", "middle", None, 64, 4096, True, "pack_pad_position"),
      ("capitalized_pos", "Start", None, 64, 4096, True, "pack_pad_position"),
      ("int_position", 1, None, 64, 4096, True, "pack_pad_position"),
      (
          "start_with_packing_disabled",
          "start",
          None,
          64,
          None,
          False,
          "does not pack",
      ),
      (
          "start_explicit_with_packing_disabled",
          "start",
          128,
          64,
          None,
          False,
          "does not pack",
      ),
      (
          "explicit_align_with_packing_disabled",
          "end",
          4096,
          64,
          None,
          False,
          "does not pack",
      ),
      (
          "explicit_align_with_end",
          "end",
          4096,
          64,
          8192,
          True,
          "only applies with pack_pad_position='start'",
      ),
      (
          "small_align_with_end",
          "end",
          128,
          64,
          8192,
          True,
          "only applies with pack_pad_position='start'",
      ),
      (
          "zero_align_with_start",
          "start",
          0,
          64,
          8192,
          True,
          "pack_pad_align must be positive",
      ),
      (
          "negative_align_with_start",
          "start",
          -64,
          64,
          8192,
          True,
          "pack_pad_align must be positive",
      ),
      (
          "bool_align_with_start",
          "start",
          True,
          1,
          8192,
          True,
          "pack_pad_align must be a positive int",
      ),
      (
          "str_align_with_start",
          "start",
          "64",
          64,
          8192,
          True,
          "pack_pad_align must be a positive int",
      ),
      (
          "float_align_with_start",
          "start",
          64.0,
          64,
          8192,
          True,
          "pack_pad_align must be a positive int",
      ),
      (
          "align_not_multiple_of_sam",
          "start",
          100,
          64,
          8192,
          True,
          "positive multiple",
      ),
      (
          "align_below_sam",
          "start",
          32,
          64,
          8192,
          True,
          "positive multiple",
      ),
      (
          "explicit_align_ge_max_packed_len",
          "start",
          4096,
          64,
          4096,
          True,
          "never moves a row",
      ),
      (
          "default_align_ge_max_packed_len",
          "start",
          None,
          64,
          4096,
          True,
          "never moves a row",
      ),
      (
          "zero_sam_with_packing_disabled",
          "end",
          None,
          0,
          None,
          False,
          "segment_alignment_boundary",
      ),
      (
          "bool_sam_with_packing_disabled",
          "end",
          None,
          True,
          None,
          False,
          "segment_alignment_boundary",
      ),
  )
  def test_validate_pack_padding_config_invalid(
      self,
      pad_position,
      pad_align,
      sam,
      max_packed_len,
      packing_enabled,
      regex,
  ):
    with self.assertRaisesRegex(ValueError, regex):
      configs.validate_pack_padding_config(
          pad_position,
          pad_align,
          segment_alignment_boundary=sam,
          max_packed_len=max_packed_len,
          packing_enabled=packing_enabled,
      )


class HostLocalRolloutConfigTest(parameterized.TestCase):

  def test_defaults_and_frozen(self):
    config = configs.HostLocalRolloutConfig()
    self.assertIsNone(config.tensor_parallel_size)
    self.assertEqual(config.data_parallel_size, 1)
    self.assertEqual(config.expert_parallel_size, 1)
    self.assertEqual(config.device_order, "auto")
    self.assertTrue(config.pre_reshard_barrier)
    self.assertEqual(config.prompt_sharding, "stride")
    self.assertEqual(config.routing, configs.PerHostRoutingConfig())
    with self.assertRaises(dataclasses.FrozenInstanceError):
      config.data_parallel_size = 2  # pytype: disable=attribute-error

  @parameterized.named_parameters(
      ("zero_tp", dict(tensor_parallel_size=0), "tensor_parallel_size"),
      ("bool_tp", dict(tensor_parallel_size=True), "tensor_parallel_size"),
      ("negative_dp", dict(data_parallel_size=-1), "data_parallel_size"),
      ("none_dp", dict(data_parallel_size=None), "data_parallel_size"),
      ("float_ep", dict(expert_parallel_size=2.0), "expert_parallel_size"),
      ("device_order", dict(device_order="snake"), "device_order must be"),
      (
          "ici_ring_with_dp",
          dict(data_parallel_size=2, device_order="ici_ring"),
          "device_order='ici_ring' requires data_parallel_size == 1",
      ),
      (
          "barrier",
          dict(pre_reshard_barrier="yes"),
          "pre_reshard_barrier must be a bool",
      ),
      (
          "prompt_sharding",
          dict(prompt_sharding="contiguous"),
          "prompt_sharding must be one of",
      ),
      (
          "prompt_sharding_none",
          dict(prompt_sharding=None),
          "prompt_sharding must be one of",
      ),
      (
          "routing_type",
          dict(routing="cal.json"),
          (
              "routing must be a PerHostRoutingConfig or a mapping of its"
              " fields, got str"
          ),
      ),
      (
          "routing_unknown_key",
          dict(routing={"seed": 1, "calibration": "cal.json"}),
          r"Unknown routing keys \['calibration'\]",
      ),
      (
          "routing_mapping_bad_value",
          dict(routing={"seed": -1}),
          "seed must be an int >= 0",
      ),
      (
          "calibrated_routing_mapping_without_calibration",
          dict(prompt_sharding="calibrated", routing={"seed": 1}),
          r'prompt_sharding="calibrated" requires routing.calibration_path',
      ),
      (
          "calibrated_without_calibration",
          dict(prompt_sharding="calibrated"),
          r'prompt_sharding="calibrated" requires routing.calibration_path',
      ),
  )
  def test_invalid_values_fail_fast(self, kwargs, error):
    with self.assertRaisesRegex(ValueError, error):
      configs.HostLocalRolloutConfig(**kwargs)

  @parameterized.parameters("stride", "length_balanced")
  def test_prompt_sharding(self, prompt_sharding):
    config = configs.HostLocalRolloutConfig(prompt_sharding=prompt_sharding)
    self.assertEqual(config.prompt_sharding, prompt_sharding)

  def test_calibrated_prompt_sharding(self):
    routing = configs.PerHostRoutingConfig(
        calibration_path="/tmp/calibration.json", seed=7
    )
    config = configs.HostLocalRolloutConfig(
        prompt_sharding="calibrated", routing=routing
    )
    self.assertEqual(config.prompt_sharding, "calibrated")
    self.assertIs(config.routing, routing)

  def test_routing_mapping_becomes_a_routing_config(self):
    # E.g. MaxText's train_rl passes host_local_rollout as nested dicts.
    config = configs.HostLocalRolloutConfig(
        prompt_sharding="calibrated",
        routing={"calibration_path": "/tmp/calibration.json", "seed": 7},
    )
    self.assertEqual(
        config.routing,
        configs.PerHostRoutingConfig(
            calibration_path="/tmp/calibration.json", seed=7
        ),
    )
    self.assertEqual(
        configs.HostLocalRolloutConfig(routing={}).routing,
        configs.PerHostRoutingConfig(),
    )
    self.assertEqual(
        configs.HostLocalRolloutConfig(**dataclasses.asdict(config)), config
    )

  def test_cluster_config_takes_only_a_host_local_rollout_config(self):
    config = configs.HostLocalRolloutConfig(tensor_parallel_size=4)
    cluster_config = configs.ClusterConfig(
        role_to_mesh={},
        training_config=None,
        rollout_config=None,
        host_local_rollout=config,
    )
    self.assertIs(cluster_config.host_local_rollout, config)
    with self.assertRaisesRegex(
        ValueError, "must be a HostLocalRolloutConfig or None, got dict"
    ):
      configs.ClusterConfig(
          role_to_mesh={},
          training_config=None,
          rollout_config=None,
          host_local_rollout={"tensor_parallel_size": 4},
      )

  def test_module_does_not_import_ml_frameworks(self):
    # `tunix.common.configs` stays a light config module (type-checking-only
    # imports aside); `RLCluster` does the checks that need JAX, e.g.
    # host-local rollout without Pathways.
    imported = set()

    def collect(nodes):
      for node in nodes:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
          collect(node.orelse)
          continue
        if isinstance(node, ast.Import):
          imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
          imported.add(node.module)
          imported.update(f"{node.module}.{a.name}" for a in node.names)
        collect(ast.iter_child_nodes(node))

    collect(ast.parse(inspect.getsource(configs)).body)
    for name in sorted(imported):
      for forbidden in ("jax", "flax", "tunix.utils.env_utils"):
        self.assertFalse(
            name == forbidden or name.startswith(forbidden + "."),
            f"tunix.common.configs imports {name} at runtime",
        )

  def test_cluster_config_default_is_none(self):
    cluster_config = configs.ClusterConfig(
        role_to_mesh={}, training_config=None, rollout_config=None
    )
    self.assertIsNone(cluster_config.host_local_rollout)


class PerHostRoutingConfigTest(parameterized.TestCase):

  def test_defaults_and_frozen(self):
    config = configs.PerHostRoutingConfig()
    self.assertIsNone(config.calibration_path)
    self.assertEqual(config.seed, 0)
    self.assertIsNone(config.record_dir)
    self.assertIsNone(config.run_id)
    with self.assertRaises(dataclasses.FrozenInstanceError):
      config.seed = 1  # pytype: disable=attribute-error

  def test_values(self):
    config = configs.PerHostRoutingConfig(
        calibration_path="cal.json",
        seed=np.int64(3),
        record_dir="/tmp/observations",
        run_id="job-1",
    )
    self.assertEqual(config.calibration_path, "cal.json")
    self.assertEqual(config.seed, 3)
    self.assertEqual(config.record_dir, "/tmp/observations")
    self.assertEqual(config.run_id, "job-1")

  @parameterized.named_parameters(
      ("negative_seed", dict(seed=-1), "seed must be an int >= 0"),
      ("bool_seed", dict(seed=True), "seed must be an int >= 0"),
      ("float_seed", dict(seed=1.0), "seed must be an int >= 0"),
      ("string_seed", dict(seed="7"), "seed must be an int >= 0"),
      (
          "empty_calibration_path",
          dict(calibration_path=""),
          "calibration_path must be None or a non-empty string",
      ),
      (
          "blank_record_dir",
          dict(record_dir="  "),
          "record_dir must be None or a non-empty string",
      ),
      (
          "run_id_not_a_string",
          dict(run_id=7),
          "run_id must be None or a non-empty string",
      ),
  )
  def test_invalid_values_fail_fast(self, kwargs, error):
    with self.assertRaisesRegex(ValueError, error):
      configs.PerHostRoutingConfig(**kwargs)


if __name__ == "__main__":
  absltest.main()
