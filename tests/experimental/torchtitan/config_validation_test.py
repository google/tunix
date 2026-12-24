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

"""Unit tests for TorchTitan configuration validation."""

from __future__ import annotations

from unittest import mock

from absl.testing import absltest
from tunix.deployment.launch import resolve_config
from tunix.experimental.torchtitan import config_validation


class ConfigValidationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.base_overrides = [
        "execution_targets.trainer=torch:tpu",
        "actor_model_config.dtype=bfloat16",
        "actor_model_config.mesh.shape=(8,1)",
        "actor_model_config.mesh.axis_names=('fsdp','tp')",
        "weight_sync_config.mode=basic",
        "batch_size=4",
        "rl_training_config.mini_batch_size=2",
        "rl_training_config.train_micro_batch_size=8",
        "agentic_grpo_config.sampler_is=null",
    ]

  def test_valid_config_passes(self):
    hp = resolve_config.initialize(self.base_overrides)
    config_validation.validate_torchtitan_config(hp)

  def test_reject_execution_targets_mismatch(self):
    # execution_targets.trainer='torch:tpu' rejects
    # actor_model_config.model_source='maxtext'.
    hp_maxtext = resolve_config.initialize([
        "execution_targets.trainer=torch:tpu",
        "actor_model_config.model_source=maxtext",
        "actor_model_config.model_path=/tmp/ckpt",
        "actor_model_config.kwargs.maxtext_model_name=qwen3-1.7b",
    ])
    with self.assertRaisesRegex(
        ValueError,
        r"actor_model_config\.model_source != 'maxtext'",
    ):
      config_validation.validate_torchtitan_config(hp_maxtext)

    # execution_targets.trainer='jax:tpu' rejected by validate_torchtitan_config
    hp_jax = resolve_config.initialize([])
    with self.assertRaisesRegex(
        ValueError,
        "requires execution_targets.trainer='torch:tpu'",
    ):
      config_validation.validate_torchtitan_config(hp_jax)

  def test_reject_non_1d_fsdp_mesh(self):
    with self.assertRaisesRegex(ValueError, "requires 1D FSDP"):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "actor_model_config.mesh.shape=(4,2)",
          "actor_model_config.mesh.axis_names=('fsdp','tp')",
      ])
      config_validation.validate_torchtitan_config(hp)

  def test_reject_sequence_packing(self):
    with self.assertRaisesRegex(
        ValueError, "does not support sequence packing"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "rl_training_config.max_seq_tokens_per_device=1024",
      ])
      config_validation.validate_torchtitan_config(hp)

  def test_reject_skip_step_on_nan(self):
    hp = resolve_config.initialize([
        *self.base_overrides,
        "rl_training_config.skip_step_on_nan=true",
    ])
    with self.assertRaisesRegex(
        ValueError, r"TorchTitan trainer.*skip_step_on_nan"
    ):
      config_validation.validate_torchtitan_config(hp)

  def test_reject_non_divisible_micro_batch_size(self):
    with self.assertRaisesRegex(ValueError, "must be divisible by"):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "rl_training_config.train_micro_batch_size=6",
      ])
      config_validation.validate_torchtitan_config(hp)

  def test_reject_unsupported_actor_dtype(self):
    with self.assertRaisesRegex(
        ValueError, r"must be one of \('bfloat16', 'float32'\)"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "actor_model_config.dtype=int32",
      ])
      config_validation.validate_torchtitan_config(hp)

  def test_weight_sync_modes(self):
    for mode in ("basic", "none", "noop"):
      hp = resolve_config.initialize([
          *self.base_overrides,
          f"weight_sync_config.mode={mode}",
      ])
      config_validation.validate_torchtitan_config(hp)

    # mode='fs' and mode='raiden' (both TPU accelerators) are accepted by
    # resolve_config but rejected by validate_torchtitan_config.
    for unsupported_mode in ("fs", "raiden"):
      extra = (
          ["weight_sync_config.staging_dir=/tmp/ws"]
          if unsupported_mode == "fs"
          else []
      )
      with self.assertRaisesRegex(
          ValueError, r"requires weight_sync_config\.mode to be one of"
      ):
        hp = resolve_config.initialize([
            *self.base_overrides,
            f"weight_sync_config.mode={unsupported_mode}",
            *extra,
        ])
        config_validation.validate_torchtitan_config(hp)

  def test_reject_use_hf_mapping_under_noop(self):
    hp_disabled = resolve_config.initialize([
        *self.base_overrides,
        "weight_sync_config.mode=noop",
        "weight_sync_config.use_hf_mapping=false",
    ])
    config_validation.validate_torchtitan_config(hp_disabled)

    hp_enabled = resolve_config.initialize([
        *self.base_overrides,
        "weight_sync_config.mode=noop",
        "weight_sync_config.use_hf_mapping=true",
    ])
    with self.assertRaisesRegex(
        ValueError, r"TorchTitan trainer.*use_hf_mapping=True"
    ):
      config_validation.validate_torchtitan_config(hp_enabled)

  def test_allow_fp32_master_with_bf16_export_and_vllm_under_basic(self):
    hp = resolve_config.initialize([
        *self.base_overrides,
        "actor_model_config.load_dtype=float32",
        "actor_model_config.dtype=bfloat16",
        "vllm_config.dtype=bfloat16",
        "weight_sync_config.mode=basic",
    ])
    config_validation.validate_torchtitan_config(hp)

  def test_reject_vllm_dtype_mismatch_under_basic(self):
    for actor_export_dtype, vllm_dtype in (
        ("float32", "bfloat16"),
        ("bfloat16", "auto"),
    ):
      with self.assertRaisesRegex(
          ValueError, r"export dtype.*must match explicit vllm_config\.dtype"
      ):
        hp = resolve_config.initialize([
            *self.base_overrides,
            "actor_model_config.load_dtype=float32",
            f"actor_model_config.dtype={actor_export_dtype}",
            f"vllm_config.dtype={vllm_dtype}",
            "weight_sync_config.mode=basic",
        ])
        config_validation.validate_torchtitan_config(hp)

  def test_remat_config_validation(self):
    for valid_remat in ("none", "NONE", "decoder", "DECODER"):
      with self.subTest(remat_config=valid_remat):
        hp_valid = resolve_config.initialize([
            *self.base_overrides,
            f"actor_model_config.remat_config={valid_remat}",
        ])
        config_validation.validate_torchtitan_config(hp_valid)

    for mapped_remat in ("", None):
      with self.subTest(remat_config=mapped_remat):
        hp_mapped = resolve_config.initialize(self.base_overrides)
        orig_config_mapping = hp_mapped.config_mapping
        actor_cfg = dict(orig_config_mapping("actor_model_config"))
        actor_cfg["remat_config"] = mapped_remat
        with mock.patch.object(
            hp_mapped,
            "config_mapping",
            autospec=True,
            side_effect=lambda key, cfg=actor_cfg, orig=orig_config_mapping: (
                cfg if key == "actor_model_config" else orig(key)
            ),
        ):
          config_validation.validate_torchtitan_config(hp_mapped)

    hp_invalid = resolve_config.initialize([
        *self.base_overrides,
        "actor_model_config.remat_config=block",
    ])
    with self.assertRaisesRegex(ValueError, "remat_config"):
      config_validation.validate_torchtitan_config(hp_invalid)

  def test_optimizer_validation(self):
    with self.assertRaisesRegex(
        ValueError, "TorchTitan trainer only supports AdamW optimizer"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "rl_training_config.actor_optimizer_config.opt_type=sgd",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(
        ValueError, "Unsupported schedule_type for TorchTitan: bad_schedule"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "rl_training_config.actor_optimizer_config.schedule_type=bad_schedule",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(
        ValueError, "Unsupported opt_chain_type for TorchTitan: bad_chain"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "rl_training_config.actor_optimizer_config.opt_chain_type=bad_chain",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(
        ValueError, "clip_by_global_norm requires chain_kwargs.max_norm > 0"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "rl_training_config.actor_optimizer_config.chain_kwargs.max_norm=0",
      ])
      config_validation.validate_torchtitan_config(hp)

    sched_override = (
        "rl_training_config.actor_optimizer_config.schedule_type="
        "warmup_cosine_decay_schedule"
    )
    with self.assertRaisesRegex(
        ValueError, "warmup_cosine_decay_schedule requires"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          sched_override,
          "rl_training_config.actor_optimizer_config.decay_steps=0",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(
        ValueError, "warmup_cosine_decay_schedule requires non-null init_value"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          sched_override,
          "rl_training_config.actor_optimizer_config.init_value=null",
          "rl_training_config.actor_optimizer_config.decay_steps=100",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(
        ValueError, "warmup_cosine_decay_schedule requires warmup_steps >= 0"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          sched_override,
          "rl_training_config.actor_optimizer_config.init_value=1e-6",
          "rl_training_config.actor_optimizer_config.end_value=1e-7",
          "rl_training_config.actor_optimizer_config.decay_steps=100",
          "rl_training_config.actor_optimizer_config.warmup_steps=-1",
      ])
      config_validation.validate_torchtitan_config(hp)

  def test_fused_agreement_in_loss_passes(self):
    hp = resolve_config.initialize([
        *self.base_overrides,
        "agentic_grpo_config.num_iterations=1",
        "batch_size=4",
        "rl_training_config.mini_batch_size=4",
    ])
    config_validation.validate_torchtitan_config(hp)

  def test_flash_attention_validation(self):
    hp_unset = resolve_config.initialize([
        *self.base_overrides,
        "actor_model_config.use_flash_attention=true",
    ])
    config_validation.validate_torchtitan_config(hp_unset)

    for block_size in (256, 1024):
      with self.subTest(flash_attention_block_size=block_size):
        hp_valid = resolve_config.initialize([
            *self.base_overrides,
            "actor_model_config.use_flash_attention=true",
            f"actor_model_config.flash_attention_block_size={block_size}",
        ])
        config_validation.validate_torchtitan_config(hp_valid)

    for invalid_block_size in (0, -128, 100):
      with self.subTest(flash_attention_block_size=invalid_block_size):
        hp_invalid = resolve_config.initialize([
            *self.base_overrides,
            "actor_model_config.use_flash_attention=true",
            (
                "actor_model_config.flash_attention_block_size="
                f"{invalid_block_size}"
            ),
        ])
        with self.assertRaisesRegex(ValueError, "flash_attention_block_size"):
          config_validation.validate_torchtitan_config(hp_invalid)

    hp_mock = resolve_config.initialize([
        *self.base_overrides,
        "actor_model_config.use_flash_attention=true",
    ])
    orig_config_mapping = hp_mock.config_mapping
    for use_flash, bad_block, err_re in (
        (True, True, "flash_attention_block_size"),
        (True, 128.0, "flash_attention_block_size"),
        (False, 100, "flash_attention_block_size"),
        (False, "abc", "flash_attention_block_size"),
        ("false", None, "use_flash_attention"),
    ):
      with self.subTest(use_flash=use_flash, bad_block=bad_block):
        actor_cfg_override = dict(orig_config_mapping("actor_model_config"))
        actor_cfg_override["use_flash_attention"] = use_flash
        actor_cfg_override["flash_attention_block_size"] = bad_block
        with mock.patch.object(
            hp_mock,
            "config_mapping",
            autospec=True,
            side_effect=lambda key, ov=actor_cfg_override: (
                ov if key == "actor_model_config" else orig_config_mapping(key)
            ),
        ):
          with self.assertRaisesRegex(ValueError, err_re):
            config_validation.validate_torchtitan_config(hp_mock)

  def test_reject_lora_freeze_router_and_invalid_optimizer_value(
      self,
  ):
    with self.assertRaisesRegex(ValueError, "lora_config"):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "actor_model_config.lora_config={'rank': 16, 'alpha': 32.0}",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(ValueError, "freeze_router"):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "actor_model_config.freeze_router=true",
      ])
      config_validation.validate_torchtitan_config(hp)

    const_sched = (
        "rl_training_config.actor_optimizer_config.schedule_type="
        "constant_schedule"
    )
    cosine_sched = (
        "rl_training_config.actor_optimizer_config.schedule_type="
        "warmup_cosine_decay_schedule"
    )

    with self.assertRaisesRegex(
        ValueError, "constant_schedule requires non-null"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          const_sched,
          "rl_training_config.actor_optimizer_config.value=null",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(
        ValueError, "only supported with constant_schedule"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          cosine_sched,
          "rl_training_config.actor_optimizer_config.value=1e-5",
      ])
      config_validation.validate_torchtitan_config(hp)

    with self.assertRaisesRegex(
        ValueError, "only supported with constant_schedule"
    ):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "rl_training_config.actor_optimizer_config.schedule_type=",
          "rl_training_config.actor_optimizer_config.value=1e-5",
      ])
      config_validation.validate_torchtitan_config(hp)

    hp_valid_constant = resolve_config.initialize([
        *self.base_overrides,
        const_sched,
        "rl_training_config.actor_optimizer_config.value=1e-5",
    ])
    config_validation.validate_torchtitan_config(hp_valid_constant)

  def test_reject_return_routed_experts(self):
    with self.assertRaisesRegex(ValueError, "return_routed_experts"):
      hp = resolve_config.initialize([
          *self.base_overrides,
          "vllm_config.return_routed_experts=true",
      ])
      config_validation.validate_torchtitan_config(hp)

  def test_reject_score_centering(self):
    hp = resolve_config.initialize([
        *self.base_overrides,
        "batch_size=4",
        "rl_training_config.mini_batch_size=4",
        "agentic_grpo_config.score_centering=true",
    ])
    with self.assertRaisesRegex(
        ValueError, r"TorchTitan trainer.*score_centering"
    ):
      config_validation.validate_torchtitan_config(hp)

  def test_supported_grpo_loss_options_pass(self):
    for overrides in (
        [
            "agentic_grpo_config.loss_algo=gspo-token",
            "agentic_grpo_config.loss_agg_mode=token-mean",
            "agentic_grpo_config.kl_loss_mode=mse_kl",
        ],
        [
            "agentic_grpo_config.kl_loss_mode=kl",
        ],
        [
            "agentic_grpo_config.sampler_is=token",
            "agentic_grpo_config.sampler_is_threshold=2.0",
        ],
        [
            "agentic_grpo_config.sampler_is=token",
            "agentic_grpo_config.sampler_is_threshold=null",
        ],
    ):
      hp = resolve_config.initialize([*self.base_overrides, *overrides])
      config_validation.validate_torchtitan_config(hp)

  def test_reject_unsupported_grpo_loss_options(self):
    cases = (
        ("agentic_grpo_config.sampler_is=sequence", "sampler_is"),
        ("agentic_grpo_config.sampler_is_threshold=0", "sampler_is_threshold"),
        (
            "agentic_grpo_config.sampler_is_threshold=-1.0",
            "sampler_is_threshold",
        ),
        (
            "agentic_grpo_config.sampler_is_threshold=nan",
            "sampler_is_threshold",
        ),
        (
            "agentic_grpo_config.sampler_is_threshold=inf",
            "sampler_is_threshold",
        ),
        ("agentic_grpo_config.sampler_rs=geometric", "sampler_rs"),
        ("agentic_grpo_config.sampler_rs_min=0.5", "sampler_rs"),
        ("agentic_grpo_config.sampler_rs_max=2.0", "sampler_rs"),
        (
            "agentic_grpo_config.seq_logprob_error_threshold=2.0",
            "seq_logprob_error_threshold",
        ),
        (
            "agentic_grpo_config.loss_agg_mode=seq-mean-token-sum",
            "loss_agg_mode",
        ),
        ("agentic_grpo_config.loss_algo=ppo", "loss_algo"),
        ("agentic_grpo_config.kl_loss_mode=invalid_kl", "kl_loss_mode"),
    )
    for override, expected_key in cases:
      with self.subTest(override=override):
        hp = resolve_config.initialize([*self.base_overrides, override])
        with self.assertRaisesRegex(
            ValueError, rf"TorchTitan trainer.*{expected_key}"
        ):
          config_validation.validate_torchtitan_config(hp)

  def test_reject_unsupported_actor_model_kwargs(self):
    for override in (
        "actor_model_config.kwargs.mesh_context=2",
        "actor_model_config.kwargs.mesh_context=1",
        "actor_model_config.kwargs.attention=flash",
        "actor_model_config.kwargs.warmup_steps_fraction=0.1",
    ):
      with self.subTest(override=override):
        hp = resolve_config.initialize([*self.base_overrides, override])
        with self.assertRaisesRegex(
            ValueError, r"TorchTitan trainer.*actor_model_config\.kwargs"
        ):
          config_validation.validate_torchtitan_config(hp)

    hp_cleared = resolve_config.initialize([
        *self.base_overrides,
        "actor_model_config.kwargs.mesh_context=null",
    ])
    config_validation.validate_torchtitan_config(hp_cleared)

    hp_null = resolve_config.initialize(self.base_overrides)
    orig_config_mapping = hp_null.config_mapping
    actor_cfg_null = dict(orig_config_mapping("actor_model_config"))
    actor_cfg_null["kwargs"] = None
    with mock.patch.object(
        hp_null,
        "config_mapping",
        autospec=True,
        side_effect=lambda key: (
            actor_cfg_null
            if key == "actor_model_config"
            else orig_config_mapping(key)
        ),
    ):
      config_validation.validate_torchtitan_config(hp_null)

    hp_invalid_type = resolve_config.initialize(self.base_overrides)
    orig_invalid_mapping = hp_invalid_type.config_mapping
    actor_cfg_invalid = dict(orig_invalid_mapping("actor_model_config"))
    actor_cfg_invalid["kwargs"] = "bad"
    with mock.patch.object(
        hp_invalid_type,
        "config_mapping",
        autospec=True,
        side_effect=lambda key: (
            actor_cfg_invalid
            if key == "actor_model_config"
            else orig_invalid_mapping(key)
        ),
    ):
      with self.assertRaisesRegex(
          ValueError, r"TorchTitan trainer.*actor_model_config\.kwargs"
      ):
        config_validation.validate_torchtitan_config(hp_invalid_type)


if __name__ == "__main__":
  absltest.main()
