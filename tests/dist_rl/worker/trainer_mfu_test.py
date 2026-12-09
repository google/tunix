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

"""Unit tests for Trainer MFU FLOPs and hardware peak TFLOP/s helpers."""

import dataclasses
import types

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax.numpy as jnp
from tunix.dist_rl.worker import trainer_mfu


@dataclasses.dataclass(frozen=True)
class _FakeDevice:
  device_kind: str
  coords: tuple[int, ...] | None = None
  slice_index: int = 0


@dataclasses.dataclass(frozen=True)
class _FakeModelConfig:
  num_layers: int = 2
  num_heads: int = 4
  head_dim: int = 16
  num_experts: int | None = None
  num_experts_per_tok: int | None = None


class _FakeDenseModel(nnx.Module):

  def __init__(self, *, tied: bool = True, with_lora: bool = False):
    self.config = _FakeModelConfig(num_layers=2, num_heads=4, head_dim=16)
    self.embedder = nnx.Param(jnp.zeros((100, 32), dtype=jnp.float32))
    self.w1 = nnx.Param(jnp.zeros((32, 64), dtype=jnp.float32))
    # Non-parameter NNX state must never be counted in active parameter totals.
    self.cache_stat = nnx.BatchStat(jnp.zeros((32, 32), dtype=jnp.float32))
    if not tied:
      self.lm_head = nnx.Param(jnp.zeros((32, 100), dtype=jnp.float32))
    if with_lora:
      self.lora_a = nnx.LoRAParam(jnp.zeros((32, 4), dtype=jnp.float32))
      self.lora_b = nnx.LoRAParam(jnp.zeros((4, 64), dtype=jnp.float32))


class _FakeMoEBlock(nnx.Module):

  def __init__(self, num_experts: int):
    self.router = nnx.Param(jnp.zeros((32, num_experts), dtype=jnp.float32))
    self.gate_proj = nnx.Param(
        jnp.zeros((num_experts, 32, 64), dtype=jnp.float32)
    )
    self.up_proj = nnx.Param(
        jnp.zeros((num_experts, 32, 64), dtype=jnp.float32)
    )
    self.down_proj = nnx.Param(
        jnp.zeros((num_experts, 64, 32), dtype=jnp.float32)
    )


class _FakeMoEModel(nnx.Module):

  def __init__(self, num_experts: int = 8, num_experts_per_tok: int = 2):
    self.config = _FakeModelConfig(
        num_layers=1,
        num_heads=4,
        head_dim=8,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
    )
    self.embedder = nnx.Param(jnp.zeros((100, 32), dtype=jnp.float32))
    self.lm_head = nnx.Param(jnp.zeros((32, 100), dtype=jnp.float32))
    self.mlp = _FakeMoEBlock(num_experts)


class TrainerMfuTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("tpu_v4", "TPU v4", 275.0),
      ("tpu_v5_lite", "TPU v5 lite", 197.0),
      ("tpu_v5e", "tpu-v5e-slice", 197.0),
      ("tpu_v5p_raw", "TPU v5", 459.0),
      ("tpu_v5p", "TPU v5p", 459.0),
      ("tpu_v6e", "TPU v6e", 918.0),
      ("h100", "NVIDIA H100 80GB HBM3", 989.0),
      ("h200", "NVIDIA H200", 989.0),
      ("b200", "NVIDIA B200", 2250.0),
      ("a100", "NVIDIA A100-SXM4-80GB", 312.0),
      ("l4", "NVIDIA L4", 121.0),
      ("l40s_not_l4", "NVIDIA L40S", None),
      ("v4_lite_not_v4", "TPU v4 lite", None),
      ("v7x_unpublished", "TPU7x", None),
      ("cpu", "cpu", None),
      ("empty", "", None),
  )
  def test_peak_bf16_tflops_from_device_kind(self, device_kind, expected):
    self.assertEqual(
        trainer_mfu.peak_bf16_tflops_from_device_kind(device_kind), expected
    )

  def test_resolve_peak_bf16_tflops_prefers_allocated_chips(self):
    devices = [_FakeDevice("TPU v6e", coords=(i, 0, 0)) for i in range(4)]
    self.assertAlmostEqual(
        trainer_mfu.resolve_peak_bf16_tflops(devices, allocated_chips=8),
        8 * 918.0,
    )

  def test_resolve_peak_bf16_tflops_deduplicates_dual_core_chips(self):
    # 4 logical cores across 2 physical v5p chips (same coords per chip).
    devices = [
        _FakeDevice("TPU v5", coords=(0, 0, 0), slice_index=0),
        _FakeDevice("TPU v5", coords=(0, 0, 0), slice_index=0),
        _FakeDevice("TPU v5", coords=(1, 0, 0), slice_index=0),
        _FakeDevice("TPU v5", coords=(1, 0, 0), slice_index=0),
    ]
    self.assertAlmostEqual(
        trainer_mfu.resolve_peak_bf16_tflops(devices), 2 * 459.0
    )

  def test_resolve_peak_bf16_tflops_returns_none_for_cpu_or_empty(self):
    self.assertIsNone(trainer_mfu.resolve_peak_bf16_tflops([]))
    self.assertIsNone(
        trainer_mfu.resolve_peak_bf16_tflops([_FakeDevice("cpu")])
    )

  def test_resolve_peak_bf16_tflops_handles_zero_and_invalid_allocated_chips(
      self,
  ):
    self.assertIsNone(
        trainer_mfu.resolve_peak_bf16_tflops(
            [_FakeDevice("TPU v6e")], allocated_chips=0
        )
    )
    with self.assertRaises(ValueError):
      trainer_mfu.resolve_peak_bf16_tflops(
          [_FakeDevice("TPU v6e")], allocated_chips=-1
      )
    with self.assertRaises(ValueError):
      trainer_mfu.resolve_peak_bf16_tflops(
          [_FakeDevice("TPU v6e")], allocated_chips=True
      )

  def test_tunix_dense_tied_vs_untied_excludes_input_embedding_gather(self):
    tied = trainer_mfu.flops_model_from_tunix_model(_FakeDenseModel(tied=True))
    untied = trainer_mfu.flops_model_from_tunix_model(
        _FakeDenseModel(tied=False)
    )
    self.assertIsNotNone(tied)
    self.assertIsNotNone(untied)
    # Both count w1 (32*64=2048) + output unembedding (100*32=3200) = 5248.
    expected_n = 32 * 64 + 100 * 32
    self.assertAlmostEqual(
        tied.fwd_bwd_tflops_per_token, 6.0 * expected_n / 1e12
    )
    self.assertAlmostEqual(
        untied.fwd_bwd_tflops_per_token, 6.0 * expected_n / 1e12
    )
    self.assertAlmostEqual(
        tied.fwd_only_tflops_per_token, 2.0 * expected_n / 1e12
    )
    # Causal attention: 2 * L * H * D = 2 * 2 * 4 * 16 = 256 fwd, 768 fwd_bwd.
    self.assertAlmostEqual(tied.fwd_bwd_attn_tflops_per_token_sq, 768.0 / 1e12)
    self.assertAlmostEqual(tied.fwd_only_attn_tflops_per_token_sq, 256.0 / 1e12)

  def test_tunix_lora_uses_4x_base_plus_6x_lora(self):
    model = _FakeDenseModel(tied=True, with_lora=True)
    fm = trainer_mfu.flops_model_from_tunix_model(model)
    self.assertIsNotNone(fm)
    n_base = 32 * 64 + 100 * 32
    n_lora = 32 * 4 + 4 * 64
    self.assertAlmostEqual(
        fm.fwd_bwd_tflops_per_token, (4.0 * n_base + 6.0 * n_lora) / 1e12
    )
    self.assertAlmostEqual(
        fm.fwd_only_tflops_per_token, 2.0 * (n_base + n_lora) / 1e12
    )

  def test_tunix_moe_scales_routed_experts_by_top_k_over_total(self):
    model = _FakeMoEModel(num_experts=8, num_experts_per_tok=2)
    fm = trainer_mfu.flops_model_from_tunix_model(model)
    self.assertIsNotNone(fm)
    # lm_head (3200) + router (32*8=256) + 2/8 of 3 expert tensors (3*8*32*64).
    n_active = 3200 + 256 + (2.0 / 8.0) * (3 * 8 * 32 * 64)
    self.assertAlmostEqual(fm.fwd_bwd_tflops_per_token, 6.0 * n_active / 1e12)

  def test_maxtext_config_scales_to_valid_tokens_and_recovers_full_batch(self):
    cfg = types.SimpleNamespace(
        per_device_batch_size=2,
        max_target_length=512,
        gradient_accumulation_steps=4,
    )
    # Fake MaxText per-device totals for 2 * 512 * 4 = 4096 tokens.
    weight_tflops = 120.0
    attn_tflops = 24.0
    fm = trainer_mfu.flops_model_from_maxtext_config(
        cfg,
        calculate_tflops_fn=lambda _cfg, log=False: (
            weight_tflops + attn_tflops,
            weight_tflops,
            attn_tflops,
        ),
    )
    self.assertIsNotNone(fm)
    # Full rectangular per-device batch (8 sequences of len 512 = 4096 tokens)
    # recovers exact MaxText total.
    self.assertAlmostEqual(
        fm.tflops_for_batch(valid_tokens=4096, num_sequences=8, fwd_only=False),
        weight_tflops + attn_tflops,
    )
    # Half valid tokens at same seq length (4 sequences of len 512) -> half.
    self.assertAlmostEqual(
        fm.tflops_for_batch(valid_tokens=2048, num_sequences=4, fwd_only=False),
        0.5 * (weight_tflops + attn_tflops),
    )
    # Forward-only is exactly 1/3 of fwd_bwd.
    self.assertAlmostEqual(
        fm.tflops_for_batch(valid_tokens=4096, num_sequences=8, fwd_only=True),
        (weight_tflops + attn_tflops) / 3.0,
    )

  def test_flops_model_from_trainer_dispatches_tunix_and_maxtext(self):
    tunix_trainer = types.SimpleNamespace(model=_FakeDenseModel(tied=True))
    self.assertIsNotNone(trainer_mfu.flops_model_from_trainer(tunix_trainer))

    # Unknown / mock trainer without nnx.Module or MaxText config returns None.
    self.assertIsNone(
        trainer_mfu.flops_model_from_trainer(types.SimpleNamespace(model=None))
    )

  def test_tflops_for_batch_zero_valid_tokens_returns_zero(self):
    fm = trainer_mfu.TrainerFlopsModel(
        fwd_bwd_tflops_per_token=1e-3,
        fwd_only_tflops_per_token=1e-3 / 3.0,
    )
    self.assertEqual(fm.tflops_for_batch(valid_tokens=0), 0.0)
    self.assertEqual(fm.tflops_for_batch(valid_tokens=-5), 0.0)


if __name__ == "__main__":
  absltest.main()
