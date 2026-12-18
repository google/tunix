# Copyright 2025 Google LLC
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

import dataclasses
import logging
import math
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import optax
from tunix.models.gemma4 import config as gemma4_config
from tunix.models.qwen3 import model as qwen3_model
from tunix.models.qwen3p5 import model as qwen3p5_model
from tunix.sft import flops_spec
from tunix.sft import system_metrics_calculator

_PARAMS = 1_000_000_000
_GLOBAL_BATCH_SIZE = 32
_STEP_TIME = 0.5


def _fake_train_step(model, optimizer, inputs):
  """A representative train step function for testing."""
  grad_fn = nnx.value_and_grad(lambda m, x: jnp.sum(m(x)))
  loss, grads = grad_fn(model, **inputs)
  optimizer.update(grads)
  return loss, {}


class SystemMetricsCalculatorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.model = nnx.Linear(10, 2, rngs=nnx.Rngs(0))
    self.optimizer = nnx.ModelAndOptimizer(self.model, optax.sgd(0.1))
    self.train_example = {'x': jnp.ones((1, 10))}
    self.jitted_train_step = nnx.jit(_fake_train_step)

  def test_measure_tflops_per_step_success(self):
    """Tests that measure_tflops_per_step returns a valid float."""
    tflops_per_step = system_metrics_calculator.measure_tflops_per_step(
        train_step_fn=self.jitted_train_step,
        model=self.model,
        optimizer=self.optimizer,
        train_example=self.train_example,
    )
    self.assertIsInstance(tflops_per_step, float)
    # The exact value depends on the JAX implementation and the model.
    self.assertBetween(tflops_per_step, 0.0, 0.0000001)

  def test_measure_tflops_per_step_not_jitted(self):
    """Tests that measure_tflops_per_step returns None for a non-jitted function."""
    with self.assertLogs(level=logging.WARNING) as cm:
      tflops_per_step = system_metrics_calculator.measure_tflops_per_step(
          train_step_fn=_fake_train_step,  # Passing the non-jitted version
          model=self.model,
          optimizer=self.optimizer,
          train_example=self.train_example,
      )
      self.assertIsNone(tflops_per_step)
      self.assertIn('must be a JIT-compiled function', cm.output[0])

  @mock.patch.object(
      jax.stages.Lowered, 'compile', side_effect=ValueError('Test Error')
  )
  def test_measure_tflops_per_step_jax_error(self, _):
    """Tests that measure_tflops_per_step handles internal JAX errors."""
    with self.assertLogs(level=logging.WARNING) as cm:
      tflops_per_step = system_metrics_calculator.measure_tflops_per_step(
          train_step_fn=self.jitted_train_step,
          model=self.model,
          optimizer=self.optimizer,
          train_example=self.train_example,
      )
      self.assertIsNone(tflops_per_step)
      self.assertIn('Could not measure TFLOPs', cm.output[0])
      self.assertIn('Test Error', cm.output[0])

  def test_approximate_tflops_per_second(self):
    """Tests TFLOPS approximation calculation."""
    expected_tflops = 6 * _GLOBAL_BATCH_SIZE * _PARAMS / _STEP_TIME / 1e12

    result = system_metrics_calculator.approximate_tflops_per_second(
        total_model_params=_PARAMS,
        global_batch_size=_GLOBAL_BATCH_SIZE,
        step_time_delta=_STEP_TIME,
    )

    self.assertAlmostEqual(result, expected_tflops, places=6)

  def test_approximate_tflops_per_second_invalid_step_time_delta(self):
    """Tests TFLOPS approximation returns 0.0 when step_time_delta is zero."""
    with self.assertLogs(level=logging.WARNING) as cm:
      result = system_metrics_calculator.approximate_tflops_per_second(
          total_model_params=_PARAMS,
          global_batch_size=_GLOBAL_BATCH_SIZE,
          step_time_delta=0.0,
      )
      self.assertLen(cm.output, 1)
      self.assertIn(
          'TFLOPS cannot be approximated',
          cm.output[0],
      )

    self.assertEqual(result, 0.0)

  def test_approximate_tflops_per_second_invalid_total_model_params(self):
    """Tests TFLOPS approximation returns 0.0 when total_model_params is zero."""
    with self.assertLogs(level=logging.WARNING) as cm:
      result = system_metrics_calculator.approximate_tflops_per_second(
          total_model_params=0,
          global_batch_size=_GLOBAL_BATCH_SIZE,
          step_time_delta=_STEP_TIME,
      )
      self.assertLen(cm.output, 1)
      self.assertIn(
          'TFLOPS cannot be approximated',
          cm.output[0],
      )

    self.assertEqual(result, 0.0)

  def test_estimate_model_flops_dense_moe_lora_and_hybrid_attention(self):
    q3_cfg = qwen3_model.ModelConfig(
        num_layers=4,
        vocab_size=100,
        embed_dim=16,
        hidden_dim=32,
        num_heads=2,
        head_dim=16,
        num_kv_heads=2,
        rope_theta=10_000,
        norm_eps=1e-6,
    )

    class _DenseModel(nnx.Module):

      def __init__(self, cfg):
        self.config = cfg
        self.embedder = nnx.Param(jnp.zeros((100, 16)))
        self.body = nnx.Param(jnp.zeros((100, 16)))
        self.lm_head = nnx.Param(jnp.zeros((16, 100)))

    # Separate lm_head skips input embedder: active = 1600 + 1600 = 3200.
    dense = system_metrics_calculator.estimate_model_flops(_DenseModel(q3_cfg))
    self.assertAlmostEqual(
        dense.fwd_bwd_tflops_per_token, 6.0 * 3200 / 1e12, places=15
    )
    self.assertAlmostEqual(
        dense.fwd_only_tflops_per_token, 2.0 * 3200 / 1e12, places=15
    )
    self.assertAlmostEqual(
        dense.attn_fwd_tflops_per_token_sq, 2.0 * 4 * 2 * 16 / 1e12, places=15
    )

    q3p5_cfg = qwen3p5_model.ModelConfig(
        num_layers=4,
        vocab_size=100,
        embed_dim=16,
        hidden_dim=32,
        num_heads=2,
        head_dim=16,
        num_kv_heads=2,
        rope_theta=10_000,
        norm_eps=1e-6,
        full_attention_interval=4,
    )
    hybrid = system_metrics_calculator.estimate_model_flops(
        _DenseModel(q3p5_cfg)
    )
    # 3 linear GDN layers: 8 * H_v * D_k * D_v = 8 * 16 * 128 * 128 per layer.
    expected_gdn_fwd = 3.0 * 8.0 * 16.0 * 128.0 * 128.0 / 1e12
    self.assertAlmostEqual(
        hybrid.fwd_bwd_tflops_per_token,
        6.0 * 3200 / 1e12 + 3.0 * expected_gdn_fwd,
        places=15,
    )
    self.assertAlmostEqual(
        hybrid.fwd_only_tflops_per_token,
        2.0 * 3200 / 1e12 + expected_gdn_fwd,
        places=15,
    )
    self.assertAlmostEqual(
        hybrid.attn_fwd_tflops_per_token_sq, 2.0 * 1 * 2 * 16 / 1e12, places=15
    )
    bad_lt_cfg = types.SimpleNamespace(
        num_layers=2,
        num_heads=2,
        head_dim=16,
        layer_types=('full_attention', 'unknown_attn'),
    )
    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(_DenseModel(bad_lt_cfg))

    # MoE active expert scaling + LoRA (4*N_base + 6*N_lora), skipping
    # BatchStat, gather-only `per_layer_input_embedding`, and multimodal, while
    # keeping 2D `gate_proj` and 3D non-expert params unscaled.
    moe_cfg = qwen3_model.ModelConfig(
        num_layers=2,
        vocab_size=50,
        embed_dim=8,
        hidden_dim=16,
        num_heads=2,
        head_dim=8,
        num_kv_heads=2,
        rope_theta=10_000,
        norm_eps=1e-6,
        num_experts=8,
        num_experts_per_tok=2,
    )

    class _DenseBlock(nnx.Module):

      def __init__(self):
        self.gate_proj = nnx.Param(jnp.zeros((8, 4)))  # 2D -> 32

    class _EmbedWithLora(nnx.Module):

      def __init__(self):
        self.weight = nnx.Param(jnp.zeros((50, 8)))  # 400
        self.lora_a = nnx.LoRAParam(jnp.zeros((8, 4)))  # 32

    class _BoxedQArray(nnx.Module):

      def __init__(self):
        self.qvalue = nnx.Param(jnp.zeros((16, 4)))  # 64 (counted)
        self.scale = nnx.Param(jnp.zeros((16, 1)))  # skipped under `array`
        self.zero_point = nnx.Param(jnp.zeros((16, 1)))  # skipped under `array`

    class _WithAuxParam(nnx.Module):

      def __init__(self):
        self.array = _BoxedQArray()

    class _RmsNorm(nnx.Module):

      def __init__(self):
        self.scale = nnx.Param(jnp.zeros((8,)))  # standalone norm -> 8

    class _MoeLoraModel(nnx.Module):

      def __init__(self):
        self.config = moe_cfg
        self.lm_head = None  # Tied embedder (`lm_head=None`) must be counted.
        self.embedder = _EmbedWithLora()
        self.per_layer_input_embedding = nnx.Param(jnp.zeros((50, 16)))
        self.vision_encoder = nnx.Param(jnp.zeros((64, 64)))
        self.audio_encoder = nnx.Param(jnp.zeros((32, 32)))
        self.mm_input_projection = nnx.Param(jnp.zeros((16, 16)))
        self.gate_proj = nnx.Param(jnp.zeros((8, 8, 8)))  # 512 * 2/8 = 128
        self.dense_blk = _DenseBlock()
        self.q_proj = nnx.Param(jnp.zeros((8, 2, 4)))  # 3D non-expert -> 64
        self.qlora_w = _WithAuxParam()  # qvalue=64, scale/zero_point skipped
        self.rms_norm = _RmsNorm()  # standalone scale -> 8
        self.no_shape = nnx.Param(1.0)  # scalar without `.shape` -> skipped
        self.bn_stat = nnx.BatchStat(jnp.zeros((8,)))

    moe_lora = system_metrics_calculator.estimate_model_flops(_MoeLoraModel())
    # n_base = 400 + 128 + 32 + 64 + 64 + 8 = 696; n_lora = 32.
    self.assertAlmostEqual(
        moe_lora.fwd_bwd_tflops_per_token,
        (4.0 * 696.0 + 6.0 * 32.0) / 1e12,
        places=15,
    )
    self.assertAlmostEqual(
        moe_lora.fwd_only_tflops_per_token, 2.0 * 728.0 / 1e12, places=15
    )

  def test_estimate_model_flops_rejects_non_module_and_missing_config(self):
    with self.assertRaises(TypeError):
      system_metrics_calculator.estimate_model_flops(None)  # type: ignore[arg-type]
    with self.assertRaises(TypeError):
      system_metrics_calculator.estimate_model_flops(
          types.SimpleNamespace(config=types.SimpleNamespace())  # type: ignore[arg-type]
      )

    class _NoConfigModule(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.zeros((4,)))

    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(_NoConfigModule())

    class _EmptyParamsModule(nnx.Module):

      def __init__(self):
        self.config = qwen3_model.ModelConfig(
            num_layers=2,
            vocab_size=16,
            embed_dim=8,
            hidden_dim=16,
            num_heads=2,
            head_dim=8,
            num_kv_heads=2,
            rope_theta=10_000,
            norm_eps=1e-6,
        )

    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(_EmptyParamsModule())
    spec = flops_spec.ModelFlopsSpec(1.0, 0.5)
    self.assertEqual(
        spec.tflops_for_batch(valid_tokens=0, num_sequences=1), 0.0
    )
    with self.assertRaises(TypeError):
      spec.tflops_for_batch(valid_tokens=16)  # type: ignore[call-arg]

  def test_flops_spec_protocols_and_from_like(self):
    @dataclasses.dataclass(frozen=True)
    class _ExternalSpec:
      fwd_bwd_tflops_per_token: float
      fwd_only_tflops_per_token: float
      attn_fwd_tflops_per_token_sq: float = 0.0
      local_attn_fwd_tflops_per_token_sq: float = 0.0
      sliding_window_size: int | None = None

    class _ExternalTrainer:

      def flops_spec(self) -> _ExternalSpec:
        return _ExternalSpec(1.2, 0.4, 0.01, 0.02, 128)

    ext = _ExternalSpec(1.2, 0.4, 0.01, 0.02, 128)
    self.assertIsInstance(ext, flops_spec.ModelFlopsSpecLike)
    self.assertIsInstance(_ExternalTrainer(), flops_spec.SupportsFlopsSpec)
    self.assertNotIsInstance(object(), flops_spec.ModelFlopsSpecLike)
    self.assertNotIsInstance(object(), flops_spec.SupportsFlopsSpec)

    converted = flops_spec.ModelFlopsSpec.from_like(ext)
    self.assertEqual(
        converted, flops_spec.ModelFlopsSpec(1.2, 0.4, 0.01, 0.02, 128)
    )
    self.assertIs(flops_spec.ModelFlopsSpec.from_like(converted), converted)
    with self.assertRaises(ValueError):
      flops_spec.ModelFlopsSpec.from_like(_ExternalSpec(-1.0, 0.4))

  def test_estimate_model_flops_sliding_window_attention_variants(self):
    class _CfgModel(nnx.Module):

      def __init__(self, cfg, layers=()):
        self.config = cfg
        self.layers = layers
        self.w = nnx.Param(jnp.zeros((1000,)))

    g_per, l_per = 2.0 * 4 * 32 / 1e12, 2.0 * 4 * 16 / 1e12
    # Gemma 4: `layer.attn.attn_type` split + distinct `global_key_size`.
    g4_cfg = gemma4_config.ModelConfig(
        num_layers=12,
        num_embed=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_kv_heads=2,
        global_key_size=32,
        sliding_window_size=512,
    )
    g4_layers = tuple(
        types.SimpleNamespace(attn=types.SimpleNamespace(attn_type=t))
        for t in (
            (gemma4_config.AttentionType.LOCAL_SLIDING,) * 5
            + (gemma4_config.AttentionType.GLOBAL,)
        )
        * 2
    )
    g4 = system_metrics_calculator.estimate_model_flops(
        _CfgModel(g4_cfg, layers=g4_layers)
    )
    self.assertAlmostEqual(
        g4.attn_fwd_tflops_per_token_sq, 2.0 * g_per, places=15
    )
    self.assertAlmostEqual(
        g4.local_attn_fwd_tflops_per_token_sq, 10.0 * l_per, places=15
    )
    self.assertEqual(g4.sliding_window_size, 512)
    eff_long = 2.0 * 512.0 - (512.0 * 512.0) / 4096.0
    self.assertAlmostEqual(
        g4.tflops_for_batch(valid_tokens=4096, num_sequences=1, fwd_only=True),
        4096.0 * (2e-9 + 2.0 * 4096.0 * g_per + 10.0 * eff_long * l_per),
        places=12,
    )
    # Verify 3x attention factor in `fwd_bwd` with sliding window.
    self.assertAlmostEqual(
        g4.tflops_for_batch(valid_tokens=4096, num_sequences=1, fwd_only=False),
        4096.0
        * (6e-9 + 3.0 * (2.0 * 4096.0 * g_per + 10.0 * eff_long * l_per)),
        places=12,
    )
    self.assertAlmostEqual(
        g4.tflops_for_batch(valid_tokens=256, num_sequences=1, fwd_only=True),
        256.0 * (2e-9 + (2.0 * g_per + 10.0 * l_per) * 256.0),
        places=12,
    )

    uncapped = system_metrics_calculator.ModelFlopsSpec(
        0.0, 0.0, local_attn_fwd_tflops_per_token_sq=1e-6
    )
    self.assertAlmostEqual(
        uncapped.tflops_for_batch(
            valid_tokens=100, num_sequences=2, fwd_only=True
        ),
        5e-3,
        places=12,
    )
    # Sliding-window config without `layer.attn.attn_type` must fail fast.
    layerless_sw_cfg = gemma4_config.ModelConfig(
        num_layers=6,
        num_embed=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_kv_heads=2,
        global_key_size=16,
        sliding_window_size=512,
    )
    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(
          _CfgModel(layerless_sw_cfg)
      )

  @parameterized.named_parameters(
      (
          'layer_types_empty',
          dict(layer_types=()),
          (),
      ),
      (
          'layer_types_len_mismatch',
          dict(layer_types=('full_attention',)),
          (),
      ),
      (
          'linear_heads_zero',
          dict(
              layer_types=('full_attention', 'linear_attention'),
              linear_num_value_heads=0,
              linear_key_head_dim=8,
              linear_value_head_dim=8,
          ),
          (),
      ),
      (
          'linear_paired_neg',
          dict(
              layer_types=('full_attention', 'linear_attention'),
              linear_num_value_heads=-2,
              linear_key_head_dim=-8,
              linear_value_head_dim=8,
          ),
          (),
      ),
      (
          'linear_bool_dim',
          dict(
              layer_types=('full_attention', 'linear_attention'),
              linear_num_value_heads=True,
              linear_key_head_dim=8,
              linear_value_head_dim=8,
          ),
          (),
      ),
      (
          'layer_attn_len_mismatch',
          dict(sliding_window_size=16),
          (gemma4_config.AttentionType.LOCAL_SLIDING,),
      ),
      (
          'layer_attn_unknown',
          dict(sliding_window_size=16),
          ('global', 'chunked'),
      ),
      (
          'local_without_window',
          dict(),
          ('global', 'local_sliding'),
      ),
      (
          'zero_sliding_window',
          dict(sliding_window_size=0),
          ('global', 'local_sliding'),
      ),
      (
          'bool_sliding_window',
          dict(sliding_window_size=True),
          ('global', 'local_sliding'),
      ),
      (
          'zero_global_key_size',
          dict(global_key_size=0),
          (),
      ),
      (
          'neg_global_key_size',
          dict(global_key_size=-4),
          (),
      ),
  )
  def test_estimate_model_flops_rejects_malformed_attention_config(
      self, cfg_overrides, attn_types
  ):
    class _AttnLayer(nnx.Module):

      def __init__(self, attn_type):
        self.attn = types.SimpleNamespace(attn_type=attn_type)

    class _BadAttnModule(nnx.Module):

      def __init__(self):
        self.config = types.SimpleNamespace(
            num_layers=2, num_heads=2, head_dim=8, **cfg_overrides
        )
        self.layers = tuple(_AttnLayer(t) for t in attn_types)
        self.w = nnx.Param(jnp.zeros((16,)))

    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(_BadAttnModule())

  @parameterized.named_parameters(
      ('bool_num_layers', True, 2, 8),
      ('zero_num_layers', 0, 2, 8),
      ('zero_num_heads', 2, 0, 8),
      ('neg_head_dim', 2, 2, -1),
  )
  def test_estimate_model_flops_rejects_invalid_tunix_config(
      self, num_layers, num_heads, head_dim
  ):
    class _BadCfgModule(nnx.Module):

      def __init__(self):
        self.config = types.SimpleNamespace(
            num_layers=num_layers, num_heads=num_heads, head_dim=head_dim
        )
        self.w = nnx.Param(jnp.zeros((4,)))

    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(_BadCfgModule())

  @parameterized.named_parameters(
      ('none_k', None),
      ('zero_k', 0),
      ('neg_k', -1),
      ('gt_experts', 9),
      ('bool_k', True),
  )
  def test_estimate_model_flops_rejects_invalid_moe_top_k(self, top_k):
    class _BadMoeModule(nnx.Module):

      def __init__(self):
        self.config = qwen3_model.ModelConfig(
            num_layers=2,
            vocab_size=16,
            embed_dim=8,
            hidden_dim=16,
            num_heads=2,
            head_dim=8,
            num_kv_heads=2,
            rope_theta=10_000,
            norm_eps=1e-6,
            num_experts=8,
            num_experts_per_tok=top_k,  # type: ignore[arg-type]
        )
        self.gate_proj = nnx.Param(jnp.zeros((8, 4, 4)))

    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(_BadMoeModule())

  @parameterized.named_parameters(
      ('zero_experts', 0),
      ('neg_experts', -1),
      ('bool_experts', True),
      ('float_experts', 2.5),
  )
  def test_estimate_model_flops_rejects_invalid_num_experts(self, num_experts):
    class _BadExpertsModule(nnx.Module):

      def __init__(self):
        self.config = types.SimpleNamespace(
            num_layers=2,
            num_heads=2,
            head_dim=8,
            num_experts=num_experts,
            num_experts_per_tok=1,
        )
        self.w = nnx.Param(jnp.zeros((16,)))

    with self.assertRaises(ValueError):
      system_metrics_calculator.estimate_model_flops(_BadExpertsModule())

  @parameterized.named_parameters(
      ('neg_coeff', dict(fwd_bwd_tflops_per_token=-1.0), ValueError),
      ('nan_coeff', dict(fwd_bwd_tflops_per_token=math.nan), ValueError),
      ('inf_coeff', dict(fwd_bwd_tflops_per_token=math.inf), ValueError),
      ('zero_window', dict(sliding_window_size=0), ValueError),
      ('neg_window', dict(sliding_window_size=-1), ValueError),
      ('bool_window', dict(sliding_window_size=True), TypeError),
      ('float_window', dict(sliding_window_size=1.5), TypeError),
  )
  def test_model_flops_spec_validation(self, overrides, exc_type):
    kwargs = dict(fwd_bwd_tflops_per_token=0.0, fwd_only_tflops_per_token=0.0)
    kwargs.update(overrides)
    with self.assertRaises(exc_type):
      system_metrics_calculator.ModelFlopsSpec(**kwargs)  # type: ignore[arg-type]

  @parameterized.named_parameters(
      ('zero_nseq', 16, 0, ValueError),
      ('neg_nseq', 16, -2, ValueError),
      ('bool_nseq', 16, True, TypeError),
      ('float_nseq', 16, 1.5, TypeError),
      ('neg_tokens', -1, 1, ValueError),
      ('bool_tokens', True, 1, TypeError),
      ('float_tokens', 1.5, 1, TypeError),
  )
  def test_tflops_for_batch_validation(
      self, valid_tokens, num_sequences, exc_type
  ):
    spec = system_metrics_calculator.ModelFlopsSpec(1.0, 0.5)
    with self.assertRaises(exc_type):
      spec.tflops_for_batch(
          valid_tokens=valid_tokens,  # type: ignore[arg-type]
          num_sequences=num_sequences,  # type: ignore[arg-type]
      )


if __name__ == '__main__':
  absltest.main()
