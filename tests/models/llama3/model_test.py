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

"""Llama3 RoPE tests."""

import dataclasses
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax.numpy as jnp
import numpy as np
from tunix.models.llama3 import model as llama3_model


def _reference_inv_freq(
    head_dim, theta, factor=None, low=1.0, high=4.0, original=8192
):
  """Per-frequency loop from the Llama 3.1 reference implementation."""
  inv_freq = [1.0 / theta ** (i / head_dim) for i in range(0, head_dim, 2)]
  if factor is None:
    return np.asarray(inv_freq)
  low_freq_wavelen = original / low
  high_freq_wavelen = original / high
  out = []
  for freq in inv_freq:
    wavelen = 2 * math.pi / freq
    if wavelen < high_freq_wavelen:
      out.append(freq)
    elif wavelen > low_freq_wavelen:
      out.append(freq / factor)
    else:
      smooth = (original / wavelen - low) / (high - low)
      out.append((1 - smooth) * freq / factor + smooth * freq)
  return np.asarray(out)


def _reference_rope(x, positions, inv_freq):
  angles = positions[..., None, None] * inv_freq  # [B, L, 1, H/2]
  half = x.shape[-1] // 2
  first, second = x[..., :half], x[..., half:]
  return np.concatenate(
      [
          first * np.cos(angles) - second * np.sin(angles),
          second * np.cos(angles) + first * np.sin(angles),
      ],
      axis=-1,
  )


class Llama3RopeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name="llama3", factor=None),
      dict(testcase_name="llama3p1", factor=8.0),
      dict(testcase_name="llama3p2", factor=32.0),
  )
  def test_apply_rope_matches_reference(self, factor):
    head_dim, theta = 64, 500_000
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 6, 2, head_dim)).astype(np.float32)
    positions = np.array([[0, 1, 17, 900, 4000, 9000]], dtype=np.float32)
    expected = _reference_rope(
        x, positions, _reference_inv_freq(head_dim, theta, factor)
    )
    out = llama3_model.apply_rope(
        jnp.asarray(x),
        jnp.asarray(positions),
        head_dim=head_dim,
        rope_theta=theta,
        scaling_factor=factor,
    )
    np.testing.assert_allclose(np.asarray(out), expected, atol=2e-3)

  def test_attention_uses_config_rope_parameters(self):
    config = llama3_model.ModelConfig(
        num_layers=1,
        vocab_size=32,
        embed_dim=16,
        hidden_dim=32,
        num_heads=2,
        head_dim=8,
        num_kv_heads=1,
        rope_theta=500_000,
        norm_eps=1e-5,
        rope_scaling_factor=32.0,
    )
    attn = llama3_model.Attention(config, rngs=nnx.Rngs(0))
    x = jnp.ones((1, 3, 16), dtype=jnp.float32)
    pos = jnp.arange(3)[None]
    with mock.patch.object(
        llama3_model, "apply_rope", wraps=llama3_model.apply_rope
    ) as rope:
      attn(x, pos, None, jnp.tril(jnp.ones((1, 3, 3), dtype=bool)))
    self.assertEqual(rope.call_count, 2)
    for call in rope.call_args_list:
      self.assertEqual(call.kwargs["rope_theta"], 500_000)
      self.assertEqual(call.kwargs["scaling_factor"], 32.0)

  def test_presets_carry_rope_scaling(self):
    cfg = llama3_model.ModelConfig
    self.assertIsNone(cfg.llama3_70b().rope_scaling_factor)
    self.assertEqual(cfg.llama3p1_8b().rope_scaling_factor, 8.0)
    self.assertEqual(cfg.llama3p1_70b().rope_scaling_factor, 8.0)
    self.assertEqual(cfg.llama3p1_405b().rope_scaling_factor, 8.0)
    self.assertEqual(cfg.llama3p2_1b().rope_scaling_factor, 32.0)
    self.assertEqual(cfg.llama3p2_3b().rope_scaling_factor, 32.0)

  @parameterized.parameters(
      dict(rope_scaling_factor=0.0),
      dict(rope_scaling_factor=8.0, rope_low_freq_factor=0.0),
      dict(rope_scaling_factor=8.0, rope_high_freq_factor=-1.0),
      dict(
          rope_scaling_factor=8.0,
          rope_low_freq_factor=4.0,
          rope_high_freq_factor=4.0,
      ),
  )
  def test_invalid_rope_scaling_raises(self, **rope_kwargs):
    with self.assertRaises(ValueError):
      dataclasses.replace(
          llama3_model.ModelConfig.llama3p1_8b(), **rope_kwargs
      )

  def test_rope_factors_ignored_without_scaling(self):
    cfg = dataclasses.replace(
        llama3_model.ModelConfig.llama3_70b(),
        rope_low_freq_factor=4.0,
        rope_high_freq_factor=4.0,
    )
    self.assertIsNone(cfg.rope_scaling_factor)


if __name__ == "__main__":
  absltest.main()
