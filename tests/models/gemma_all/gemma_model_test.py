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

"""Tests for the Gemma 2 sliding window attention."""

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.generate import utils
from tunix.models.gemma import model as gemma_model

_LOCAL = gemma_model.AttentionType.LOCAL_SLIDING
_GLOBAL = gemma_model.AttentionType.GLOBAL
_VOCAB_SIZE = 64
_WINDOW = 8


def _create_model(
    attention_types: tuple[gemma_model.AttentionType, ...],
) -> gemma_model.Gemma:
  config = gemma_model.ModelConfig(
      num_layers=len(attention_types),
      num_embed=_VOCAB_SIZE,
      embed_dim=32,
      hidden_dim=64,
      num_heads=4,
      head_dim=8,
      num_kv_heads=2,
      final_logit_softcap=30.0,
      attention_types=attention_types,
      use_post_attn_norm=True,
      use_post_ffw_norm=True,
      attn_logits_soft_cap=50.0,
      sliding_window_size=_WINDOW,
  )
  model = gemma_model.Gemma(config, rngs=nnx.Rngs(0))
  # MLP kernels are zero-initialized; randomize every weight so that each layer
  # contributes to the logits.
  graphdef, state = nnx.split(model)
  leaves, treedef = jax.tree.flatten(state)
  keys = jax.random.split(jax.random.key(0), len(leaves))
  leaves = [
      0.3 * jax.random.normal(key, leaf.shape, jnp.float32)
      for key, leaf in zip(keys, leaves)
  ]
  return nnx.merge(graphdef, jax.tree.unflatten(treedef, leaves))


def _random_tokens(length: int) -> np.ndarray:
  return np.random.default_rng(0).integers(1, _VOCAB_SIZE, size=(1, length))


def _left_pad(tokens: np.ndarray, num_pads: int) -> jax.Array:
  return jnp.pad(jnp.asarray(tokens), ((0, 0), (num_pads, 0)))


def _forward(model: gemma_model.Gemma, tokens: jax.Array) -> np.ndarray:
  input_mask = tokens != 0
  logits, _ = model(
      tokens,
      utils.build_positions_from_mask(input_mask),
      None,
      utils.make_causal_attn_mask(input_mask, tokens.shape[-1]),
  )
  return np.asarray(logits)


class GemmaSlidingWindowTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('pads_fewer_than_window', 24, _WINDOW // 2),
      ('pads_equal_window', 24, _WINDOW),
      ('pads_more_than_window', 24, 3 * _WINDOW),
      ('prompt_shorter_than_window', _WINDOW // 2, 2 * _WINDOW),
  )
  def test_left_padding_does_not_change_logits(self, length, num_pads):
    model = _create_model((_LOCAL, _GLOBAL))
    tokens = _random_tokens(length)

    expected = _forward(model, jnp.asarray(tokens))
    padded = _forward(model, _left_pad(tokens, num_pads))

    np.testing.assert_allclose(padded[:, num_pads:], expected, atol=1e-4)

  @parameterized.named_parameters(
      ('no_padding', 0),
      ('pads_fewer_than_window', _WINDOW // 2),
      ('pads_more_than_window', 2 * _WINDOW),
  )
  def test_cached_decode_matches_unpadded_forward(self, num_pads):
    model = _create_model((_LOCAL, _GLOBAL))
    prompt_len, num_steps = 12, 6
    tokens = _random_tokens(prompt_len + num_steps)
    expected = _forward(model, jnp.asarray(tokens))

    padded = _left_pad(tokens, num_pads)
    input_mask = padded != 0
    positions = utils.build_positions_from_mask(input_mask)
    prefill_len = num_pads + prompt_len
    cache_size = padded.shape[-1] + 2
    pad_mask = jnp.arange(cache_size)[None, :] < num_pads

    logits, cache = model(
        padded[:, :prefill_len],
        positions[:, :prefill_len],
        model.init_cache(1, cache_size, jnp.float32),
        utils.make_causal_attn_mask(input_mask[:, :prefill_len], cache_size),
    )
    outputs = [logits[:, num_pads:]]
    for step in range(prefill_len, padded.shape[-1]):
      logits, cache = model(
          padded[:, step : step + 1],
          positions[:, step : step + 1],
          cache,
          utils.compute_attention_masks(step, cache_size, pad_mask),
      )
      outputs.append(logits)

    np.testing.assert_allclose(
        jnp.concatenate(outputs, axis=1), expected, atol=1e-4
    )

  @parameterized.named_parameters(
      ('no_padding', 0),
      ('pads_fewer_than_window', _WINDOW // 2),
      ('pads_more_than_window', 2 * _WINDOW),
  )
  def test_local_layer_attends_to_exactly_the_window(self, num_pads):
    model = _create_model((_LOCAL,))
    length = 3 * _WINDOW
    tokens = _random_tokens(length)
    baseline = _forward(model, _left_pad(tokens, num_pads))[0, -1]

    affects_last_token = []
    for i in range(length):
      perturbed = tokens.copy()
      perturbed[0, i] = perturbed[0, i] % (_VOCAB_SIZE - 1) + 1
      logits = _forward(model, _left_pad(perturbed, num_pads))[0, -1]
      affects_last_token.append(bool(np.abs(logits - baseline).max() > 1e-5))

    self.assertEqual(
        affects_last_token, [False] * (length - _WINDOW) + [True] * _WINDOW
    )


if __name__ == '__main__':
  absltest.main()
