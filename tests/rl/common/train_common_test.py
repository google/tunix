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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.models.gemma import model as gemma_model
from tunix.models.gemma3 import model as gemma3_model
from tunix.models.llama3 import model as llama3_model
from tunix.models.qwen2 import model as qwen2_model
from tunix.rl.common import sharded_logps_head
from tunix.rl.common import train_common as common
from tunix.sft import utils
from tunix.tests import test_common as tc

jax.config.update("jax_threefry_partitionable", False)
jax.config.update("jax_default_matmul_precision", "highest")

_VOCAB_SIZE = 32


def _create_tiny_model(family: str) -> nnx.Module:
  """Creates a two-layer model of a real model family with random weights."""
  dims = dict(
      num_layers=2,
      embed_dim=32,
      hidden_dim=64,
      num_heads=4,
      head_dim=8,
      num_kv_heads=2,
  )
  rngs = nnx.Rngs(0)
  match family:
    case "llama3":
      config = llama3_model.ModelConfig(
          vocab_size=_VOCAB_SIZE, rope_theta=10_000, norm_eps=1e-6, **dims
      )
      model = llama3_model.Llama3(config, rngs=rngs)
    case "qwen2":
      config = qwen2_model.ModelConfig(
          vocab_size=_VOCAB_SIZE, rope_theta=10_000, norm_eps=1e-6, **dims
      )
      model = qwen2_model.Qwen2(config, rngs=rngs)
    case "gemma":
      config = gemma_model.ModelConfig(
          num_embed=_VOCAB_SIZE,
          final_logit_softcap=None,
          use_post_attn_norm=False,
          use_post_ffw_norm=False,
          attention_types=(gemma_model.AttentionType.GLOBAL,) * 2,
          **dims,
      )
      model = gemma_model.Gemma(config, rngs=rngs)
    case "gemma3":
      config = gemma3_model.ModelConfig(
          num_embed=_VOCAB_SIZE,
          sliding_window_size=64,
          local_base_frequency=10_000,
          global_base_frequency=1_000_000,
          **dims,
      )
      model = gemma3_model.Gemma3(config, rngs=rngs)
    case _:
      raise ValueError(f"Unknown model family: {family}")

  # Some kernels are zero-initialized, which would hide attention differences.
  graphdef, state = nnx.split(model)
  leaves, treedef = jax.tree.flatten(state)
  keys = jax.random.split(jax.random.key(0), len(leaves))
  leaves = [
      0.3 * jax.random.normal(key, leaf.shape, jnp.float32)
      for key, leaf in zip(keys, leaves)
  ]
  return nnx.merge(graphdef, jax.tree.unflatten(treedef, leaves))


def _pack(sequences: list[np.ndarray], row_len: int) -> dict[str, jax.Array]:
  """Packs `sequences` into one end-padded row of `row_len` tokens."""
  num_pads = row_len - sum(len(seq) for seq in sequences)
  pads = np.zeros(num_pads, np.int32)
  ids = [np.full(len(seq), i + 1) for i, seq in enumerate(sequences)]
  positions = [np.arange(len(seq)) for seq in sequences]
  return dict(
      prompt_tokens=jnp.zeros((1, 0), jnp.int32),
      completion_tokens=jnp.asarray(np.concatenate([*sequences, pads]))[None],
      segment_ids=jnp.asarray(np.concatenate([*ids, pads]))[None],
      segment_positions=jnp.asarray(np.concatenate([*positions, pads]))[None],
  )


def _random_sequences() -> list[np.ndarray]:
  rng = np.random.default_rng(0)
  return [
      rng.integers(1, _VOCAB_SIZE, size=length, dtype=np.int32)
      for length in (5, 9, 7)
  ]


def _compute_loss(*args, **kwargs):
  out = getattr(common, "aggregate_loss")(*args, **kwargs)
  return out.compute()


class CommonTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          "kl",
          "kl",
          np.array([
              [
                  [0.38486493, 0.7469206, 0.3495195, 0.5621129],
                  [-0.4474684, -0.13095665, 0.46064317, -0.19887352],
              ],
              [
                  [0.43108296, 0.53564644, -0.25296474, 0.44137287],
                  [-0.06834459, -0.12115264, -0.61533415, 0.15468943],
              ],
          ]),
      ),
      (
          "mse_kl",
          "mse_kl",
          np.array([
              [
                  [0.07406051, 0.27894518, 0.06108194, 0.15798548],
                  [0.10011399, 0.00857482, 0.10609607, 0.01977534],
              ],
              [
                  [0.09291626, 0.14345856, 0.03199558, 0.09740501],
                  [0.00233549, 0.00733898, 0.18931806, 0.01196441],
              ],
          ]),
      ),
      (
          "low_var_kl",
          "low_var_kl",
          np.array([
              [
                  [0.0654075, 0.220744, 0.0545462, 0.1321163],
                  [0.1168784, 0.0089617, 0.0915209, 0.0211542],
              ],
              [
                  [0.080888, 0.1209372, 0.0348731, 0.0845257],
                  [0.0023897, 0.0076445, 0.2349406, 0.0113707],
              ],
          ]),
      ),
  )
  def test_compute_kl_divergence(self, method, expected_value):
    rng = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(rng)
    per_token_logps = jax.random.uniform(k1, shape=(2, 2, 4))
    ref_per_token_logps = jax.random.uniform(k2, shape=(2, 2, 4))
    kl_divergence = common.compute_kl_divergence(
        per_token_logps, ref_per_token_logps, method=method
    )
    np.testing.assert_allclose(
        kl_divergence, expected_value, atol=1e-5, rtol=1e-2
    )

  def test_selective_log_softmax(self):
    rng = jax.random.PRNGKey(0)
    logits = jax.random.uniform(rng, shape=(2, 4, 8))
    input_ids = jax.random.randint(rng, shape=(2, 4), minval=0, maxval=8)
    per_token_logps = common.selective_log_softmax(logits, input_ids)
    jitted_per_token_logps = jax.jit(common.selective_log_softmax)(
        logits, input_ids
    )
    expected_value = jnp.array([
        [-2.242679, -2.2733693, -2.1024966, -1.9994389],
        [-2.0603075, -2.4863663, -1.9176172, -2.0206313],
    ])
    np.testing.assert_allclose(
        per_token_logps, expected_value, rtol=1e-04, atol=1e-04
    )
    np.testing.assert_allclose(
        per_token_logps, jitted_per_token_logps, rtol=1e-05, atol=1e-05
    )

  def test_get_per_token_logps(self):
    rng = jax.random.PRNGKey(0)
    model = tc.ToyTransformer(config=tc.ModelConfig(), rngs=nnx.Rngs(0))
    input_tokens = jax.random.randint(rng, shape=(2, 4), minval=0, maxval=8)
    positions = jnp.ones((2, 4))
    attn_mask = common.make_causal_attn_mask(positions)
    per_token_logps = common.get_per_token_logps(
        model, input_tokens, positions, attn_mask, logits_to_keep=2
    )
    np.testing.assert_allclose(
        per_token_logps,
        np.array([[-5.7448483, -5.937829], [-4.222273, -4.41953]]),
        rtol=1e-02,
        atol=1e-03,
    )

  def test_process_ids_raises_value_error(self):
    prompt_tokens = jnp.array([[1, 2], [3, 4]])
    completion_tokens = jnp.array([[5, 6], [7, 8]])
    segment_ids = jnp.array([[1, 1, 2, 2], [1, 1, 2, 2]])
    with self.assertRaisesRegex(
        ValueError,
        "segment_positions must be explicitly provided for packed sequences.",
    ):
      common.process_ids(
          prompt_tokens,
          completion_tokens,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=None,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="normal",
          prompt_tokens=np.array([[1, 2, 3, 4], [0, 0, 1, 2], [0, 1, 2, 3]]),
          completion_tokens=np.array(
              [[10, 11, -1, 12], [10, 11, 12, 13], [10, 11, 12, -1]]
          ),
          segment_ids=None,
          segment_positions=None,
          expected_logps=np.array([
              [-5.876301, -8.700251, -5.046069, -5.788748],
              [-6.071025, -7.5328417, -5.9712567, -4.653783],
              [-6.039485, -8.264197, -6.2771187, -4.767109],
          ]),
      ),
      dict(
          testcase_name="seq-packed-single-item",
          prompt_tokens=np.zeros((3, 0), dtype=np.int32),
          completion_tokens=np.array([
              [1, 2, 3, 4, 10, 11, -1, 12],
              [0, 0, 1, 2, 10, 11, 12, 13],
              [0, 1, 2, 3, 10, 11, 12, -1],
          ]),
          segment_ids=np.ones((3, 8), dtype=np.int32),
          segment_positions=np.tile(np.arange(8), (3, 1)),
          expected_logps=np.array([
              [
                  0.0,
                  -7.3199797,
                  -6.8320303,
                  -5.6091313,
                  -5.876301,
                  -8.700251,
                  -5.0460696,
                  -5.788748,
              ],
              [
                  0.0,
                  -6.4536085,
                  -5.5156517,
                  -7.103587,
                  -6.0710244,
                  -7.5328417,
                  -5.971257,
                  -4.653783,
              ],
              [
                  0.0,
                  -5.789238,
                  -7.7057056,
                  -6.7916627,
                  -6.0394855,
                  -8.264197,
                  -6.2771187,
                  -4.7671094,
              ],
          ]),
      ),
      dict(
          testcase_name="seq-packed-multi-item",
          prompt_tokens=np.zeros((2, 0), dtype=np.int32),
          completion_tokens=np.array([
              [1, 2, 3, 4, 10, 11, -1, 12, 0, 0, 1, 2, 10, 11, 12, 13],
              [0, 1, 2, 3, 10, 11, 12, -1, 0, 0, 0, 0, 0, 0, 0, 0],
          ]),
          segment_ids=np.array([
              [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
              [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
          ]),
          segment_positions=np.array([
              [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],
              [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],
          ]),
          # NOTE: Expected logprobs diverge from single-item values because
          # floating-point reductions in XLA compound differently when changing
          # batch size from 3 to 2 and sequence length from 8 to 16.
          expected_logps=np.array([
              [
                  0.0,
                  -7.255163,
                  -6.413455,
                  -5.682157,
                  -5.83097,
                  -8.132578,
                  -4.8891325,
                  -5.7902822,
                  -6.452383,
                  -6.524351,
                  -5.778284,
                  -7.255163,
                  -6.245493,
                  -8.132578,
                  -6.025977,
                  -4.6675467,
              ],
              [
                  0.0,
                  -4.070095,
                  -7.792082,
                  -6.3780885,
                  -6.312748,
                  -6.536421,
                  -6.0986547,
                  -5.62961,
                  -5.558264,
                  -6.595858,
                  -6.595858,
                  -6.595858,
                  -6.595858,
                  -6.595858,
                  -6.595858,
                  -6.595858,
              ],
          ]),
      ),
  )
  def test_compute_per_token_logps(
      self,
      prompt_tokens,
      completion_tokens,
      segment_ids,
      segment_positions,
      expected_logps,
  ):
    model = tc.ToyTransformer(config=tc.ModelConfig(), rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(model)

    per_token_logps = common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens,
        completion_tokens,
        pad_id=0,
        eos_id=-1,
        return_entropy=False,
        segment_ids=segment_ids,
        segment_positions=segment_positions,
    )

    np.testing.assert_allclose(
        per_token_logps, expected_logps, atol=1e-4, rtol=1e-4
    )

    _, entropy = common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens,
        completion_tokens,
        pad_id=0,
        eos_id=-1,
        return_entropy=True,
        segment_ids=segment_ids,
        segment_positions=segment_positions,
    )
    np.testing.assert_equal(entropy.shape, expected_logps.shape)

  @parameterized.named_parameters(
      dict(
          testcase_name="normal",
          prompt_tokens=np.array([[1, 2, 3, 4], [0, 0, 1, 2], [0, 1, 2, 3]]),
          completion_tokens=np.array(
              [[10, 11, -1, 12], [10, 11, 12, 13], [10, 11, 12, -1]]
          ),
          segment_ids=None,
          segment_positions=None,
          temperature=1.0,
      ),
      dict(
          testcase_name="seq-packed-single-item",
          prompt_tokens=np.zeros((3, 0), dtype=np.int32),
          completion_tokens=np.array([
              [1, 2, 3, 4, 10, 11, -1, 12],
              [0, 0, 1, 2, 10, 11, 12, 13],
              [0, 1, 2, 3, 10, 11, 12, -1],
          ]),
          segment_ids=np.ones((3, 8), dtype=np.int32),
          segment_positions=np.tile(np.arange(8), (3, 1)),
          temperature=0.7,
      ),
      dict(
          testcase_name="seq-packed-multi-item",
          prompt_tokens=np.zeros((2, 0), dtype=np.int32),
          completion_tokens=np.array([
              [1, 2, 3, 4, 10, 11, -1, 12, 0, 0, 1, 2, 10, 11, 12, 13],
              [0, 1, 2, 3, 10, 11, 12, -1, 0, 0, 0, 0, 0, 0, 0, 0],
          ]),
          segment_ids=np.array([
              [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
              [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
          ]),
          segment_positions=np.array([
              [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],
              [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],
          ]),
          temperature=1.5,
      ),
  )
  def test_chunked_compute_per_token_logps(
      self,
      prompt_tokens,
      completion_tokens,
      segment_ids,
      segment_positions,
      temperature,
  ):
    model = tc.ToyTransformer(config=tc.ModelConfig(), rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(model)

    for return_entropy in [True, False]:
      res = common.compute_per_token_logps(
          graphdef,
          state,
          prompt_tokens,
          completion_tokens,
          pad_id=0,
          eos_id=-1,
          return_entropy=return_entropy,
          segment_ids=segment_ids,
          segment_positions=segment_positions,
          temperature=temperature,
          chunk_size=0,
      )
      if return_entropy:
        expected_logps, expected_entropy = res
      else:
        expected_logps = res

      for chunk_size in [2, 4, 8, 16]:
        chunked_res = common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens,
            completion_tokens,
            pad_id=0,
            eos_id=-1,
            return_entropy=return_entropy,
            segment_ids=segment_ids,
            segment_positions=segment_positions,
            temperature=temperature,
            chunk_size=chunk_size,
        )
        if return_entropy:
          chunked_logps, chunked_entropy = chunked_res
        else:
          chunked_logps = chunked_res

        np.testing.assert_allclose(
            chunked_logps, expected_logps, atol=1e-5, rtol=1e-5
        )
        if return_entropy:
          # NB: skip first one since it's a padded value.
          np.testing.assert_allclose(
              chunked_entropy[..., 1:],
              expected_entropy[..., 1:],
              atol=1e-5,
              rtol=1e-5,
          )

  def test_compute_per_token_logps_sharded_head_hook(self):
    model = tc.ToyTransformer(config=tc.ModelConfig(), rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(model)
    tokens = jnp.array(
        [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 0, 0, 0, 0]],
        dtype=jnp.int32,
    )
    segment_ids = jnp.array(
        [[1, 1, 1, 1, 2, 2, 2, 2], [1, 1, 1, 1, 0, 0, 0, 0]],
        dtype=jnp.int32,
    )
    segment_positions = jnp.array(
        [[0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 3, 0, 1, 2, 3]],
        dtype=jnp.int32,
    )
    # Packed rows consult the sharded head and fall back cleanly when no mesh
    # is active.
    with mock.patch.object(
        sharded_logps_head,
        "maybe_compute_sharded_chunked_logps",
        wraps=sharded_logps_head.maybe_compute_sharded_chunked_logps,
        autospec=True,
    ) as sharded_fn:
      out = common.compute_per_token_logps(
          graphdef,
          state,
          jnp.zeros((2, 0), dtype=jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=segment_positions,
          chunk_size=4,
      )
    sharded_fn.assert_called_once()
    self.assertEqual(out.shape, (2, 8))

    # Unpacked rows skip the sharded head entirely.
    with mock.patch.object(
        sharded_logps_head,
        "maybe_compute_sharded_chunked_logps",
        autospec=True,
    ) as sharded_fn:
      unpacked = common.compute_per_token_logps(
          graphdef,
          state,
          tokens[:, :4],
          tokens[:, 4:],
          pad_id=0,
          eos_id=-1,
          chunk_size=4,
      )
    sharded_fn.assert_not_called()
    self.assertEqual(unpacked.shape, (2, 4))

  def test_np_make_completion_mask(self):
    completion_ids = np.array(
        [
            [1, 2, 3, 4],
            [1, 2, 3, 0],
            [1, 2, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    np_completion_mask = common.np_make_completion_mask(completion_ids)
    expected_value = np.array([
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 0],
        [1, 1, 0, 0],
    ])
    np.testing.assert_allclose(np_completion_mask, expected_value)

  def test_make_completion_mask(self):
    completion_ids = jnp.array(
        [
            [1, 2, 3, 4],
            [1, 2, 3, 0],
            [1, 2, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    completion_mask = common.make_completion_mask(completion_ids)
    expected_value = np.array([
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 0],
        [1, 1, 0, 0],
    ])
    np.testing.assert_allclose(completion_mask, expected_value)

  def test_pad_to_length(self):
    x = jnp.ones((2, 4))
    padded_x = common.pad_to_length(x, target_length=5)
    self.assertEqual(padded_x.shape, (5, 4))
    self.assertEqual(jnp.sum(padded_x), 8)
    padded_x = common.pad_to_length(x, target_length=5, axis=-1)
    self.assertEqual(padded_x.shape, (2, 5))
    self.assertEqual(jnp.sum(padded_x), 8)
    padded_x = common.pad_to_length(x, target_length=5, pad_value=1, axis=-1)
    self.assertEqual(padded_x.shape, (2, 5))
    self.assertEqual(jnp.sum(padded_x), 10)
    padded_x = common.pad_to_length(x, target_length=3, axis=-1)
    np.testing.assert_array_equal(padded_x, x)
    padded_x = common.pad_to_length(x, target_length=5, left=True, axis=-1)
    np.testing.assert_array_equal(
        padded_x, jnp.array([[0, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="token_mean",
          loss_agg_mode="token-mean",
          per_token_loss_list=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
          completion_mask_list=[[1, 1, 0], [1, 1, 1]],
          kwargs={},
          expected_loss=(0.1 + 0.2 + 0.4 + 0.5 + 0.6) / 5.0,
      ),
      dict(
          testcase_name="sequence_mean_token_mean",
          loss_agg_mode="sequence-mean-token-mean",
          per_token_loss_list=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
          completion_mask_list=[[1, 1, 0], [1, 1, 1]],
          kwargs={},
          expected_loss=((0.1 + 0.2) / 2 + (0.4 + 0.5 + 0.6) / 3) / 2,
      ),
      dict(
          testcase_name="sequence_mean_token_scale",
          loss_agg_mode="sequence-mean-token-scale",
          per_token_loss_list=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
          completion_mask_list=[[1, 1, 0], [1, 1, 1]],
          kwargs={},
          expected_loss=((0.1 + 0.2) / 3 + (0.4 + 0.5 + 0.6) / 3) / 2,
      ),
      dict(
          testcase_name="sequence_mean_token_scale_custom",
          loss_agg_mode="sequence-mean-token-scale",
          per_token_loss_list=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
          completion_mask_list=[[1, 1, 0], [1, 1, 1]],
          kwargs={"norm": 3.14},
          expected_loss=((0.1 + 0.2) / 3.14 + (0.4 + 0.5 + 0.6) / 3.14) / 2,
      ),
      dict(
          testcase_name="sequence_mean_token_sum_norm_default",
          loss_agg_mode="sequence-mean-token-sum-norm",
          per_token_loss_list=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
          completion_mask_list=[[1, 1, 0], [1, 1, 1]],
          kwargs={},
          expected_loss=(0.1 + 0.2 + 0.4 + 0.5 + 0.6) / 2.0,
      ),
      dict(
          testcase_name="sequence_mean_token_sum_norm_custom",
          loss_agg_mode="sequence-mean-token-sum-norm",
          per_token_loss_list=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
          completion_mask_list=[[1, 1, 0], [1, 1, 1]],
          kwargs={"norm": 4.0},
          expected_loss=(0.1 + 0.2 + 0.4 + 0.5 + 0.6) / 4.0,
      ),
      dict(
          testcase_name="token_mean_zero_mask",
          loss_agg_mode="token-mean",
          per_token_loss_list=[[0.1, 0.2], [0.3, 0.4]],
          completion_mask_list=[[0, 0], [0, 0]],
          kwargs={},
          expected_loss=0.0,
      ),
      dict(
          testcase_name="sequence_mean_token_mean_zero_mask",
          loss_agg_mode="sequence-mean-token-mean",
          per_token_loss_list=[[0.1, 0.2], [0.3, 0.4]],
          completion_mask_list=[[0, 0], [0, 0]],
          kwargs={},
          expected_loss=0.0,
      ),
      dict(
          testcase_name="sequence_mean_token_sum_norm_zero_mask",
          loss_agg_mode="sequence-mean-token-sum-norm",
          per_token_loss_list=[[0.1, 0.2], [0.3, 0.4]],
          completion_mask_list=[[0, 0], [0, 0]],
          kwargs={"norm": 4.0},
          expected_loss=0.0,
      ),
      dict(
          testcase_name="seq_mean_token_sum",
          loss_agg_mode="seq-mean-token-sum",
          per_token_loss_list=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
          completion_mask_list=[[1, 1, 0], [1, 1, 1]],
          kwargs={},
          expected_loss=0.9,
      ),
      dict(
          testcase_name="seq_mean_token_sum_zero_mask",
          loss_agg_mode="seq-mean-token-sum",
          per_token_loss_list=[[0.1, 0.2], [0.3, 0.4]],
          completion_mask_list=[[0, 0], [0, 0]],
          kwargs={},
          expected_loss=0.0,
      ),
      dict(
          testcase_name="seq_mean_token_sum_partial_zero_mask",
          loss_agg_mode="seq-mean-token-sum",
          per_token_loss_list=[[0.1, 0.2], [0.3, 0.4]],
          completion_mask_list=[[1, 1], [0, 0]],
          kwargs={},
          expected_loss=0.3,
      ),
      dict(
          testcase_name="sequence_mean_token_sum_norm_partial_zero_mask",
          loss_agg_mode="sequence-mean-token-sum-norm",
          per_token_loss_list=[[0.1, 0.2], [0.3, 0.4]],
          completion_mask_list=[[1, 1], [0, 0]],
          kwargs={"norm": 4.0},
          expected_loss=(0.1 + 0.2) / 4.0,
      ),
  )
  def test_aggregate_loss_values(
      self,
      loss_agg_mode,
      per_token_loss_list,
      completion_mask_list,
      kwargs,
      expected_loss,
  ):
    per_token_loss = jnp.array(per_token_loss_list)
    completion_mask = jnp.array(completion_mask_list)
    actual_loss = _compute_loss(
        per_token_loss, completion_mask, loss_agg_mode, **kwargs
    )
    np.testing.assert_allclose(actual_loss, expected_loss, rtol=1e-6, atol=1e-6)

  @parameterized.named_parameters(
      ("token_mean", "token-mean", {}),
      ("seq_mean_token_mean", "sequence-mean-token-mean", {}),
      ("seq_mean_token_scale", "sequence-mean-token-scale", {"norm": 5.0}),
      ("seq_mean_token_sum", "seq-mean-token-sum", {}),
      ("seq_mean_token_sum_norm", "sequence-mean-token-sum-norm", {"norm": 3.0}),
  )
  def test_reduced_equals_unreduced_compute(self, loss_agg_mode, kwargs):
    # reduced_loss_agg (eager scalar) must equal aggregate_loss(...).compute()
    # (deferred WeightedMetric) for every mode, including empty rows and
    # varying lengths. This ties the two independent aggregations together so
    # they cannot silently diverge.
    per_token_loss = jnp.array([
        [0.5, 1.5, 2.5, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0, 0.0],
    ])
    completion_mask = jnp.array([
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
    ])
    reduced = common.reduced_loss_agg(
        per_token_loss, completion_mask, loss_agg_mode, **kwargs
    )
    unreduced = _compute_loss(
        per_token_loss, completion_mask, loss_agg_mode, **kwargs
    )
    np.testing.assert_allclose(reduced, unreduced, rtol=1e-6, atol=1e-6)

  def test_mean_of_means_matches_legacy_np_mean(self):
    # mean_of_means computes each WeightedMetric then averages — exactly what
    # the old pipeline did (pre-compute to scalar, then np.mean). No regression.
    metrics = [
        utils.WeightedMetric(jnp.array(6.0), jnp.array(3.0)),  # -> 2.0
        utils.WeightedMetric(jnp.array(4.0), jnp.array(1.0)),  # -> 4.0
    ]
    legacy = np.mean([float(m.compute()) for m in metrics])
    self.assertAlmostEqual(float(common.mean_of_means(metrics)), legacy, places=6)
    self.assertAlmostEqual(float(common.mean_of_means(metrics)), 3.0, places=6)

  def test_mean_of_means_is_np_mean_for_scalars(self):
    # Safe drop-in for np.mean on plain scalars.
    self.assertAlmostEqual(
        float(common.mean_of_means([2.0, 4.0])), 3.0, places=6
    )

  def test_global_weighted_mean_is_sum_over_sum(self):
    # Global sum(S)/sum(d), and it DIVERGES from mean_of_means when the
    # denominator varies across micro-batches.
    metrics = [
        utils.WeightedMetric(jnp.array(10.0), jnp.array(4.0)),  # mean 2.5
        utils.WeightedMetric(jnp.array(2.0), jnp.array(1.0)),   # mean 2.0
    ]
    self.assertAlmostEqual(
        common.global_weighted_mean(metrics), 12.0 / 5.0, places=6
    )
    self.assertNotAlmostEqual(
        common.global_weighted_mean(metrics),
        float(common.mean_of_means(metrics)),  # 2.25
        places=3,
    )

  def test_global_weighted_mean_zero_denominator(self):
    metrics = [utils.WeightedMetric(jnp.array(0.0), jnp.array(0.0))]
    self.assertEqual(common.global_weighted_mean(metrics), 0.0)

  def test_invalid_mode(self):
    with self.assertRaisesRegex(
        ValueError, "Unsupported loss aggregation mode"
    ):
      _compute_loss(jnp.ones((2, 2)), jnp.ones((2, 2)), "invalid-mode")

  @parameterized.named_parameters(
      dict(
          testcase_name="norm_zero_token_sum_norm",
          norm_val=0,
          loss_agg_mode="sequence-mean-token-sum-norm",
      ),
      dict(
          testcase_name="norm_negative_token_sum_norm",
          norm_val=-1.0,
          loss_agg_mode="sequence-mean-token-sum-norm",
      ),
      dict(
          testcase_name="norm_string_token_sum_norm",
          norm_val="abc",
          loss_agg_mode="sequence-mean-token-sum-norm",
      ),
      dict(
          testcase_name="norm_zero_token_scale",
          norm_val=0,
          loss_agg_mode="sequence-mean-token-scale",
      ),
      dict(
          testcase_name="norm_negative_token_scale",
          norm_val=-1.0,
          loss_agg_mode="sequence-mean-token-scale",
      ),
      dict(
          testcase_name="norm_string_token_scale",
          norm_val="abc",
          loss_agg_mode="sequence-mean-token-scale",
      ),
  )
  def test_invalid_norm(self, norm_val, loss_agg_mode):
    with self.assertRaisesRegex(ValueError, "Invalid 'norm' value"):
      _compute_loss(
          jnp.ones((2, 2)),
          jnp.ones((2, 2)),
          loss_agg_mode,
          norm=norm_val,
      )

  def test_compute_kl_divergence_bf16(self):
    per_token_logps = jnp.array([-10.0, -1.0, 0.0], dtype=jnp.bfloat16)
    ref_per_token_logps = jnp.array([-1.0, -10.0, 0.0], dtype=jnp.bfloat16)

    kl = common.compute_kl_divergence(
        per_token_logps, ref_per_token_logps, method="low_var_kl"
    )
    self.assertEqual(kl.dtype, jnp.float32)
    expected_kl = common.compute_kl_divergence(
        per_token_logps.astype(jnp.float32),
        ref_per_token_logps.astype(jnp.float32),
        method="low_var_kl",
    )
    np.testing.assert_allclose(kl, expected_kl, rtol=1e-3)

  @parameterized.named_parameters(
      ("kl", "kl"),
      ("mse_kl", "mse_kl"),
      ("low_var_kl", "low_var_kl"),
  )
  def test_compute_kl_divergence_output_clamp_default_is_no_op(self, method):
    rng = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(rng)
    per_token_logps = jax.random.uniform(k1, shape=(2, 2, 4))
    ref_per_token_logps = jax.random.uniform(k2, shape=(2, 2, 4))
    baseline = common.compute_kl_divergence(
        per_token_logps, ref_per_token_logps, method=method
    )
    with_explicit_none = common.compute_kl_divergence(
        per_token_logps,
        ref_per_token_logps,
        method=method,
        clamp_value=None,
    )
    np.testing.assert_array_equal(baseline, with_explicit_none)

  @parameterized.named_parameters(
      ("kl", "kl"),
      ("mse_kl", "mse_kl"),
      ("low_var_kl", "low_var_kl"),
  )
  def test_compute_kl_divergence_output_clamp_caps_outliers(self, method):
    per_token_logps = jnp.array([-50.0, 0.0, 50.0], dtype=jnp.float32)
    ref_per_token_logps = jnp.array([50.0, 0.0, -50.0], dtype=jnp.float32)
    clamp = 10.0
    kl = common.compute_kl_divergence(
        per_token_logps,
        ref_per_token_logps,
        method=method,
        clamp_value=clamp,
    )
    self.assertTrue(bool(jnp.all(kl >= -clamp)))
    self.assertTrue(bool(jnp.all(kl <= clamp)))

  def test_compute_kl_divergence_output_clamp_passes_through_in_range(self):
    per_token_logps = jnp.array([0.1, 0.2, 0.3], dtype=jnp.float32)
    ref_per_token_logps = jnp.array([0.4, 0.5, 0.6], dtype=jnp.float32)
    unclamped = common.compute_kl_divergence(
        per_token_logps, ref_per_token_logps, method="kl"
    )
    clamped = common.compute_kl_divergence(
        per_token_logps,
        ref_per_token_logps,
        method="kl",
        clamp_value=10000.0,
    )
    np.testing.assert_array_equal(clamped, unclamped)

  def test_compute_kl_divergence_output_clamp_symmetric(self):
    per_token_logps = jnp.array([100.0], dtype=jnp.float32)
    ref_per_token_logps = jnp.array([-100.0], dtype=jnp.float32)
    pos = common.compute_kl_divergence(
        per_token_logps,
        ref_per_token_logps,
        method="kl",
        clamp_value=5.0,
    )
    neg = common.compute_kl_divergence(
        ref_per_token_logps,
        per_token_logps,
        method="kl",
        clamp_value=5.0,
    )
    np.testing.assert_array_equal(pos, jnp.array([5.0]))
    np.testing.assert_array_equal(neg, jnp.array([-5.0]))

  def test_aggregate_loss_bf16(self):
    per_token_loss = jnp.array([1.0, 2.0, 3.0], dtype=jnp.bfloat16)
    completion_mask = jnp.array([1, 1, 0], dtype=jnp.int32)

    loss = _compute_loss(
        per_token_loss, completion_mask, loss_agg_mode="token-mean"
    )
    self.assertEqual(loss.dtype, jnp.float32)
    self.assertAlmostEqual(loss, 1.5, places=5)

  def test_model_call_contains(self):
    class ModelWithSegIds:
      def __call__(self, x, segment_ids=None):
        pass

    class ModelWithoutSegIds:
      def __call__(self, x):
        pass

    class WrapperWithKwargs:
      def __init__(self, transformer):
        self.transformer = transformer

      def __call__(self, *args, **kwargs):
        pass

    class ModelWithKwargsOnly:
      def __call__(self, **kwargs):
        pass

    # 1. Test raw models
    self.assertTrue(
        common.model_call_contains(ModelWithSegIds(), "segment_ids")
    )
    self.assertFalse(
        common.model_call_contains(ModelWithoutSegIds(), "segment_ids")
    )

    # 2. Test wrapped models (looks at model.transformer)
    self.assertTrue(
        common.model_call_contains(
            WrapperWithKwargs(ModelWithSegIds()), "segment_ids"
        )
    )
    self.assertFalse(
        common.model_call_contains(
            WrapperWithKwargs(ModelWithoutSegIds()), "segment_ids"
        )
    )

    # 3. Test models with **kwargs
    self.assertTrue(
        common.model_call_contains(ModelWithKwargsOnly(), "segment_ids")
    )

  def test_compute_score_with_wrapped_model_without_segment_ids(self):
    """Test that segment ids are not passed when a model doesn't accept segment_ids.

    This test reproduces the GemmaWithScoreHead scenario where Gemma doesn't
    accept segment_ids.
    """

    class ModelWithoutSegIds(nnx.Module):
      def __call__(self, x, positions=None, cache=None, attention_mask=None):
        return jnp.zeros((*x.shape, 1))

    class ScoreHeadWrapper(nnx.Module):
      def __init__(self, transformer):
        self.transformer = transformer

      def __call__(self, *args, **kwargs):
        return self.transformer(*args, **kwargs)

    wrapped_model = ScoreHeadWrapper(ModelWithoutSegIds())
    prompt_tokens = jnp.array([[1, 2]])
    completion_tokens = jnp.array([[3, 4]])

    # Verifies score is computed cleanly without raising
    # TypeError for segment_ids
    scores = common.compute_score(
        wrapped_model, prompt_tokens, completion_tokens, pad_id=0, eos_id=-1
    )
    self.assertEqual(scores.shape, (1, 4))

  def test_compute_per_token_logps_segment_ids_fallback(self):
    """Verifies compute_per_token_logps falls back cleanly if model doesn't support segment_ids."""

    class ModelWithoutSegIds(nnx.Module):
      def __call__(self, x, positions=None, cache=None, attention_mask=None):
        return jnp.zeros((*x.shape, 10)), cache

    model = ModelWithoutSegIds()
    graphdef, state = nnx.split(model)

    prompt_tokens = jnp.array([[1, 2]])
    completion_tokens = jnp.array([[3, 4]])

    # Packed mode on model without segment_ids should fall back
    # gracefully without TypeError
    logps_packed = common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens,
        completion_tokens,
        pad_id=0,
        eos_id=-1,
        segment_ids=jnp.ones((1, 4), dtype=jnp.int32),
        segment_positions=jnp.arange(4, dtype=jnp.int32),
    )
    self.assertEqual(logps_packed.shape, (1, 4))

  def test_compute_per_token_logps_segment_ids_supported(self):
    """Verifies compute_per_token_logps passes segment_ids to model when supplied and supported."""

    class ModelWithSegIds(nnx.Module):
      def __call__(
          self,
          x,
          segment_ids=None,
          positions=None,
          cache=None,
          attention_mask=None,
      ):
        # Segment_ids should be passed when supplied and supported
        if segment_ids is None:
          raise ValueError("segment_ids should be passed when supported.")
        return jnp.zeros((*x.shape, 10)), cache

    model = ModelWithSegIds()
    graphdef, state = nnx.split(model)

    prompt_tokens = jnp.array([[1, 2]])
    completion_tokens = jnp.array([[3, 4]])

    # Verifies segment_ids are passed when supported and supplied
    logps_packed = common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens,
        completion_tokens,
        pad_id=0,
        eos_id=-1,
        segment_ids=jnp.ones((1, 4), dtype=jnp.int32),
        segment_positions=jnp.arange(4, dtype=jnp.int32),
    )
    self.assertEqual(logps_packed.shape, (1, 4))

  @parameterized.parameters("llama3", "qwen2", "gemma", "gemma3")
  def test_packed_logps_match_separate_forward_passes(self, family):
    """Packing must not change the logps of real models.

    `llama3`, `gemma` and `gemma3` do not accept `segment_ids`; `qwen2` does.
    """
    graphdef, state = nnx.split(_create_tiny_model(family))
    sequences = _random_sequences()

    packed_logps = common.compute_per_token_logps(
        graphdef, state, **_pack(sequences, row_len=24), pad_id=0, eos_id=-1
    )

    start = 0
    for seq in sequences:
      logps = common.compute_per_token_logps(
          graphdef,
          state,
          prompt_tokens=jnp.asarray(seq[None, :1]),
          completion_tokens=jnp.asarray(seq[None, 1:]),
          pad_id=0,
          eos_id=-1,
      )
      # A segment's first token has no preceding token to predict it.
      np.testing.assert_allclose(
          packed_logps[0, start + 1 : start + len(seq)], logps[0], atol=1e-5
      )
      start += len(seq)

  def test_packed_scores_match_separate_forward_passes(self):
    class ScoreModel(nnx.Module):

      def __init__(self, transformer):
        self.transformer = transformer

      def __call__(self, *args, **kwargs):
        logits, _ = self.transformer(*args, **kwargs)
        return logits[..., :1]

    model = ScoreModel(_create_tiny_model("llama3"))
    sequences = _random_sequences()

    packed_scores = common.compute_score(
        model, **_pack(sequences, row_len=24), pad_id=0, eos_id=-1
    )

    start = 0
    for seq in sequences:
      scores = common.compute_score(
          model,
          prompt_tokens=jnp.asarray(seq[None, :1]),
          completion_tokens=jnp.asarray(seq[None, 1:]),
          pad_id=0,
          eos_id=-1,
      )
      np.testing.assert_allclose(
          packed_scores[0, start : start + len(seq)], scores[0], atol=1e-5
      )
      start += len(seq)

  def test_packed_logps_match_unpacked_per_segment(self):
    """Packed segment-aware per-token logps == unpacked per-row logps.

    Packs `num_seq` sequences into a single row and checks that
    `compute_per_token_logps` with `segment_ids` reproduces, token-for-token,
    the logps computed with each sequence on its own row. This is the core
    correctness property of pack-first log-probs: the segment-aware forward must
    not let one packed sequence leak into another. Uses a self-contained
    segment-aware toy (attention confined to same-segment positions) so the
    check runs on CPU with no real model. The first token of each packed segment
    is a cross-segment-boundary prediction (masked out downstream by
    `completion_mask`), so only positions `t >= 1` within each segment are
    compared.
    """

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

    model = _SegAwareToy(vocab=16, dim=16, rngs=nnx.Rngs(42))
    graphdef, state = nnx.split(model)
    num_seq, seq_len = 3, 4
    tokens = (
        np.random.default_rng(7)
        .integers(1, 16, size=(num_seq, seq_len))
        .astype(np.int32)
    )

    def _logps(completion_tokens, segment_ids, segment_positions):
      return np.asarray(
          common.compute_per_token_logps(
              graphdef,
              state,
              jnp.zeros((completion_tokens.shape[0], 0), dtype=jnp.int32),
              jnp.asarray(completion_tokens, jnp.int32),
              pad_id=0,
              eos_id=-1,
              segment_ids=jnp.asarray(segment_ids, jnp.int32),
              segment_positions=jnp.asarray(segment_positions, jnp.int32),
          )
      )

    # Unpacked: [num_seq, seq_len], one segment per row.
    unpacked = _logps(
        tokens,
        np.ones((num_seq, seq_len), np.int32),
        np.broadcast_to(np.arange(seq_len, dtype=np.int32), (num_seq, seq_len)),
    )

    # Packed: [1, num_seq * seq_len], one row holding num_seq segments.
    packed = _logps(
        tokens.reshape(1, -1),
        np.concatenate(
            [np.full(seq_len, i + 1, np.int32) for i in range(num_seq)]
        )[None, :],
        np.concatenate(
            [np.arange(seq_len, dtype=np.int32) for _ in range(num_seq)]
        )[None, :],
    ).reshape(num_seq, seq_len)

    np.testing.assert_allclose(
        packed[:, 1:], unpacked[:, 1:], atol=1e-4, rtol=1e-4
    )

  @parameterized.named_parameters(
      ("unchunked", 0),
      ("chunked", 2),
  )
  def test_packed_start_padded_zeroes_after_pad_logps_entropy_and_grad(
      self, chunk_size
  ):
    """Start-padded rows zero logps, entropy, and hidden grad at pad transitions."""

    class _SegAwareChunkedToy(nnx.Module):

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

      def compute_final_logits(self, hidden):
        return self.head(hidden)

      def __call__(
          self,
          x,
          segment_ids=None,
          positions=None,
          cache=None,
          attention_mask=None,
          skip_lm_head=False,
      ):
        del positions, attention_mask
        h = self.emb(x)
        if segment_ids is not None:
          same_seg = segment_ids[:, :, None] == segment_ids[:, None, :]
          h = self.attn(h, mask=same_seg[:, None, :, :]) + h
        else:
          h = self.attn(h) + h
        return (h if skip_lm_head else self.compute_final_logits(h)), cache

    model = _SegAwareChunkedToy(vocab=16, dim=8, rngs=nnx.Rngs(11))
    graphdef, state = nnx.split(model)
    seq1 = np.array([1, 2, 3, 4], dtype=np.int32)
    seq2 = np.array([5, 6, 7], dtype=np.int32)
    # Row 0: end-padded; Row 1: start-padded by shift=4.
    tokens_end = np.array([[1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0]], np.int32)
    seg_end = np.array([[1, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0]], np.int32)
    pos_end = np.array([[0, 1, 2, 3, 0, 1, 2, 0, 0, 0, 0, 0]], np.int32)

    shift = 4
    tokens_start = np.roll(tokens_end, shift, axis=1)
    seg_start = np.roll(seg_end, shift, axis=1)
    pos_start = np.roll(pos_end, shift, axis=1)

    end_logps, end_ent = common.compute_per_token_logps(
        graphdef,
        state,
        jnp.zeros((1, 0), dtype=jnp.int32),
        jnp.asarray(tokens_end),
        pad_id=0,
        eos_id=-1,
        return_entropy=True,
        segment_ids=jnp.asarray(seg_end),
        segment_positions=jnp.asarray(pos_end),
        chunk_size=chunk_size,
    )
    start_logps, start_ent = common.compute_per_token_logps(
        graphdef,
        state,
        jnp.zeros((1, 0), dtype=jnp.int32),
        jnp.asarray(tokens_start),
        pad_id=0,
        eos_id=-1,
        return_entropy=True,
        segment_ids=jnp.asarray(seg_start),
        segment_positions=jnp.asarray(pos_start),
        chunk_size=chunk_size,
    )
    # First real token after front-pad (`0 -> 1` transition at index
    # `shift`) has exact 0.0 log-prob and entropy.
    self.assertEqual(float(start_logps[0, shift]), 0.0)
    self.assertEqual(float(start_ent[0, shift]), 0.0)
    # All subsequent tokens in segment 1 and segment 2 match end-padded.
    np.testing.assert_allclose(
        start_logps[0, shift + 1 : shift + len(seq1) + len(seq2)],
        end_logps[0, 1 : len(seq1) + len(seq2)],
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        start_ent[0, shift + 1 : shift + len(seq1) + len(seq2)],
        end_ent[0, 1 : len(seq1) + len(seq2)],
        atol=1e-5,
        rtol=1e-5,
    )

    # Verify backward cotangent into `hidden_states[:, shift - 1]` is exact 0.0
    # on both chunked and unchunked paths (via trainable hidden_states param).
    class _HeadOnlyHidden(nnx.Module):

      def __init__(self, hidden: jax.Array, vocab: int, rngs: nnx.Rngs):
        self.hidden_states = nnx.Param(hidden)
        self.head = nnx.Linear(hidden.shape[-1], vocab, rngs=rngs)

      def compute_final_logits(self, hidden):
        return self.head(hidden)

      def __call__(
          self,
          x,
          segment_ids=None,
          positions=None,
          cache=None,
          attention_mask=None,
          skip_lm_head=False,
      ):
        del x, segment_ids, positions, cache, attention_mask
        h = self.hidden_states[...]
        return (h if skip_lm_head else self.compute_final_logits(h)), None

    hidden_init = jax.random.normal(jax.random.key(3), (1, 12, 8))
    h_model = _HeadOnlyHidden(hidden_init, vocab=16, rngs=nnx.Rngs(5))
    h_graphdef, h_state = nnx.split(h_model)

    def loss_fn(st):
      lp, ent = common.compute_per_token_logps(
          h_graphdef,
          st,
          jnp.zeros((1, 0), dtype=jnp.int32),
          jnp.asarray(tokens_start),
          pad_id=0,
          eos_id=-1,
          stop_gradient=False,
          return_entropy=True,
          segment_ids=jnp.asarray(seg_start),
          segment_positions=jnp.asarray(pos_start),
          chunk_size=chunk_size,
      )
      return lp.sum() + ent.sum()

    grads = jax.grad(loss_fn)(h_state)
    np.testing.assert_array_equal(
        np.asarray(grads.hidden_states[0, shift - 1]),
        np.zeros(8, dtype=np.float32),
    )
    # Real-token positions (e.g. `shift`) still receive non-zero grads for
    # predicting `shift + 1`.
    self.assertTrue(np.any(np.asarray(grads.hidden_states[0, shift]) != 0.0))

    # End-padded with alignment gap (`segment_alignment_boundary=4`): the first
    # token after the gap (`0 -> 2` transition at index 4) gets 0.0 logps and
    # entropy, while back-to-back segments (`boundary=1`, `1 -> 2` at index 3)
    # retain their cross-segment logits/entropy unchanged. Keep length 12 to
    # reuse the compiled `(1, 12)` XLA executables above.
    gap_tokens = np.array([[1, 2, 3, 0, 4, 5, 6, 0, 0, 0, 0, 0]], np.int32)
    gap_seg = np.array([[1, 1, 1, 0, 2, 2, 2, 0, 0, 0, 0, 0]], np.int32)
    gap_pos = np.array([[0, 1, 2, 0, 0, 1, 2, 0, 0, 0, 0, 0]], np.int32)
    tight_tokens = np.array([[1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0]], np.int32)
    tight_seg = np.array([[1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0, 0]], np.int32)
    tight_pos = np.array([[0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 0, 0]], np.int32)
    gap_lp, gap_ent = common.compute_per_token_logps(
        graphdef,
        state,
        jnp.zeros((1, 0), dtype=jnp.int32),
        jnp.asarray(gap_tokens),
        pad_id=0,
        eos_id=-1,
        return_entropy=True,
        segment_ids=jnp.asarray(gap_seg),
        segment_positions=jnp.asarray(gap_pos),
        chunk_size=chunk_size,
    )
    self.assertEqual(float(gap_lp[0, 4]), 0.0)
    self.assertEqual(float(gap_ent[0, 4]), 0.0)

    tight_lp, tight_ent = common.compute_per_token_logps(
        graphdef,
        state,
        jnp.zeros((1, 0), dtype=jnp.int32),
        jnp.asarray(tight_tokens),
        pad_id=0,
        eos_id=-1,
        return_entropy=True,
        segment_ids=jnp.asarray(tight_seg),
        segment_positions=jnp.asarray(tight_pos),
        chunk_size=chunk_size,
    )
    self.assertNotEqual(float(tight_lp[0, 3]), 0.0)
    self.assertGreater(float(tight_ent[0, 3]), 0.0)


_ROUTING_LAYERS = 2
_ROUTING_TOP_K = 2
_UNSET = common.UNSET_ROUTED_EXPERT


def _routing(length, fill):
  """`[length, num_layers, top_k]` routing where every slot holds `fill`."""
  return np.full(
      (length, _ROUTING_LAYERS, _ROUTING_TOP_K), fill, dtype=np.int32
  )


class AlignRoutedExpertsTest(parameterized.TestCase):
  """Rollout routing must be padded exactly like the token ids it describes."""

  def test_prompt_right_aligned_and_completion_left_aligned(self):
    """Prompts are left-padded and completions right-padded, so routing must

    follow, or every replayed expert lands on the wrong token.
    """
    prompt_len, completion_len = 2, 3
    prompt_width, completion_width = 5, 6
    routed = np.concatenate(
        [_routing(prompt_len, 7), _routing(completion_len, 9)], axis=0
    )

    out = common.align_routed_experts(
        [routed],
        completion_lengths=[completion_len],
        prompt_width=prompt_width,
        completion_width=completion_width,
    )

    self.assertEqual(out.dtype, np.int16)
    self.assertEqual(
        out.shape,
        (1, prompt_width + completion_width, _ROUTING_LAYERS, _ROUTING_TOP_K),
    )
    row = out[0]
    np.testing.assert_array_equal(row[: prompt_width - prompt_len], _UNSET)
    np.testing.assert_array_equal(
        row[prompt_width - prompt_len : prompt_width], 7
    )
    np.testing.assert_array_equal(
        row[prompt_width : prompt_width + completion_len], 9
    )
    np.testing.assert_array_equal(row[prompt_width + completion_len :], _UNSET)

  def test_batches_rows_in_order(self):
    """Row i's routing must stay on row i, or rows train on each other's."""
    rows = [
        np.concatenate([_routing(1, i), _routing(2, i)], axis=0)
        for i in range(3)
    ]
    out = common.align_routed_experts(
        rows, completion_lengths=[2] * 3, prompt_width=1, completion_width=2
    )
    self.assertEqual(out.shape[0], 3)
    for i in range(3):
      np.testing.assert_array_equal(out[i], i)

  @parameterized.named_parameters(
      ("nothing_captured", None),
      ("empty", []),
      ("partially_captured", "partial"),
  )
  def test_replay_is_all_or_nothing(self, rows):
    """A half-replayed batch would mix replayed and freshly routed rows."""
    if rows == "partial":
      rows = [np.concatenate([_routing(1, 1), _routing(2, 1)], axis=0), None]
    lengths = [2] * (len(rows) if rows else 0)
    self.assertIsNone(
        common.align_routed_experts(
            rows,
            completion_lengths=lengths,
            prompt_width=1,
            completion_width=2,
        )
    )

  def test_overlong_prompt_keeps_the_tail(self):
    """Left padding keeps the last prompt tokens, so routing must too."""
    prompt = np.concatenate([_routing(1, 5), _routing(1, 6)], axis=0)
    routed = np.concatenate([prompt, _routing(1, 9)], axis=0)
    out = common.align_routed_experts(
        [routed], completion_lengths=[1], prompt_width=1, completion_width=1
    )
    # Prompt row 5 is dropped; 6 survives.
    np.testing.assert_array_equal(out[0, 0], 6)
    np.testing.assert_array_equal(out[0, 1], 9)

  def test_wrong_rank_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "length, num_layers, top_k"):
      common.align_routed_experts(
          [np.zeros((3, _ROUTING_TOP_K), dtype=np.int32)],
          completion_lengths=[2],
          prompt_width=1,
          completion_width=2,
      )

  def test_upcasts_int16_routed_experts_to_int32_on_trainer_end(self):
    """Trainer receives int16 routing over IPC and upcasts to int32 on device."""
    captured = {}

    class DummyModel(nnx.Module):

      def __call__(
          self,
          x,
          positions=None,
          attention_mask=None,
          cache=None,
          forced_routed_experts=None,
          **kwargs,
      ):
        del positions, attention_mask, cache, kwargs
        captured["forced_routed_experts"] = forced_routed_experts
        return jnp.zeros((x.shape[0], x.shape[1], 16), dtype=jnp.float32), None

    model = DummyModel()
    graphdef, state = nnx.split(model)
    routed_int16 = jnp.ones((1, 4, 2, 2), dtype=jnp.int16)
    common.compute_per_token_logps(
        graphdef,
        state,
        prompt_tokens=jnp.ones((1, 2), dtype=jnp.int32),
        completion_tokens=jnp.ones((1, 2), dtype=jnp.int32),
        pad_id=0,
        eos_id=1,
        routed_experts=routed_int16,
    )
    self.assertIn("forced_routed_experts", captured)
    self.assertEqual(captured["forced_routed_experts"].dtype, jnp.int32)


class SamplerTrainerAgreementTest(parameterized.TestCase):

  def test_returns_empty_when_logps_missing(self):
    mask = jnp.ones((2, 3), dtype=jnp.int32)
    logps = jnp.zeros((2, 3), dtype=jnp.float32)
    metrics, weights, filtered_mask = common.sampler_trainer_agreement(
        None, logps, mask
    )
    self.assertEqual((metrics, weights), ({}, None))
    np.testing.assert_array_equal(filtered_mask, mask)
    metrics, weights, filtered_mask = common.sampler_trainer_agreement(
        logps, None, mask
    )
    self.assertEqual((metrics, weights), ({}, None))
    np.testing.assert_array_equal(filtered_mask, mask)

  @parameterized.named_parameters(
      ("trainer_shape_mismatch", (2, 3), (2, 4), (2, 3)),
      ("mask_shape_mismatch", (2, 3), (2, 3), (2, 4)),
      ("broadcastable_trainer_shape_mismatch", (2, 1), (2, 3), (2, 3)),
      ("broadcastable_mask_shape_mismatch", (2, 3), (2, 3), (1, 3)),
  )
  def test_shape_mismatch_raises_value_error(
      self, rollout_shape, trainer_shape, mask_shape
  ):
    rollout = jnp.zeros(rollout_shape, dtype=jnp.float32)
    trainer = jnp.zeros(trainer_shape, dtype=jnp.float32)
    mask = jnp.ones(mask_shape, dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "Shape mismatch"):
      common.sampler_trainer_agreement(rollout, trainer, mask)

  def test_none_completion_mask_raises_value_error(self):
    logps = jnp.zeros((2, 3), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "Completion mask"):
      common.sampler_trainer_agreement(logps, logps, None)

  def test_identical_logps_report_agreement(self):
    logps = jnp.array(
        [[-0.1, -0.5, -2.0], [-0.3, -1.0, -0.2]], dtype=jnp.float32
    )
    mask = jnp.ones((2, 3), dtype=jnp.int32)
    metrics, weights, filtered_mask = common.sampler_trainer_agreement(
        logps, logps, mask
    )
    self.assertIsNone(weights)
    np.testing.assert_array_equal(filtered_mask, mask)
    self.assertAlmostEqual(
        float(common._metric_scalar(metrics["rollout_corr/logp_diff_mean"][0])),
        0.0,
    )
    self.assertAlmostEqual(metrics["rollout_corr/logp_diff_max"][0], 0.0)
    self.assertAlmostEqual(
        float(common._metric_scalar(metrics["rollout_corr/prob_diff_mean"][0])),
        0.0,
    )
    self.assertAlmostEqual(
        float(
            common._metric_scalar(metrics["rollout_corr/probs_pearson_corr"][0])
        ),
        1.0,
        places=4,
    )
    # No importance-sampling metrics unless sampler_is == "token".
    self.assertNotIn("rollout_corr/is_weight_mean", metrics)

  def test_logp_diff_uses_only_masked_positions(self):
    rollout = jnp.array([[-0.1, -0.5, -2.0]], dtype=jnp.float32)
    trainer = jnp.array([[-0.1, -0.5, -5.0]], dtype=jnp.float32)
    # Mask out the divergent third token; the metric must ignore it.
    mask = jnp.array([[1, 1, 0]], dtype=jnp.int32)
    metrics, _, _ = common.sampler_trainer_agreement(rollout, trainer, mask)
    self.assertAlmostEqual(
        float(common._metric_scalar(metrics["rollout_corr/logp_diff_mean"][0])),
        0.0,
    )
    self.assertAlmostEqual(metrics["rollout_corr/logp_diff_max"][0], 0.0)

  def test_token_importance_sampling_weights(self):
    rollout = jnp.array([[-1.0, -1.0, -1.0]], dtype=jnp.float32)
    # trainer - rollout = log([1, 3, 10]) -> exp(log_ratio) = [1, 3, 10].
    trainer = rollout + jnp.log(
        jnp.array([[1.0, 3.0, 10.0]], dtype=jnp.float32)
    )
    mask = jnp.ones((1, 3), dtype=jnp.int32)
    metrics, weights, filtered_mask = common.sampler_trainer_agreement(
        rollout, trainer, mask, sampler_is="token", sampler_is_threshold=2.0
    )
    np.testing.assert_array_equal(filtered_mask, mask)
    self.assertIsNotNone(weights)
    # Clamped at threshold 2.0: [1, 2, 2].
    np.testing.assert_allclose(
        np.asarray(weights), np.array([[1.0, 2.0, 2.0]]), rtol=1e-5
    )
    self.assertAlmostEqual(
        float(common._metric_scalar(metrics["rollout_corr/is_weight_mean"][0])),
        5.0 / 3.0,
        places=5,
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/is_weight_max"][0], 2.0, places=5
    )
    # Two of three positions (3x, 10x) exceed the threshold.
    self.assertAlmostEqual(
        float(
            common._metric_scalar(metrics["rollout_corr/is_clipped_frac"][0])
        ),
        2.0 / 3.0,
        places=5,
    )

  def test_token_importance_sampling_unclipped_threshold_none(self):
    rollout = jnp.array([[-1.0, -1.0, -1.0, -1.0]], dtype=jnp.float32)
    trainer = rollout + jnp.log(
        jnp.array([[1.0, 3.0, 10.0, 50.0]], dtype=jnp.float32)
    )
    # Mask out the fourth token so both unclipped weights and mask exclusion
    # in weight_mean/weight_max are exercised.
    mask = jnp.array([[1, 1, 1, 0]], dtype=jnp.int32)
    with self.assertLogs(level="INFO") as logs:
      metrics, weights, filtered_mask = common.sampler_trainer_agreement(
          rollout,
          trainer,
          mask,
          sampler_is="token",
          sampler_is_threshold=None,
      )
    np.testing.assert_array_equal(filtered_mask, mask)
    np.testing.assert_allclose(
        np.asarray(weights), np.array([[1.0, 3.0, 10.0, 0.0]]), rtol=1e-5
    )
    self.assertAlmostEqual(
        float(common._metric_scalar(metrics["rollout_corr/is_weight_mean"][0])),
        14.0 / 3.0,
        places=5,
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/is_weight_max"][0], 10.0, places=5
    )
    self.assertAlmostEqual(
        float(
            common._metric_scalar(metrics["rollout_corr/is_clipped_frac"][0])
        ),
        0.0,
        places=5,
    )
    is_logs = [line for line in logs.output if "is_weight_mean=" in line]
    self.assertLen(is_logs, 1)
    self.assertIn("(threshold=none)", is_logs[0])

  def test_seq_logprob_error_threshold_unpacked_masks_divergent_sequence(self):
    # Seq 0: |diff| = 0.1 -> exp(0.1) = 1.105 <= 2.0 (kept)
    # Seq 1: |diff| = 1.0 -> exp(1.0) = 2.718 > 2.0 (masked out)
    rollout = jnp.array([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]], dtype=jnp.float32)
    trainer = jnp.array([[-0.9, -1.1, -1.0], [-2.0, -2.0, -2.0]], dtype=jnp.float32)
    mask = jnp.ones((2, 3), dtype=jnp.int32)
    metrics, weights, filtered_mask = common.sampler_trainer_agreement(
        rollout,
        trainer,
        mask,
        sampler_is="token",
        sampler_is_threshold=2.0,
        seq_logprob_error_threshold=2.0,
    )
    self.assertIsNotNone(filtered_mask)
    np.testing.assert_array_equal(
        np.asarray(filtered_mask),
        np.array([[1, 1, 1], [0, 0, 0]], dtype=np.int32),
    )
    # TIS weights on the rejected sequence must also be zeroed out.
    np.testing.assert_array_equal(np.asarray(weights)[1], np.zeros(3))
    self.assertAlmostEqual(
        float(
            common._metric_scalar(
                metrics["rollout_corr/seq_error_masked_frac"][0]
            )
        ),
        0.5,
        places=5,
    )
    self.assertAlmostEqual(
        metrics["rollout_corr/seq_error_masked_count"][0], 1.0, places=5
    )

  def test_seq_logprob_error_threshold_packed_masks_only_divergent_segment(self):
    # Single packed row with 2 segments (seg 1: tokens 0..1, seg 2: tokens 2..3, pad: token 4)
    # Seg 1 has |diff| = 0.0 -> mult_err = 1.0 <= 2.0 (kept)
    # Seg 2 has |diff| = 1.2 -> mult_err = exp(1.2) = 3.32 > 2.0 (masked out)
    rollout = jnp.array([[-1.0, -1.0, -1.0, -1.0, 0.0]], dtype=jnp.float32)
    trainer = jnp.array([[-1.0, -1.0, -2.2, -2.2, 0.0]], dtype=jnp.float32)
    mask = jnp.array([[1, 1, 1, 1, 0]], dtype=jnp.int32)
    segment_ids = jnp.array([[1, 1, 2, 2, 0]], dtype=jnp.int32)
    metrics, _, filtered_mask = common.sampler_trainer_agreement(
        rollout,
        trainer,
        mask,
        seq_logprob_error_threshold=2.0,
        segment_ids=segment_ids,
    )
    np.testing.assert_array_equal(
        np.asarray(filtered_mask),
        np.array([[1, 1, 0, 0, 0]], dtype=np.int32),
    )
    self.assertAlmostEqual(
        float(
            common._metric_scalar(
                metrics["rollout_corr/seq_error_masked_frac"][0]
            )
        ),
        0.5,
        places=5,
    )

  def test_seq_logprob_error_threshold_packed_all_padding_and_negative_ids(self):
    # Degenerate all-padding row (with 0 and -1 pad segment IDs) should not
    # fail or wrap negative indices in take_along_axis.
    rollout = jnp.array([[-1.0, -1.0, -1.0]], dtype=jnp.float32)
    trainer = jnp.array([[-1.0, -1.0, -1.0]], dtype=jnp.float32)
    mask = jnp.array([[0, 0, 0]], dtype=jnp.int32)
    segment_ids = jnp.array([[-1, 0, -1]], dtype=jnp.int32)
    metrics, _, filtered_mask = common.sampler_trainer_agreement(
        rollout,
        trainer,
        mask,
        seq_logprob_error_threshold=2.0,
        segment_ids=segment_ids,
    )
    np.testing.assert_array_equal(
        np.asarray(filtered_mask),
        np.array([[0, 0, 0]], dtype=np.int32),
    )
    self.assertAlmostEqual(
        float(
            common._metric_scalar(
                metrics["rollout_corr/seq_error_masked_frac"][0]
            )
        ),
        0.0,
        places=5,
    )

  def test_low_variance_identical_logps_preserve_unit_pearson(self):
    # Converged policies often emit high-confidence tokens in [0.998, 1.000]
    # where sigma_p ~ 5e-4 (sigma_p^4 ~ 6e-14 < 1e-12). Pearson correlation must
    # still report 1.0 rather than collapsing due to a premature variance clamp.
    logps = jnp.array(
        [[-0.0020, -0.0015, -0.0010, -0.0005, -0.0012, -0.0018]],
        dtype=jnp.float32,
    )
    mask = jnp.ones_like(logps, dtype=jnp.int32)
    metrics, _, _ = common.sampler_trainer_agreement(logps, logps, mask)
    self.assertAlmostEqual(
        float(
            common._metric_scalar(metrics["rollout_corr/probs_pearson_corr"][0])
        ),
        1.0,
        places=5,
    )

  def test_multi_microbatch_weighted_agreement_reduction(self):
    # Microbatch 1: high-variance batch with strong agreement (r ~ 1.0).
    mb1_r = jnp.array([[-0.1, -0.5, -1.2, -2.0]], dtype=jnp.float32)
    mb1_t = jnp.array([[-0.1, -0.5, -1.2, -2.0]], dtype=jnp.float32)
    mb1_m = jnp.ones_like(mb1_r, dtype=jnp.int32)
    # Microbatch 2: constant probabilities (zero variance -> cov_sum=0, std_sum=0).
    mb2_r = jnp.array([[-0.001, -0.001, -0.001, -0.001]], dtype=jnp.float32)
    mb2_t = jnp.array([[-0.001, -0.001, -0.001, -0.001]], dtype=jnp.float32)
    mb2_m = jnp.ones_like(mb2_r, dtype=jnp.int32)

    m1, _, _ = common.sampler_trainer_agreement(mb1_r, mb1_t, mb1_m)
    m2, _, _ = common.sampler_trainer_agreement(mb2_r, mb2_t, mb2_m)
    p1, op = m1["rollout_corr/probs_pearson_corr"]
    p2, _ = m2["rollout_corr/probs_pearson_corr"]
    # Zero-variance microbatch has std_sum=0 and should not drag the step
    # correlation down to 0.5 when reduced with weighted_metric_mean.
    self.assertAlmostEqual(op([p1, p2]), 1.0, places=5)

  def test_chan_parallel_pearson_equivalence_with_global_batch(self):
    """Proves Chan's parallel covariance/variance formula equals global Pearson."""
    rng = np.random.default_rng(12345)

    def _microbatch_chan_stats(rollout_logps, trainer_logps, comp_mask):
      """Per-microbatch sufficient statistics (n, mean_x, mean_y, C_xy, C_xx, C_yy)."""
      mf = np.asarray(comp_mask, dtype=np.float64).reshape(-1)
      rp = np.exp(np.asarray(rollout_logps, dtype=np.float64)).reshape(-1)
      tp = np.exp(np.asarray(trainer_logps, dtype=np.float64)).reshape(-1)
      n = mf.sum()
      denom = max(n, 1.0)
      mean_x = (rp * mf).sum() / denom
      mean_y = (tp * mf).sum() / denom
      dx = (rp - mean_x) * mf
      dy = (tp - mean_y) * mf
      c_xy = (dx * dy).sum()
      c_xx = (dx * dx).sum()
      c_yy = (dy * dy).sum()
      return n, mean_x, mean_y, c_xy, c_xx, c_yy

    def _reduce_chan_pearson(stats_list):
      """Reduces per-microbatch Chan stats via the Law of Total Covariance."""
      ns = np.array([s[0] for s in stats_list], dtype=np.float64)
      mean_xs = np.array([s[1] for s in stats_list], dtype=np.float64)
      mean_ys = np.array([s[2] for s in stats_list], dtype=np.float64)
      c_xys = np.array([s[3] for s in stats_list], dtype=np.float64)
      c_xxs = np.array([s[4] for s in stats_list], dtype=np.float64)
      c_yys = np.array([s[5] for s in stats_list], dtype=np.float64)

      total_n = ns.sum()
      if total_n == 0:
        return 0.0
      global_mean_x = (ns * mean_xs).sum() / total_n
      global_mean_y = (ns * mean_ys).sum() / total_n

      total_c_xy = c_xys.sum() + (
          ns * (mean_xs - global_mean_x) * (mean_ys - global_mean_y)
      ).sum()
      total_c_xx = c_xxs.sum() + (ns * (mean_xs - global_mean_x) ** 2).sum()
      total_c_yy = c_yys.sum() + (ns * (mean_ys - global_mean_y) ** 2).sum()
      return float(
          total_c_xy / np.sqrt(max(total_c_xx * total_c_yy, 1e-24))
      )

    # Case 1: 8 heterogeneous microbatches with different prompt means, lengths,
    # and masks (including an all-masked empty microbatch and a constant microbatch).
    microbatches = []
    for m, prompt_base_logp in enumerate(
        [-0.002, -0.8, -0.05, -1.5, -0.001, -0.3, -2.2, -0.15]
    ):
      b, l = 4, 16
      if m == 4:
        # Constant low-entropy microbatch (zero within-microbatch variance)
        r_logps = np.full((b, l), prompt_base_logp, dtype=np.float32)
        t_logps = r_logps + np.float32(1e-4)
        mask = np.ones((b, l), dtype=np.int32)
      elif m == 6:
        # Empty (all-masked) microbatch
        r_logps = rng.uniform(-2.0, -0.01, size=(b, l)).astype(np.float32)
        t_logps = r_logps + rng.normal(0.0, 0.02, size=(b, l)).astype(np.float32)
        mask = np.zeros((b, l), dtype=np.int32)
      else:
        r_logps = (
            prompt_base_logp
            + rng.normal(0.0, 0.15, size=(b, l))
        ).clip(-5.0, -1e-4).astype(np.float32)
        t_logps = (
            r_logps + rng.normal(0.0, 0.01, size=(b, l)).astype(np.float32)
        ).clip(-5.0, -1e-4)
        mask = (rng.uniform(0.0, 1.0, size=(b, l)) > 0.25).astype(np.int32)
      microbatches.append((r_logps, t_logps, mask))

    # Compute Chan's parallel Pearson correlation across the 8 microbatches.
    stats_list = [
        _microbatch_chan_stats(r, t, m) for r, t, m in microbatches
    ]
    chan_pearson = _reduce_chan_pearson(stats_list)

    # Compute the ground-truth global Pearson correlation on the single
    # concatenated batch of all 8 * 4 = 32 sequences.
    global_r = np.concatenate([r for r, _, _ in microbatches], axis=0)
    global_t = np.concatenate([t for _, t, _ in microbatches], axis=0)
    global_m = np.concatenate([m for _, _, m in microbatches], axis=0)
    global_metrics, _, _ = common.sampler_trainer_agreement(
        global_r, global_t, global_m
    )
    global_pearson = float(
        common._metric_scalar(
            global_metrics["rollout_corr/probs_pearson_corr"][0]
        )
    )

    np.testing.assert_allclose(chan_pearson, global_pearson, rtol=1e-7, atol=1e-7)

    # Also verify the production JAX implementation (`compute_sampler_trainer_agreement_jax`
    # reduced via `utils.weighted_metric_mean` / `common.global_weighted_mean`)
    # matches the concatenated global batch correlation within float32 tolerance.
    mb_jax_metrics = [
        common.compute_sampler_trainer_agreement_jax(
            jnp.asarray(r), jnp.asarray(t), jnp.asarray(m)
        )[0]["rollout_corr/probs_pearson_corr"][0]
        for r, t, m in microbatches
    ]
    prod_chan_pearson = utils.weighted_metric_mean(mb_jax_metrics)
    np.testing.assert_allclose(
        prod_chan_pearson, global_pearson, rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        common.global_weighted_mean(mb_jax_metrics),
        global_pearson,
        rtol=1e-7,
        atol=1e-7,
    )

    # Case 2: Regime where within-microbatch variance is near zero (each prompt
    # is deterministic with tiny bf16 noise), while between-microbatch variance
    # across prompts is large. Within-only correlation collapses, whereas Chan's
    # parallel formula recovers the exact global correlation (~0.9999).
    mb_easy_r = np.full((4, 8), -0.001, dtype=np.float32)
    mb_easy_t = mb_easy_r + np.array(
        [[1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4]] * 4,
        dtype=np.float32,
    )
    mb_hard_r = np.full((4, 8), -0.700, dtype=np.float32)
    mb_hard_t = mb_hard_r + np.array(
        [[1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4]] * 4,
        dtype=np.float32,
    )
    mask_4x8 = np.ones((4, 8), dtype=np.int32)
    chan_two_prompt = _reduce_chan_pearson([
        _microbatch_chan_stats(mb_easy_r, mb_easy_t, mask_4x8),
        _microbatch_chan_stats(mb_hard_r, mb_hard_t, mask_4x8),
    ])
    concat_metrics, _, _ = common.sampler_trainer_agreement(
        np.concatenate([mb_easy_r, mb_hard_r], axis=0),
        np.concatenate([mb_easy_t, mb_hard_t], axis=0),
        np.concatenate([mask_4x8, mask_4x8], axis=0),
    )
    concat_pearson = float(
        common._metric_scalar(
            concat_metrics["rollout_corr/probs_pearson_corr"][0]
        )
    )
    np.testing.assert_allclose(
        chan_two_prompt,
        concat_pearson,
        rtol=1e-7,
        atol=1e-7,
    )
    self.assertGreater(chan_two_prompt, 0.9999)

    prod_two_prompt = common.global_weighted_mean([
        common.compute_sampler_trainer_agreement_jax(
            jnp.asarray(mb_easy_r),
            jnp.asarray(mb_easy_t),
            jnp.asarray(mask_4x8),
        )[0]["rollout_corr/probs_pearson_corr"][0],
        common.compute_sampler_trainer_agreement_jax(
            jnp.asarray(mb_hard_r),
            jnp.asarray(mb_hard_t),
            jnp.asarray(mask_4x8),
        )[0]["rollout_corr/probs_pearson_corr"][0],
    ])
    np.testing.assert_allclose(
        prod_two_prompt,
        concat_pearson,
        rtol=1e-7,
        atol=1e-7,
    )
    self.assertGreater(prod_two_prompt, 0.9999)

    # Also verify `sampler_trainer_agreement` directly preserves WeightedMetric
    # and PearsonMetric and reduces identically to the concatenated global batch.
    mb_kept_metrics = [
        common.sampler_trainer_agreement(r, t, m, sampler_is="token")[0]
        for r, t, m in microbatches
    ]
    global_is_metrics, _, _ = common.sampler_trainer_agreement(
        global_r, global_t, global_m, sampler_is="token"
    )
    for k, (global_val, _) in global_is_metrics.items():
      op = mb_kept_metrics[0][k][1]
      vals = [mb[k][0] for mb in mb_kept_metrics]
      np.testing.assert_allclose(
          float(op(vals)),
          float(common._metric_scalar(global_val)),
          rtol=1e-6,
          atol=1e-6,
          err_msg=f"Mismatch for {k}",
      )

  def test_pearson_metric_stacked_microbatches_compute_and_reduce(self):
    mb_easy_r = np.full((4, 8), -0.001, dtype=np.float32)
    mb_easy_t = mb_easy_r + np.array(
        [[1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4]] * 4,
        dtype=np.float32,
    )
    mb_hard_r = np.full((4, 8), -0.700, dtype=np.float32)
    mb_hard_t = mb_hard_r + np.array(
        [[1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4, 1e-4, -1e-4]] * 4,
        dtype=np.float32,
    )
    mask = np.ones((4, 8), dtype=np.int32)
    pm_easy = common.compute_sampler_trainer_agreement_jax(
        jnp.asarray(mb_easy_r), jnp.asarray(mb_easy_t), jnp.asarray(mask)
    )[0]["rollout_corr/probs_pearson_corr"][0]
    pm_hard = common.compute_sampler_trainer_agreement_jax(
        jnp.asarray(mb_hard_r), jnp.asarray(mb_hard_t), jnp.asarray(mask)
    )[0]["rollout_corr/probs_pearson_corr"][0]
    expected = float(
        common.compute_sampler_trainer_agreement_jax(
            jnp.asarray(np.concatenate([mb_easy_r, mb_hard_r], axis=0)),
            jnp.asarray(np.concatenate([mb_easy_t, mb_hard_t], axis=0)),
            jnp.asarray(np.concatenate([mask, mask], axis=0)),
        )[0]["rollout_corr/probs_pearson_corr"][0].compute()
    )

    # Single-microbatch (1, 3) stacked representation matches (3,).
    stacked_single = common.PearsonMetric(
        unreduced_sum=jnp.stack([pm_easy.unreduced_sum], axis=0),
        denominator=jnp.stack([pm_easy.denominator], axis=0),
        eps=pm_easy.eps,
        min_denom=pm_easy.min_denom,
    )
    np.testing.assert_allclose(
        float(stacked_single.compute()),
        float(pm_easy.compute()),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        common.PearsonMetric.reduce([stacked_single]),
        float(pm_easy.compute()),
        rtol=1e-6,
        atol=1e-6,
    )

    # Multi-microbatch (M, 3) stacked representation (MaxText MetricsRecorder).
    stacked_multi = common.PearsonMetric(
        unreduced_sum=jnp.stack(
            [pm_easy.unreduced_sum, pm_hard.unreduced_sum], axis=0
        ),
        denominator=jnp.stack(
            [pm_easy.denominator, pm_hard.denominator], axis=0
        ),
        eps=pm_easy.eps,
        min_denom=pm_easy.min_denom,
    )
    np.testing.assert_allclose(
        float(stacked_multi.compute()), expected, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        common.PearsonMetric.reduce([stacked_multi]),
        expected,
        rtol=1e-7,
        atol=1e-7,
    )
    # Multiple stacked chunks combine identically to a single concatenated pass.
    stacked_hard = common.PearsonMetric(
        unreduced_sum=jnp.stack([pm_hard.unreduced_sum], axis=0),
        denominator=jnp.stack([pm_hard.denominator], axis=0),
        eps=pm_hard.eps,
        min_denom=pm_hard.min_denom,
    )
    np.testing.assert_allclose(
        common.PearsonMetric.reduce([stacked_single, stacked_hard]),
        expected,
        rtol=1e-7,
        atol=1e-7,
    )

    # Zero-count single- and multi-microbatch stacks return 0.0 cleanly.
    zero_single = common.PearsonMetric(
        unreduced_sum=jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32),
        denominator=jnp.zeros((3,), dtype=jnp.float32),
        min_denom=1e-12,
    )
    self.assertEqual(float(zero_single.compute()), 0.0)
    self.assertEqual(common.PearsonMetric.reduce([zero_single]), 0.0)

    zero_stacked = common.PearsonMetric(
        unreduced_sum=jnp.zeros((2, 3), dtype=jnp.float32),
        denominator=jnp.zeros((2, 3), dtype=jnp.float32),
        min_denom=1e-12,
    )
    self.assertEqual(float(zero_stacked.compute()), 0.0)
    self.assertEqual(common.PearsonMetric.reduce([zero_stacked]), 0.0)

    # Zero-variance float32 inputs must stay 0.0 (shifted coordinates avoid
    # 1-ULP cancellation exceeding min_denom=1e-12).
    const_single = common.PearsonMetric(
        unreduced_sum=jnp.zeros((3,), dtype=jnp.float32),
        denominator=jnp.array([366.0, 0.7, 0.7], dtype=jnp.float32),
        min_denom=1e-12,
    )
    self.assertEqual(float(const_single.compute()), 0.0)
    const_stacked = common.PearsonMetric(
        unreduced_sum=jnp.zeros((8, 3), dtype=jnp.float32),
        denominator=jnp.concatenate(
            [
                jnp.zeros((1, 3), dtype=jnp.float32),
                jnp.tile(
                    jnp.array([[128.0, 0.7, 0.7]], dtype=jnp.float32), (7, 1)
                ),
            ],
            axis=0,
        ),
        min_denom=1e-12,
    )
    self.assertEqual(float(const_stacked.compute()), 0.0)

    # Empty (0, 3) and flattened (3*M,) arrays fail fast instead of silently
    # corrupting Pearson.
    bad_empty = common.PearsonMetric(
        unreduced_sum=jnp.zeros((0, 3), dtype=jnp.float32),
        denominator=jnp.zeros((0, 3), dtype=jnp.float32),
        min_denom=1e-12,
    )
    with self.assertRaisesRegex(ValueError, r"shape \(3,\) or \(M, 3\)"):
      bad_empty.compute()
    with self.assertRaisesRegex(ValueError, r"shape \(3,\) or \(M, 3\)"):
      common.PearsonMetric.reduce([bad_empty])

    bad_flattened = common.PearsonMetric(
        unreduced_sum=jnp.zeros((6,), dtype=jnp.float32),
        denominator=jnp.zeros((6,), dtype=jnp.float32),
        min_denom=1e-12,
    )
    with self.assertRaisesRegex(ValueError, r"shape \(3,\) or \(M, 3\)"):
      bad_flattened.compute()
    with self.assertRaisesRegex(ValueError, r"shape \(3,\) or \(M, 3\)"):
      common.PearsonMetric.reduce([bad_flattened])
    with self.assertRaisesRegex(ValueError, "consistent bounds"):
      common.PearsonMetric.reduce([
          pm_easy,
          common.PearsonMetric(
              unreduced_sum=pm_hard.unreduced_sum,
              denominator=pm_hard.denominator,
              min_denom=1e-6,
          ),
      ])


class ProcessIdsTokenMaskTest(absltest.TestCase):

  def test_explicit_token_mask_marks_validity_independent_of_pad_id(self):
    prompt = jnp.array([[0, 5]])
    completion = jnp.array([[6, 0, 7, 0]])  # a real token equal to pad id (0)
    explicit = jnp.array([[1, 1, 1, 1, 1, 0]])
    _, positions, attention, segments = common.process_ids(
        prompt, completion, 0, 255, token_mask=explicit
    )
    np.testing.assert_array_equal(positions, [[0, 1, 2, 3, 4, 4]])
    np.testing.assert_array_equal(segments, explicit)
    expected = np.tril(np.ones((6, 6), dtype=bool))
    expected[:, 5] = False
    np.testing.assert_array_equal(attention[0], expected)
    # Without token_mask the legacy pad-id rule is unchanged.
    _, old_positions, _, old_segments = common.process_ids(
        prompt, completion, 0, 255
    )
    np.testing.assert_array_equal(old_positions, [[0, 0, 1, 1, 2, 2]])
    np.testing.assert_array_equal(old_segments, [[0, 1, 1, 0, 1, 0]])
    with self.assertRaises(ValueError):  # shape must cover prompt+completion
      common.process_ids(
          jnp.array([[1, 2]]),
          jnp.array([[3, 4]]),
          0,
          255,
          token_mask=np.ones((1, 3), bool),
      )
    with self.assertRaises(ValueError):  # exclusive with packed segments
      common.process_ids(
          jnp.array([[1, 2]]),
          jnp.array([[3, 4]]),
          0,
          255,
          token_mask=np.ones((1, 4), bool),
          segment_ids=np.ones((1, 4), np.int32),
          segment_positions=np.arange(4)[None],
      )

  def test_compute_kl_divergence_low_var_kl_extreme_diff_grad(self):
    per_token_logps = jnp.array(
        [-100.0, -50.0, -1.0, 50.0, -jnp.inf], dtype=jnp.float32
    )
    ref_per_token_logps = jnp.array(
        [0.0, 0.0, -1.0, 0.0, -jnp.inf], dtype=jnp.float32
    )
    loss_fn = lambda lp: jnp.sum(
        common.compute_kl_divergence(
            lp, ref_per_token_logps, method="low_var_kl"
        )
    )
    val, grad = jax.value_and_grad(loss_fn)(per_token_logps)
    self.assertTrue(bool(jnp.isfinite(val)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(jnp.square(grad)))))
    # Outside [-20, 20], clipped_diff saturates and gradient goes to 0
    # (never +1).
    self.assertEqual(float(grad[0]), 0.0)
    self.assertEqual(float(grad[1]), 0.0)
    self.assertEqual(float(grad[3]), 0.0)
    self.assertEqual(float(grad[4]), 0.0)

    for method in ("kl", "mse_kl"):
      with self.subTest(method=method):
        m_val, m_grad = jax.value_and_grad(
            lambda lp, m=method: jnp.sum(
                common.compute_kl_divergence(lp, ref_per_token_logps, method=m)
            )
        )(per_token_logps)
        self.assertTrue(bool(jnp.isfinite(m_val)))
        self.assertTrue(bool(jnp.all(jnp.isfinite(m_grad))))
        self.assertEqual(float(m_grad[4]), 0.0)

  def test_compute_entropy_from_logits_nan_and_inf_safe(self):
    logits = jnp.array(
        [
            [[1.0, 2.0, 3.0, -1e9], [0.0, 0.0, -jnp.inf, jnp.nan]],
        ],
        dtype=jnp.float32,
    )
    entropy = common.compute_entropy_from_logits(logits)
    self.assertTrue(bool(jnp.all(jnp.isfinite(entropy))))
    grad_fn = jax.grad(
        lambda x: jnp.sum(common.compute_entropy_from_logits(x))
    )
    grads = grad_fn(logits)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))

  def test_selective_log_softmax_nan_and_inf_safe(self):
    logits = jnp.array(
        [
            [[1.0, 2.0, -1e9], [jnp.nan, -jnp.inf, 0.5]],
        ],
        dtype=jnp.float32,
    )
    index = jnp.array([[1, 0]], dtype=jnp.int32)
    val, grads = jax.value_and_grad(
        lambda x: jnp.sum(common.selective_log_softmax(x, index))
    )(logits)
    self.assertTrue(bool(jnp.isfinite(val)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))

    # Verify that -jnp.inf on an unused vocabulary token does not distort the
    # partition function of valid tokens.
    masked_vocab_logits = jnp.array([[1.0, 2.0, -jnp.inf]], dtype=jnp.float32)
    target_idx = jnp.array([1], dtype=jnp.int32)
    logp = common.selective_log_softmax(masked_vocab_logits, target_idx)
    expected_logp = 2.0 - float(np.log(np.exp(1.0) + np.exp(2.0)))
    self.assertAlmostEqual(float(logp[0]), expected_logp, places=5)

  def test_reduced_loss_agg_matches_aggregate_loss_with_padding_rows(self):
    loss = jnp.array([[1.0, 2.0], [0.0, 0.0]], dtype=jnp.float32)
    mask = jnp.array([[1.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    for mode in ("sequence-mean-token-mean", "sequence-mean-token-scale"):
      with self.subTest(mode=mode):
        agg = common.aggregate_loss(loss, mask, mode)
        reduced = common.reduced_loss_agg(loss, mask, mode)
        self.assertAlmostEqual(float(agg.compute()), float(reduced), places=6)

  def test_compute_kl_divergence_infinite_ref_penalty(self):
    per_token_logps = jnp.array([-2.0], dtype=jnp.float32)
    ref_per_token_logps = jnp.array([-jnp.inf], dtype=jnp.float32)
    kl = common.compute_kl_divergence(
        per_token_logps, ref_per_token_logps, method="kl"
    )
    # Ref prob is 0 (-inf), so KL penalty should be strongly positive, not 0.0.
    self.assertGreater(float(kl[0]), 0.0)
    self.assertTrue(bool(jnp.isfinite(kl[0])))

  def test_compute_kl_divergence_detached_reward_slot_semantics(self):
    # Exact finite-simplex check for E_p[stop_gradient(k) * grad_z log p].
    z_q = jnp.array([0.8, -0.3, 0.2, -1.1, 0.4], dtype=jnp.float32)
    log_q = jax.nn.log_softmax(z_q)
    q = jnp.exp(log_q)

    # Function default remains "low_var_kl" for direct callers.
    z_off = z_q + jnp.array([0.4, -0.2, 0.1, -0.3, 0.0], dtype=jnp.float32)
    log_p_off = jax.nn.log_softmax(z_off)
    np.testing.assert_allclose(
        common.compute_kl_divergence(log_p_off, log_q),
        common.compute_kl_divergence(log_p_off, log_q, method="low_var_kl"),
        atol=1e-6,
    )

    def reward_slot_grad(z: jax.Array, method: str) -> jax.Array:
      def surrogate(z_live: jax.Array, z_detached: jax.Array) -> jax.Array:
        log_p = jax.nn.log_softmax(z_live)
        log_p_sg = jax.nn.log_softmax(z_detached)
        p_sg = jnp.exp(log_p_sg)
        k_sg = common.compute_kl_divergence(log_p_sg, log_q, method=method)
        return jnp.sum(p_sg * k_sg * log_p)

      return jax.grad(surrogate, argnums=0)(z, z)

    grad_kl_pq = jax.grad(
        lambda z: jnp.sum(jax.nn.softmax(z) * (jax.nn.log_softmax(z) - log_q))
    )(z_off)
    grad_kl_qp = jax.grad(
        lambda z: jnp.sum(q * (log_q - jax.nn.log_softmax(z)))
    )(z_off)

    # In a detached reward slot, "kl" (k1) yields exact grad KL(p || q),
    # pulling p back toward q, whereas "low_var_kl" (k3) yields
    # grad(KL(p || q) - KL(q || p)).
    g_kl = reward_slot_grad(z_off, "kl")
    g_k3 = reward_slot_grad(z_off, "low_var_kl")
    np.testing.assert_allclose(g_kl, grad_kl_pq, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        g_k3, grad_kl_pq - grad_kl_qp, rtol=1e-5, atol=1e-5
    )
    self.assertGreater(float(jnp.dot(g_kl, z_off - z_q)), 0.0)

    # At p == q, "kl" has Fisher curvature F = diag(q) - q q^T
    # (positive-definite on the simplex tangent space; PSD in logits with a
    # null direction along the constant logit shift), while "low_var_kl" has
    # zero Hessian (F - F = 0).
    h_kl = jax.jacfwd(lambda z: reward_slot_grad(z, "kl"))(z_q)
    h_k3 = jax.jacfwd(lambda z: reward_slot_grad(z, "low_var_kl"))(z_q)
    fisher = jnp.diag(q) - jnp.outer(q, q)
    np.testing.assert_allclose(h_kl, fisher, rtol=1e-5, atol=1e-5)
    eigvals = np.linalg.eigvalsh(np.asarray(h_kl))
    self.assertGreater(float(eigvals[1]), 1e-3)
    np.testing.assert_allclose(h_k3, jnp.zeros_like(fisher), atol=1e-5)

    # For a suppressed token (p_0 < q_0), gradient descent (-grad) under "kl"
    # raises its logit back toward z_q[0], whereas "low_var_kl" pushes it
    # further down (wrong restoring direction).
    z_suppressed = z_q.at[0].add(-1.5)
    self.assertLess(float(reward_slot_grad(z_suppressed, "kl")[0]), -1e-3)
    self.assertGreater(
        float(reward_slot_grad(z_suppressed, "low_var_kl")[0]), 1e-3
    )

  def test_selective_log_softmax_nan_does_not_inflate_normalizer(self):
    logits = jnp.array([[-5.0, -10.0, jnp.nan]], dtype=jnp.float32)
    target = jnp.array([0], dtype=jnp.int32)
    logp = common.selective_log_softmax(logits, target)
    expected_logp = -5.0 - float(np.log(np.exp(-5.0) + np.exp(-10.0)))
    self.assertAlmostEqual(float(logp[0]), expected_logp, places=4)

  def test_reduced_loss_agg_all_zero_mask_autodiff_safe(self):
    loss = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    all_zero_mask = jnp.zeros_like(loss)
    for mode in ("sequence-mean-token-mean", "sequence-mean-token-scale"):
      with self.subTest(mode=mode):
        val, grad = jax.value_and_grad(
            lambda l, m=mode: common.reduced_loss_agg(l, all_zero_mask, m)
        )(loss)
        self.assertEqual(float(val), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))
        self.assertTrue(bool(jnp.all(grad == 0.0)))

  def test_decode_routed_experts_jax_matches_host_decoder(self):
    from tunix.rl.common import packing  # pylint: disable=g-import-not-at-top

    rng = np.random.default_rng(42)
    # 1. Mode 1: uint8 [B, T, L, K]
    raw_u8 = rng.integers(-1, 255, size=(2, 8, 4, 6), dtype=np.int16)
    raw_u8[:, -2:] = -1
    enc_u8 = packing.encode_routed_experts(raw_u8)
    self.assertEqual(enc_u8.dtype, np.uint8)
    self.assertEqual(enc_u8.ndim, 4)
    jax_u8 = jax.jit(common.decode_routed_experts_jax)(jnp.asarray(enc_u8))
    self.assertEqual(jax_u8.dtype, jnp.int32)
    np.testing.assert_array_equal(np.asarray(jax_u8), raw_u8.astype(np.int32))

    # 2. Mode 2: uint10 [B, T, L, K//4, 5] and non-div4
    # [B, T, L, 1, ceil(10*K/8)] across all K % 4 in {0, 1, 2, 3} remainder
    # classes (including pure tail K < 4).
    for k_u10, expected_trailing in (
        (1, (1, 2)),
        (2, (1, 3)),
        (3, (1, 4)),
        (5, (1, 7)),
        (6, (1, 8)),
        (7, (1, 9)),
        (8, (2, 5)),
        (10, (1, 13)),
    ):
      raw_u10 = rng.integers(-1, 1023, size=(2, 8, 4, k_u10), dtype=np.int16)
      raw_u10[0, 0, 0, 0] = 777
      raw_u10[:, -2:] = -1
      enc_u10 = packing.encode_routed_experts(raw_u10, batched=True)
      self.assertEqual(enc_u10.dtype, np.uint8)
      self.assertEqual(enc_u10.shape, (2, 8, 4, *expected_trailing))
      jax_u10 = jax.jit(common.decode_routed_experts_jax)(jnp.asarray(enc_u10))
      self.assertEqual(jax_u10.dtype, jnp.int32)
      np.testing.assert_array_equal(
          np.asarray(jax_u10), raw_u10.astype(np.int32)
      )

    # 3. Raw int16 [B, T, L, K]
    raw_i16 = rng.integers(-1, 2048, size=(2, 8, 4, 8), dtype=np.int16)
    jax_i16 = jax.jit(common.decode_routed_experts_jax)(jnp.asarray(raw_i16))
    self.assertEqual(jax_i16.dtype, jnp.int32)
    np.testing.assert_array_equal(np.asarray(jax_i16), raw_i16.astype(np.int32))

    # 4. Batched uint8 with K == 5 [B, T, L, 5] must decode as 4D uint8 (and
    # never collide with unbatched 4D uint10 [T, L, K // 4, 5]).
    raw_k5 = rng.integers(-1, 255, size=(2, 8, 4, 5), dtype=np.int16)
    raw_k5[:, -2:] = -1
    enc_k5 = packing.encode_routed_experts(raw_k5, batched=True)
    self.assertEqual(enc_k5.dtype, np.uint8)
    self.assertEqual(enc_k5.shape, (2, 8, 4, 5))
    jax_k5 = jax.jit(common.decode_routed_experts_jax)(jnp.asarray(enc_k5))
    self.assertEqual(jax_k5.dtype, jnp.int32)
    self.assertEqual(jax_k5.shape, (2, 8, 4, 5))
    np.testing.assert_array_equal(np.asarray(jax_k5), raw_k5.astype(np.int32))

    # 5. Non-batched ranks fail loud with ValueError.
    with self.assertRaisesRegex(ValueError, "expects a batched"):
      common.decode_routed_experts_jax(jnp.zeros((8, 4, 5), dtype=jnp.uint8))
    with self.assertRaisesRegex(ValueError, "expects a batched"):
      common.decode_routed_experts_jax(jnp.zeros((8, 4, 5), dtype=jnp.int16))

  def test_compute_per_token_logps_decodes_compact_routed_experts(self):
    from tunix.rl.common import packing  # pylint: disable=g-import-not-at-top

    captured_forced: list[np.ndarray] = []

    class _RoutedCapturingModel(nnx.Module):

      def __call__(
          self,
          x,
          positions=None,
          cache=None,
          attention_mask=None,
          forced_routed_experts=None,
      ):
        del positions, attention_mask
        if forced_routed_experts is None:
          raise ValueError("forced_routed_experts must be provided.")
        if forced_routed_experts.dtype != jnp.int32:
          raise ValueError(
              f"Expected int32 forced_routed_experts, got"
              f" {forced_routed_experts.dtype}."
          )
        jax.debug.callback(
            lambda arr: captured_forced.append(np.asarray(arr)),
            forced_routed_experts,
        )
        # Modulate logits deterministically from forced_routed_experts so
        # per_token_logps depends on exact decoded routing IDs.
        routing_bias = jnp.sum(
            forced_routed_experts.astype(jnp.float32), axis=(-2, -1)
        )[..., None]
        vocab_ramp = jnp.arange(16, dtype=jnp.float32)[None, None, :]
        logits = (x[..., None].astype(jnp.float32) + routing_bias * 0.01) * (
            vocab_ramp * 0.1
        )
        return logits, cache

    model = _RoutedCapturingModel()
    graphdef, state = nnx.split(model)
    prompt_tokens = jnp.array([[1, 2], [3, 4]], dtype=jnp.int32)
    completion_tokens = jnp.array([[5, 6, 7], [8, 9, 10]], dtype=jnp.int32)

    rng = np.random.default_rng(99)
    for top_k, max_expert, mode in (
        (4, 128, "uint8"),
        (5, 200, "uint8"),
        (8, 512, "uint10"),
        (10, 512, "uint10"),
    ):
      with self.subTest(top_k=top_k, mode=mode):
        raw_i16 = rng.integers(
            -1, max_expert, size=(2, 5, 3, top_k), dtype=np.int16
        )
        raw_i16[:, -1] = -1
        if mode == "uint10":
          raw_i16[0, 0, 0, 0] = 383
        compact = packing.encode_routed_experts(
            raw_i16, mode=mode, batched=True
        )
        self.assertEqual(compact.dtype, np.uint8)

        captured_forced.clear()
        logps_i16 = common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens,
            completion_tokens,
            pad_id=0,
            eos_id=-1,
            routed_experts=jnp.asarray(raw_i16),
        )
        jax.block_until_ready(logps_i16)
        self.assertLen(captured_forced, 1)
        expected_forced = captured_forced[0]
        np.testing.assert_array_equal(
            expected_forced, raw_i16.astype(np.int32)
        )

        captured_forced.clear()
        logps_compact = common.compute_per_token_logps(
            graphdef,
            state,
            prompt_tokens,
            completion_tokens,
            pad_id=0,
            eos_id=-1,
            routed_experts=jnp.asarray(compact),
        )
        jax.block_until_ready(logps_compact)
        self.assertLen(captured_forced, 1)
        np.testing.assert_array_equal(captured_forced[0], expected_forced)
        np.testing.assert_array_equal(
            np.asarray(logps_compact), np.asarray(logps_i16)
        )


class ScoreCenteringTest(parameterized.TestCase):

  def test_selective_log_softmax_3d_topk_matches_per_column(self):
    # A clip-boundary logit, NaN and +/-inf, also at the top-k ids.
    raw_logits = [[
        [1.0, 2.0, -1e9, 0.0],
        [jnp.nan, -jnp.inf, 0.5, -1.0],
        [jnp.inf, 0.0, 1.0, jnp.nan],
    ]]
    topk_ids = jnp.array([[[1, 2], [2, 3], [0, 3]]], dtype=jnp.int32)
    for dtype in (jnp.float32, jnp.bfloat16):
      with self.subTest(dtype=jnp.dtype(dtype).name):
        logits = jnp.array(raw_logits, dtype=dtype)
        topk_logps = common.selective_log_softmax(logits, topk_ids)
        for k in range(topk_ids.shape[-1]):
          np.testing.assert_allclose(
              topk_logps[..., k],
              common.selective_log_softmax(logits, topk_ids[..., k]),
              rtol=1e-6,
          )
        grads = jax.grad(
            lambda x: common.selective_log_softmax(x, topk_ids).sum()
        )(logits)
        self.assertTrue(np.isfinite(topk_logps).all())
        self.assertTrue(np.isfinite(grads).all())

  def test_chunked_topk_logps_match_unchunked(self):
    vocab_size, hidden_dim, nan_token = 8, 4, 7

    class EmbedModel(nnx.Module):
      """Per-token model whose `nan_token` hidden state is NaN."""

      def __init__(self):
        embed = jax.random.normal(jax.random.key(0), (vocab_size, hidden_dim))
        self.embed = nnx.Param(embed.at[nan_token].set(jnp.nan))
        self.head = nnx.Param(
            jax.random.normal(jax.random.key(1), (hidden_dim, vocab_size))
        )

      def compute_final_logits(self, hidden):
        return hidden @ self.head[...]

      def __call__(
          self, tokens, positions, cache, attention_mask, skip_lm_head=False
      ):
        del positions, cache, attention_mask
        hidden = self.embed[...][tokens]
        logits = hidden if skip_lm_head else self.compute_final_logits(hidden)
        return logits, None

    graphdef, state = nnx.split(EmbedModel())
    prompt_tokens = jnp.array([[1, 2], [3, 4]], dtype=jnp.int32)
    # The completion length (5) is not a multiple of the chunk sizes below. In
    # row 1 the NaN hidden state of `nan_token` predicts completion position 2.
    completion_tokens = jnp.array(
        [[1, 2, 3, 4, 5], [6, nan_token, 1, 2, 3]], dtype=jnp.int32
    )
    # Column 0 is the sampled token itself.
    topk_token_ids = (
        jnp.stack([completion_tokens + k for k in range(3)], axis=-1)
        % vocab_size
    )
    finite = np.ones(completion_tokens.shape, dtype=bool)
    finite[1, 2] = False

    def run(state, chunk_size, return_entropy=False, stop_gradient=True):
      return common.compute_per_token_logps(
          graphdef,
          state,
          prompt_tokens,
          completion_tokens,
          pad_id=0,
          eos_id=-1,
          stop_gradient=stop_gradient,
          return_entropy=return_entropy,
          temperature=0.7,
          chunk_size=chunk_size,
          topk_token_ids=topk_token_ids,
      )

    (ref_logps, ref_entropy), ref_topk = run(state, 0, return_entropy=True)
    np.testing.assert_allclose(ref_topk[..., 0], ref_logps, rtol=1e-6)
    for chunk_size in (2, 8):
      with self.subTest(chunk_size=chunk_size):
        logps, topk = run(state, chunk_size)
        (_, entropy), topk_with_entropy = run(
            state, chunk_size, return_entropy=True
        )
        np.testing.assert_array_equal(topk_with_entropy, topk)
        for out, ref in ((logps, ref_logps), (entropy, ref_entropy)):
          self.assertTrue(np.isfinite(out).all())
          np.testing.assert_allclose(out[finite], ref[finite], atol=1e-5)
        np.testing.assert_allclose(topk[finite], ref_topk[finite], atol=1e-5)
        # The non-finite hidden state is zeroed, so that position is uniform.
        np.testing.assert_allclose(
            topk[1, 2], np.full(3, -np.log(vocab_size)), rtol=1e-5
        )

    grads = jax.grad(lambda s: run(s, 2, stop_gradient=False)[1].sum())(state)
    for grad in jax.tree.leaves(grads):
      self.assertTrue(np.isfinite(grad).all())

  @parameterized.parameters(
      dict(sampler_is=None, threshold=2.0),
      dict(sampler_is="token", threshold=2.0),
      dict(sampler_is="token", threshold=0.5),
      dict(sampler_is="token", threshold=None),
  )
  def test_score_centering_matches_full_vocab_gradient(
      self, sampler_is, threshold
  ):
    vocab_size, top_k = 16, 4
    rng = np.random.default_rng(42)
    z_q = jnp.asarray(rng.normal(size=(1, 2, vocab_size)), dtype=jnp.float32)
    z_p = jnp.asarray(rng.normal(size=(1, 2, vocab_size)), dtype=jnp.float32)
    q_logps = jax.nn.log_softmax(z_q, axis=-1)
    topk_q_logps, topk_ids = jax.lax.top_k(q_logps, top_k)

    def topk_loss(logits):
      trainer_topk_logps = common.selective_log_softmax(logits, topk_ids)
      correction, _ = common.compute_score_centering_correction(
          trainer_topk_logps, topk_q_logps, sampler_is, threshold, eps=1e-12
      )
      return correction.sum()

    def full_vocab_loss(logits):
      # Expected (clipped-IS-weighted) score under q_hat, which keeps the
      # sampler's top-k probabilities and rescales the trainer's tail.
      p_logps = jax.nn.log_softmax(logits, axis=-1)
      p = jax.lax.stop_gradient(jnp.exp(p_logps))
      q = jnp.exp(q_logps)
      head = (jnp.arange(vocab_size) == topk_ids[..., None]).any(axis=-2)
      rho = (1 - jnp.where(head, q, 0).sum(-1, keepdims=True)) / (
          1 - jnp.where(head, p, 0).sum(-1, keepdims=True)
      )
      q_hat = jnp.where(head, q, rho * p)
      w = jnp.where(head, p / q, 1 / rho)
      if sampler_is == "token":
        w = jnp.minimum(w, jnp.inf if threshold is None else threshold)
      else:
        w = jnp.ones_like(w)
      return jnp.sum(jax.lax.stop_gradient(q_hat * w) * p_logps)

    np.testing.assert_allclose(
        jax.grad(topk_loss)(z_p),
        jax.grad(full_vocab_loss)(z_p),
        rtol=1e-5,
        atol=1e-6,
    )

  def test_score_centering_padded_slots_and_weighted_metrics(self):
    # Position 0 has two valid slots (0.6 + 0.2 = 0.8); position 1 is all -inf
    # padding despite completion_mask=1 and must be excluded from denominators.
    sampler_topk_logps = jnp.array(
        [[[jnp.log(0.6), jnp.log(0.2), -jnp.inf], [-jnp.inf] * 3]],
        dtype=jnp.float32,
    )
    topk_ids = jnp.array([[[4, 7, 0], [0, 0, 0]]], dtype=jnp.int32)
    mask = jnp.array([[1.0, 1.0]], dtype=jnp.float32)

    def run(logits, m):
      trainer_topk_logps = common.selective_log_softmax(logits, topk_ids)
      return common.compute_score_centering_correction(
          trainer_topk_logps,
          sampler_topk_logps,
          "token",
          2.0,
          eps=1e-6,
          completion_mask=m,
      )

    logits = jnp.ones((1, 2, 16), dtype=jnp.float32)
    value, grads = jax.value_and_grad(lambda x: run(x, mask)[0].sum())(logits)
    self.assertTrue(np.isfinite(value) and np.isfinite(grads).all())

    _, stats = run(logits, mask)
    hm_q = stats["rollout_corr/score_centering/head_mass_q_mean"]
    self.assertAlmostEqual(float(hm_q.denominator), 1.0)
    self.assertAlmostEqual(float(hm_q.compute()), 0.8, places=5)

    _, empty_stats = run(logits, jnp.zeros_like(mask))
    combined = common.global_weighted_mean(
        [hm_q, empty_stats["rollout_corr/score_centering/head_mass_q_mean"]]
    )
    self.assertAlmostEqual(float(combined), 0.8, places=5)

  def test_packed_compute_per_token_logps_with_topk(self):
    vocab_size, dim = 11, 4

    class EmbedModel(nnx.Module):

      def __init__(self):
        rng = np.random.default_rng(7)
        self.emb = nnx.Param(
            jnp.asarray(rng.normal(size=(vocab_size, dim)), dtype=jnp.float32)
        )
        self.proj = nnx.Param(
            jnp.asarray(rng.normal(size=(dim, vocab_size)), dtype=jnp.float32)
        )

      def compute_final_logits(self, h):
        return h @ self.proj[...]

      def __call__(
          self, x, positions, cache, attention_mask, skip_lm_head=False
      ):
        del positions, cache, attention_mask
        h = self.emb[...][x]
        return (h if skip_lm_head else self.compute_final_logits(h)), None

    graphdef, state = nnx.split(EmbedModel())
    prompt_tokens = jnp.zeros((2, 0), dtype=jnp.int32)
    packed_tokens = jnp.array(
        [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], dtype=jnp.int32
    )
    segment_ids = jnp.array(
        [[1, 1, 1, 2, 2, 0], [0, 1, 1, 2, 2, 2]], dtype=jnp.int32
    )
    segment_positions = jnp.array(
        [[0, 1, 2, 0, 1, 0], [0, 0, 1, 0, 1, 2]], dtype=jnp.int32
    )
    topk_token_ids = (
        jnp.stack([packed_tokens, packed_tokens + 2, packed_tokens], axis=-1)
        % vocab_size
    )

    def run(s, chunk_size, return_entropy=False, stop_gradient=True):
      return common.compute_per_token_logps(
          graphdef,
          s,
          prompt_tokens,
          packed_tokens,
          pad_id=0,
          eos_id=-1,
          stop_gradient=stop_gradient,
          return_entropy=return_entropy,
          segment_ids=segment_ids,
          segment_positions=segment_positions,
          temperature=0.8,
          chunk_size=chunk_size,
          topk_token_ids=topk_token_ids,
      )

    (ref_logps, ref_ent), ref_topk = run(state, 0, return_entropy=True)
    self.assertEqual(ref_topk.shape, (2, 6, 3))
    np.testing.assert_array_equal(ref_topk[:, 0, :], 0.0)
    np.testing.assert_array_equal(ref_logps[1, 1], 0.0)
    np.testing.assert_array_equal(ref_topk[1, 1, :], 0.0)
    np.testing.assert_allclose(ref_topk[..., 0], ref_logps, rtol=1e-6)
    (chk_logps, chk_ent), chk_topk = run(state, 2, return_entropy=True)
    np.testing.assert_allclose(chk_logps, ref_logps, atol=1e-5)
    np.testing.assert_array_equal(chk_ent[:, 0], 0.0)
    np.testing.assert_allclose(chk_ent[:, 1:], ref_ent[:, 1:], atol=1e-5)
    np.testing.assert_allclose(chk_topk, ref_topk, atol=1e-5)

    def loss_fn(s, chunk_size):
      logps, topk = run(s, chunk_size, stop_gradient=False)
      return logps.sum() + 0.5 * topk.sum()

    ref_grads = jax.grad(loss_fn)(state, 0)
    chk_grads = jax.grad(loss_fn)(state, 2)
    for rg, cg in zip(jax.tree.leaves(ref_grads), jax.tree.leaves(chk_grads)):
      np.testing.assert_allclose(cg, rg, rtol=1e-5, atol=1e-5)

    with self.assertRaisesRegex(ValueError, "topk_token_ids"):
      common.compute_per_token_logps(
          graphdef,
          state,
          prompt_tokens,
          packed_tokens,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=segment_positions,
          topk_token_ids=topk_token_ids[:, 1:, :],
      )

    # Packed mode with non-empty prompt_tokens checks input_tokens.shape.
    nonempty_prompt = jnp.array([[1, 2], [6, 5]], dtype=jnp.int32)
    packed_comp = jnp.array([[3, 4, 5, 6], [4, 3, 2, 1]], dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, "topk_token_ids"):
      common.compute_per_token_logps(
          graphdef,
          state,
          nonempty_prompt,
          packed_comp,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=segment_positions,
          topk_token_ids=topk_token_ids[:, 2:, :],
      )
    full_ref, full_ref_topk = common.compute_per_token_logps(
        graphdef,
        state,
        nonempty_prompt,
        packed_comp,
        pad_id=0,
        eos_id=-1,
        segment_ids=segment_ids,
        segment_positions=segment_positions,
        temperature=0.8,
        chunk_size=0,
        topk_token_ids=topk_token_ids,
    )
    full_chk, full_chk_topk = common.compute_per_token_logps(
        graphdef,
        state,
        nonempty_prompt,
        packed_comp,
        pad_id=0,
        eos_id=-1,
        segment_ids=segment_ids,
        segment_positions=segment_positions,
        temperature=0.8,
        chunk_size=2,
        topk_token_ids=topk_token_ids,
    )
    np.testing.assert_allclose(full_chk, full_ref, atol=1e-5)
    np.testing.assert_allclose(full_chk_topk, full_ref_topk, atol=1e-5)


if __name__ == "__main__":
  absltest.main()
