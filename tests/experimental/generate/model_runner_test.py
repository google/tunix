# Copyright 2026 The Tunix Authors.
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

import dataclasses
import math
import os
import re
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.common import datatypes
from tunix.experimental.generate import configs
from tunix.experimental.generate import model_runner as model_runner_lib
from tunix.experimental.generate import request as request_lib
from tunix.models import paged_attention
from tunix.tests import test_common as tc
from tunix.utils import reshard

# Splitting the sampled rows across DP groups needs up to 4 devices.
os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'


def _logits(row: list[float], num_rows: int = 1) -> jnp.ndarray:
  """Returns `[num_rows, vocab]` logits, repeating `row`."""
  return jnp.tile(jnp.array(row, dtype=jnp.float32), (num_rows, 1))


def _transformer(seed: int = 0, **config_kwargs) -> tc.ToyTransformer:
  return tc.ToyTransformer(
      config=tc.ModelConfig(**config_kwargs), rngs=nnx.Rngs(seed)
  )


def _mesh() -> jax.sharding.Mesh:
  return jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))


def _default_cache_config(
    mesh: jax.sharding.Mesh,
) -> tuple[configs.CacheConfig, dict[str, datatypes.CacheGeometry]]:
  geometries = {
      'cache_0': datatypes.CacheGeometry(num_kv_heads=2, head_dim=8),
  }
  dp_size = math.prod(
      mesh.shape[a] for a in mesh.axis_names if a in ('dp', 'fsdp', 'data')
  )
  page_bytes = 4 * 4 * 8 * 4
  cache_config = configs.CacheConfig(
      max_device_size_gib=(max(2, dp_size) * 4 * page_bytes) / (1 << 30),
      max_host_size_gib=0.0,
      page_size=4,
      dtype=jnp.float32,
  )
  return cache_config, geometries


def _runner(
    transformer: nnx.Module,
    *,
    cache_config: configs.CacheConfig | None = None,
    cache_geometries: dict[str, datatypes.CacheGeometry] | None = None,
    **config_kwargs,
) -> model_runner_lib.ModelRunner:
  config_kwargs.setdefault('max_top_k', 8)
  config_kwargs.setdefault('mesh', _mesh())
  if cache_config is None or cache_geometries is None:
    default_cfg, default_geoms = _default_cache_config(config_kwargs['mesh'])
    cache_config = cache_config or default_cfg
    cache_geometries = cache_geometries or default_geoms
  return model_runner_lib.ModelRunner(
      transformer,
      configs.ModelRunnerConfig(**config_kwargs),
      cache_config,
      cache_geometries,
  )


def _params(**kwargs) -> request_lib.SamplingParams:
  return request_lib.SamplingParams(max_tokens=8, **kwargs)


def _metadata(
    *params: request_lib.SamplingParams,
    num_rows: int | None = None,
    max_top_k: int = 8,
) -> model_runner_lib.SamplingMetadata:
  n = len(params)
  return model_runner_lib.SamplingMetadata.from_sampling_params(
      params,
      num_rows or n,
      max_top_k,
      distribution=np.array([[n, n, n]], dtype=np.int32),
  )


class SamplingMetadataTest(absltest.TestCase):

  def test_packs_each_request_into_its_row(self):
    metadata = _metadata(
        _params(temperature=0.0),
        _params(temperature=0.7, top_p=0.9, top_k=3),
    )

    np.testing.assert_allclose(metadata.temperature, [0.0, 0.7])
    np.testing.assert_allclose(metadata.top_p, [1.0, 0.9])
    np.testing.assert_array_equal(metadata.top_k, [8, 3])

  def test_unset_top_k_falls_back_to_max_top_k(self):
    metadata = _metadata(_params())

    np.testing.assert_array_equal(metadata.top_k, [8])

  def test_padding_rows_sample_greedily(self):
    metadata = _metadata(_params(temperature=0.7), num_rows=3)

    np.testing.assert_allclose(metadata.temperature, [0.7, 0.0, 0.0])
    np.testing.assert_allclose(metadata.top_p, [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(metadata.top_k, [8, 1, 1])

  def test_more_requests_than_rows_raises(self):
    with self.assertRaisesRegex(ValueError, 'rows'):
      _metadata(_params(), _params(), num_rows=1)

  def test_top_k_above_max_top_k_raises(self):
    with self.assertRaisesRegex(ValueError, 'max_top_k'):
      _metadata(_params(top_k=9))

  def test_no_max_top_k_allows_any_top_k(self):
    metadata = _metadata(_params(top_k=100), _params(), max_top_k=-1)

    # An unset `top_k` inherits the engine's lack of a limit.
    np.testing.assert_array_equal(metadata.top_k, [100, -1])

  def test_unconstrained_requires_no_top_k_or_top_p_truncation(self):
    greedy = _params(temperature=0.0, top_k=1, top_p=0.5)
    for metadata, expected in (
        (_metadata(_params(), greedy, num_rows=4, max_top_k=-1), True),
        (_metadata(_params(), max_top_k=0), True),
        (_metadata(_params(), max_top_k=8), False),
        (_metadata(_params(), _params(top_k=2), max_top_k=-1), False),
        (_metadata(_params(), _params(top_p=0.9), max_top_k=-1), False),
    ):
      self.assertIs(metadata.unconstrained, expected)


class TopLogprobsTest(parameterized.TestCase):

  def _sample(self, logits, metadata, num_top_logprobs, max_top_k=8):
    tokens, logp, top_token_ids, top_logprobs = model_runner_lib.sample(
        logits,
        jax.random.PRNGKey(0),
        metadata,
        max_top_k=max_top_k,
        return_logprobs=True,
        num_top_logprobs=num_top_logprobs,
    )
    assert logp is not None
    assert top_token_ids is not None and top_logprobs is not None
    return tokens, logp, top_token_ids, top_logprobs

  @parameterized.named_parameters(
      ('top_k_path', 8, dict(top_k=4)),
      ('unconstrained', -1, dict()),
  )
  def test_returns_the_most_likely_tokens(self, max_top_k, row_kwargs):
    logits = jnp.array(
        [[0.0, 3.0, 1.0, 2.0], [4.0, 0.0, 1.0, -1.0]], dtype=jnp.float32
    )
    metadata = _metadata(
        _params(temperature=0.5, **row_kwargs),
        _params(temperature=0.0, **row_kwargs),
        max_top_k=max_top_k,
    )

    tokens, _, top_token_ids, top_logprobs = self._sample(
        logits, metadata, 3, max_top_k=max_top_k
    )

    self.assertEqual(top_token_ids.shape, (2, 3))
    self.assertEqual(top_token_ids.dtype, jnp.int32)
    np.testing.assert_array_equal(top_token_ids, [[1, 3, 2], [0, 2, 1]])
    # Greedy row 1 samples its most likely token.
    self.assertEqual(int(tokens[1]), 0)
    # Row 0 is scaled by its temperature; greedy row 1 is not scaled.
    expected = np.stack([
        jax.nn.log_softmax(logits[0] / 0.5)[top_token_ids[0]],
        jax.nn.log_softmax(logits[1])[top_token_ids[1]],
    ])
    np.testing.assert_allclose(top_logprobs, expected, rtol=1e-6, atol=1e-6)

  def test_ignores_top_k_and_top_p(self):
    probs = jnp.array([0.5, 0.3, 0.2], dtype=jnp.float32)
    metadata = _metadata(_params(top_k=1, top_p=0.1))

    _, logp, top_token_ids, top_logprobs = self._sample(
        jnp.log(probs)[None], metadata, 3
    )

    # Sampled logprob is post-filter (top_k=1 -> deterministic -> log(1)=0.0),
    # while top_logprobs remains full-vocab temperature-scaled log pi_old.
    np.testing.assert_allclose(logp, [0.0], atol=1e-6)
    np.testing.assert_array_equal(top_token_ids[0], [0, 1, 2])
    np.testing.assert_allclose(
        top_logprobs, jnp.log(probs)[top_token_ids], rtol=1e-6
    )

  @parameterized.named_parameters(
      ('top_k_path', 8, dict(top_k=4)),
      ('unconstrained', -1, dict()),
  )
  def test_top_logprobs_span_blocks(self, max_top_k, row_kwargs):
    # Wider than one `_top_k` block, so it takes the two-stage path.
    vocab_size = 20000
    logits = jax.random.normal(
        jax.random.PRNGKey(1), (2, vocab_size), dtype=jnp.float32
    )
    metadata = _metadata(
        _params(temperature=0.7, **row_kwargs),
        _params(temperature=0.0, **row_kwargs),
        max_top_k=max_top_k,
    )

    tokens, _, top_token_ids, top_logprobs = self._sample(
        logits, metadata, 10, max_top_k
    )

    if 'top_k' in row_kwargs:
      # Sampling still only draws from the `top_k` most likely tokens.
      _, candidates = jax.lax.top_k(logits[0], row_kwargs['top_k'])
      self.assertIn(int(tokens[0]), np.asarray(candidates).tolist())
    self.assertEqual(int(tokens[1]), int(jnp.argmax(logits[1])))
    _, expected_ids = jax.lax.top_k(logits, 10)
    np.testing.assert_array_equal(top_token_ids, expected_ids)
    expected = np.stack([
        jax.nn.log_softmax(logits[0] / 0.7)[top_token_ids[0]],
        jax.nn.log_softmax(logits[1])[top_token_ids[1]],
    ])
    np.testing.assert_allclose(top_logprobs, expected, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ('top_k_path', 8, dict(top_k=4)),
      ('block_sampler', -1, dict()),
  )
  def test_vocab_size_top_logprobs_return_every_token(
      self, max_top_k, row_kwargs
  ):
    # 300 tokens pad out to two blocks.
    vocab_size = 300
    logits = jax.random.normal(
        jax.random.PRNGKey(2), (2, vocab_size), dtype=jnp.float32
    )
    metadata = _metadata(
        _params(temperature=0.7, **row_kwargs),
        _params(temperature=0.0, **row_kwargs),
        max_top_k=max_top_k,
    )

    tokens, logp, top_token_ids, top_logprobs = self._sample(
        logits, metadata, vocab_size, max_top_k
    )

    _, expected_ids = jax.lax.top_k(logits, vocab_size)
    np.testing.assert_array_equal(top_token_ids, expected_ids)
    expected = np.stack([
        jax.nn.log_softmax(logits[0] / 0.7),
        jax.nn.log_softmax(logits[1]),
    ])
    np.testing.assert_allclose(
        top_logprobs,
        np.take_along_axis(expected, np.asarray(top_token_ids), axis=-1),
        rtol=1e-5,
        atol=1e-5,
    )
    if 'top_k' in row_kwargs:
      top_k_logits, top_k_ids = jax.lax.top_k(logits[0] / 0.7, row_kwargs['top_k'])
      top_k_logp = jax.nn.log_softmax(top_k_logits)
      pos0 = int(np.where(np.asarray(top_k_ids) == int(tokens[0]))[0][0])
      expected_logp = np.array([
          float(top_k_logp[pos0]),
          float(expected[1, int(tokens[1])]),
      ])
    else:
      expected_logp = np.take_along_axis(
          expected, np.asarray(tokens)[:, None], axis=-1
      )[:, 0]
    np.testing.assert_allclose(
        logp,
        expected_logp,
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.named_parameters(
      ('top_k_path', 8),
      ('unconstrained', -1),
  )
  def test_no_top_logprobs_by_default(self, max_top_k):
    _, logp, top_token_ids, top_logprobs = model_runner_lib.sample(
        jnp.zeros((1, 4), dtype=jnp.float32),
        jax.random.PRNGKey(0),
        _metadata(_params(), max_top_k=max_top_k),
        max_top_k=max_top_k,
        return_logprobs=True,
    )

    self.assertIsNotNone(logp)
    self.assertIsNone(top_token_ids)
    self.assertIsNone(top_logprobs)

  @parameterized.parameters(-1, 5)
  def test_num_top_logprobs_outside_the_vocab_raises(self, num_top_logprobs):
    with self.assertRaisesRegex(ValueError, 'between 0 and 4'):
      model_runner_lib.sample(
          jnp.zeros((1, 4), dtype=jnp.float32),
          jax.random.PRNGKey(0),
          _metadata(_params()),
          max_top_k=8,
          return_logprobs=True,
          num_top_logprobs=num_top_logprobs,
      )

  def test_top_logprobs_require_return_logprobs(self):
    with self.assertRaisesRegex(ValueError, 'return_logprobs'):
      model_runner_lib.sample(
          jnp.zeros((1, 4), dtype=jnp.float32),
          jax.random.PRNGKey(0),
          _metadata(_params()),
          max_top_k=8,
          num_top_logprobs=2,
      )


class SampleTest(absltest.TestCase):

  def _sample(self, logits, metadata, max_top_k=8, seed=0):
    tokens, logp, _, _ = model_runner_lib.sample(
        logits,
        jax.random.PRNGKey(seed),
        metadata,
        max_top_k=max_top_k,
        return_logprobs=True,
    )
    return tokens, logp

  def _sampled_set(self, tokens) -> set[int]:
    return set(np.asarray(tokens).tolist())

  def test_zero_temperature_picks_the_argmax(self):
    logits = jnp.array([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0]])

    tokens, logp = self._sample(
        logits, _metadata(_params(temperature=0.0), _params(temperature=0.0))
    )

    np.testing.assert_array_equal(tokens, [1, 0])
    # Greedy logprobs are taken over the unscaled logits.
    expected = jax.nn.log_softmax(logits, axis=-1)[jnp.arange(2), tokens]
    np.testing.assert_allclose(logp, expected, rtol=1e-6)

  def test_rows_follow_their_own_settings(self):
    # Row 0 is greedy, row 1 samples, both from the same logits.
    logits = _logits([0.0, 1.0, 1.0, 1.0], num_rows=2)
    metadata = _metadata(_params(temperature=0.0), _params())

    samples = [
        self._sample(logits, metadata, seed=seed)[0] for seed in range(200)
    ]

    self.assertEqual(self._sampled_set([s[0] for s in samples]), {1})
    self.assertEqual(
        self._sampled_set([s[1] for s in samples]), {0, 1, 2, 3}
    )

  def test_top_k_keeps_the_k_most_likely_tokens(self):
    logits = _logits([0.0, 3.0, 2.9, 1.0], num_rows=1000)

    tokens, _ = self._sample(logits, _metadata(*[_params(top_k=2)] * 1000))

    self.assertEqual(self._sampled_set(tokens), {1, 2})

  def test_top_k_one_picks_the_argmax(self):
    logits = _logits([0.0, 2.0, 1.0], num_rows=64)

    tokens, _ = self._sample(logits, _metadata(*[_params(top_k=1)] * 64))

    self.assertEqual(self._sampled_set(tokens), {1})

  def test_non_positive_top_k_disables_top_k_filtering(self):
    logits = _logits([0.0, 0.0, 0.0], num_rows=1000)

    tokens, _ = self._sample(logits, _metadata(*[_params(top_k=0)] * 1000))

    self.assertEqual(self._sampled_set(tokens), {0, 1, 2})

  def test_top_p_keeps_the_smallest_prefix_reaching_top_p(self):
    # Probabilities 0.4, 0.35 and 0.25: the first two already exceed 0.5.
    logits = _logits(np.log([0.4, 0.35, 0.25]).tolist(), num_rows=1000)

    tokens, logp = self._sample(
        logits, _metadata(*[_params(top_p=0.5)] * 1000)
    )

    self.assertEqual(self._sampled_set(tokens), {0, 1})
    # The logprob is taken over the filtered (top-p) distribution.
    filtered_probs = np.array([0.4, 0.35]) / (0.4 + 0.35)
    np.testing.assert_allclose(
        logp, np.log(filtered_probs)[np.asarray(tokens)], rtol=1e-5
    )

  def test_unset_top_k_is_capped_at_max_top_k(self):
    logits = _logits([0.0, 3.0, 2.9, 1.0], num_rows=1000)

    tokens, _ = self._sample(
        logits,
        _metadata(*[_params()] * 1000, max_top_k=2),
        max_top_k=2,
    )

    self.assertEqual(self._sampled_set(tokens), {1, 2})

  def test_max_top_k_above_the_vocab_keeps_every_token(self):
    logits = _logits([0.0, 0.0, 0.0], num_rows=1000)

    tokens, _ = self._sample(logits, _metadata(*[_params()] * 1000))

    self.assertEqual(self._sampled_set(tokens), {0, 1, 2})

  def test_no_max_top_k_keeps_every_token(self):
    logits = _logits([0.0, 0.0, 0.0], num_rows=1000)
    metadata = _metadata(*[_params()] * 1000, max_top_k=-1)

    tokens, _ = self._sample(logits, metadata, max_top_k=-1)

    self.assertEqual(self._sampled_set(tokens), {0, 1, 2})

  def test_row_top_k_still_applies_without_max_top_k(self):
    logits = _logits([0.0, 3.0, 2.9, 1.0], num_rows=1000)
    metadata = _metadata(*[_params(top_k=2)] * 1000, max_top_k=-1)

    tokens, _ = self._sample(logits, metadata, max_top_k=-1)

    self.assertEqual(self._sampled_set(tokens), {1, 2})

  def test_temperature_scales_logits_before_top_p(self):
    logits = _logits([1.0, 0.0], num_rows=1000)

    low_temp, _ = self._sample(
        logits, _metadata(*[_params(temperature=0.5, top_p=0.8)] * 1000)
    )
    high_temp, _ = self._sample(
        logits, _metadata(*[_params(temperature=2.0, top_p=0.8)] * 1000)
    )

    self.assertEqual(self._sampled_set(low_temp), {0})
    self.assertEqual(self._sampled_set(high_temp), {0, 1})

  def test_logprobs_use_the_row_temperature(self):
    logits = _logits([0.0, 2.0, 1.0], num_rows=64)

    tokens, logp = self._sample(
        logits, _metadata(*[_params(temperature=2.0, top_k=0)] * 64)
    )

    expected = jax.nn.log_softmax(jnp.array([0.0, 1.0, 0.5]))[
        np.asarray(tokens)
    ]
    np.testing.assert_allclose(logp, expected, rtol=1e-6)

  def test_top_k_one_and_mixed_greedy_logprobs(self):
    logits = jnp.array([[0.0, 2.0, 1.0], [0.0, 2.0, 1.0], [0.0, 2.0, 1.0]])
    metadata = _metadata(
        _params(temperature=0.0),
        _params(temperature=2.0, top_k=1),
        _params(temperature=1.0, top_k=2, top_p=1.0),
    )

    tokens, logp = self._sample(logits, metadata)

    # Row 0 (greedy): full-vocab unscaled logprob of argmax token 1.
    expected_greedy = float(jax.nn.log_softmax(jnp.array([0.0, 2.0, 1.0]))[1])
    np.testing.assert_allclose(float(logp[0]), expected_greedy, rtol=1e-6)
    # Row 1 (top_k=1): deterministic over filtered support -> log(1.0) = 0.0.
    self.assertEqual(int(tokens[1]), 1)
    np.testing.assert_allclose(float(logp[1]), 0.0, atol=1e-6)
    # Row 2 (top_k=2): renormalized over top-2 logits [2.0, 1.0] (tokens 1, 2).
    top2_logp = jax.nn.log_softmax(jnp.array([2.0, 1.0]))
    expected_row2 = float(top2_logp[0 if int(tokens[2]) == 1 else 1])
    np.testing.assert_allclose(float(logp[2]), expected_row2, rtol=1e-6)

  def test_rows_sample_independently_under_one_key(self):
    logits = _logits([0.0, 0.0, 0.0, 0.0], num_rows=64)

    tokens, _, _, _ = model_runner_lib.sample(
        logits, jax.random.PRNGKey(3), _metadata(*[_params()] * 64), max_top_k=8
    )

    self.assertGreater(len(self._sampled_set(tokens)), 1)

  def test_the_same_key_samples_the_same_tokens(self):
    logits = _logits([0.0, 0.0, 0.0, 0.0], num_rows=64)
    metadata = _metadata(*[_params()] * 64)

    first, _ = self._sample(logits, metadata, seed=3)
    second, _ = self._sample(logits, metadata, seed=3)

    np.testing.assert_array_equal(first, second)

  def test_without_logprobs_returns_none(self):
    _, logp, top_token_ids, top_logprobs = model_runner_lib.sample(
        _logits([0.0, 1.0]),
        jax.random.PRNGKey(0),
        _metadata(_params()),
        max_top_k=8,
    )

    self.assertIsNone(logp)
    self.assertIsNone(top_token_ids)
    self.assertIsNone(top_logprobs)

  def test_unconstrained_skips_top_k_and_handles_all_neg_inf(self):
    metadata = _metadata(_params(temperature=0.0), _params(), max_top_k=-1)
    for vocab_size in (16, 4096):
      logits = jnp.full((2, vocab_size), -jnp.inf, dtype=jnp.bfloat16)
      with mock.patch.object(jax.lax, 'top_k') as mock_top_k:
        tokens, logp, top_token_ids, top_logprobs = model_runner_lib.sample(
            logits, jax.random.PRNGKey(0), metadata, max_top_k=-1
        )
        mock_top_k.assert_not_called()
      self.assertEqual(tokens.dtype, jnp.int32)
      np.testing.assert_array_equal(tokens, [0, 0])
      self.assertIsNone(logp)
      self.assertIsNone(top_token_ids)
      self.assertIsNone(top_logprobs)
      _, neg_inf_logp = self._sample(logits, metadata, max_top_k=-1)
      assert neg_inf_logp is not None
      self.assertTrue(bool(jnp.all(jnp.isnan(neg_inf_logp))))

  def test_unconstrained_greedy_ties_extreme_temps_and_logprobs(self):
    for vocab_size, mask_start, mask_stop, ties, solo in (
        (16, 4, 8, [2, 3, 12], 13),
        (4096, 512, 768, [300, 310, 3000], 3500),
    ):
      base = jax.random.normal(
          jax.random.PRNGKey(1), (6, vocab_size), dtype=jnp.bfloat16
      )
      logits = (
          base.at[:, mask_start:mask_stop]
          .set(-jnp.inf)
          .at[0, jnp.array(ties)]
          .set(jnp.bfloat16(12.0))
          .at[2, :]
          .set(-jnp.inf)
          .at[
              jnp.array([2, 3, 3, 5]), jnp.array([solo, ties[0], solo, ties[2]])
          ]
          .set(jnp.array([-100.0, 8.0, 12.0, 11.0], dtype=jnp.bfloat16))
      )
      metadata = _metadata(
          *(_params(temperature=t) for t in (0.0, 0.7, 1e-40, 2e-38, 1e38)),
          num_rows=6,
          max_top_k=-1,
      )
      tokens, logp = self._sample(logits, metadata, max_top_k=-1, seed=2)
      self.assertEqual(tokens.dtype, jnp.int32)
      np.testing.assert_array_equal(
          np.asarray(tokens)[[0, 2, 3, 5]], [ties[0], solo, solo, ties[2]]
      )
      self.assertTrue(
          bool(jnp.all((tokens < mask_start) | (tokens >= mask_stop)))
      )
      f32 = logits.astype(jnp.float32)
      normal_logp = jax.nn.log_softmax(
          f32 / jnp.array([1.0, 0.7, 1.0, 1.0, 1.0, 1.0])[:, None], axis=-1
      )[jnp.arange(6), tokens]
      expected = np.array([
          float(normal_logp[0]),
          float(normal_logp[1]),
          0.0,
          0.0,
          -np.log(vocab_size - (mask_stop - mask_start)),
          float(normal_logp[5]),
      ])
      np.testing.assert_allclose(logp, expected, rtol=1e-5, atol=1e-6)

  def test_hierarchical_unconstrained_matches_softmax_frequencies(self):
    row_logits = (
        jnp.full((4096,), -6.0, dtype=jnp.bfloat16)
        .at[512:768]
        .set(-jnp.inf)
        .at[jnp.array([13, 300, 1025, 2500, 4095])]
        .set(jnp.array([1.5, 0.75, 0.25, -0.25, 1.0], dtype=jnp.bfloat16))
    )
    num_rows, temperature = 16384, 0.8
    metadata = model_runner_lib.SamplingMetadata(
        temperature=jnp.full((num_rows,), temperature, dtype=jnp.float32),
        top_p=jnp.ones((num_rows,), dtype=jnp.float32),
        top_k=jnp.full((num_rows,), -1, dtype=jnp.int32),
        unconstrained=True,
    )
    jit_sample = jax.jit(
        model_runner_lib.sample,
        static_argnames=['max_top_k', 'return_logprobs'],
    )
    tokens, _, _, _ = jit_sample(
        jnp.broadcast_to(row_logits, (num_rows, 4096)),
        jax.random.PRNGKey(0),
        metadata,
        max_top_k=-1,
    )
    counts = np.bincount(np.asarray(tokens), minlength=4096)
    expected = jax.nn.softmax(row_logits.astype(jnp.float32) / temperature)
    np.testing.assert_array_equal(counts[512:768], 0)
    np.testing.assert_allclose(counts / num_rows, expected, atol=1.5e-2)

  def test_unconstrained_pads_the_vocab_to_whole_blocks(self):
    # 300 tokens fill one 256-token block and part of a second.
    row_logits = (
        jnp.full((300,), -6.0, dtype=jnp.float32)
        .at[jnp.array([7, 260, 299])]
        .set(jnp.array([1.0, 1.5, 0.5]))
    )
    num_rows = 8192
    metadata = _metadata(*[_params()] * num_rows, max_top_k=-1)

    tokens, logp, _, _ = model_runner_lib.sample(
        jnp.broadcast_to(row_logits, (num_rows, 300)),
        jax.random.PRNGKey(0),
        metadata,
        max_top_k=-1,
        return_logprobs=True,
    )

    assert logp is not None
    self.assertLess(int(jnp.max(tokens)), 300)
    counts = np.bincount(np.asarray(tokens), minlength=300)
    expected = jax.nn.softmax(row_logits)
    np.testing.assert_allclose(counts / num_rows, expected, atol=1.5e-2)
    np.testing.assert_allclose(
        logp, jax.nn.log_softmax(row_logits)[tokens], rtol=1e-5, atol=1e-6
    )


class ModelRunnerTest(absltest.TestCase):

  def _assert_trees_equal(self, x, y):
    jax.tree.map(np.testing.assert_array_equal, x, y)

  def test_config_is_exposed(self):
    runner = _runner(_transformer(), return_logprobs=True)

    self.assertTrue(runner.config.return_logprobs)

  def test_transformer_merges_the_state(self):
    transformer = _transformer()
    runner = _runner(transformer)

    graphdef, state = runner.model_def_and_state()

    self.assertEqual(graphdef, nnx.graphdef(transformer))
    self._assert_trees_equal(
        nnx.state(nnx.merge(graphdef, state)), nnx.state(transformer)
    )
    self._assert_trees_equal(
        nnx.state(runner.transformer), nnx.state(transformer)
    )

  def test_dtype_comes_from_the_model_config(self):
    runner = _runner(_transformer(dtype=jnp.bfloat16))

    self.assertEqual(runner.dtype, jnp.bfloat16)

  def test_dtype_falls_back_to_the_weights(self):
    class NoConfig(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((1,), dtype=jnp.bfloat16))

      def __call__(self, tokens, positions, cache, metadata):
        raise NotImplementedError()

    runner = _runner(NoConfig())

    self.assertEqual(runner.dtype, jnp.bfloat16)

  def test_set_transformer_state_replaces_the_full_state(self):
    runner = _runner(_transformer(seed=0))
    new_state = nnx.variables(_transformer(seed=1), nnx.Param)

    runner.transformer_state = new_state

    self._assert_trees_equal(runner.transformer_state, new_state)
    self._assert_trees_equal(nnx.state(runner.transformer), new_state)

  def test_set_transformer_state_rejects_a_different_structure(self):
    runner = _runner(_transformer(num_layers=4))

    with self.assertRaisesRegex(ValueError, 'same structure'):
      runner.transformer_state = nnx.variables(
          _transformer(num_layers=6), nnx.Param
      )

  def test_set_transformer_state_rejects_a_different_dtype(self):
    runner = _runner(_transformer())

    with self.assertRaisesRegex(ValueError, 'same shape, dtype and sharding'):
      runner.transformer_state = nnx.variables(
          _transformer(dtype=jnp.bfloat16), nnx.Param
      )

  def test_set_transformer_state_rejects_a_different_sharding_type(self):
    runner = _runner(_transformer())
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))
    new_state = jax.device_put(
        nnx.variables(_transformer(seed=1), nnx.Param),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    with self.assertRaisesRegex(ValueError, 'same shape, dtype and sharding'):
      runner.transformer_state = new_state

  def test_set_transformer_state_compares_named_shardings_by_mesh_axes(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))
    other_mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('y',))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    transformer = _transformer()
    nnx.update(transformer, jax.device_put(nnx.state(transformer), replicated))
    runner = _runner(transformer)
    new_state = nnx.variables(_transformer(seed=1), nnx.Param)

    # Sharding over an axis of size 1 is the same as replicating.
    runner.transformer_state = jax.device_put(
        new_state,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x')),
    )
    with self.assertRaisesRegex(ValueError, 'same shape, dtype and sharding'):
      runner.transformer_state = jax.device_put(
          new_state,
          jax.sharding.NamedSharding(other_mesh, jax.sharding.PartitionSpec()),
      )

  def test_set_transformer_state_replaces_only_the_lora_params(self):
    runner = _runner(tc.get_lora_model(_transformer()))
    base_state = nnx.state(runner.transformer, nnx.Not(nnx.LoRAParam))
    new_lora_state = jax.tree.map(
        lambda x: x + 1, nnx.state(runner.transformer, nnx.LoRAParam)
    )

    runner.transformer_state = new_lora_state

    self._assert_trees_equal(
        nnx.state(runner.transformer, nnx.LoRAParam), new_lora_state
    )
    self._assert_trees_equal(
        nnx.state(runner.transformer, nnx.Not(nnx.LoRAParam)), base_state
    )

  def test_set_transformer_state_rejects_a_different_lora_structure(self):
    runner = _runner(tc.get_lora_model(_transformer()))
    other = tc.get_lora_model(_transformer(), module_path='.*w1')

    with self.assertRaisesRegex(ValueError, 'same structure'):
      runner.transformer_state = nnx.state(other, nnx.LoRAParam)

  def test_set_transformer_state_rejects_other_variable_types(self):
    runner = _runner(_transformer())

    with self.assertRaisesRegex(ValueError, 'Only LoRAParam is supported'):
      runner.transformer_state = nnx.State(
          {'w': nnx.BatchStat(jnp.ones((1,)))}
      )

  def test_update_params_replaces_the_weights(self):
    runner = _runner(_transformer(seed=0))
    new_state = nnx.state(_transformer(seed=1), nnx.Param)

    runner.update_params(new_state)

    self._assert_trees_equal(runner.transformer_state, new_state)

  def test_update_params_keeps_the_weights_it_is_not_given(self):
    runner = _runner(_transformer(seed=0))
    original = nnx.to_pure_dict(runner.transformer_state)
    new_kernel = jnp.ones_like(original['lm_head']['kernel'])

    runner.update_params({'lm_head': {'kernel': new_kernel}})

    updated = nnx.to_pure_dict(runner.transformer_state)
    np.testing.assert_array_equal(updated['lm_head']['kernel'], new_kernel)
    np.testing.assert_array_equal(
        updated['lm_head']['bias'], original['lm_head']['bias']
    )
    self._assert_trees_equal(updated['layers'], original['layers'])

  def test_update_params_casts_to_the_model_dtype(self):
    runner = _runner(_transformer(seed=0))
    new_state = nnx.state(_transformer(seed=1, dtype=jnp.bfloat16), nnx.Param)

    runner.update_params(new_state)

    self._assert_trees_equal(
        runner.transformer_state,
        jax.tree.map(lambda x: x.astype(jnp.float32), new_state),
    )

  def test_update_params_reshards_onto_the_filtered_params(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    transformer = _transformer(seed=0)
    nnx.update(transformer, jax.device_put(nnx.state(transformer), replicated))
    runner = _runner(transformer)
    new_state = jax.device_put(
        nnx.state(_transformer(seed=1), nnx.Param), replicated
    )

    with mock.patch.object(
        reshard, 'reshard_pytree', wraps=reshard.reshard_pytree
    ) as mock_reshard:
      runner.update_params(new_state, filter_types=(nnx.Param,))

    mock_reshard.assert_called_once()
    self.assertIs(mock_reshard.call_args.args[0], new_state)
    self._assert_trees_equal(
        mock_reshard.call_args.args[1], nnx.state(_transformer(), nnx.Param)
    )
    self._assert_trees_equal(runner.transformer_state, new_state)

  def test_update_params_skips_resharding_without_named_sharding(self):
    runner = _runner(_transformer(seed=0))
    new_state = nnx.state(_transformer(seed=1), nnx.Param)

    with mock.patch.object(reshard, 'reshard_pytree') as mock_reshard:
      runner.update_params(new_state, filter_types=(nnx.Param,))

    mock_reshard.assert_not_called()
    self._assert_trees_equal(runner.transformer_state, new_state)


_VOCAB_SIZE = 16


class _NextTokenTransformer(nnx.Module):
  """A stand-in transformer that follows the RPA calling convention.

  Each token's most likely successor is `token + 1`, then `token + 2`, and the
  positions it was called with are written into the cache, so tests can check
  both what the runner sampled and what it fed in.
  """

  def __init__(self):
    self.scale = nnx.Param(jnp.ones(()))

  def __call__(
      self, tokens, positions, cache, metadata, mesh, logits_idxs=None
  ):
    del metadata, mesh
    logits = self.scale * (
        10.0 * jax.nn.one_hot((tokens + 1) % _VOCAB_SIZE, _VOCAB_SIZE)
        + 5.0 * jax.nn.one_hot((tokens + 2) % _VOCAB_SIZE, _VOCAB_SIZE)
    )
    if logits_idxs is not None:
      logits = jnp.take_along_axis(logits, logits_idxs[..., None], axis=1)
    logits = logits.reshape(-1, _VOCAB_SIZE)
    flat_positions = positions.reshape(-1)
    # The cache keeps its shape, as the decode loop carries it between steps.
    return logits, {
        'positions': (
            cache['positions']
            .at[: flat_positions.shape[0]]
            .set(flat_positions)
        )
    }


class _UniformTransformer(nnx.Module):
  """A stand-in transformer that gives every token the same logit."""

  def __init__(self):
    self.scale = nnx.Param(jnp.ones(()))

  def __call__(
      self, tokens, positions, cache, metadata, mesh, logits_idxs=None
  ):
    del positions, metadata, mesh
    logits = self.scale * jnp.zeros((*tokens.shape, _VOCAB_SIZE))
    if logits_idxs is not None:
      logits = jnp.take_along_axis(logits, logits_idxs[..., None], axis=1)
    return logits.reshape(-1, _VOCAB_SIZE), cache


def _rpa_metadata(
    kv_lens: list[int], query_lens: list[int], distribution: list[int]
) -> paged_attention.PagedAttnMetadata:
  num_rows = len(query_lens)
  return paged_attention.PagedAttnMetadata(
      page_indices={
          'layer_0': np.arange(2 * num_rows, dtype=np.int32).reshape(
              num_rows, 2
          )
      },
      kv_lens=np.array(kv_lens, dtype=np.int32),
      query_lens=np.array(query_lens, dtype=np.int32),
      distribution=np.array([distribution], dtype=np.int32),
  )


def _positions_cache(num_tokens: int) -> model_runner_lib.Cache:
  return {'positions': jnp.zeros((num_tokens,), dtype=jnp.int32)}


class ExecuteStepTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # One decode with 5 cached tokens, then a full prefill of 3 tokens, then a
    # padding row.
    self.metadata = _rpa_metadata(
        kv_lens=[6, 3, 0], query_lens=[1, 3, 0], distribution=[1, 1, 2]
    )
    self.tokens = jnp.array([[4, 7, 8, 9]], dtype=jnp.int32)
    self.greedy = (_params(temperature=0.0), _params(temperature=0.0))

  def _execute(self, runner, sampling_params=None):
    runner._kv_caches = _positions_cache(4)  # pylint: disable=protected-access
    output = runner.execute_step(
        tokens=self.tokens,
        metadata=self.metadata,
        sampling_params=sampling_params or self.greedy,
    )
    return output, runner.kv_caches

  def test_get_token_positions(self):
    runner = _runner(_NextTokenTransformer())
    metadata = _rpa_metadata(
        kv_lens=[1, 7, 0], query_lens=[1, 3, 0], distribution=[1, 1, 2]
    )

    positions = runner._get_token_positions(
        tokens=jnp.zeros((1, 6), dtype=jnp.int32), metadata=metadata
    )

    # Row 0 starts at 1 - 1 = 0 ([0]); row 1 starts at 7 - 3 = 4 ([4, 5, 6]);
    # the two trailing padding elements belong to row 2 (start 0 -> [0, 1]).
    np.testing.assert_array_equal(positions, [[0, 4, 5, 6, 0, 1]])

  def test_samples_from_the_last_token_of_each_row(self):
    output, _ = self._execute(
        _runner(_NextTokenTransformer())
    )
    tokens, logits, logp = output.sampled_tokens, output.logits, output.logprobs

    self.assertIsInstance(tokens, jax.Array)
    # The decode continues from 4, and the prefill from its last token 9.
    np.testing.assert_array_equal(tokens[:2], [[5], [10]])
    self.assertIsNone(logits)
    self.assertIsNone(logp)

  def test_positions_continue_from_the_cached_tokens(self):
    output, cache = self._execute(_runner(_NextTokenTransformer()))

    np.testing.assert_array_equal(cache['positions'], [5, 0, 1, 2])

  def test_returns_last_token_logits_per_row(self):
    runner = _runner(_NextTokenTransformer(), return_logits=True)

    output, _ = self._execute(runner)
    tokens, logits = output.sampled_tokens, output.logits

    np.testing.assert_array_equal(tokens[:2], [[5], [10]])
    self.assertEqual(logits.shape, (3, 1, _VOCAB_SIZE))
    # The prefill's logits come from its last token, 9.
    self.assertEqual(int(np.argmax(logits[1, 0])), 10)

  def test_returns_logprobs_per_row(self):
    runner = _runner(_NextTokenTransformer(), return_logprobs=True)

    output, _ = self._execute(runner)
    logp = output.logprobs

    self.assertEqual(logp.shape, (3, 1))
    expected = jax.nn.log_softmax(
        10.0 * jax.nn.one_hot(5, _VOCAB_SIZE)
        + 5.0 * jax.nn.one_hot(6, _VOCAB_SIZE)
    )[5]
    np.testing.assert_allclose(logp[0, 0], expected, rtol=1e-6)

  def test_each_row_uses_its_own_sampling_params(self):
    # The prefill is limited to its single most likely token, whatever its
    # temperature, while the decode stays greedy.
    runner = _runner(_NextTokenTransformer())

    output, _ = self._execute(
        runner, (_params(temperature=0.0), _params(temperature=5.0, top_k=1))
    )
    tokens = output.sampled_tokens

    np.testing.assert_array_equal(tokens[:2], [[5], [10]])

  def test_batches_metadata_transfer(self):
    runner = _runner(
        _NextTokenTransformer(), return_logits=True, return_logprobs=True
    )
    with mock.patch.object(
        runner, '_to_device', wraps=runner._to_device
    ) as mock_to_device:
      output, _ = self._execute(runner)
      tokens = output.sampled_tokens
      logits = output.logits
      logp = output.logprobs

    # Both `metadata` and `sampling_metadata` are transferred in one call.
    mock_to_device.assert_called_once()
    self.assertEqual(tokens.shape, (3, 1))
    self.assertEqual(logits.shape, (3, 1, _VOCAB_SIZE))
    self.assertEqual(logp.shape, (3, 1))

  def test_sampling_params_must_match_the_scheduled_requests(self):
    runner = _runner(_NextTokenTransformer())

    with self.assertRaisesRegex(ValueError, 'sampling params'):
      self._execute(runner, (_params(),))

  def test_non_positive_num_scheduler_steps_raises(self):
    with self.assertRaisesRegex(ValueError, 'num_scheduler_steps'):
      _runner(_NextTokenTransformer(), num_scheduler_steps=0)

  def test_execute_step_sets_mesh_context_during_tracing(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ('tp',))
    seen_meshes: list[jax.sharding.AbstractMesh] = []

    class _MeshRecordingTransformer(nnx.Module):

      def __init__(self):
        self.bias = nnx.Param(jnp.zeros((4,), dtype=jnp.float32))

      def __call__(self, tokens, positions, cache, metadata, mesh, logits_idxs):
        del tokens, positions, metadata, mesh
        seen_meshes.append(jax.sharding.get_abstract_mesh())
        num_rows = logits_idxs.size
        logits = jnp.broadcast_to(self.bias[...], (num_rows, 4))
        return logits, cache

    runner = _runner(
        _MeshRecordingTransformer(),
        mesh=mesh,
        max_top_k=4,
        num_scheduler_steps=2,
    )
    metadata = paged_attention.PagedAttnMetadata(
        page_indices={'layer_0': np.arange(4, dtype=np.int32).reshape(2, 2)},
        kv_lens=np.array([2, 2], dtype=np.int32),
        query_lens=np.array([1, 1], dtype=np.int32),
        distribution=np.array([[2, 2, 2]], dtype=np.int32),
    )
    sampling_params = (_params(temperature=0.0), _params(temperature=0.0))

    # Run on a fresh thread (matching server_mode) with no active mesh context.
    before_mesh: jax.sharding.AbstractMesh | None = None
    after_mesh: jax.sharding.AbstractMesh | None = None
    worker_exc: BaseException | None = None

    def _run():
      nonlocal before_mesh, after_mesh, worker_exc
      try:
        before_mesh = jax.sharding.get_abstract_mesh()
        runner.execute_step(
            tokens=jnp.zeros((1, 2), dtype=jnp.int32),
            metadata=metadata,
            sampling_params=sampling_params,
        )
        after_mesh = jax.sharding.get_abstract_mesh()
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        worker_exc = exc

    worker = threading.Thread(target=_run)
    worker.start()
    worker.join(timeout=60)
    self.assertFalse(worker.is_alive())
    if worker_exc is not None:
      raise worker_exc

    assert before_mesh is not None and after_mesh is not None
    self.assertTrue(before_mesh.empty)
    self.assertTrue(after_mesh.empty)
    # Both _compiled_model_step_fn and _compiled_decode_loop_fn trace with mesh.
    self.assertEqual(seen_meshes, [mesh.abstract_mesh, mesh.abstract_mesh])


class ExecuteStepSeedTest(absltest.TestCase):
  """Checks how sampling depends on the engine seed."""

  _NUM_ROWS = 64

  def _execute(self, runner, sampling_params=None):
    # Every row decodes one token from a uniform distribution.
    num_rows = len(sampling_params) if sampling_params else self._NUM_ROWS
    metadata = _rpa_metadata(
        kv_lens=[1] * num_rows,
        query_lens=[1] * num_rows,
        distribution=[num_rows] * 3,
    )
    output = runner.execute_step(
        tokens=jnp.zeros((1, num_rows), dtype=jnp.int32),
        metadata=metadata,
        sampling_params=sampling_params or (_params(),) * num_rows,
    )
    tokens = output.sampled_tokens
    return tokens

  def test_unseeded_sampling_is_reproducible_for_an_engine_seed(self):
    tokens = self._execute(_runner(_UniformTransformer(), seed=3))
    again = self._execute(_runner(_UniformTransformer(), seed=3))

    np.testing.assert_array_equal(tokens, again)

  def test_unseeded_sampling_differs_every_step(self):
    runner = _runner(_UniformTransformer())

    first = self._execute(runner)
    second = self._execute(runner)

    self.assertFalse(np.array_equal(first, second))

  def test_unseeded_sampling_depends_on_the_engine_seed(self):
    tokens = self._execute(_runner(_UniformTransformer(), seed=0))
    other = self._execute(_runner(_UniformTransformer(), seed=1))

    self.assertFalse(np.array_equal(tokens, other))


def _fake_step_fn(params, cache, tokens, metadata, sampling_metadata, rng):
  """A stand-in for `ModelRunner._model_step_fn` that always samples token 1."""
  del params, tokens, sampling_metadata
  rng, _ = jax.random.split(rng)
  num_rows = len(metadata.query_lens)
  output = model_runner_lib.ModelRunnerOutput(
      sampled_tokens=jnp.ones((num_rows,), dtype=jnp.int32),
      logits=None,
      logprobs=None,
      top_token_ids=None,
      top_logprobs=None,
  )
  return output, cache, rng


class SplitRowsTest(absltest.TestCase):
  """Tests sampling each device's share of the rows."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest('needs 4 devices')

  def _mesh_2x2(self) -> jax.sharding.Mesh:
    return jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ('dp', 'tp')
    )

  def test_splits_rows_across_the_dp_axes(self):
    mesh = self._mesh_2x2()
    runner = _runner(_NextTokenTransformer(), mesh=mesh)

    split = jax.jit(runner._split_rows)(jnp.zeros((8, 3)))

    # The "tp" devices of a DP group share its rows.
    self.assertTrue(
        split.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec('dp')
            ),
            2,
        )
    )

  def test_rows_that_do_not_divide_stay_whole(self):
    mesh = self._mesh_2x2()
    runner = _runner(_NextTokenTransformer(), mesh=mesh)
    x = jax.device_put(
        jnp.zeros((3, 3)),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )

    out = jax.jit(runner._split_rows)(x)

    self.assertTrue(out.sharding.is_fully_replicated)

  def test_samples_every_row_on_its_dp_group(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ('dp',))
    runner = _runner(_NextTokenTransformer(), mesh=mesh, num_scheduler_steps=2)

    # Four decodes, one row per DP group.
    runner._kv_caches = _positions_cache(4)  # pylint: disable=protected-access
    output = runner.execute_step(
        tokens=jnp.array([[4], [7], [1], [2]], dtype=jnp.int32),
        metadata=paged_attention.PagedAttnMetadata(
            page_indices={
                'layer_0': np.arange(8, dtype=np.int32).reshape(4, 2)
            },
            kv_lens=np.array([6, 3, 5, 2], dtype=np.int32),
            query_lens=np.array([1, 1, 1, 1], dtype=np.int32),
            distribution=np.array([[1, 1, 1]] * 4, dtype=np.int32),
        ),
        sampling_params=(_params(temperature=0.0),) * 4,
    )
    tokens = output.sampled_tokens

    np.testing.assert_array_equal(tokens, [[5, 6], [8, 9], [2, 3], [3, 4]])
    self.assertTrue(
        tokens.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('dp')),
            2,
        )
    )

  def test_multi_process_mesh_replicates_all_output_leaves(self):
    mesh = self._mesh_2x2()
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )
    for num_scheduler_steps, expected_tokens in (
        (1, [[5], [8], [2], [3]]),
        (2, [[5, 6], [8, 9], [2, 3], [3, 4]]),
    ):
      with self.subTest(num_scheduler_steps=num_scheduler_steps):
        with mock.patch.object(
            jax.sharding.Mesh,
            'is_multi_process',
            new_callable=mock.PropertyMock,
            return_value=True,
        ):
          runner = _runner(
              _NextTokenTransformer(),
              mesh=mesh,
              num_scheduler_steps=num_scheduler_steps,
              return_logits=True,
          )
        runner._kv_caches = _positions_cache(4)  # pylint: disable=protected-access
        output = runner.execute_step(
            tokens=jnp.array([[4, 7], [1, 2]], dtype=jnp.int32),
            metadata=paged_attention.PagedAttnMetadata(
                page_indices={
                    'layer_0': np.arange(8, dtype=np.int32).reshape(4, 2)
                },
                kv_lens=np.array([6, 3, 5, 2], dtype=np.int32),
                query_lens=np.array([1, 1, 1, 1], dtype=np.int32),
                distribution=np.array([[2, 2, 2], [2, 2, 2]], dtype=np.int32),
            ),
            sampling_params=(_params(temperature=0.0),) * 4,
        )

        self.assertTrue(
            output.sampled_tokens.sharding.is_equivalent_to(
                replicated_sharding, output.sampled_tokens.ndim
            )
        )
        self.assertIsNotNone(output.logits)
        assert output.logits is not None
        self.assertTrue(
            output.logits.sharding.is_equivalent_to(
                replicated_sharding, output.logits.ndim
            )
        )
        self.assertIsNone(output.logprobs)
        self.assertIsNone(output.top_token_ids)
        self.assertIsNone(output.top_logprobs)
        np.testing.assert_array_equal(output.sampled_tokens, expected_tokens)

  def test_multi_group_mixed_rows_pack_and_compact_within_each_group(self):
    mesh = self._mesh_2x2()
    runner = _runner(
        _NextTokenTransformer(),
        mesh=mesh,
        num_scheduler_steps=2,
        return_logprobs=True,
    )

    # Group 0: [decode (4), chunked prefill (1, 2), full prefill (7, 8), pad].
    # Group 1: [decode (2), full prefill (10, 11), pad, pad].
    runner._kv_caches = _positions_cache(12)  # pylint: disable=protected-access
    output = runner.execute_step(
        tokens=jnp.array(
            [[4, 1, 2, 7, 8, 0], [2, 10, 11, 0, 0, 0]], dtype=jnp.int32
        ),
        metadata=paged_attention.PagedAttnMetadata(
            page_indices={
                'layer_0': np.arange(16, dtype=np.int32).reshape(8, 2)
            },
            kv_lens=np.array([6, 2, 2, 0, 4, 2, 0, 0], dtype=np.int32),
            query_lens=np.array([1, 2, 2, 0, 1, 2, 0, 0], dtype=np.int32),
            distribution=np.array([[1, 2, 3], [1, 1, 2]], dtype=np.int32),
        ),
        sampling_params=(
            _params(temperature=0.5, top_k=2),
            _params(temperature=0.6, top_k=2),
            _params(temperature=0.7, top_k=2),
            _params(temperature=0.8, top_k=2),
            _params(temperature=0.9, top_k=2),
        ),
    )
    cache = runner.kv_caches
    tokens, logp = output.sampled_tokens, output.logprobs

    # Surviving rows (0, 2 in group 0; 4, 5 in group 1) return to their
    # scheduled row positions after compacting within each group, and keep
    # their own temperature across both steps.
    # Decode step 2 positions: group 0 survivors at [6, 2], group 1 at [4, 2].
    np.testing.assert_array_equal(cache['positions'][:2], [6, 2])
    np.testing.assert_array_equal(cache['positions'][4:6], [4, 2])
    assert logp is not None
    for row, start_tok, temp in (
        (0, 4, 0.5),
        (2, 8, 0.7),
        (4, 2, 0.8),
        (5, 11, 0.9),
    ):
      top2_logp = jax.nn.log_softmax(jnp.array([10.0, 5.0]) / temp)
      prev = start_tok
      expected_logps = []
      for tok in np.asarray(tokens[row]).tolist():
        candidates = ((prev + 1) % _VOCAB_SIZE, (prev + 2) % _VOCAB_SIZE)
        self.assertIn(tok, candidates)
        expected_logps.append(float(top2_logp[candidates.index(tok)]))
        prev = tok
      np.testing.assert_allclose(logp[row], expected_logps, rtol=1e-5, atol=1e-6)
    self.assertTrue(
        tokens.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('dp')),
            2,
        )
    )


class MultiStepExecuteTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # A decode continuing from 4, a chunked prefill ending in 4, a full
    # prefill ending in 9, and a padding row.
    self.metadata = _rpa_metadata(
        kv_lens=[6, 4, 3, 0], query_lens=[1, 4, 3, 0], distribution=[1, 2, 3]
    )
    self.tokens = jnp.array([[4, 1, 2, 3, 4, 7, 8, 9]], dtype=jnp.int32)
    self.greedy = (_params(temperature=0.0),) * 3

  def _execute(self, runner):
    runner._kv_caches = _positions_cache(8)  # pylint: disable=protected-access
    output = runner.execute_step(
        tokens=self.tokens,
        metadata=self.metadata,
        sampling_params=self.greedy,
    )
    return output, runner.kv_caches

  def test_surviving_rows_keep_decoding(self):
    runner = _runner(_NextTokenTransformer(), num_scheduler_steps=3)
    decode_loop_traces = mock.Mock(wraps=runner._decode_loop_fn)
    runner._compiled_decode_loop_fn = jax.jit(
        decode_loop_traces,
        donate_argnames=['cache'],
        static_argnames=['num_steps'],
    )

    output, cache = self._execute(runner)
    tokens = output.sampled_tokens
    runner._kv_caches = _positions_cache(8)  # pylint: disable=protected-access
    runner.execute_step(
        tokens=self.tokens,
        metadata=dataclasses.replace(self.metadata, decode_only=True),
        sampling_params=self.greedy,
    )

    # `_compiled_decode_loop_fn` compiles once across mixed and decode_only
    # steps.
    decode_loop_traces.assert_called_once()
    np.testing.assert_array_equal(tokens[0], [5, 6, 7])
    np.testing.assert_array_equal(tokens[2], [10, 11, 12])
    # The last step decoded the two survivors at the ends of their sequences.
    np.testing.assert_array_equal(cache['positions'][:2], [7, 4])

  def test_returns_logits_and_logprobs_for_every_step(self):
    runner = _runner(
        _NextTokenTransformer(),
        num_scheduler_steps=3,
        return_logits=True,
        return_logprobs=True,
    )

    output, _ = self._execute(runner)
    logits, logp = output.logits, output.logprobs

    self.assertEqual(logits.shape, (4, 3, _VOCAB_SIZE))
    self.assertEqual(logp.shape, (4, 3))
    # The full prefill's second step decoded 10, so it favours 11.
    np.testing.assert_array_equal(np.argmax(logits[2, 1]), 11)
    expected = jax.nn.log_softmax(
        10.0 * jax.nn.one_hot(11, _VOCAB_SIZE)
        + 5.0 * jax.nn.one_hot(12, _VOCAB_SIZE)
    )[11]
    np.testing.assert_allclose(logp[2, 1], expected, rtol=1e-6)

  def test_returns_the_most_likely_tokens_for_every_step(self):
    runner = _runner(
        _NextTokenTransformer(),
        num_scheduler_steps=3,
        return_logprobs=True,
        num_top_logprobs=2,
    )

    output, _ = self._execute(runner)
    tokens = output.sampled_tokens
    top_token_ids = output.top_token_ids
    top_logprobs = output.top_logprobs
    assert top_token_ids is not None and top_logprobs is not None

    self.assertEqual(top_token_ids.shape, (4, 3, 2))
    self.assertEqual(top_logprobs.shape, (4, 3, 2))
    # The full prefill's second step decoded 10, so it favours 11, then 12.
    self.assertEqual(int(tokens[2, 1]), 11)
    np.testing.assert_array_equal(top_token_ids[2, 1], [11, 12])
    expected = jax.nn.log_softmax(
        10.0 * jax.nn.one_hot(11, _VOCAB_SIZE)
        + 5.0 * jax.nn.one_hot(12, _VOCAB_SIZE)
    )[top_token_ids[2, 1]]
    np.testing.assert_allclose(
        top_logprobs[2, 1], expected, rtol=1e-6, atol=1e-6
    )

  def test_returns_no_top_logprobs_without_num_top_logprobs(self):
    runner = _runner(
        _NextTokenTransformer(), num_scheduler_steps=3, return_logprobs=True
    )

    output, _ = self._execute(runner)
    logp = output.logprobs
    top_token_ids = output.top_token_ids
    top_logprobs = output.top_logprobs

    self.assertIsNotNone(logp)
    self.assertIsNone(top_token_ids)
    self.assertIsNone(top_logprobs)

  def test_vocab_size_num_top_logprobs_returns_every_token(self):
    # Without `top_k`, the greedy rows take the block sampler.
    runner = _runner(
        _NextTokenTransformer(),
        num_scheduler_steps=3,
        return_logprobs=True,
        num_top_logprobs=_VOCAB_SIZE,
        max_top_k=-1,
    )

    output, _ = self._execute(runner)
    top_token_ids, top_logprobs = output.top_token_ids, output.top_logprobs
    assert top_token_ids is not None and top_logprobs is not None

    self.assertEqual(top_token_ids.shape, (4, 3, _VOCAB_SIZE))
    self.assertEqual(top_logprobs.shape, (4, 3, _VOCAB_SIZE))
    # The full prefill's second step decoded 10, so it favours 11, then 12. The
    # other tokens tie, so only their set is checked.
    np.testing.assert_array_equal(top_token_ids[2, 1, :2], [11, 12])
    np.testing.assert_array_equal(
        np.sort(top_token_ids[2, 1]), np.arange(_VOCAB_SIZE)
    )
    expected = jax.nn.log_softmax(
        10.0 * jax.nn.one_hot(11, _VOCAB_SIZE)
        + 5.0 * jax.nn.one_hot(12, _VOCAB_SIZE)
    )[top_token_ids[2, 1]]
    np.testing.assert_allclose(
        top_logprobs[2, 1], expected, rtol=1e-6, atol=1e-6
    )

  def test_the_metadata_advances_between_steps(self):
    runner = _runner(_NextTokenTransformer(), num_scheduler_steps=3)
    mock_step = mock.Mock(wraps=_fake_step_fn)
    runner._model_step_fn = mock_step
    runner._compiled_model_step_fn = mock_step

    # The decode loop is a compiled `scan`, so its metadata is only concrete
    # with tracing turned off.
    with jax.disable_jit():
      self._execute(runner)

    step_metadata = [call.args[3] for call in mock_step.call_args_list]
    self.assertLen(step_metadata, 3)
    # The scheduled batch runs as-is.
    np.testing.assert_array_equal(step_metadata[0].query_lens, [1, 4, 3, 0])
    np.testing.assert_array_equal(step_metadata[0].distribution, [[1, 2, 3]])
    self.assertIs(step_metadata[0].decode_only, False)
    # The chunked prefill drops out and the rest decode one token per step.
    for metadata in step_metadata[1:]:
      np.testing.assert_array_equal(metadata.query_lens, [1, 1, 0, 0])
      np.testing.assert_array_equal(metadata.distribution, [[2, 2, 2]])
      self.assertIs(metadata.decode_only, True)
      self.assertEqual(metadata.query_lens.dtype, jnp.int32)
      self.assertEqual(metadata.kv_lens.dtype, jnp.int32)
      self.assertEqual(metadata.distribution.dtype, jnp.int32)
      self.assertEqual(metadata.page_indices['layer_0'].dtype, jnp.int32)
    np.testing.assert_array_equal(step_metadata[1].kv_lens, [7, 4, 0, 0])
    np.testing.assert_array_equal(step_metadata[2].kv_lens, [8, 5, 0, 0])
    # The full prefill's pages move up with it into the second row.
    np.testing.assert_array_equal(
        step_metadata[1].page_indices['layer_0'][:2], [[0, 1], [4, 5]]
    )
    step_rngs = [call.args[5] for call in mock_step.call_args_list]
    self.assertFalse(np.array_equal(step_rngs[0], step_rngs[1]))
    self.assertFalse(np.array_equal(step_rngs[1], step_rngs[2]))

  def test_sampling_settings_follow_their_rows(self):
    runner = _runner(_NextTokenTransformer(), num_scheduler_steps=2)
    mock_step = mock.Mock(wraps=_fake_step_fn)
    runner._model_step_fn = mock_step
    runner._compiled_model_step_fn = mock_step

    with jax.disable_jit():
      runner._kv_caches = _positions_cache(8)  # pylint: disable=protected-access
      runner.execute_step(
          tokens=self.tokens,
          metadata=self.metadata,
          sampling_params=(
              _params(temperature=0.5, top_k=2),
              _params(temperature=0.9),
              _params(temperature=0.7, top_p=0.8),
          ),
      )

    decode_sampling_metadata = mock_step.call_args_list[1].args[4]
    # The full prefill's settings move up with it, and the vacated rows sample
    # greedily like any other padding row.
    np.testing.assert_allclose(
        decode_sampling_metadata.temperature, [0.5, 0.7, 0.0, 0.0]
    )
    np.testing.assert_allclose(
        decode_sampling_metadata.top_p, [1.0, 0.8, 1.0, 1.0]
    )
    np.testing.assert_array_equal(decode_sampling_metadata.top_k, [2, 8, 1, 1])
    self.assertEqual(decode_sampling_metadata.temperature.dtype, jnp.float32)
    self.assertEqual(decode_sampling_metadata.top_p.dtype, jnp.float32)
    self.assertEqual(decode_sampling_metadata.top_k.dtype, jnp.int32)

  def test_decode_loop_preserves_unconstrained(self):
    runner = _runner(
        _NextTokenTransformer(), max_top_k=-1, num_scheduler_steps=2
    )
    mock_step = mock.Mock(wraps=_fake_step_fn)
    runner._model_step_fn = mock_step
    runner._compiled_model_step_fn = mock_step
    for sampling_params, expected in (
        ((_params(temperature=0.5), _params(), _params(temperature=0.0)), True),
        ((_params(temperature=0.5, top_p=0.8), _params(), _params()), False),
    ):
      mock_step.reset_mock()
      with jax.disable_jit():
        runner._kv_caches = _positions_cache(8)  # pylint: disable=protected-access
        runner.execute_step(
            tokens=self.tokens,
            metadata=self.metadata,
            sampling_params=sampling_params,
        )
      self.assertEqual(
          [c.args[4].unconstrained for c in mock_step.call_args_list],
          [expected, expected],
      )

  def test_stops_when_every_row_drops_out(self):
    # A batch of nothing but chunked prefills has no row left to decode, so
    # only the scheduled step runs.
    runner = _runner(_NextTokenTransformer(), num_scheduler_steps=4)
    runner._compiled_decode_loop_fn = mock.Mock()

    runner._kv_caches = _positions_cache(8)  # pylint: disable=protected-access
    output = runner.execute_step(
        tokens=self.tokens,
        metadata=_rpa_metadata(
            kv_lens=[4, 4, 0], query_lens=[4, 4, 0], distribution=[0, 2, 2]
        ),
        sampling_params=self.greedy[:2],
    )
    tokens = output.sampled_tokens

    runner._compiled_decode_loop_fn.assert_not_called()
    self.assertEqual(tokens.shape, (3, 4))
    np.testing.assert_array_equal(tokens[:, 1:], 0)


class TwoStageTopKTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest('needs 4 devices')

  @staticmethod
  def _collective_max_elements(hlo: str | None) -> tuple[int, int]:
    """Returns `(num_collectives, max_result_elements)` across HLO collectives."""
    assert hlo is not None
    collective_re = re.compile(
        r'^\s*(?:ROOT\s+)?%?[A-Za-z0-9_.-]+\s*=\s*(.+?)\s+'
        r'(?:all-gather|all-reduce|all-to-all|reduce-scatter|'
        r'collective-permute)(?:-start)?\('
    )
    shape_re = re.compile(r'\b(?:pred|[fsucb][0-9a-z]*)\[([0-9,]*)\]')
    count = 0
    max_elems = 0
    for line in hlo.splitlines():
      op_match = collective_re.match(line)
      if op_match is None:
        continue
      count += 1
      for shape_match in shape_re.finditer(op_match.group(1)):
        dims = [int(d) for d in shape_match.group(1).split(',') if d]
        max_elems = max(max_elems, math.prod(dims))
    return count, max_elems

  def test_collective_max_elements_parses_sync_and_async_hlo(self):
    k_only_hlo = '\n'.join([
        'HloModule two_stage',
        'ENTRY %main {',
        '  %ag = s32[32,64]{0,1:T(8,128)} all-gather(s32[32,16] %p0)',
        '  %a2a = s32[1,4,8,512]{3,2,0,1:T(8,128)S(1)} all-to-all(%p1)',
        '  %ar = s32[32,64]{1,0:T(8,128)S(1)} all-reduce(s32[32,64] %p2)',
        '  %done = s32[32,64]{0,1} all-gather-done(%ag)',
        '}',
    ])
    self.assertEqual(self._collective_max_elements(k_only_hlo), (3, 16384))

    vocab_gather_hlo = '\n'.join([
        (
            '  %ags = (bf16[32,65536]{1,0}, bf16[32,262144]{1,0:T(8,128)(2,1)})'
            ' all-gather-start(bf16[32,65536]{1,0} %x)'
        ),
    ])
    self.assertEqual(
        self._collective_max_elements(vocab_gather_hlo), (1, 32 * 262144)
    )

    vocab_a2a_hlo = (
        '  %a2a = bf16[1,4,8,65536]{3,2,0,1:T(8,128)(2,1)S(1)}'
        ' all-to-all(bf16[1,4,8,65536] %x)'
    )
    self.assertEqual(
        self._collective_max_elements(vocab_a2a_hlo), (1, 32 * 65536)
    )

  def test_top_k_num_blocks_selection_and_validation(self):
    # Single-device still blocks large vocabularies into <= 8K chunks.
    self.assertEqual(model_runner_lib._top_k_num_blocks(262144, 64, 1), 32)
    self.assertEqual(model_runner_lib._top_k_num_blocks(10000, 16, 1), 2)
    # Multi-TP always picks a multiple of tp_size, including ragged vocabs.
    self.assertEqual(model_runner_lib._top_k_num_blocks(262144, 64, 4), 32)
    self.assertEqual(model_runner_lib._top_k_num_blocks(151937, 64, 4), 20)
    # Falls back to 1 when k exceeds the per-TP block size or covers all vocab.
    self.assertEqual(model_runner_lib._top_k_num_blocks(64, 20, 4), 1)
    self.assertEqual(model_runner_lib._top_k_num_blocks(64, 64, 4), 1)
    with self.assertRaisesRegex(ValueError, 'tp_size must be positive'):
      model_runner_lib._top_k_num_blocks(64, 4, 0)

  def test_top_k_matches_lax_top_k_with_ties_padding_and_neg_inf(
      self,
  ):
    mesh_1x4 = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ('fsdp', 'tp')
    )
    mesh_2x2 = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ('dp', 'tp')
    )
    rng = np.random.default_rng(42)
    dp_tp = jax.sharding.PartitionSpec('dp', 'tp')
    cases = (
        # Single-device multi-block ragged bf16.
        (16385, jnp.bfloat16, 1, None, None, 16),
        # TP=4 unaligned f32 (exercises uneven sharding + -inf tail padding).
        (
            65,
            np.float32,
            4,
            mesh_1x4,
            jax.sharding.PartitionSpec(None, 'tp'),
            8,
        ),
        # DPxTP multi-block aligned and ragged bf16.
        (16384, jnp.bfloat16, 2, mesh_2x2, dp_tp, 16),
        (16385, jnp.bfloat16, 2, mesh_2x2, dp_tp, 16),
    )
    for vocab_size, dtype, tp_size, mesh, spec, k in cases:
      base = rng.normal(size=(4, vocab_size)).astype(np.float32)
      quarter = vocab_size // 4
      base[0, [1, quarter + 1, 2 * quarter + 1, vocab_size - 1]] = 11.25
      base[1, :] = 0.0  # all-equal row
      base[2, :] = -np.inf  # almost all -inf row
      base[2, vocab_size - 2] = -3.5
      base[3, :] = -np.inf  # all -inf row (ties against trailing pad)
      logits = jnp.asarray(base, dtype=dtype)

      expected_vals, expected_idxs = jax.lax.top_k(logits, k)
      num_blocks = model_runner_lib._top_k_num_blocks(vocab_size, k, tp_size)
      self.assertGreater(num_blocks, 1)
      inp = logits
      sharding = None
      if mesh is not None and spec is not None:
        sharding = jax.sharding.NamedSharding(mesh, spec)
        if vocab_size % tp_size == 0:
          inp = jax.device_put(logits, sharding)

      def _run(x, k=k, tp_size=tp_size, s=sharding):
        if s is not None:
          x = jax.lax.with_sharding_constraint(x, s)
        return model_runner_lib._top_k(x, k, tp_size)

      got_vals, got_idxs = jax.jit(_run)(inp)
      np.testing.assert_array_equal(got_vals, expected_vals)
      np.testing.assert_array_equal(got_idxs, expected_idxs)

  def test_sample_with_tp_matches_reference(self):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ('fsdp', 'tp')
    )
    rng = np.random.default_rng(7)
    logits = jnp.asarray(rng.normal(size=(4, 64)).astype(np.float32))
    key = jax.random.PRNGKey(123)
    meta = model_runner_lib.SamplingMetadata(
        temperature=jnp.array([0.0, 0.7, 1.0, 0.5], dtype=jnp.float32),
        top_p=jnp.array([1.0, 0.9, 0.95, 1.0], dtype=jnp.float32),
        top_k=jnp.array([1, 8, 12, 4], dtype=jnp.int32),
    )
    ref_toks, ref_logp, _, _ = jax.jit(
        lambda x: model_runner_lib.sample(
            x, key, meta, max_top_k=12, return_logprobs=True, tp_size=1
        )
    )(logits)
    sharded_logits = jax.device_put(
        logits,
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(None, 'tp')
        ),
    )
    got_toks, got_logp, _, _ = jax.jit(
        lambda x: model_runner_lib.sample(
            x, key, meta, max_top_k=12, return_logprobs=True, tp_size=4
        )
    )(sharded_logits)
    np.testing.assert_array_equal(got_toks, ref_toks)
    np.testing.assert_allclose(got_logp, ref_logp, rtol=1e-5, atol=1e-5)  # pyrefly: ignore[no-matching-overload]

  def test_unconstrained_sample_with_tp_matches_reference(self):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ('fsdp', 'tp')
    )
    vocab_size = 600
    # 600 tokens take 3 blocks, which `tp_size=4` rounds up to 4, leaving an
    # all-padding block.
    self.assertEqual(model_runner_lib._hierarchical_num_blocks(vocab_size), 3)
    self.assertEqual(
        model_runner_lib._hierarchical_num_blocks(vocab_size, tp_size=4), 4
    )
    rng = np.random.default_rng(7)
    logits = jnp.asarray(rng.normal(size=(4, vocab_size)).astype(np.float32))
    temperature = np.array([0.0, 0.7, 1.0, 0.5], dtype=np.float32)
    meta = model_runner_lib.SamplingMetadata(
        temperature=jnp.asarray(temperature),
        top_p=jnp.ones((4,), dtype=jnp.float32),
        top_k=jnp.zeros((4,), dtype=jnp.int32),
        unconstrained=True,
    )

    def _sample(x, tp_size):
      return model_runner_lib.sample(
          x,
          jax.random.PRNGKey(123),
          meta,
          max_top_k=-1,
          return_logprobs=True,
          tp_size=tp_size,
      )

    ref_toks, _, _, _ = jax.jit(lambda x: _sample(x, 1))(logits)
    sharded_logits = jax.device_put(
        logits,
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(None, 'tp')
        ),
    )
    got_toks, got_logp, _, _ = jax.jit(lambda x: _sample(x, 4))(
        sharded_logits
    )

    # The block counts differ, so only the greedy row samples the same token.
    self.assertEqual(int(got_toks[0]), int(ref_toks[0]))
    self.assertEqual(int(got_toks[0]), int(jnp.argmax(logits[0])))
    self.assertLess(int(jnp.max(got_toks)), vocab_size)
    assert got_logp is not None
    scale = np.where(temperature > 0.0, temperature, 1.0)
    expected = jax.nn.log_softmax(logits / scale[:, None], axis=-1)
    np.testing.assert_allclose(
        got_logp,
        jnp.take_along_axis(expected, got_toks[:, None], axis=-1)[:, 0],
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.named_parameters(
      ('top_k_path', 8, 4, False),
      ('block_sampler', -1, 0, True),
  )
  def test_top_logprobs_with_tp_match_reference(
      self, max_top_k, top_k, unconstrained
  ):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ('fsdp', 'tp')
    )
    rng = np.random.default_rng(7)
    logits = jnp.asarray(rng.normal(size=(4, 600)).astype(np.float32))
    sharded_logits = jax.device_put(
        logits,
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(None, 'tp')
        ),
    )
    temperature = np.array([0.0, 0.7, 1.0, 0.5], dtype=np.float32)
    scale = np.where(temperature > 0.0, temperature, 1.0)
    expected_logprobs = jax.nn.log_softmax(logits / scale[:, None], axis=-1)
    _, expected_ids = jax.lax.top_k(logits, 10)
    meta = model_runner_lib.SamplingMetadata(
        temperature=jnp.asarray(temperature),
        top_p=jnp.ones((4,), dtype=jnp.float32),
        top_k=jnp.full((4,), top_k, dtype=jnp.int32),
        unconstrained=unconstrained,
    )

    def _sample(x):
      return model_runner_lib.sample(
          x,
          jax.random.PRNGKey(123),
          meta,
          max_top_k=max_top_k,
          return_logprobs=True,
          num_top_logprobs=10,
          tp_size=4,
      )

    with mock.patch.object(
        model_runner_lib, '_top_k', wraps=model_runner_lib._top_k
    ) as mock_top_k:
      _, _, top_token_ids, top_logprobs = jax.jit(_sample)(sharded_logits)
    assert top_token_ids is not None and top_logprobs is not None

    mock_top_k.assert_called_once()
    self.assertEqual(mock_top_k.call_args.args[1:], (10, 4))
    np.testing.assert_array_equal(top_token_ids, expected_ids)
    np.testing.assert_allclose(
        top_logprobs,
        jnp.take_along_axis(expected_logprobs, top_token_ids, axis=-1),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_non_positive_tp_size_raises(self):
    with self.assertRaisesRegex(ValueError, 'tp_size must be positive'):
      model_runner_lib._hierarchical_num_blocks(600, tp_size=0)

  def test_compiled_hlo_has_no_vocab_sized_collective(self):
    if jax.default_backend() == 'cpu':
      self.skipTest('XLA:CPU runs TopkDecomposer after SPMD partitioning.')
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ('dp', 'tp')
    )
    rows = 8
    vocab_size = 65536
    k = 16
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('dp', 'tp')
    )
    logits = jax.device_put(
        jnp.zeros((rows, vocab_size), dtype=jnp.bfloat16), sharding
    )
    num_blocks = model_runner_lib._top_k_num_blocks(vocab_size, k, tp_size=2)
    self.assertEqual(num_blocks, 8)

    hlo = (
        jax.jit(lambda x: model_runner_lib._top_k(x, k, tp_size=2))
        .lower(logits)
        .compile()
        .as_text()
    )
    num_collectives, max_elems = self._collective_max_elements(hlo)
    self.assertGreater(num_collectives, 0)
    self.assertLessEqual(max_elems, rows * num_blocks * k)

    # Negative control: plain lax.top_k emits a vocab-sized collective.
    plain_hlo = (
        jax.jit(lambda x: jax.lax.top_k(x, k)).lower(logits).compile().as_text()
    )
    _, plain_max_elems = self._collective_max_elements(plain_hlo)
    self.assertGreaterEqual(plain_max_elems, (rows // 2) * (vocab_size // 2))

    # Non-divisible vocab constrained to P('dp', 'tp') also emits only k-sized
    # collectives after tail padding.
    ragged_vocab = vocab_size + 1
    ragged_blocks = model_runner_lib._top_k_num_blocks(
        ragged_vocab, k, tp_size=2
    )

    def _ragged_fn(x):
      x = jax.lax.with_sharding_constraint(x, sharding)
      return model_runner_lib._top_k(x, k, tp_size=2)

    ragged_hlo = (
        jax.jit(_ragged_fn)
        .lower(jnp.zeros((rows, ragged_vocab), dtype=jnp.bfloat16))
        .compile()
        .as_text()
    )
    ragged_collectives, ragged_max_elems = self._collective_max_elements(
        ragged_hlo
    )
    self.assertGreater(ragged_collectives, 0)
    self.assertLessEqual(ragged_max_elems, rows * ragged_blocks * k)

  def test_model_step_preserves_tp_logits_sharding_and_avoids_vocab_gather(
      self,
  ):
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ('dp', 'tp')
    )
    rows = 4
    vocab_size = 64 if jax.default_backend() == 'cpu' else 65536
    k = 16
    raw_logits = np.zeros((rows, vocab_size), dtype=np.float32)
    raw_logits[:, vocab_size - 1] = 5.0

    class _TpLogitsTransformer(nnx.Module):

      def __init__(self, table: np.ndarray, shard_tp: bool = True):
        spec = (
            jax.sharding.PartitionSpec('dp', 'tp')
            if shard_tp
            else jax.sharding.PartitionSpec('dp', None)
        )
        self.table = nnx.Param(
            jax.device_put(
                jnp.asarray(table, dtype=jnp.bfloat16),
                jax.sharding.NamedSharding(mesh, spec),
            )
        )

      def __call__(self, tokens, positions, cache, metadata, mesh, logits_idxs):
        del tokens, positions, metadata, mesh, logits_idxs
        return self.table[...], cache

    runner = _runner(
        _TpLogitsTransformer(raw_logits),
        mesh=mesh,
        max_top_k=k,
        return_logits=True,
    )
    metadata = paged_attention.PagedAttnMetadata(
        page_indices={'layer_0': np.arange(8, dtype=np.int32).reshape(4, 2)},
        kv_lens=np.array([2, 2, 2, 2], dtype=np.int32),
        query_lens=np.array([1, 1, 1, 1], dtype=np.int32),
        distribution=np.array([[2, 2, 2], [2, 2, 2]], dtype=np.int32),
    )
    sampling_params = (_params(temperature=0.0),) * rows
    output = runner.execute_step(
        tokens=jnp.zeros((2, 2), dtype=jnp.int32),
        metadata=metadata,
        sampling_params=sampling_params,
    )
    tokens, out_logits = output.sampled_tokens, output.logits
    np.testing.assert_array_equal(tokens[:, 0], [vocab_size - 1] * rows)
    assert out_logits is not None
    self.assertTrue(
        out_logits.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec('dp', None, 'tp')
            ),
            3,
        )
    )

    # Unaligned vocabularies (vocab % tp != 0) also work end-to-end without a
    # divisibility guard, including when returning logits.
    ragged_logits = np.zeros((rows, 65), dtype=np.float32)
    ragged_logits[:, 64] = 5.0
    ragged_runner = _runner(
        _TpLogitsTransformer(ragged_logits, shard_tp=False),
        mesh=mesh,
        max_top_k=8,
        return_logits=True,
    )
    ragged_output = ragged_runner.execute_step(
        tokens=jnp.zeros((2, 2), dtype=jnp.int32),
        metadata=metadata,
        sampling_params=sampling_params,
    )
    ragged_tokens = ragged_output.sampled_tokens
    ragged_out = ragged_output.logits
    np.testing.assert_array_equal(ragged_tokens[:, 0], [64] * rows)
    assert ragged_out is not None
    self.assertEqual(ragged_out.shape, (rows, 1, 65))

    if jax.default_backend() != 'cpu':
      num_blocks = model_runner_lib._top_k_num_blocks(vocab_size, k, tp_size=2)
      step_hlo = (
          runner._compiled_model_step_fn.lower(  # pylint: disable=protected-access
              runner._flattened_transformer_state,  # pylint: disable=protected-access
              {},
              runner._to_device(jnp.zeros((2, 2), dtype=jnp.int32)),  # pylint: disable=protected-access
              runner._to_device(metadata),  # pylint: disable=protected-access
              runner._to_device(  # pylint: disable=protected-access
                  model_runner_lib.SamplingMetadata.from_sampling_params(
                      sampling_params, rows, k, metadata.distribution
                  )
              ),
              runner._rng,  # pylint: disable=protected-access
          )
          .compile()
          .as_text()
      )
      num_collectives, max_elems = self._collective_max_elements(step_hlo)
      self.assertGreater(num_collectives, 0)
      self.assertLessEqual(max_elems, rows * num_blocks * k)

  def test_split_rows_preserves_trailing_spec_without_dp_split(self):
    mesh_1x4 = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ('fsdp', 'tp')
    )
    mesh_2x2 = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2), ('dp', 'tp')
    )
    runner_1x4 = _runner(_transformer(), mesh=mesh_1x4)
    runner_2x2 = _runner(_transformer(), mesh=mesh_2x2)

    # Single DP shard: no-op without trailing_spec, P(None, 'tp') with it.
    x_single_dp = jnp.zeros((4, 16), dtype=jnp.float32)
    self.assertIs(
        runner_1x4._split_rows(x_single_dp),  # pylint: disable=protected-access
        x_single_dp,
    )
    out_single_dp = jax.jit(
        lambda x: runner_1x4._split_rows(x, trailing_spec=('tp',))  # pylint: disable=protected-access
    )(x_single_dp)
    self.assertTrue(
        out_single_dp.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(
                mesh_1x4, jax.sharding.PartitionSpec(None, 'tp')
            ),
            2,
        )
    )

    # Multi-DP with indivisible rows: still applies P(None, 'tp') for vocab.
    x_odd_rows = jnp.zeros((3, 16), dtype=jnp.float32)
    self.assertIs(
        runner_2x2._split_rows(x_odd_rows),  # pylint: disable=protected-access
        x_odd_rows,
    )
    out_odd_rows = jax.jit(
        lambda x: runner_2x2._split_rows(x, trailing_spec=('tp',))  # pylint: disable=protected-access
    )(x_odd_rows)
    self.assertTrue(
        out_odd_rows.sharding.is_equivalent_to(
            jax.sharding.NamedSharding(
                mesh_2x2, jax.sharding.PartitionSpec(None, 'tp')
            ),
            2,
        )
    )

  @parameterized.parameters(
      ([1], 8, [1]),
      ([1, 2], 8, [1, 2]),
      ([1, 2, 3], 8, [1, 2, 3, 1]),
      ([0, 1, 2, 3, 4], 6, [0, 1, 2, 3, 4, 0]),
  )
  def test_pad_page_indices(self, idxs, max_length, expected):
    self.assertEqual(
        model_runner_lib._pad_page_indices(idxs, max_length), expected  # pylint: disable=protected-access
    )

  @parameterized.parameters(1, 2)
  def test_kv_cache_lifecycle_and_host_offload(self, tp_size):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:tp_size]), ('tp',))
    geometries = {
        'layer_0': datatypes.CacheGeometry(
            num_kv_heads=2, head_dim=8, window_size=None
        ),
        'layer_1': datatypes.CacheGeometry(
            num_kv_heads=2, head_dim=8, window_size=None
        ),
    }
    page_bytes = 4 * 4 * 8 * 4  # page_size=4, 2*kv_heads=4, head_dim=8, f32
    cache_config = configs.CacheConfig(
        max_device_size_gib=(2 * 6 * page_bytes) / (1 << 30),
        max_host_size_gib=(2 * 6 * page_bytes) / (1 << 30),
        page_size=4,
        dtype=jnp.float32,
    )
    runner = _runner(
        _transformer(),
        mesh=mesh,
        cache_config=cache_config,
        cache_geometries=geometries,
    )
    expected_sharding = runner.kv_caches['layer_0'].sharding
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    # Write distinct data to device pages 0..2, offload to host pages 1..3,
    # overwrite device pages, and reload into device pages 3..5 (3 pages tests
    # power-of-2 padding to 4).
    expected_vals = {}
    for idx, layer in enumerate(('layer_0', 'layer_1')):
      arr = np.zeros(runner.kv_caches[layer].shape, dtype=np.float32)
      for p in range(3):
        arr[p] = float(idx * 10 + p + 1)
      expected_vals[layer] = arr[:3].copy()
      runner._kv_caches[layer] = jax.device_put(arr, expected_sharding)  # pylint: disable=protected-access

    with mock.patch.object(
        model_runner_lib,
        '_get_device_slices',
        wraps=model_runner_lib._get_device_slices,  # pylint: disable=protected-access
    ) as get_slices:
      runner.offload_kv_pages(
          ('layer_0', 'layer_1'), device_idxs=[0, 1, 2], host_idxs=[1, 2, 3]
      )
    self.assertEqual(get_slices.call_args.args[1].shape, (4,))
    self.assertEqual(get_slices.call_args.args[1].sharding, replicated_sharding)

    for layer in ('layer_0', 'layer_1'):
      runner._kv_caches[layer] = jax.device_put(  # pylint: disable=protected-access
          np.zeros(runner.kv_caches[layer].shape, dtype=np.float32),
          expected_sharding,
      )

    with mock.patch.object(
        model_runner_lib,
        '_scatter_device_pages',
        wraps=model_runner_lib._scatter_device_pages,  # pylint: disable=protected-access
    ) as scatter:
      runner.load_kv_pages(
          ('layer_0', 'layer_1'), host_idxs=[1, 2, 3], device_idxs=[3, 4, 5]
      )
    self.assertEqual(scatter.call_args.args[1].shape, (4,))
    self.assertEqual(scatter.call_args.args[1].sharding, replicated_sharding)

    for layer in ('layer_0', 'layer_1'):
      self.assertEqual(runner.kv_caches[layer].sharding, expected_sharding)
      np.testing.assert_array_equal(
          runner.kv_caches[layer][3:6], expected_vals[layer]
      )

    # reallocate_kv_caches is a no-op while device buffers are live.
    before_arrays = dict(runner.kv_caches)
    runner.reallocate_kv_caches()
    for layer in ('layer_0', 'layer_1'):
      self.assertIs(runner.kv_caches[layer], before_arrays[layer])

    runner.delete_kv_caches()
    for layer in ('layer_0', 'layer_1'):
      self.assertTrue(runner.kv_caches[layer].is_deleted())

    runner.reallocate_kv_caches()
    for layer in ('layer_0', 'layer_1'):
      self.assertFalse(runner.kv_caches[layer].is_deleted())
      self.assertEqual(runner.kv_caches[layer].sharding, expected_sharding)
      np.testing.assert_array_equal(
          runner.kv_caches[layer],
          np.zeros_like(runner.kv_caches[layer]),
      )

    # Host buffers survive device reallocation and can be reloaded.
    runner.load_kv_pages(('layer_0',), host_idxs=[1], device_idxs=[0])
    np.testing.assert_array_equal(
        runner.kv_caches['layer_0'][0], expected_vals['layer_0'][0]
    )

  def test_kv_cache_transfer_validations(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('tp',))
    geometries = {
        'layer_0': datatypes.CacheGeometry(
            num_kv_heads=2, head_dim=8, window_size=None
        ),
    }
    page_bytes = 4 * 4 * 8 * 4
    no_host_runner = _runner(
        _transformer(),
        mesh=mesh,
        cache_config=configs.CacheConfig(
            max_device_size_gib=(4 * page_bytes) / (1 << 30),
            max_host_size_gib=0.0,
            page_size=4,
            dtype=jnp.float32,
        ),
        cache_geometries=geometries,
    )
    # Empty index lists are a no-op even without host buffers.
    no_host_runner.load_kv_pages(('layer_0',), host_idxs=[], device_idxs=[])
    no_host_runner.offload_kv_pages(('layer_0',), device_idxs=[], host_idxs=[])

    with self.assertRaisesRegex(ValueError, 'Mismatched index lengths'):
      no_host_runner.load_kv_pages(('layer_0',), host_idxs=[0], device_idxs=[])
    with self.assertRaisesRegex(ValueError, 'Mismatched index lengths'):
      no_host_runner.offload_kv_pages(
          ('layer_0',), device_idxs=[0], host_idxs=[]
      )
    with self.assertRaisesRegex(ValueError, 'Host KV cache not allocated'):
      no_host_runner.load_kv_pages(('layer_0',), host_idxs=[0], device_idxs=[0])
    with self.assertRaisesRegex(ValueError, 'Host KV cache not allocated'):
      no_host_runner.offload_kv_pages(
          ('layer_0',), device_idxs=[0], host_idxs=[0]
      )

  def test_init_kv_caches_rejects_host_offload_with_dp_or_multihost(self):
    geometries = {
        'layer_0': datatypes.CacheGeometry(
            num_kv_heads=2, head_dim=8, window_size=None
        ),
    }
    page_bytes = 4 * 4 * 8 * 4
    host_cfg = configs.CacheConfig(
        max_device_size_gib=(4 * page_bytes) / (1 << 30),
        max_host_size_gib=(4 * page_bytes) / (1 << 30),
        page_size=4,
        dtype=jnp.float32,
    )
    dp_mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:2]).reshape(2, 1), ('dp', 'tp')
    )
    with self.assertRaisesRegex(ValueError, 'Host KV cache offloading'):
      _runner(
          _transformer(),
          mesh=dp_mesh,
          cache_config=host_cfg,
          cache_geometries=geometries,
      )
    single_mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('tp',))
    with mock.patch.object(jax, 'process_count', return_value=2):
      with self.assertRaisesRegex(ValueError, 'Host KV cache offloading'):
        _runner(
            _transformer(),
            mesh=single_mesh,
            cache_config=host_cfg,
            cache_geometries=geometries,
        )


if __name__ == '__main__':
  absltest.main()
