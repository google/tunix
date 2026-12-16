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
"""Tests for pallas_matmul (CPU, Pallas interpret mode)."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import test_utils


def setUpModule():
  test_utils.configure_cpu(num_devices=4)


def _launches(fn):
  """Runs ``fn`` and returns its result and the (name, grid) of each launch."""
  with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
    result = fn()
  return result, [
      (call.kwargs["name"], tuple(call.kwargs["grid_spec"].grid))
      for call in spy.call_args_list
  ]


class TilePolicyTest(parameterized.TestCase):

  @parameterized.parameters(
      # (m, k, n, caller tiles, expected tiles)
      (256, 4096, 6144, (128, 256, 256), (256, 1024, 256)),
      (128, 4096, 2560, (128, 256, 256), (128, 1280, 256)),
      (512, 1216, 1280, (128, 128, 128), (256, 1280, 128)),
      (384, 256, 768, (128, 256, 256), (128, 256, 256)),
      (256, 4096, 1024, (128, 128, 128), (256, 1024, 128)),
      (256, 2560, 640, (128, 256, 256), (256, 640, 256)),
      (256, 2048, 1536, (128, 256, 256), (256, 512, 256)),
      (8, 2048, 1024, (8, 256, 256), (8, 1024, 256)),
      (32, 2048, 1536, (32, 128, 128), (32, 512, 128)),
  )
  def test_tile_policy(self, m, k, n, tiles, expected):
    self.assertEqual(pallas_matmul.tile_policy(m, k, n, tiles), expected)

  @parameterized.parameters(
      (1, 128, (8, 8)),
      (4, 128, (8, 8)),
      (8, 128, (8, 8)),
      (12, 128, (16, 16)),
      (32, 128, (32, 32)),
      (64, 128, (64, 64)),
      (65, 128, (128, 128)),
      (128, 128, (128, 128)),
      (200, 128, (256, 128)),
      (4, 256, (8, 8)),
      (128, 256, (128, 128)),
      (200, 256, (256, 256)),
  )
  def test_adaptive_row_bucket(self, m, default_bm, expected):
    self.assertEqual(pallas_matmul.adaptive_row_bucket(m, default_bm), expected)

  def test_adaptive_row_bucket_rejects_non_positive(self):
    with self.assertRaises(ValueError):
      pallas_matmul.adaptive_row_bucket(0, 128)
    with self.assertRaises(ValueError):
      pallas_matmul.adaptive_row_bucket(8, 0)

  def test_dot_k_is_never_changed(self):
    for tiles in pallas_matmul.CONTRACT_TILES:
      for m in (128, 256, 384, 512):
        for n in (256, 512, 640, 1024, 1280, 2560, 38144):
          self.assertEqual(
              pallas_matmul.tile_policy(m, 4096, n, tiles)[2], tiles[2]
          )

  def test_contract_tiles_get_the_policy_and_others_are_honored(self):
    rng = np.random.default_rng(0)
    x = test_utils.exact_bf16(rng, (256, 512))
    y = test_utils.exact_bf16(rng, (512, 1024))
    _, launches = _launches(lambda: pallas_matmul.matmul(x, y, interpret=True))
    self.assertEqual(launches, [("canon_matmul_bm256_bn1024_bk256", (1, 1, 2))])
    _, launches = _launches(
        lambda: pallas_matmul.matmul(
            x, y, interpret=True, block_m=128, block_n=128, block_k=256
        )
    )
    self.assertEqual(launches, [("canon_matmul_bm128_bn128_bk256", (2, 8, 2))])
    _, launches = _launches(
        lambda: pallas_matmul.matmul(
            x[:8], y, interpret=True, block_m=8, block_n=256, block_k=512
        )
    )
    self.assertEqual(
        launches, [("canon_matmul_bm8_bn1024_bk256_ks2", (1, 1, 1))]
    )
    _, launches = _launches(
        lambda: pallas_matmul.matmul(x, y, interpret=True, block_k=512)
    )
    self.assertEqual(
        launches, [("canon_matmul_bm256_bn1024_bk256_ks2", (1, 1, 1))]
    )


class MatmulNumericsTest(parameterized.TestCase):

  @parameterized.parameters(
      (256, 256, 256),
      (512, 256, 1024),
      (128, 512, 640),
      (384, 256, 512),
      (128, 1024, 256),
  )
  def test_exact_known_answer(self, m, k, n):
    rng = np.random.default_rng(m + k + n)
    x = test_utils.exact_bf16(rng, (m, k))
    y = test_utils.exact_bf16(rng, (k, n))
    out = pallas_matmul.matmul(x, y, interpret=True)
    self.assertEqual(out.dtype, jnp.bfloat16)
    test_utils.assert_bitwise_equal(
        out, test_utils.exact_matmul_reference(x, y)
    )

  def test_random_operands_close_to_f32_reference(self):
    rng = np.random.default_rng(1)
    x = test_utils.random_bf16(rng, (256, 768))
    y = test_utils.random_bf16(rng, (768, 512), scale=0.05)
    out = pallas_matmul.matmul(x, y, interpret=True)
    reference = np.asarray(x, np.float64) @ np.asarray(y, np.float64)
    np.testing.assert_allclose(
        test_utils.as_f32(out), reference, rtol=1e-2, atol=1e-2
    )

  def test_rows_do_not_depend_on_batch_size_or_other_rows(self):
    # Same tiles (bm=256) for M=256 and M=512: every row runs the identical
    # per-element chain, whatever the other rows hold.
    rng = np.random.default_rng(2)
    x = test_utils.random_bf16(rng, (256, 512))
    y = test_utils.random_bf16(rng, (512, 1024), scale=0.05)
    alone = pallas_matmul.matmul(x, y, interpret=True)
    for filler in (
        jnp.zeros_like(x),
        jnp.full_like(x, 1e4),
        jnp.full_like(x, jnp.nan),
        -x,
    ):
      below = pallas_matmul.matmul(
          jnp.concatenate([x, filler]), y, interpret=True
      )
      above = pallas_matmul.matmul(
          jnp.concatenate([filler, x]), y, interpret=True
      )
      test_utils.assert_bitwise_equal(below[:256], alone)
      test_utils.assert_bitwise_equal(above[256:], alone)

  def test_rows_invariant_at_block_m_128(self):
    # M=384 does not divide 256, so it keeps bm=128 like M=128.
    rng = np.random.default_rng(3)
    x = test_utils.random_bf16(rng, (384, 256))
    y = test_utils.random_bf16(rng, (256, 512), scale=0.05)
    full = pallas_matmul.matmul(x, y, interpret=True)
    for start in (0, 128, 256):
      part = pallas_matmul.matmul(x[start : start + 128], y, interpret=True)
      test_utils.assert_bitwise_equal(full[start : start + 128], part)

  @parameterized.parameters(
      (128, 128, 256), (256, 512, 256), (128, 1024, 256), (256, 256, 256)
  )
  def test_output_tiles_are_neutral_on_exact_operands(self, bm, bn, bk):
    rng = np.random.default_rng(4)
    x = test_utils.exact_bf16(rng, (512, 512))
    y = test_utils.exact_bf16(rng, (512, 1024))
    default = pallas_matmul.matmul(x, y, interpret=True)
    tiled = pallas_matmul.matmul(
        x, y, interpret=True, block_m=bm, block_n=bn, block_k=bk
    )
    test_utils.assert_bitwise_equal(tiled, default)

  def test_jit_matches_eager(self):
    rng = np.random.default_rng(5)
    x = test_utils.random_bf16(rng, (256, 256))
    y = test_utils.random_bf16(rng, (256, 256))
    eager = pallas_matmul.matmul(x, y, interpret=True)
    jitted = jax.jit(lambda a, b: pallas_matmul.matmul(a, b, interpret=True))(
        x, y
    )
    test_utils.assert_bitwise_equal(jitted, eager)

  def test_dot_k_controls_numerics_while_block_m_and_n_are_neutral(self):
    rng = np.random.default_rng(7)
    x = test_utils.random_bf16(rng, (256, 256))
    y = test_utils.random_bf16(rng, (256, 256))
    # Put canceling large terms at k=0 (first 128-slice) and k=128 (second
    # 128-slice): with dot_k=256 the single dot cancels k=0 and k=128 before
    # k=129..255 are accumulated, whereas with dot_k=128 the second slice
    # accumulates k=128..255 starting from -256 (swamping low mantissa bits)
    # before adding to the first slice.
    x = x.at[:, 0].set(jnp.bfloat16(16.0)).at[:, 128].set(jnp.bfloat16(16.0))
    y = y.at[0, :].set(jnp.bfloat16(16.0)).at[128, :].set(jnp.bfloat16(-16.0))

    ref_bm128_bn256_bk256 = pallas_matmul.matmul(
        x, y, interpret=True, block_m=128, block_n=256, dot_k=256
    )
    bm256_bn128_bk256 = pallas_matmul.matmul(
        x, y, interpret=True, block_m=256, block_n=128, dot_k=256
    )
    bk128 = pallas_matmul.matmul(
        x, y, interpret=True, block_m=128, block_n=256, block_k=128, dot_k=128
    )

    # Output blocks (BM, BN) only partition which block writes which output
    # submatrix: they are 100% bitwise neutral even on ill-conditioned inputs.
    test_utils.assert_bitwise_equal(bm256_bn128_bk256, ref_bm128_bn256_bk256)
    # Contraction sub-block dot_k changes the K-reduction grouping and drifts.
    self.assertFalse(
        np.array_equal(
            np.asarray(bk128.view(jnp.uint16)),
            np.asarray(ref_bm128_bn256_bk256.view(jnp.uint16)),
        )
    )


class MatmulValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("rank", (2, 128, 256), (256, 256), {}),
      ("contracted_mismatch", (128, 256), (512, 256), {}),
      ("m_not_tiled", (100, 256), (256, 256), {}),
      ("k_not_tiled", (128, 200), (200, 256), {}),
      ("n_not_tiled", (128, 256), (256, 200), {}),
      ("non_positive_tile", (128, 256), (256, 256), {"block_m": 0}),
      ("non_positive_block_k", (128, 256), (256, 256), {"block_k": 0}),
      ("non_positive_dot_k", (128, 256), (256, 256), {"dot_k": 0}),
      ("negative_dot_k", (128, 256), (256, 256), {"dot_k": -1}),
      (
          "block_k_smaller_than_dot_k",
          (128, 256),
          (256, 256),
          {"block_k": 128, "dot_k": 256},
      ),
      (
          "k_not_multiple_of_block_k",
          (128, 512),
          (512, 256),
          {"block_k": 1024, "dot_k": 256},
      ),
      (
          "block_k_not_multiple_of_dot_k",
          (128, 512),
          (512, 256),
          {"block_k": 512, "dot_k": 192},
      ),
  )
  def test_rejects(self, x_shape, y_shape, kwargs):
    x = jnp.zeros(x_shape, jnp.bfloat16)
    y = jnp.zeros(y_shape, jnp.bfloat16)
    with self.assertRaises(ValueError):
      pallas_matmul.matmul(x, y, interpret=True, **kwargs)

  @parameterized.named_parameters(
      # Last block holds 232 / 6 / 96 / 976 valid columns at grid index > 0:
      # the in-bounds columns of a partial block must be read from the right
      # offset (no clamped, shifted window), in interpret mode as on TPU.
      ("n744_bn256", 16, 744, {}, 256),
      ("n1542_bn256", 8, 1542, {}, 256),
      ("lm_head_tail", 8, 6 * 256 + 96, {}, 256),
      ("tile_policy_bn1024", 128, 2000, {}, 1024),
      ("small_bm", 8, 744, {"block_m": 8}, 256),
  )
  def test_ragged_n_matches_zero_padded_bitwise(
      self, m, n, kwargs, expected_bn
  ):
    rng = np.random.default_rng(n)
    x = test_utils.random_bf16(rng, (m, 512))
    y = test_utils.random_bf16(rng, (512, n), scale=0.05)
    block_n = kwargs.get("block_n", pallas_matmul.BN)
    n_pad = -(-n // block_n) * block_n
    tiles = dict(kwargs)
    if m < pallas_matmul.BM:
      tiles.setdefault("block_m", m)
    ragged, launches = _launches(
        lambda: pallas_matmul.matmul(
            x, y, interpret=True, ragged_n=True, **tiles
        )
    )
    padded = pallas_matmul.matmul(
        x, jnp.pad(y, ((0, 0), (0, n_pad - n))), interpret=True, **tiles
    )
    self.assertEqual(ragged.shape, (m, n))
    test_utils.assert_bitwise_equal(ragged, padded[:, :n])
    ((name, grid),) = launches
    bn = int(name.split("_bn")[1].split("_")[0])
    self.assertEqual(bn, expected_bn)
    self.assertEqual(grid[1], -(-n // bn))
    self.assertGreater(grid[1], 1)

  @parameterized.named_parameters(
      ("aligned", 128, 512, {}),
      ("ragged_tail", 8, 6 * 256 + 96, {"ragged_n": True}),
      ("ragged_bn1024", 128, 2000, {"ragged_n": True}),
  )
  def test_rhs_transposed_matches_nn_bitwise(self, m, n, kwargs):
    rng = np.random.default_rng(m + n)
    # Exact bf16 operands: the CPU dot behind interpret mode may order a tile's
    # products differently for the NN and NT layouts (TPU fingerprints verify
    # general bf16 values on hardware).
    x = test_utils.exact_bf16(rng, (m, 512))
    y = test_utils.exact_bf16(rng, (512, n))
    tiles = dict(kwargs)
    if m < pallas_matmul.BM:
      tiles["block_m"] = m
    nn = pallas_matmul.matmul(x, y, interpret=True, **tiles)
    nt, launches = _launches(
        lambda: pallas_matmul.matmul(
            x, y.T, interpret=True, rhs_transposed=True, **tiles
        )
    )
    test_utils.assert_bitwise_equal(nt, nn)
    ((name, grid),) = launches
    self.assertTrue(name.startswith("canon_matmul_nt_bm"), name)
    if kwargs.get("ragged_n"):
      self.assertGreater(grid[1], 1)

  @parameterized.named_parameters(
      ("nn_bk512", 128, 1024, 2, False, False),
      ("nn_bk1024_ragged", 8, 1100, 4, True, False),
      ("nt_bk1024_ragged", 16, 1100, 4, True, True),
      ("nt_bk2048", 256, 2048, 8, False, True),
  )
  def test_wide_block_k_matches_one_dot_per_block_bitwise(
      self, m, n, k_steps, ragged, transposed
  ):
    rng = np.random.default_rng(m + n + k_steps)
    x = test_utils.random_bf16(rng, (m, 2048))
    y = test_utils.random_bf16(rng, (2048, n), scale=0.05)
    rhs = y.T if transposed else y
    common = dict(
        interpret=True,
        ragged_n=ragged,
        rhs_transposed=transposed,
        block_m=min(m, 128),
        block_n=1024,
        dot_k=256,
    )
    base = pallas_matmul.matmul(x, rhs, block_k=256, **common)
    wide, launches = _launches(
        lambda: pallas_matmul.matmul(x, rhs, block_k=256 * k_steps, **common)
    )
    test_utils.assert_bitwise_equal(wide, base)
    ((name, grid),) = launches
    self.assertTrue(name.endswith(f"_ks{k_steps}"), name)
    self.assertEqual(grid[2], 2048 // (256 * k_steps))

  def test_wide_block_k_preserves_ascending_dot_order(self):
    """Canceling terms verify wide `block_k` accumulates `dot_k` slices in order."""
    # Sub-block 0 contributes +2^24, sub-block 1 contributes +0.5 (swamped in
    # f32 against 2^24), and sub-block 2 contributes -2^24: ascending order
    # gives ((2^24 + 0.5) - 2^24) == 0.0, whereas pairing sub-blocks 0 and 2
    # first would give 0.5.
    x = jnp.zeros((128, 1024), jnp.bfloat16)
    y = jnp.zeros((1024, 256), jnp.bfloat16)
    x = (
        x.at[:, 0]
        .set(jnp.bfloat16(4096.0))
        .at[:, 256]
        .set(jnp.bfloat16(0.5))
        .at[:, 512]
        .set(jnp.bfloat16(4096.0))
    )
    y = (
        y.at[0, :]
        .set(jnp.bfloat16(4096.0))
        .at[256, :]
        .set(jnp.bfloat16(1.0))
        .at[512, :]
        .set(jnp.bfloat16(-4096.0))
    )
    ks1 = pallas_matmul.matmul(
        x, y, interpret=True, block_m=128, block_n=256, block_k=256, dot_k=256
    )
    ks4 = pallas_matmul.matmul(
        x, y, interpret=True, block_m=128, block_n=256, block_k=1024, dot_k=256
    )
    test_utils.assert_bitwise_equal(ks4, ks1)
    np.testing.assert_array_equal(np.asarray(ks4, np.float32), 0.0)

  def test_ragged_n_is_opt_in(self):
    x = jnp.zeros((128, 256), jnp.bfloat16)
    y = jnp.zeros((256, 200), jnp.bfloat16)
    with self.assertRaises(ValueError):
      pallas_matmul.matmul(x, y, interpret=True)
    # K is never ragged.
    with self.assertRaises(ValueError):
      pallas_matmul.matmul(
          jnp.zeros((128, 200), jnp.bfloat16),
          jnp.zeros((200, 256), jnp.bfloat16),
          interpret=True,
          ragged_n=True,
      )

  def test_rejects_non_bf16(self):
    with self.assertRaisesRegex(ValueError, "bf16"):
      pallas_matmul.matmul(
          jnp.zeros((128, 256), jnp.float32),
          jnp.zeros((256, 256), jnp.float32),
          interpret=True,
      )


if __name__ == "__main__":
  absltest.main()
