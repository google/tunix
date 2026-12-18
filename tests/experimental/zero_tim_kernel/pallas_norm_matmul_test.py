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
"""Tests for pallas_norm_matmul (CPU, Pallas interpret mode)."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import pallas_norm_matmul
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel import test_utils

_EPS = 1e-6


def setUpModule():
  test_utils.configure_cpu()


def _two_kernel_chain(x, gamma, y, **tiles):
  normed = pallas_rmsnorm.rmsnorm(x, gamma, epsilon=_EPS, interpret=True)
  return pallas_matmul.matmul(normed, y, interpret=True, **tiles)


class NormMatmulTest(parameterized.TestCase):

  def test_fused_equals_two_kernel_chain_at_equal_tiles(self):
    # M=128/N=256 match the fused kernel's (128, 256, 256) tiles, so
    # both programs run identical per-tile dots on random gamma/y.  Exact
    # rows keep the sum of squares order-free (the fused kernel normalizes
    # 128 rows per block, the standalone kernel 8).
    rng = np.random.default_rng(0)
    x = test_utils.exact_bf16(rng, (128, 512))
    gamma = test_utils.random_bf16(rng, (512,))
    y = test_utils.random_bf16(rng, (512, 256), scale=0.05)
    fused = pallas_norm_matmul.norm_matmul(
        x, gamma, y, epsilon=_EPS, interpret=True
    )
    test_utils.assert_bitwise_equal(fused, _two_kernel_chain(x, gamma, y))

  @parameterized.parameters((256, 512, 1024), (384, 256, 512))
  def test_fused_equals_two_kernel_chain_on_exact_operands(self, m, k, n):
    # With x in {0, +-1/8, +-1/4} and gamma = 1 every normalized value is
    # +-bf16(inv) * 2^-j, so the projection sums are exact and differing tile
    # shapes between fused and standalone matmul cannot change a bit.
    rng = np.random.default_rng(m + n)
    x = test_utils.exact_bf16(rng, (m, k))
    gamma = jnp.ones((k,), jnp.bfloat16)
    y = test_utils.exact_bf16(rng, (k, n))
    fused = pallas_norm_matmul.norm_matmul(
        x, gamma, y, epsilon=_EPS, interpret=True
    )
    test_utils.assert_bitwise_equal(fused, _two_kernel_chain(x, gamma, y))

  def test_wide_block_n_promotion_and_column_grouping_are_bitwise_identical(
      self,
  ):
    rng = np.random.default_rng(42)
    x = test_utils.random_bf16(rng, (16, 512))
    gamma = test_utils.random_bf16(rng, (512,))
    # N = 6144 exceeds MAX_GROUP_N = 3072: block_n promotes 256 -> 1024 and
    # group_n caps at 3072 -> 2 parallel column groups of 3072 each.
    y = test_utils.random_bf16(rng, (512, 6144), scale=0.05)
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      fused = pallas_norm_matmul.norm_matmul(
          x, gamma, y, epsilon=_EPS, interpret=True, block_m=16
      )
    self.assertLen(spy.call_args_list, 1)
    call = spy.call_args_list[0]
    self.assertEqual(
        call.kwargs["name"],
        "canon_norm_matmul_bm16_bn1024_gn3072_bk256_f512",
    )
    self.assertEqual(tuple(call.kwargs["grid_spec"].grid), (1, 2, 2))
    test_utils.assert_bitwise_equal(
        fused, _two_kernel_chain(x, gamma, y, block_m=16, block_n=1024)
    )

  @parameterized.parameters(
      (256, 512, 1536, 2),
      (512, 768, 768, 4),
      (128, 384, 768, 1),
      (512, 1536, 1536, 2),
  )
  def test_group_n_and_k_steps_are_bitwise_neutral(
      self, block_m, block_n, group_n, k_steps
  ):
    # Exact operands (see above): the planned tiles of `fused_tiles` and the
    # default contract tiles agree bit for bit; the TPU sweep checks random
    # operands.
    rng = np.random.default_rng(block_m + group_n + k_steps)
    x = test_utils.exact_bf16(rng, (512, 1024))
    gamma = jnp.ones((1024,), jnp.bfloat16)
    y = test_utils.exact_bf16(rng, (1024, 1536))
    want = pallas_norm_matmul.norm_matmul(
        x, gamma, y, epsilon=_EPS, interpret=True
    )
    got = pallas_norm_matmul.norm_matmul(
        x,
        gamma,
        y,
        epsilon=_EPS,
        interpret=True,
        block_m=block_m,
        block_n=block_n,
        group_n=group_n,
        k_steps=k_steps,
        vmem_limit_bytes=48 << 20,
    )
    test_utils.assert_bitwise_equal(got, want)

  def test_explicit_group_n_with_default_block_n_avoids_incompatible_promotion(
      self,
  ):
    rng = np.random.default_rng(19)
    x = test_utils.exact_bf16(rng, (8, 512))
    gamma = jnp.ones((512,), jnp.bfloat16)
    y = test_utils.exact_bf16(rng, (512, 1536))
    want = pallas_norm_matmul.norm_matmul(
        x, gamma, y, epsilon=_EPS, block_m=8, interpret=True
    )
    for group_n, expected_bn in ((768, 256), (1536, 512)):
      with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
        got = pallas_norm_matmul.norm_matmul(
            x,
            gamma,
            y,
            epsilon=_EPS,
            block_m=8,
            group_n=group_n,
            interpret=True,
        )
      self.assertLen(spy.call_args_list, 1)
      self.assertIn(
          f"_bn{expected_bn}_gn{group_n}_",
          spy.call_args_list[0].kwargs["name"],
      )
      test_utils.assert_bitwise_equal(got, want)

  def test_k_steps_preserves_ascending_subblock_order(self):
    # Case 1 (k_steps=4, 1 slab): sub-blocks 0/1/2 = +0.5/+2^24/-2^24 catches a
    # reversed inner loop: ascending gives ((0.5 + 2^24) - 2^24) == 0.0,
    # descending gives ((-2^24 + 2^24) + 0.5) == 0.5.
    # Case 2 (k_steps=2, 2 slabs): sub-blocks 0/2/3 = +0.5/+2^24/-2^24 catches
    # a hoisted per-slab partial sum or merged slab dot: sequential accumulation
    # into `acc` gives ((0.5 + 2^24) - 2^24) == 0.0, whereas summing slab 1
    # first gives 0.5 + (2^24 - 2^24) == 0.5.
    x = jnp.ones((8, 1024), jnp.bfloat16)
    gamma = jnp.ones((1024,), jnp.bfloat16)
    kwargs = dict(
        epsilon=_EPS,
        interpret=True,
        block_m=8,
        block_n=256,
        block_k=256,
        group_n=256,
    )
    for k_steps, pos_row, neg_row in ((4, 256, 512), (2, 512, 768)):
      with self.subTest(k_steps=k_steps):
        y = (
            jnp.zeros((1024, 256), jnp.bfloat16)
            .at[0, :]
            .set(jnp.bfloat16(0.5))
            .at[pos_row, :]
            .set(jnp.bfloat16(16777216.0))
            .at[neg_row, :]
            .set(jnp.bfloat16(-16777216.0))
        )
        ks1 = pallas_norm_matmul.norm_matmul(x, gamma, y, k_steps=1, **kwargs)
        got = pallas_norm_matmul.norm_matmul(
            x, gamma, y, k_steps=k_steps, **kwargs
        )
        test_utils.assert_bitwise_equal(got, ks1)
        np.testing.assert_array_equal(np.asarray(got, np.float32), 0.0)
        got_parts = pallas_norm_matmul.norm_matmul_parts(
            x,
            gamma,
            (y[:, :128], y[:, 128:]),
            epsilon=_EPS,
            interpret=True,
            block_m=8,
            block_n=128,
            block_k=256,
            k_steps=k_steps,
        )
        test_utils.assert_bitwise_equal(jnp.concatenate(got_parts, axis=1), ks1)
        np.testing.assert_array_equal(
            np.asarray(jnp.concatenate(got_parts, axis=1), np.float32), 0.0
        )

  @parameterized.parameters(
      (256, 512, 1, (1024, 256, 256)),
      (512, 512, 4, (1024, 256, 256)),
      (128, 256, 2, (384, 128)),
      (512, 1024, 1, (1536,)),
  )
  def test_parts_and_lazy_norm_are_the_concatenated_kernel(
      self, block_m, block_n, k_steps, widths
  ):
    # Exact operands (see above). The per-slab normalization and the split
    # outputs are elementwise / column regroupings of the same chain.
    rng = np.random.default_rng(block_m + k_steps + len(widths))
    x = test_utils.exact_bf16(rng, (512, 1024))
    gamma = jnp.ones((1024,), jnp.bfloat16)
    ys = tuple(test_utils.exact_bf16(rng, (1024, w)) for w in widths)
    want = pallas_norm_matmul.norm_matmul(
        x, gamma, jnp.concatenate(ys, axis=1), epsilon=_EPS, interpret=True
    )
    got = pallas_norm_matmul.norm_matmul_parts(
        x,
        gamma,
        ys,
        epsilon=_EPS,
        interpret=True,
        block_m=block_m,
        block_n=block_n,
        k_steps=k_steps,
    )
    self.assertLen(got, len(ys))
    test_utils.assert_bitwise_equal(jnp.concatenate(got, axis=1), want)

  def test_parts_on_random_operands_match_the_two_kernel_chain(self):
    # Random gamma / weights with exact rows (order-free sum of squares).
    rng = np.random.default_rng(7)
    x = test_utils.exact_bf16(rng, (128, 512))
    gamma = test_utils.random_bf16(rng, (512,))
    ys = (
        test_utils.random_bf16(rng, (512, 512), scale=0.05),
        test_utils.random_bf16(rng, (512, 256), scale=0.05),
    )
    want = _two_kernel_chain(x, gamma, jnp.concatenate(ys, axis=1))
    for label, block_m, k_steps, n_groups in (
        ("ks1", 128, 1, 1),
        ("ks2_random_gamma", 128, 2, 1),
        ("ng2", 128, 1, 2),
    ):
      with self.subTest(case=label):
        got = pallas_norm_matmul.norm_matmul_parts(
            x,
            gamma,
            ys,
            epsilon=_EPS,
            interpret=True,
            block_m=block_m,
            k_steps=k_steps,
            n_groups=n_groups,
        )
        test_utils.assert_bitwise_equal(jnp.concatenate(got, axis=1), want)
    # Decode bucket (block_m=8, n_groups=2) and block_k=128 with k_steps=2.
    want_decode = _two_kernel_chain(
        x[:8], gamma, jnp.concatenate(ys, axis=1), block_m=8
    )
    got_decode = pallas_norm_matmul.norm_matmul_parts(
        x[:8],
        gamma,
        ys,
        epsilon=_EPS,
        interpret=True,
        block_m=8,
        k_steps=2,
        n_groups=2,
    )
    test_utils.assert_bitwise_equal(
        jnp.concatenate(got_decode, axis=1), want_decode
    )
    want_bk128 = _two_kernel_chain(
        x[:8],
        gamma,
        jnp.concatenate(ys, axis=1),
        block_m=8,
        block_k=128,
        dot_k=128,
    )
    got_bk128 = pallas_norm_matmul.norm_matmul_parts(
        x[:8],
        gamma,
        ys,
        epsilon=_EPS,
        interpret=True,
        block_m=8,
        block_k=128,
        k_steps=2,
    )
    test_utils.assert_bitwise_equal(
        jnp.concatenate(got_bk128, axis=1), want_bk128
    )

  def test_parts_rejects(self):
    x = jnp.zeros((128, 512), jnp.bfloat16)
    gamma = jnp.ones((512,), jnp.bfloat16)
    y_ok = (jnp.zeros((512, 128), jnp.bfloat16),)
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      pallas_norm_matmul.norm_matmul_parts(
          x,
          gamma,
          (jnp.zeros((512, 200), jnp.bfloat16),),
          epsilon=_EPS,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "multiple of 256"):
      pallas_norm_matmul.norm_matmul_parts(
          x,
          gamma,
          y_ok,
          epsilon=_EPS,
          interpret=True,
          n_groups=2,
      )
    with self.assertRaisesRegex(ValueError, "ys of shape"):
      pallas_norm_matmul.norm_matmul_parts(
          x,
          gamma,
          (jnp.zeros((256, 128), jnp.bfloat16),),
          epsilon=_EPS,
          interpret=True,
      )
    with self.assertRaisesRegex(ValueError, "gamma must be"):
      pallas_norm_matmul.norm_matmul_parts(
          x, jnp.ones((), jnp.bfloat16), y_ok, epsilon=_EPS, interpret=True
      )
    with self.assertRaisesRegex(ValueError, r"expects x\[M, K\]"):
      pallas_norm_matmul.norm_matmul_parts(
          jnp.zeros((512,), jnp.bfloat16),
          gamma,
          y_ok,
          epsilon=_EPS,
          interpret=True,
      )
    for block_m, block_n, block_k in (
        (0, 512, 256),
        (128, 512, 0),
        (128, 64, 256),
        (-128, 512, 256),
    ):
      with self.assertRaisesRegex(ValueError, "positive dims/tiles"):
        pallas_norm_matmul.norm_matmul_parts(
            x,
            gamma,
            y_ok,
            epsilon=_EPS,
            interpret=True,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
        )
    with self.assertRaisesRegex(ValueError, "positive dims/tiles"):
      pallas_norm_matmul.norm_matmul_parts(
          x,
          gamma,
          (jnp.zeros((512, 0), jnp.bfloat16),),
          epsilon=_EPS,
          interpret=True,
      )
    for bad_x, bad_g, bad_ys in (
        (jnp.zeros((128, 512), jnp.float32), gamma, y_ok),
        (x, jnp.ones((512,), jnp.float32), y_ok),
        (x, gamma, (jnp.zeros((512, 128), jnp.float32),)),
    ):
      with self.assertRaisesRegex(ValueError, "requires bf16"):
        pallas_norm_matmul.norm_matmul_parts(
            bad_x, bad_g, bad_ys, epsilon=_EPS, interpret=True
        )
    for bad_eps in (0.0, -1e-6):
      with self.assertRaisesRegex(ValueError, "epsilon must be positive"):
        pallas_norm_matmul.norm_matmul_parts(
            x, gamma, y_ok, epsilon=bad_eps, interpret=True
        )
    for k_steps, n_groups in ((0, 1), (1, 0)):
      with self.assertRaisesRegex(ValueError, "positive dims/tiles"):
        pallas_norm_matmul.norm_matmul_parts(
            x,
            gamma,
            y_ok,
            epsilon=_EPS,
            interpret=True,
            k_steps=k_steps,
            n_groups=n_groups,
        )
    for bad_x, block_k, k_steps in (
        (jnp.zeros((100, 512), jnp.bfloat16), 256, 1),
        (x, 256, 4),
        (x, 64, 1),
    ):
      with self.assertRaisesRegex(ValueError, "shape must divide"):
        pallas_norm_matmul.norm_matmul_parts(
            bad_x,
            gamma,
            y_ok,
            epsilon=_EPS,
            interpret=True,
            block_k=block_k,
            k_steps=k_steps,
        )

  def test_rejects_bad_group_n_and_k_steps(self):
    x = jnp.zeros((8, 512), jnp.bfloat16)
    gamma = jnp.ones((512,), jnp.bfloat16)
    y = jnp.zeros((512, 1536), jnp.bfloat16)
    # (group_n, k_steps) with block_n=512, N=1536, K=512, block_k=256:
    # covers non-positive group_n, group_n % block_n != 0, N % group_n != 0,
    # non-positive k_steps, and K % (block_k * k_steps) != 0.
    for group_n, k_steps in (
        (0, 1),
        (-512, 1),
        (768, 1),
        (1024, 1),
        (None, 0),
        (None, -1),
        (None, 4),
    ):
      with self.assertRaises(ValueError, msg=f"{group_n=} {k_steps=}"):
        pallas_norm_matmul.norm_matmul(
            x,
            gamma,
            y,
            epsilon=_EPS,
            interpret=True,
            block_m=8,
            block_n=512,
            group_n=group_n,
            k_steps=k_steps,
        )

  def test_column_group_width(self):
    self.assertEqual(pallas_norm_matmul.column_group_width(1536, 512), 1536)
    self.assertEqual(pallas_norm_matmul.column_group_width(2560, 1280), 2560)
    self.assertEqual(pallas_norm_matmul.column_group_width(6144, 1024), 3072)
    self.assertEqual(pallas_norm_matmul.column_group_width(5120, 1024), 1024)
    self.assertEqual(pallas_norm_matmul.column_group_width(24576, 1024), 3072)
    with self.assertRaises(ValueError):
      pallas_norm_matmul.column_group_width(1024, 300)

  @parameterized.named_parameters(
      ("rank", (128, 256, 1), (256,), (256, 256), {}),
      ("gamma_mismatch", (128, 256), (128,), (256, 256), {}),
      ("m_not_tiled", (64, 256), (256,), (256, 256), {}),
      ("n_not_tiled", (128, 256), (256,), (256, 128), {}),
  )
  def test_rejects(self, x_shape, gamma_shape, y_shape, kwargs):
    with self.assertRaises(ValueError):
      pallas_norm_matmul.norm_matmul(
          jnp.zeros(x_shape, jnp.bfloat16),
          jnp.ones(gamma_shape, jnp.bfloat16),
          jnp.zeros(y_shape, jnp.bfloat16),
          epsilon=_EPS,
          interpret=True,
          **kwargs,
      )

  def test_rejects_bad_dtype_and_epsilon(self):
    x = jnp.zeros((128, 256), jnp.bfloat16)
    gamma = jnp.ones((256,), jnp.bfloat16)
    y = jnp.zeros((256, 256), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "bf16"):
      pallas_norm_matmul.norm_matmul(
          x, gamma.astype(jnp.float32), y, epsilon=_EPS, interpret=True
      )
    with self.assertRaisesRegex(ValueError, "epsilon"):
      pallas_norm_matmul.norm_matmul(x, gamma, y, epsilon=0.0, interpret=True)


if __name__ == "__main__":
  absltest.main()
