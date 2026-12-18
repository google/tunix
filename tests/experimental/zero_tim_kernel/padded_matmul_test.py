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
"""Tests for `padded_matmul` (CPU, Pallas interpret mode)."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import fused_tiles
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import test_utils


def setUpModule():
  test_utils.configure_cpu()


def _contract(name):
  return model_contracts.get_contract(name)


class ExtentsTest(parameterized.TestCase):

  @parameterized.parameters(
      ("qwen8b", 4096, 37984, (4096, 38144)),
      ("qwen8b", 4096, 3072, (4096, 3072)),
      ("qwen4b", 1216, 2560, (1280, 2560)),
      ("qwen4b", 2560, 1216, (2560, 1280)),
      ("qwen4b_tp4", 2432, 2560, (2432, 2560)),
      ("qwen4b_tp4", 2432, 2560, (2560, 2560), 256),
      ("qwen8b_tp8", 4096, 18992, (4096, 19200)),
      ("qwen8b", 1000, 1000, (1024, 1024)),
  )
  def test_padded_extents(self, name, k, n, expected, block_k=None):
    self.assertEqual(
        padded_matmul.padded_matmul_extents(
            k, n, contract=_contract(name), block_k=block_k
        ),
        expected,
    )

  def test_rejects_non_positive_widths(self):
    with self.assertRaises(ValueError):
      padded_matmul.padded_matmul_extents(0, 128, contract=_contract("qwen4b"))
    with self.assertRaises(ValueError):
      padded_matmul.padded_matmul_extents(128, 0, contract=_contract("qwen4b"))

  def test_wide_n_tiles(self):
    tiles = _contract("qwen4b").tiles
    # 4B MLP widths get a wide tile on their 256-aligned padded width.
    self.assertEqual(
        padded_matmul.wide_n_tiles(128, 2560, 1216, tiles),
        (1280, 1280),
    )
    self.assertEqual(
        padded_matmul.wide_n_tiles(128, 2560, 2432, tiles),
        (2560, 1280),
    )
    self.assertEqual(
        padded_matmul.wide_n_tiles(8, 2560, 1216, (8, 128, 128)),
        (1280, 1280),
    )
    # A padded lm_head width no wide candidate divides keeps the contract.
    self.assertIsNone(padded_matmul.wide_n_tiles(128, 2560, 37984, tiles))
    # Widths the policy already tiles or explicit non-contract tiles.
    self.assertIsNone(padded_matmul.wide_n_tiles(128, 2560, 2560, tiles))
    self.assertIsNone(
        padded_matmul.wide_n_tiles(128, 2560, 1216, (128, 128, 256))
    )

  @parameterized.named_parameters(
      ("o_proj_decode_m8", 8, 1024, 4096, (8, 1024, 256, 4)),
      ("o_proj_decode_m128", 128, 1024, 4096, (128, 1024, 256, 4)),
      ("o_proj_m256", 256, 1024, 4096, (256, 1024, 256, 4)),
      # m = 400 rounds up to mp = 512 (mp % 512 == 0) with no extra padding.
      ("o_proj_m400_mp512", 400, 1024, 4096, (512, 1024, 256, 4)),
      ("o_proj_cm_block_m512", 512, 1024, 4096, (512, 1024, 256, 4)),
      # m = 768 (mp = 768 % 512 != 0) keeps bm = 256 to avoid over-padding.
      ("o_proj_m768_keeps_bm256", 768, 1024, 4096, (256, 1024, 256, 4)),
      ("o_proj_train_m4096", 4096, 1024, 4096, (512, 1024, 256, 4)),
      ("down_proj_decode_m8", 8, 3072, 4096, (8, 1024, 256, 4)),
      ("down_proj_cm_block_m512", 512, 3072, 4096, (512, 1024, 256, 4)),
      ("down_proj_train_m4096", 4096, 3072, 4096, (512, 1024, 256, 4)),
      # K = 512 = 2 * 256 halves k_steps to 2; K = 768 = 3 * 256 halves to 1.
      ("k512_ks2", 1024, 512, 4096, (512, 1024, 256, 2)),
      ("k768_ks1", 1024, 768, 4096, (512, 1024, 256, 1)),
      # Single N tile at m = 512 keeps bm = 256 so both TensorCores have work;
      # at m = 1024 two row blocks keep both TensorCores busy with bm = 512.
      ("megacore_m512_n1024", 512, 1024, 1024, (256, 1024, 256, 4)),
      ("megacore_m1024_n1024", 1024, 1024, 1024, (512, 1024, 256, 4)),
  )
  def test_matmul_tiles_qwen8b(self, m, k, n, want):
    self.assertEqual(
        padded_matmul.matmul_tiles(
            m, k, n, contract=_contract("qwen8b"), interpret=True
        ),
        want,
    )

  def test_matmul_tiles_wide_n_override_and_device_spec(self):
    # wide_n_tiles shape (qwen4b, n=2432 -> np=2560, bn=1280).
    self.assertEqual(
        padded_matmul.matmul_tiles(
            1024, 2560, 2432, contract=_contract("qwen4b"), interpret=True
        ),
        (512, 1280, 128, 4),
    )
    # m = 384 (mp % 256 != 0) keeps bm = 128 rather than over-padding to 512.
    self.assertEqual(
        padded_matmul.matmul_tiles(
            384, 2560, 2432, contract=_contract("qwen4b"), interpret=True
        ),
        (128, 1280, 128, 4),
    )
    # Non-contract tile override (block_n=512) skips tile promotion.
    self.assertEqual(
        padded_matmul.matmul_tiles(
            4096,
            3072,
            4096,
            contract=_contract("qwen8b"),
            block_n=512,
            interpret=True,
        ),
        (128, 512, 256, 1),
    )
    # Tight VMEM capacity falls back to default policy tiles and ks=1.
    tiny = fused_tiles.DeviceSpec(vmem_bytes=1 << 20, num_cores=2)
    with mock.patch.object(fused_tiles, "device_spec", return_value=tiny):
      self.assertEqual(
          padded_matmul.matmul_tiles(
              4096, 3072, 4096, contract=_contract("qwen8b"), interpret=True
          ),
          (256, 1024, 256, 1),
      )
    # Plans exceeding the default 16 MiB scoped-VMEM budget stay on defaults.
    with mock.patch.object(padded_matmul, "WIDE_K_STEPS", 8):
      self.assertEqual(
          padded_matmul.matmul_tiles(
              4096, 2048, 4096, contract=_contract("qwen8b"), interpret=True
          ),
          (256, 1024, 256, 1),
      )
    # Single-TensorCore spec allows bm=512 even with a single N tile.
    single_tc = fused_tiles.DeviceSpec(vmem_bytes=64 << 20, num_cores=1)
    with mock.patch.object(fused_tiles, "device_spec", return_value=single_tc):
      self.assertEqual(
          padded_matmul.matmul_tiles(
              512, 1024, 1024, contract=_contract("qwen8b"), interpret=True
          ),
          (512, 1024, 256, 4),
      )

  @parameterized.parameters("TPU v5 lite", "TPU v6 lite", "TPU v4", "cpu")
  def test_unvalidated_devices_keep_default_matmul_tiles(self, device_kind):
    contract = _contract("qwen8b")
    device = mock.Mock(device_kind=device_kind)
    with mock.patch.object(jax, "devices", return_value=[device]):
      self.assertEqual(
          padded_matmul.matmul_tiles(
              4096, 3072, 4096, contract=contract, interpret=False
          ),
          (256, 1024, 256, 1),
      )
      self.assertEqual(
          padded_matmul.matmul_tiles(
              8, 3072, 4096, contract=contract, interpret=False
          ),
          (8, 1024, 256, 1),
      )
    v5p = mock.Mock(device_kind="TPU v5p")
    with mock.patch.object(jax, "devices", return_value=[v5p]):
      self.assertEqual(
          padded_matmul.matmul_tiles(
              4096, 3072, 4096, contract=contract, interpret=False
          ),
          (512, 1024, 256, 4),
      )


class PaddedMatmulTest(parameterized.TestCase):

  @parameterized.parameters(1, 7, 8, 100, 127)
  def test_decode_rows_equal_the_128_row_program(self, m):
    contract = _contract("qwen8b")
    # Exact operands: in interpret mode the CPU dot's internal order may
    # depend on `M` (random operands flaked at ~1/4096 elements by one ULP);
    # the TPU kernel is `M`-invariant by construction and the model-level
    # TPU tests check decode == prefill on real hardware. This test keeps
    # the row-padding and slicing of the decode program under check.
    rng = np.random.default_rng(m)
    x = test_utils.exact_bf16(rng, (128, 512))
    y = test_utils.exact_bf16(rng, (512, 1024))
    full = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    part = padded_matmul.matmul(x[:m], y, contract=contract, interpret=True)
    test_utils.assert_bitwise_equal(part, full[:m])

  def test_m_padding_to_256_rows(self):
    contract = _contract("qwen8b")
    rng = np.random.default_rng(1)
    x = test_utils.exact_bf16(rng, (200, 256))
    y = test_utils.exact_bf16(rng, (256, 512))
    out = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    self.assertEqual(out.shape, (200, 512))
    test_utils.assert_bitwise_equal(
        out, test_utils.exact_matmul_reference(x, y)
    )

  def test_arbitrary_k_and_n_padding(self):
    contract = _contract("qwen4b")
    rng = np.random.default_rng(2)
    x = test_utils.exact_bf16(rng, (16, 200))
    y = test_utils.exact_bf16(rng, (200, 200))
    out = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    self.assertEqual(out.shape, (16, 200))
    test_utils.assert_bitwise_equal(
        out, test_utils.exact_matmul_reference(x, y)
    )

  def test_wide_padded_width_is_bitwise_neutral(self):
    contract = _contract("qwen4b")
    rng = np.random.default_rng(3)
    x = test_utils.exact_bf16(rng, (8, 256))
    y = test_utils.exact_bf16(rng, (256, 1216))
    out = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    self.assertEqual(out.shape, (8, 1216))
    test_utils.assert_bitwise_equal(
        out, test_utils.exact_matmul_reference(x, y)
    )

  @parameterized.parameters(
      (1, 8),
      (4, 8),
      (8, 8),
      (12, 16),
      (32, 32),
      (64, 64),
      (100, 128),
  )
  def test_decode_uses_adaptive_row_bucket_and_skips_aligned_weight_pad(
      self, m, expected_bm
  ):
    contract = _contract("qwen8b")
    rng = np.random.default_rng(100 + m)
    x = test_utils.random_bf16(rng, (m, 512))
    y = test_utils.random_bf16(rng, (512, 1024), scale=0.05)
    with (
        mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy,
        mock.patch.object(padded_matmul.jnp, "pad", wraps=jnp.pad) as pad_spy,
    ):
      out = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    self.assertEqual(out.shape, (m, 1024))
    self.assertLen(spy.call_args_list, 1)
    call = spy.call_args_list[0]
    self.assertEqual(
        call.kwargs["name"], f"canon_matmul_bm{expected_bm}_bn1024_bk256"
    )
    self.assertEqual(tuple(call.kwargs["grid_spec"].grid), (1, 1, 2))
    self.assertEqual(pad_spy.call_count, 0 if m == expected_bm else 1)
    if m != expected_bm:
      self.assertIs(pad_spy.call_args_list[0].args[0], x)
    # Aligned weight `y` must not emit a zero-width `pad` instruction in JAXPR.
    jaxpr = jax.make_jaxpr(
        lambda a, b: padded_matmul.matmul(
            a, b, contract=contract, interpret=True
        )
    )(x, y)
    self.assertEqual(str(jaxpr).count(" pad["), 0 if m == expected_bm else 1)

  def test_tile_policy_promotion_and_non_contract_override(self):
    rng = np.random.default_rng(256)
    x = test_utils.exact_bf16(rng, (256, 512))
    y = test_utils.exact_bf16(rng, (512, 1024))
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      padded_matmul.matmul(x, y, interpret=True)
    self.assertLen(spy.call_args_list, 1)
    self.assertEqual(
        spy.call_args_list[0].kwargs["name"], "canon_matmul_bm256_bn1024_bk256"
    )
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      padded_matmul.matmul(x, y, block_n=128, interpret=True)
    self.assertLen(spy.call_args_list, 1)
    self.assertEqual(
        spy.call_args_list[0].kwargs["name"], "canon_matmul_bm128_bn128_bk256"
    )

  @parameterized.parameters(
      # 6 full 256-column blocks + a 96-column tail (matching 37984 % 256 = 96).
      (8, "qwen8b", 1632, 256, 7),
      (300, "qwen8b", 1632, 256, 7),
      # Qwen3-4B TP=4 MLP width: 2432 -> wide_n_tiles (2560, bn=1280), 2 blocks.
      (16, "qwen4b_tp4", 2432, 1280, 2),
  )
  def test_unaligned_n_runs_ragged_without_weight_pad(
      self, m, contract_name, n, expected_bn, expected_grid_n
  ):
    """`N % block_n != 0`: partial last block at grid[1] > 1, no `y` pad."""
    contract = _contract(contract_name)
    rng = np.random.default_rng(7 + m + n)
    k = 512
    x = test_utils.exact_bf16(rng, (m, k))
    y = test_utils.exact_bf16(rng, (k, n))
    jaxpr = str(
        jax.make_jaxpr(
            lambda a, b: padded_matmul.matmul(
                a, b, contract=contract, interpret=True
            )
        )(x, y)
    )
    mp, _ = pallas_matmul.adaptive_row_bucket(m, contract.block_m)
    _, n_pad = padded_matmul.padded_matmul_extents(k, n, contract=contract)
    # Only the row pad of `x` (if any); `y` is consumed as is.
    self.assertEqual(jaxpr.count(" pad["), 0 if mp == m else 1)
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      out = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    self.assertLen(spy.call_args_list, 1)
    call = spy.call_args_list[0]
    self.assertIn(f"_bn{expected_bn}_", call.kwargs["name"])
    grid = tuple(call.kwargs["grid_spec"].grid)
    self.assertEqual(grid[1], expected_grid_n)
    self.assertGreater(grid[1], 1)
    self.assertEqual(out.shape, (m, n))
    test_utils.assert_bitwise_equal(
        out, test_utils.exact_matmul_reference(x, y)
    )
    # Bitwise the zero-padded-N program it replaces.
    padded = padded_matmul.matmul(
        x,
        jnp.pad(y, ((0, 0), (0, n_pad - n))),
        contract=contract,
        interpret=True,
    )
    test_utils.assert_bitwise_equal(out, padded[:, :n])

  @parameterized.parameters(
      ("qwen8b", 8, 512, 1632),
      ("qwen8b", 300, 512, 1024),
      ("qwen4b", 16, 200, 200),  # K zero-padded on the transposed operand.
  )
  def test_transpose_rhs_is_bitwise_neutral(self, contract_name, m, k, n):
    contract = _contract(contract_name)
    rng = np.random.default_rng(m + k + n)
    x = test_utils.exact_bf16(rng, (m, k))
    y = test_utils.exact_bf16(rng, (k, n))
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as nn_spy:
      nn = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    self.assertLen(nn_spy.call_args_list, 1)
    self.assertTrue(
        nn_spy.call_args_list[0].kwargs["name"].startswith("canon_matmul_bm")
    )
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as nt_spy:
      nt = padded_matmul.matmul(
          x, y, contract=contract, interpret=True, transpose_rhs=True
      )
    self.assertLen(nt_spy.call_args_list, 1)
    self.assertTrue(
        nt_spy.call_args_list[0].kwargs["name"].startswith("canon_matmul_nt_bm")
    )
    kp, _ = padded_matmul.padded_matmul_extents(k, n, contract=contract)
    if kp == k:
      mp, _ = pallas_matmul.adaptive_row_bucket(m, contract.block_m)
      jaxpr = str(
          jax.make_jaxpr(
              lambda a, b: padded_matmul.matmul(
                  a, b, contract=contract, interpret=True, transpose_rhs=True
              )
          )(x, y)
      )
      self.assertEqual(jaxpr.count(" pad["), 0 if mp == m else 1)
    self.assertEqual(nt.shape, (m, n))
    test_utils.assert_bitwise_equal(nt, nn)
    test_utils.assert_bitwise_equal(nt, test_utils.exact_matmul_reference(x, y))

  @parameterized.parameters(False, True)
  def test_k_steps_pads_unaligned_k_and_forwards_vmem_limit(
      self, transpose_rhs
  ):
    """`k_steps > 1` zero-pads K and forwards `vmem_limit_bytes`."""
    contract = _contract("qwen4b_tp4")  # block_k = 128
    rng = np.random.default_rng(19 + int(transpose_rhs))
    m, k, n = 16, 300, 300  # kp = round_up(300, 128 * 4) = 512
    x = test_utils.exact_bf16(rng, (m, k))
    y = test_utils.exact_bf16(rng, (k, n))
    vmem_limit = 32 * 1024 * 1024
    ref = padded_matmul.matmul(
        x,
        y,
        contract=contract,
        interpret=True,
        transpose_rhs=transpose_rhs,
        k_steps=1,
    )
    with mock.patch.object(pl, "pallas_call", wraps=pl.pallas_call) as spy:
      got = padded_matmul.matmul(
          x,
          y,
          contract=contract,
          interpret=True,
          transpose_rhs=transpose_rhs,
          k_steps=4,
          vmem_limit_bytes=vmem_limit,
      )
    self.assertLen(spy.call_args_list, 1)
    call = spy.call_args_list[0]
    self.assertTrue(call.kwargs["name"].endswith("_ks4"), call.kwargs["name"])
    self.assertEqual(tuple(call.kwargs["grid_spec"].grid)[2], 1)
    self.assertEqual(
        call.kwargs["compiler_params"].vmem_limit_bytes, vmem_limit
    )
    test_utils.assert_bitwise_equal(got, ref)
    test_utils.assert_bitwise_equal(
        got, test_utils.exact_matmul_reference(x, y)
    )
    with self.assertRaises(ValueError):
      padded_matmul.matmul(x, y, contract=contract, interpret=True, k_steps=0)

  @parameterized.parameters(8, 200, 512)
  def test_matmul_tiles_is_bitwise_neutral(self, m):
    contract = _contract("qwen8b")
    rng = np.random.default_rng(m + 500)
    x = test_utils.exact_bf16(rng, (m, 1024))
    y = test_utils.exact_bf16(rng, (1024, 2048))
    base = padded_matmul.matmul(x, y, contract=contract, interpret=True)
    bm, bn, bk, ks = padded_matmul.matmul_tiles(
        m, 1024, 2048, contract=contract, interpret=True
    )
    wide = padded_matmul.matmul(
        x,
        y,
        contract=contract,
        interpret=True,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        k_steps=ks,
    )
    test_utils.assert_bitwise_equal(wide, base)

  def test_rejects(self):
    contract = _contract("qwen8b")
    with self.assertRaises(ValueError):
      padded_matmul.matmul(
          jnp.zeros((8, 256), jnp.bfloat16),
          jnp.zeros((512, 256), jnp.bfloat16),
          contract=contract,
          interpret=True,
      )
    with self.assertRaises(ValueError):
      padded_matmul.matmul(
          jnp.zeros((0, 256), jnp.bfloat16),
          jnp.zeros((256, 256), jnp.bfloat16),
          contract=contract,
          interpret=True,
      )


if __name__ == "__main__":
  absltest.main()
