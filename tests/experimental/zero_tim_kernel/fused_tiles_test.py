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
"""Tests for fused_tiles (pure planning; no kernels run)."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.experimental.zero_tim_kernel import fused_tiles

_V5P = 64 << 20
_K = 4096
_BK = 256


def _plan(m_padded, block_m, n, *, n_weights, n_outputs, norm):
  return fused_tiles.plan(
      m_padded=m_padded,
      block_m=block_m,
      k=_K,
      n=n,
      block_k=_BK,
      n_weights=n_weights,
      n_outputs=n_outputs,
      norm=norm,
      interpret=True,
  )


class FusedTilesTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # Qwen3-8B TP=4 per rank, the TPU v5p sweep winners.
      ("gate_up_train", 16384, 128, 3072, 2, 1, False, (512, 1024, 3072, 2)),
      (
          "gate_up_train_emit",
          4096,
          128,
          3072,
          2,
          3,
          False,
          (512, 1024, 3072, 2),
      ),
      ("norm_gate_up_train", 4096, 128, 3072, 2, 1, True, (512, 1024, 3072, 2)),
      # gate / up residual + norm prologue: 3072 columns exceed v5p VMEM.
      ("norm_gate_up_emit", 4096, 128, 3072, 2, 3, True, (512, 512, 1536, 2)),
      ("gate_up_decode", 8, 8, 3072, 2, 1, True, (8, 512, 1536, 2)),
      ("gate_up_decode_m128", 128, 128, 3072, 2, 3, True, (128, 512, 1536, 2)),
      ("qkv_train", 4096, 128, 1536, 1, 1, True, (512, 512, 1536, 4)),
      ("qkv_decode", 8, 8, 1536, 1, 1, True, (8, 768, 768, 4)),
      ("rows_256", 256, 128, 1536, 1, 1, True, (256, 768, 768, 4)),
      (
          "rows_384_decode_policy",
          384,
          128,
          3072,
          2,
          1,
          False,
          (128, 512, 1536, 2),
      ),
  )
  def test_qwen3_8b_plans(
      self, m_padded, block_m, n, n_weights, n_outputs, norm, want
  ):
    tiles = _plan(
        m_padded,
        block_m,
        n,
        n_weights=n_weights,
        n_outputs=n_outputs,
        norm=norm,
    )
    self.assertIsNotNone(tiles)
    self.assertEqual(
        (tiles.block_m, tiles.block_n, tiles.group_n, tiles.k_steps), want
    )
    self.assertIn(tiles.vmem_limit_bytes, (None, int(0.9 * _V5P)))
    if m_padded >= 4096:  # Wide train plans need the raised limit.
      self.assertEqual(tiles.vmem_limit_bytes, int(0.9 * _V5P))

  def test_plans_divide_and_fit(self):
    for m_padded, block_m in ((8, 8), (64, 64), (128, 128), (1024, 128)):
      for n in (256, 768, 1536, 3072, 6144):
        for n_weights, n_outputs, norm in ((2, 3, True), (1, 1, True)):
          tiles = _plan(
              m_padded,
              block_m,
              n,
              n_weights=n_weights,
              n_outputs=n_outputs,
              norm=norm,
          )
          if tiles is None:
            continue
          with self.subTest(m=m_padded, n=n, w=n_weights):
            self.assertEqual(m_padded % tiles.block_m, 0)
            self.assertEqual(n % tiles.group_n, 0)
            self.assertEqual(tiles.group_n % tiles.block_n, 0)
            self.assertNotEqual(tiles.block_n, 256)  # Never the promoted BN.
            self.assertEqual(_K % (_BK * tiles.k_steps), 0)
            self.assertGreaterEqual(
                (m_padded // tiles.block_m) * (n // tiles.group_n), 2
            )
            self.assertLessEqual(
                fused_tiles.estimate_vmem_bytes(
                    block_m=tiles.block_m,
                    group_n=tiles.group_n,
                    slab_k=_BK * tiles.k_steps,
                    k=_K,
                    n_weights=n_weights,
                    n_outputs=n_outputs,
                    norm=norm,
                ),
                fused_tiles.VMEM_BUDGET_FRACTION * _V5P,
            )

  def test_small_plans_keep_the_default_vmem_limit(self):
    # Decode QKV: leaving the limit unset lets XLA stage the per-call
    # `[W_q | W_k | W_v]` concatenation in VMEM.
    tiles = _plan(8, 8, 1536, n_weights=1, n_outputs=1, norm=True)
    self.assertIsNotNone(tiles)
    self.assertIsNone(tiles.vmem_limit_bytes)

  @parameterized.parameters("TPU v5", "TPU v5p")
  def test_validated_devices_plan_with_v5p_spec(self, device_kind):
    device = mock.Mock(device_kind=device_kind)
    with mock.patch.object(fused_tiles.jax, "devices", return_value=[device]):
      self.assertEqual(
          fused_tiles.device_spec(interpret=False),
          fused_tiles.DeviceSpec(vmem_bytes=_V5P, num_cores=2),
      )
      self.assertEqual(
          fused_tiles.plan(
              m_padded=4096,
              block_m=128,
              k=_K,
              n=3072,
              block_k=_BK,
              n_weights=2,
              n_outputs=1,
              norm=False,
              interpret=False,
          ),
          fused_tiles.FusedTiles(
              block_m=512,
              block_n=1024,
              group_n=3072,
              k_steps=2,
              vmem_limit_bytes=int(0.9 * _V5P),
          ),
      )

  @parameterized.parameters("TPU v5 lite", "TPU v6 lite", "TPU v4", "cpu")
  def test_unvalidated_devices_keep_default_tiles(self, device_kind):
    device = mock.Mock(device_kind=device_kind)
    with mock.patch.object(fused_tiles.jax, "devices", return_value=[device]):
      self.assertIsNone(fused_tiles.device_spec(interpret=False))
      self.assertIsNone(fused_tiles.vmem_capacity_bytes(interpret=False))
      self.assertIsNone(
          fused_tiles.plan(
              m_padded=4096,
              block_m=128,
              k=_K,
              n=3072,
              block_k=_BK,
              n_weights=2,
              n_outputs=1,
              norm=False,
              interpret=False,
          )
      )

  def test_unknown_device_keeps_default_tiles(self):
    with mock.patch.object(fused_tiles, "device_spec", return_value=None):
      self.assertIsNone(fused_tiles.vmem_capacity_bytes(interpret=True))
      self.assertIsNone(
          _plan(4096, 128, 3072, n_weights=2, n_outputs=1, norm=False)
      )

  def test_single_core_spec_allows_single_program_and_wider_vmem(self):
    single_tc_128m = fused_tiles.DeviceSpec(vmem_bytes=128 << 20, num_cores=1)
    with mock.patch.object(
        fused_tiles, "device_spec", return_value=single_tc_128m
    ):
      self.assertEqual(
          fused_tiles.vmem_capacity_bytes(interpret=True), 128 << 20
      )
      # Single-TC decode keeps full N in one program (no forced N / 2 split).
      qkv_decode = _plan(8, 8, 1536, n_weights=1, n_outputs=1, norm=True)
      self.assertEqual(
          qkv_decode,
          fused_tiles.FusedTiles(
              block_m=8,
              block_n=512,
              group_n=1536,
              k_steps=4,
              vmem_limit_bytes=None,
          ),
      )
      gu_decode = _plan(8, 8, 3072, n_weights=2, n_outputs=1, norm=True)
      self.assertEqual(
          gu_decode,
          fused_tiles.FusedTiles(
              block_m=8,
              block_n=1024,
              group_n=3072,
              k_steps=2,
              vmem_limit_bytes=None,
          ),
      )
      # 128 MiB VMEM fits norm_gate_up with 3 outputs at full group_n=3072.
      norm_gu_emit = _plan(4096, 128, 3072, n_weights=2, n_outputs=3, norm=True)
      self.assertEqual(
          norm_gu_emit,
          fused_tiles.FusedTiles(
              block_m=512,
              block_n=1024,
              group_n=3072,
              k_steps=2,
              vmem_limit_bytes=int(0.9 * (128 << 20)),
          ),
      )

  def test_device_spec_rejects_non_positive_values(self):
    with self.assertRaises(ValueError):
      fused_tiles.DeviceSpec(vmem_bytes=0, num_cores=1)
    with self.assertRaises(ValueError):
      fused_tiles.DeviceSpec(vmem_bytes=64 << 20, num_cores=0)

  def test_k_steps_fall_back_to_divide_k(self):
    tiles = fused_tiles.plan(
        m_padded=4096,
        block_m=128,
        k=768,  # 3 x block_k: no k_steps of 2 or 4 divides it.
        n=1536,
        block_k=_BK,
        n_weights=1,
        n_outputs=1,
        norm=True,
        interpret=True,
    )
    self.assertIsNotNone(tiles)
    self.assertEqual(tiles.k_steps, 1)


if __name__ == "__main__":
  absltest.main()
