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
"""Tests for Tokamax autotunable `PallasMatmulOp`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import tokamax
from tunix.experimental.zero_tim_kernel import autotuned_matmul
from tunix.experimental.zero_tim_kernel import test_utils


def setUpModule():
  if jax.default_backend() == "cpu":
    test_utils.configure_cpu(num_devices=4)


class AutotunedMatmulTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          "decode_unaligned_nt",
          (10, 352),
          (160, 352),
          256,
          2,
          jnp.bfloat16,
          True,
          autotuned_matmul.MatmulConfig(16, 256, 256),
      ),
      (
          "gemma4_unaligned_k1536_kg8",
          (8, 1536),
          (1536, 256),
          256,
          8,
          jnp.bfloat16,
          False,
          autotuned_matmul.MatmulConfig(8, 256, 512),
      ),
      (
          "aligned_k768_kg2_keeps_aligned_bk",
          (8, 768),
          (768, 256),
          128,
          2,
          jnp.bfloat16,
          False,
          autotuned_matmul.MatmulConfig(8, 256, 128),
      ),
      (
          "prefill_wide_n_and_bk",
          (256, 1024),
          (1024, 1024),
          256,
          1,
          jnp.bfloat16,
          False,
          autotuned_matmul.MatmulConfig(256, 1024, 1024),
      ),
      (
          "f32_caps_bk_at_512",
          (8, 1024),
          (1024, 256),
          256,
          1,
          jnp.float32,
          False,
          autotuned_matmul.MatmulConfig(8, 256, 512),
      ),
  )
  def test_heuristics_config(
      self,
      lhs_shape,
      rhs_shape,
      dot_k,
      k_groups,
      dtype,
      rhs_transposed,
      expected,
  ):
    op = autotuned_matmul.PallasMatmulOp(interpret=True)
    ba = op.bind(
        jax.ShapeDtypeStruct(lhs_shape, dtype),
        jax.ShapeDtypeStruct(rhs_shape, dtype),
        dot_k=dot_k,
        k_groups=k_groups,
        out_dtype=dtype,
        rhs_transposed=rhs_transposed,
    )
    self.assertEqual(ba.default_config, expected)

  def test_autotuning_configs_are_valid_and_include_heuristic(self):
    op = autotuned_matmul.PallasMatmulOp(interpret=True)
    ba = op.bind(
        jax.ShapeDtypeStruct((256, 1024), jnp.bfloat16),
        jax.ShapeDtypeStruct((1024, 1024), jnp.bfloat16),
        dot_k=256,
        k_groups=1,
        out_dtype=jnp.bfloat16,
    )
    configs = ba.autotuning_configs
    self.assertIn(ba.default_config, configs)
    self.assertGreater(len(configs), 1)
    for cfg in configs:
      self.assertIn(cfg.block_m, (128, 256, 512))
      self.assertEqual(cfg.block_k % 256, 0)
      self.assertLessEqual(cfg.block_k, 2048)

  def test_tokamax_autotune_and_overlay_preserve_bitwise_parity(self):
    if jax.default_backend() != "cpu":
      self.skipTest("CPU interpret-mode test.")
    rng = np.random.default_rng(7)
    lhs = test_utils.random_bf16(rng, (16, 512))
    rhs = test_utils.random_bf16(rng, (512, 512), scale=0.05)

    def fn(a, b):
      return autotuned_matmul.matmul(
          a, b, dot_k=256, k_groups=2, interpret=True
      )

    ref = fn(lhs, rhs)
    result = tokamax.autotune(fn, lhs, rhs)
    self.assertNotEmpty(result.data)

    # Verify JSON round-trip and context-manager overlay.
    reloaded = tokamax.AutotuningResult.loads(result.dumps())
    with reloaded:
      tuned = fn(lhs, rhs)
    test_utils.assert_bitwise_equal(tuned, ref)

  def test_tpu_autotune_vs_heuristic_benchmark(self):
    if jax.default_backend() != "tpu":
      self.skipTest("TPU benchmark.")
    import time  # pylint: disable=g-import-not-at-top

    shapes = [
        ("gemma4_lm_decode", 8, 2816, 262144, 128, 8, True),
        ("gemma4_lm_prefill", 1024, 2816, 262144, 128, 8, True),
        ("gemma4_ffn_decode", 8, 2816, 7040, 128, 8, False),
        ("gemma4_ffn_prefill", 2048, 2816, 7040, 128, 8, False),
        ("qwen3_ffn_decode", 8, 4096, 12288, 256, 8, False),
        ("qwen3_ffn_prefill", 2048, 4096, 12288, 256, 8, False),
    ]
    print("\n=== AUTOTUNE VS HEURISTIC BENCHMARK (TPU) ===", flush=True)
    for label, m, k, n, dot_k, kg, rhs_t in shapes:
      lhs = jax.random.normal(jax.random.key(0), (m, k), jnp.bfloat16)
      rhs_shape = (n, k) if rhs_t else (k, n)
      rhs = jax.random.normal(jax.random.key(1), rhs_shape, jnp.bfloat16) * 0.05

      fn = jax.jit(
          lambda a, b, dk=dot_k, g=kg, t=rhs_t: autotuned_matmul.matmul(
              a, b, dot_k=dk, k_groups=g, rhs_transposed=t
          )
      )
      ba = autotuned_matmul.PallasMatmulOp().bind(
          lhs, rhs, dot_k=dot_k, k_groups=kg, rhs_transposed=rhs_t
      )
      heur_cfg = ba.default_config

      # Benchmark heuristic
      ref = fn(lhs, rhs).block_until_ready()
      for _ in range(3):
        fn(lhs, rhs).block_until_ready()
      iters = 10
      t0 = time.perf_counter()
      for _ in range(iters):
        fn(lhs, rhs).block_until_ready()
      heur_ms = (time.perf_counter() - t0) * 1000.0 / iters

      # Autotune
      res = tokamax.autotune(fn, lhs, rhs, progress_bar=False)
      best_cfg = res.data[0][1].fastest_config
      with res:
        tuned = fn(lhs, rhs).block_until_ready()
        test_utils.assert_bitwise_equal(tuned, ref)
        for _ in range(3):
          fn(lhs, rhs).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(iters):
          fn(lhs, rhs).block_until_ready()
        tuned_ms = (time.perf_counter() - t0) * 1000.0 / iters

      speedup = heur_ms / tuned_ms
      print(
          f"BENCH {label}: heur={heur_ms:.3f}ms ({heur_cfg}) vs "
          f"tuned={tuned_ms:.3f}ms ({best_cfg}) -> {speedup:.2f}x "
          f"(n_configs={len(ba.autotuning_configs)})",
          flush=True,
      )


if __name__ == "__main__":
  absltest.main()
