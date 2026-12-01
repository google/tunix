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
"""Compiled (Mosaic) TPU tests for canonical_logsoftmax vocab-parallel kernels.

`canonical_logsoftmax_test` covers the same kernels in Pallas interpret mode on
8 CPU devices (including TP = 8); this file runs the compiled kernels on the 4
local TPU devices (TP = 2 / 4).
"""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_logsoftmax
from tunix.experimental.zero_tim_kernel import test_utils


def _logits(seed: int, rows: int, vocab: int) -> jax.Array:
  rng = np.random.default_rng(seed)
  return jnp.asarray(
      rng.standard_normal((rows, vocab)).astype(np.float32) * 3.0
  ).astype(jnp.bfloat16)


class VocabParallelTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu" or jax.device_count() < 4:
      self.skipTest("needs 4 TPU devices")

  @parameterized.named_parameters(
      # V = 1000 has no vocab-parallel admission: single-device only.
      ("small_1000_single_m11", 1000, 2, 11),
      ("small_9000_tp2_m7", 9000, 2, 7),
      ("small_9000_tp4_m13", 9000, 4, 13),
      ("small_9000_tp4_m300", 9000, 4, 300),
      ("qwen3_prod_151936_tp2_m5", 151936, 2, 5),
      ("qwen3_prod_151936_tp4_m5", 151936, 4, 5),
      ("qwen3_prod_151936_tp4_m1030", 151936, 4, 1030),
  )
  def test_vocab_parallel_matches_single_device_tpu(
      self, vocab: int, tp_size: int, m: int
  ):
    """Compiled in-kernel halo + select grad match single-device bitwise."""
    vocab_parallel = canonical_logsoftmax.vocab_parallel_logsoftmax_admitted(
        vocab, tp_size
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:tp_size]), ("tp",))
    logits = _logits(vocab + m, m, vocab)
    rng = np.random.default_rng(vocab + m + 1)
    tokens = jnp.asarray(rng.integers(0, vocab, size=(m,)).astype(np.int32))
    cot = jnp.asarray(rng.standard_normal((m,)).astype(np.float32))

    single_fn = lambda x: canonical_logsoftmax.token_logprobs(
        x, tokens, interpret=False
    )
    single, single_vjp = jax.vjp(jax.jit(single_fn), logits)
    single_grad = single_vjp(cot)[0]

    # Analytic float32 reference check on single-device forward & grad.
    def ref_fn(x):
      lp = jax.nn.log_softmax(x.astype(jnp.float32), axis=-1)
      return jnp.take_along_axis(lp, tokens[:, None], axis=-1)[:, 0]

    ref, ref_vjp = jax.vjp(jax.jit(ref_fn), logits)
    ref_grad = ref_vjp(cot)[0]
    np.testing.assert_allclose(
        test_utils.as_f32(single), test_utils.as_f32(ref), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        test_utils.as_f32(single_grad),
        test_utils.as_f32(ref_grad),
        rtol=2e-2,
        atol=1e-2,
    )

    if vocab_parallel:
      with mesh:
        vp_fn = lambda x: canonical_logsoftmax.vocab_parallel_token_logprobs(
            x,
            tokens,
            mesh=mesh,
            tp_axis="tp",
            tp_size=tp_size,
            interpret=False,
        )
        vp_out, vp_vjp = jax.vjp(jax.jit(vp_fn), logits)
        vp_grad = vp_vjp(cot)[0]
      test_utils.assert_bitwise_equal(vp_out, single)
      test_utils.assert_bitwise_equal(vp_grad, single_grad)

  @parameterized.named_parameters(
      ("partial_tail_5000_tp4_bf16", 5000, 4, jnp.bfloat16),
      ("multistep_shifted_18000_tp2_f32", 18000, 2, jnp.float32),
  )
  def test_vocab_parallel_neginf_tpu(self, vocab: int, tp_size: int, dtype):
    """Compiled shifted-halo kernel matches single-device on -inf rows."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:tp_size]), ("tp",))
    rng = np.random.default_rng(vocab + tp_size)
    arr = np.full((4, vocab), -np.inf, dtype=np.float32)
    arr[0, :20] = np.linspace(-2.0, 3.0, 20, dtype=np.float32)
    arr[1, :] = rng.standard_normal(vocab).astype(np.float32)
    arr[2, [10, 2500, vocab - 1]] = np.array(
        [1.5, -0.5, 2.25], dtype=np.float32
    )
    # Row 3 stays all -inf (all-masked row).
    logits = jnp.asarray(arr).astype(dtype)
    tokens = jnp.asarray([19, 100, 2500, 0], dtype=jnp.int32)
    cot = jnp.asarray(rng.standard_normal((4,)).astype(np.float32))

    single_fn = lambda x: canonical_logsoftmax.token_logprobs(
        x, tokens, interpret=False
    )
    single, single_vjp = jax.vjp(jax.jit(single_fn), logits)
    single_grad = single_vjp(cot)[0]

    with mesh:
      vp_fn = lambda x: canonical_logsoftmax.vocab_parallel_token_logprobs(
          x,
          tokens,
          mesh=mesh,
          tp_axis="tp",
          tp_size=tp_size,
          interpret=False,
      )
      vp_out, vp_vjp = jax.vjp(jax.jit(vp_fn), logits)
      vp_grad = vp_vjp(cot)[0]

    self.assertFalse(np.any(np.isnan(np.asarray(vp_out, dtype=np.float32))))
    self.assertTrue(np.isneginf(float(vp_out[3])))
    self.assertTrue(np.all(np.isfinite(np.asarray(vp_grad, dtype=np.float32))))
    test_utils.assert_bitwise_equal(vp_out, single)
    test_utils.assert_bitwise_equal(vp_grad, single_grad)


if __name__ == "__main__":
  absltest.main()
