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


if __name__ == "__main__":
  absltest.main()
