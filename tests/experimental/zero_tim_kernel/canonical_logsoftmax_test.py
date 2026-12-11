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
"""Tests for canonical_logsoftmax (CPU, Pallas interpret mode + 8-device SPMD)."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_logsoftmax
from tunix.experimental.zero_tim_kernel import test_utils


def setUpModule():
  test_utils.configure_cpu(8)


def _logits(seed: int, rows: int, vocab: int, scale: float = 3.0):
  rng = np.random.default_rng(seed)
  return jnp.asarray(
      rng.standard_normal((rows, vocab)).astype(np.float32) * scale
  )


def _tokens(seed: int, rows: int, vocab: int):
  rng = np.random.default_rng(seed + 1)
  return jnp.asarray(rng.integers(0, vocab, size=(rows,)).astype(np.int32))


def _log_softmax_f64(logits) -> np.ndarray:
  x = np.asarray(logits, np.float64)
  shifted = x - x.max(axis=-1, keepdims=True)
  return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _materialize_then_gather(logits, tokens):
  full = np.asarray(canonical_logsoftmax.log_softmax(logits, interpret=True))
  rows = np.arange(full.shape[0])
  token_logprob = full[rows, np.asarray(tokens)]
  return (
      token_logprob,
      full.max(axis=-1),
      full.argmax(axis=-1).astype(np.int32),
      (full >= token_logprob[:, None]).sum(axis=-1).astype(np.int32),
  )


def _neginf_masked_logits(vocab: int, dtype) -> jax.Array:
  """Builds 4 rows covering top-k, finite, sparse top-p, and all-masked."""
  rng = np.random.default_rng(7801 + vocab)
  full = rng.standard_normal((4, vocab)).astype(np.float32) * 3.0
  masked = np.full((4, vocab), -np.inf, dtype=np.float32)
  # Row 0: top-20 concentrated in tile 0 (tiles 1..end are all -inf).
  masked[0, :20] = np.linspace(1.0, 5.0, 20, dtype=np.float32)
  # Row 1: unmasked finite row (must stay 0-ULP bit-identical vs alone).
  masked[1, :] = full[1, :]
  # Row 2: top-p style sparse mask across non-contiguous tiles.
  top_p_idx = np.array([10, 2500, vocab - 1], dtype=np.int32)
  top_p_vals = np.array([2.0, 4.5, -1.0], dtype=np.float32)
  masked[2, top_p_idx] = top_p_vals
  # Row 3: all-masked row (every vocab column is -inf).
  return jnp.asarray(masked, dtype=dtype)


class TilesPerStepTest(parameterized.TestCase):

  @parameterized.parameters(
      (1, 1),
      (5, 5),
      (8, 8),
      (9, 5),
      (16, 8),
      (19, 5),
      (38, 8),
      (75, 5),
      (149, 6),
      (150, 6),
      (152, 8),
  )
  def test_minimal_padding_widest_on_ties(self, tiles, expected):
    tps = canonical_logsoftmax._tiles_per_step(tiles)
    self.assertEqual(tps, expected)
    # The Stage 2 operand width never changes.
    padded = -(-tiles // tps) * tps
    self.assertEqual(
        canonical_logsoftmax._summary_width(padded),
        canonical_logsoftmax._summary_width(tiles),
    )


class ValidateAndShapeInvarianceTest(parameterized.TestCase):

  def test_validate_accepts_bf16_f32_and_arbitrary_positive_shapes(self):
    for dtype in (jnp.bfloat16, jnp.float32):
      for m, vocab in ((1, 512), (5, 1000), (8, 151936), (1024, 151936)):
        logits = jax.ShapeDtypeStruct((m, vocab), dtype)
        self.assertEqual(canonical_logsoftmax._validate(logits), (m, vocab))
    for bad in (
        jax.ShapeDtypeStruct((0, 512), jnp.float32),
        jax.ShapeDtypeStruct((8, 0), jnp.float32),
        jax.ShapeDtypeStruct((2, 4, 512), jnp.float32),
        jax.ShapeDtypeStruct((8, 512), jnp.int32),
    ):
      with self.assertRaises(canonical_logsoftmax.CanonicalLogSoftmaxError):
        canonical_logsoftmax._validate(bad)

  @parameterized.parameters(1, 5, 8, 260)
  def test_unaligned_and_large_m_match_padded_program_bitwise(self, m):
    vocab = 512
    logits = _logits(m, 300, vocab)
    tokens = _tokens(m, 300, vocab)
    full = canonical_logsoftmax.gathered_logprobs(
        logits, tokens, interpret=True
    )
    sliced = canonical_logsoftmax.gathered_logprobs(
        logits[:m], tokens[:m], interpret=True
    )
    self.assertLen(sliced, len(full))
    for got, want in zip(sliced, full):
      test_utils.assert_bitwise_equal(got, want[:m])


class LogSoftmaxTest(parameterized.TestCase):

  @parameterized.parameters(512, 1000, 9000)
  def test_matches_float64_log_softmax(self, vocab):
    logits = _logits(vocab, 5, vocab)
    out = canonical_logsoftmax.log_softmax(logits, interpret=True)
    self.assertEqual(out.shape, (5, vocab))
    self.assertEqual(out.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.asarray(out), _log_softmax_f64(logits), rtol=1e-6, atol=1e-5
    )

  @parameterized.parameters(512, 1000, 9000)
  def test_bf16_input_matches_upcast_f32_bitwise_forward_and_vjp(self, vocab):
    logits_bf16 = _logits(vocab + 30, 5, vocab).astype(jnp.bfloat16)
    logits_f32 = logits_bf16.astype(jnp.float32)
    tokens = _tokens(vocab + 30, 5, vocab)
    cot_1d = _logits(vocab + 31, 5, 1, scale=1.0)[:, 0]
    cot_2d = _logits(vocab + 32, 5, vocab, scale=1.0)

    ls_bf16, ls_vjp_bf16 = jax.vjp(
        lambda x: canonical_logsoftmax.log_softmax(x, interpret=True),
        logits_bf16,
    )
    ls_f32, ls_vjp_f32 = jax.vjp(
        lambda x: canonical_logsoftmax.log_softmax(x, interpret=True),
        logits_f32,
    )
    test_utils.assert_bitwise_equal(ls_bf16, ls_f32)
    (grad_ls_bf16,) = ls_vjp_bf16(cot_2d)
    (grad_ls_f32,) = ls_vjp_f32(cot_2d)
    self.assertEqual(grad_ls_bf16.dtype, jnp.bfloat16)
    test_utils.assert_bitwise_equal(
        grad_ls_bf16, grad_ls_f32.astype(jnp.bfloat16)
    )

    lp_bf16, lp_vjp_bf16 = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, tokens, interpret=True
        ),
        logits_bf16,
    )
    lp_f32, lp_vjp_f32 = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, tokens, interpret=True
        ),
        logits_f32,
    )
    test_utils.assert_bitwise_equal(lp_bf16, lp_f32)
    (grad_lp_bf16,) = lp_vjp_bf16(cot_1d)
    (grad_lp_f32,) = lp_vjp_f32(cot_1d)
    self.assertEqual(grad_lp_bf16.dtype, jnp.bfloat16)
    test_utils.assert_bitwise_equal(
        grad_lp_bf16, grad_lp_f32.astype(jnp.bfloat16)
    )

    gathered_bf16 = canonical_logsoftmax.gathered_logprobs(
        logits_bf16, tokens, interpret=True
    )
    gathered_f32 = canonical_logsoftmax.gathered_logprobs(
        logits_f32, tokens, interpret=True
    )
    for got, want in zip(gathered_bf16, gathered_f32):
      test_utils.assert_bitwise_equal(got, want)

  @parameterized.parameters(1000, 9000)
  def test_rows_are_independent_of_the_batch(self, vocab):
    # `vocab=9000` with 19 rows: 3 row blocks x 2 vocab steps in interpret
    # mode, so the fused kernel's scratch is reused across both grid axes.
    logits = _logits(1, 19, vocab)
    full = canonical_logsoftmax.log_softmax(logits, interpret=True)
    head = canonical_logsoftmax.log_softmax(logits[:5], interpret=True)
    test_utils.assert_bitwise_equal(head, full[:5])
    perm = np.random.default_rng(2).permutation(19)
    permuted = canonical_logsoftmax.log_softmax(logits[perm], interpret=True)
    test_utils.assert_bitwise_equal(permuted, np.asarray(full)[perm])

  def test_vjp_is_the_analytic_log_softmax_vjp(self):
    logits = _logits(3, 8, 1000)
    weights = _logits(4, 8, 1000, scale=1.0)

    def loss(x):
      return jnp.sum(
          weights * canonical_logsoftmax.log_softmax(x, interpret=True)
      )

    grad = jax.grad(loss)(logits)
    probability = np.exp(_log_softmax_f64(logits))
    w = np.asarray(weights, np.float64)
    expected = w - probability * w.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(np.asarray(grad), expected, rtol=1e-5, atol=1e-5)

  def test_rejects_bad_operands(self):
    for bad in (
        jnp.zeros((8, 512), jnp.int32),
        jnp.zeros((2, 4, 512), jnp.float32),
        jnp.zeros((0, 512), jnp.float32),
    ):
      with self.assertRaises(canonical_logsoftmax.CanonicalLogSoftmaxError):
        canonical_logsoftmax.log_softmax(bad, interpret=True)
    with self.assertRaises(canonical_logsoftmax.CanonicalLogSoftmaxError):
      canonical_logsoftmax.token_logprobs(
          jnp.zeros((8, 512), jnp.float32),
          jnp.zeros((7,), jnp.int32),
          interpret=True,
      )
    with self.assertRaises(canonical_logsoftmax.CanonicalLogSoftmaxError):
      canonical_logsoftmax.gathered_logprobs(
          jnp.zeros((8, 512), jnp.float32),
          jnp.zeros((7,), jnp.int32),
          interpret=True,
      )

  @parameterized.parameters(512, 1000, 9000)
  def test_token_logprobs_matches_log_softmax_forward_and_vjp_bitwise(
      self, vocab
  ):
    logits = _logits(vocab + 10, 7, vocab)
    tokens = _tokens(vocab + 10, 7, vocab)
    cotangent = _logits(vocab + 11, 7, 1, scale=1.0)[:, 0]

    def ref_fn(x):
      full = canonical_logsoftmax.log_softmax(x, interpret=True)
      return jnp.take_along_axis(full, tokens[:, None], axis=-1)[:, 0]

    def opt_fn(x):
      return canonical_logsoftmax.token_logprobs(x, tokens, interpret=True)

    ref_out, ref_vjp = jax.vjp(ref_fn, logits)
    opt_out, opt_vjp = jax.vjp(opt_fn, logits)
    test_utils.assert_bitwise_equal(opt_out, ref_out)
    (ref_grad,) = ref_vjp(cotangent)
    (opt_grad,) = opt_vjp(cotangent)
    test_utils.assert_bitwise_equal(opt_grad, ref_grad)

  @parameterized.named_parameters(
      ("v4096_f32", 4096, jnp.float32),
      ("v8192_f32", 8192, jnp.float32),
      ("v5000_partial_tail_f32", 5000, jnp.float32),
      ("v9000_multistep_f32", 9000, jnp.float32),
      ("v4096_bf16", 4096, jnp.bfloat16),
      ("v5000_partial_tail_bf16", 5000, jnp.bfloat16),
  )
  def test_neginf_topk_topp_and_all_masked_rows(self, vocab: int, dtype):
    lg = _neginf_masked_logits(vocab, dtype)
    tokens = jnp.asarray([19, 100, 2500, 0], dtype=jnp.int32)
    masked_tokens = jnp.asarray([500, 100, 2500, 0], dtype=jnp.int32)
    cot_1d = _logits(vocab + 71, 4, 1, scale=1.0)[:, 0]
    cot_2d = _logits(vocab + 72, 4, vocab, scale=1.0)

    norm = canonical_logsoftmax._pallas_normalizer(lg, interpret=True)
    self.assertEqual(float(norm[3]), 0.0)

    lsm, lsm_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.log_softmax(x, interpret=True), lg
    )
    (grad_lsm,) = lsm_vjp(cot_2d)
    lsm_jit = jax.jit(
        lambda x: canonical_logsoftmax.log_softmax(x, interpret=True)
    )(lg)
    test_utils.assert_bitwise_equal(lsm_jit, lsm)

    lp, lp_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, tokens, interpret=True
        ),
        lg,
    )
    (grad_lp,) = lp_vjp(cot_1d)

    lsm_np = np.asarray(lsm, dtype=np.float32)
    lp_np = np.asarray(lp, dtype=np.float32)
    self.assertFalse(np.any(np.isnan(lsm_np)))
    self.assertFalse(np.any(np.isnan(lp_np)))
    self.assertEqual(grad_lsm.dtype, dtype)
    self.assertEqual(grad_lp.dtype, dtype)
    self.assertTrue(np.all(np.isfinite(np.asarray(grad_lsm, dtype=np.float32))))
    self.assertTrue(np.all(np.isfinite(np.asarray(grad_lp, dtype=np.float32))))

    lg_f64 = np.asarray(lg, dtype=np.float64)
    want_r0 = -float(np.log(np.exp(lg_f64[0, :20] - lg_f64[0, 19]).sum()))
    top_p_vals = lg_f64[2, [10, 2500, vocab - 1]]
    want_r2 = -float(np.log(np.exp(top_p_vals - top_p_vals.max()).sum()))
    np.testing.assert_allclose(lp_np[0], want_r0, rtol=0, atol=3e-6)
    np.testing.assert_allclose(lp_np[2], want_r2, rtol=0, atol=3e-6)
    self.assertTrue(np.isneginf(lp_np[3]))
    self.assertTrue(np.all(np.isneginf(lsm_np[3])))
    self.assertTrue(np.all(np.isneginf(lsm_np[0, 20:])))

    # Unmasked finite row is 0-ULP bit-identical vs running alone.
    solo = canonical_logsoftmax.log_softmax(lg[1:2], interpret=True)
    test_utils.assert_bitwise_equal(lsm[1:2], solo)

    # gathered_logprobs matches _materialize_then_gather (no OOB index/rank).
    for tok_case in (tokens, masked_tokens):
      got = canonical_logsoftmax.gathered_logprobs(lg, tok_case, interpret=True)
      want = _materialize_then_gather(lg, tok_case)
      for value, expected in zip(got, want):
        test_utils.assert_bitwise_equal(value, expected)
      self.assertTrue(np.all(np.asarray(got[2]) < vocab))
      self.assertTrue(np.all(np.asarray(got[3]) <= vocab))


class GatheredLogprobsTest(parameterized.TestCase):

  @parameterized.parameters(1000, 9000)
  def test_matches_materialize_then_gather_bitwise(self, vocab):
    logits = _logits(vocab + 1, 7, vocab)
    tokens = _tokens(vocab + 1, 7, vocab)
    got = canonical_logsoftmax.gathered_logprobs(logits, tokens, interpret=True)
    want = _materialize_then_gather(logits, tokens)
    self.assertLen(got, 4)
    for value, expected in zip(got, want):
      test_utils.assert_bitwise_equal(value, expected)

  def test_ties_take_the_lowest_index(self):
    vocab = 9000
    logits = np.array(_logits(5, 8, vocab))
    logits[0, [5, 700]] = 30.0
    logits[1, [100, 8500]] = 30.0
    logits = jnp.asarray(logits)
    tokens = jnp.asarray([700, 8500, 0, 1, 2, 3, 4, 5], jnp.int32)
    token_logprob, top_value, top_index, rank = (
        canonical_logsoftmax.gathered_logprobs(logits, tokens, interpret=True)
    )
    self.assertEqual(int(top_index[0]), 5)
    self.assertEqual(int(top_index[1]), 100)
    self.assertEqual(int(rank[0]), 2)
    self.assertEqual(int(rank[1]), 2)
    test_utils.assert_bitwise_equal(token_logprob[:2], top_value[:2])
    want = _materialize_then_gather(logits, tokens)
    for value, expected in zip(
        (token_logprob, top_value, top_index, rank), want
    ):
      test_utils.assert_bitwise_equal(value, expected)


class VocabParallelLogSoftmaxTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("aligned_4096_m5", 4096, 4, 5),
      ("non_tile_aligned_6144_m5", 6144, 4, 5),
      ("partial_tail_5000_m9", 5000, 4, 9),
      ("qwen3_prod_151936_tp2", 151936, 2, 5),
      ("qwen3_prod_151936_tp4", 151936, 4, 5),
      ("qwen3_prod_151936_tp8", 151936, 8, 5),
  )
  def test_vocab_parallel_matches_unsharded_bitwise(
      self, vocab: int, tp_size: int, m: int
  ):
    self.assertTrue(
        canonical_logsoftmax.vocab_parallel_logsoftmax_admitted(vocab, tp_size)
    )
    mesh = test_utils.cpu_mesh((tp_size,), ("tp",))
    logits_bf16 = _logits(vocab + m, m, vocab).astype(jnp.bfloat16)
    tokens = _tokens(vocab + m, m, vocab)
    cot_1d = _logits(vocab + m + 1, m, 1, scale=1.0)[:, 0]

    ref_lp, ref_lp_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, tokens, interpret=True
        ),
        logits_bf16,
    )
    (ref_grad_lp,) = ref_lp_vjp(cot_1d)
    ref_ls = canonical_logsoftmax.log_softmax(logits_bf16, interpret=True)

    with mesh:
      vp_lp, vp_lp_vjp = jax.vjp(
          lambda x: canonical_logsoftmax.vocab_parallel_token_logprobs(
              x,
              tokens,
              mesh=mesh,
              tp_axis="tp",
              tp_size=tp_size,
              interpret=True,
          ),
          logits_bf16,
      )
      (vp_grad_lp,) = vp_lp_vjp(cot_1d)
      vp_ls = canonical_logsoftmax.vocab_parallel_log_softmax(
          logits_bf16,
          mesh=mesh,
          tp_axis="tp",
          tp_size=tp_size,
          interpret=True,
      )

    test_utils.assert_bitwise_equal(vp_lp, ref_lp)
    test_utils.assert_bitwise_equal(vp_grad_lp, ref_grad_lp)
    test_utils.assert_bitwise_equal(vp_ls, ref_ls)

  @parameterized.named_parameters(
      # V = 1000 has no vocab-parallel admission: single-device only.
      ("small_1000_single", 1000, 2, 11),
      # v_local = 1250: every rank's shifted tile patches next_head in VMEM.
      ("partial_tail_5000_tp4", 5000, 4, 9),
      # v_local = 2250 / 4500: interior + halo tiles in one shifted launch.
      ("small_9000_tp4", 9000, 4, 13),
      ("small_9000_tp2", 9000, 2, 7),
      ("qwen3_prod_151936_tp2", 151936, 2, 3),
      ("qwen3_prod_151936_tp4", 151936, 4, 5),
      ("qwen3_prod_151936_tp8", 151936, 8, 3),
  )
  def test_in_kernel_halo_and_select_grad_structure_and_parity(
      self, vocab: int, tp_size: int, m: int
  ):
    """In-kernel halo + select token gradient match single-device bitwise."""
    vocab_parallel = canonical_logsoftmax.vocab_parallel_logsoftmax_admitted(
        vocab, tp_size
    )
    mesh = test_utils.cpu_mesh((tp_size,), ("tp",))
    logits_bf16 = _logits(vocab + 7 * m, m, vocab).astype(jnp.bfloat16)
    tokens = _tokens(vocab + 7 * m, m, vocab)
    cot_1d = _logits(vocab + 7 * m + 1, m, 1, scale=1.0)[:, 0]

    single_fn = lambda x: canonical_logsoftmax.token_logprobs(
        x, tokens, interpret=True
    )
    single, single_vjp = jax.vjp(single_fn, logits_bf16)
    single_grad = single_vjp(cot_1d)[0]
    jaxpr = str(
        jax.make_jaxpr(lambda x: jax.vjp(single_fn, x)[1](cot_1d))(logits_bf16)
    )
    self.assertNotIn("scatter-add", jaxpr)
    if vocab_parallel:
      with mesh:
        vp = lambda x: canonical_logsoftmax.vocab_parallel_token_logprobs(
            x,
            tokens,
            mesh=mesh,
            tp_axis="tp",
            tp_size=tp_size,
            interpret=True,
        )
        out, vjp = jax.vjp(vp, logits_bf16)
        vp_grad = vjp(cot_1d)[0]
        vp_jaxpr = str(
            jax.make_jaxpr(lambda x: jax.vjp(vp, x)[1](cot_1d))(logits_bf16)
        )
      test_utils.assert_bitwise_equal(out, single)
      test_utils.assert_bitwise_equal(vp_grad, single_grad)
      self.assertIn("vp_stage1_shifted", vp_jaxpr)
      self.assertNotIn("scatter-add", vp_jaxpr)

  def test_token_logprobs_negative_indices_and_zero_cotangent_sign_bits(self):
    vocab, tp_size, m = 4096, 2, 6
    logits_bf16 = _logits(404, m, vocab).astype(jnp.bfloat16)
    pos_tokens = _tokens(405, m, vocab)
    neg_tokens = pos_tokens - vocab
    cot_1d = _logits(406, m, 1, scale=1.0)[:, 0]

    pos_out, pos_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, pos_tokens, interpret=True
        ),
        logits_bf16,
    )
    neg_out, neg_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, neg_tokens, interpret=True
        ),
        logits_bf16,
    )
    test_utils.assert_bitwise_equal(neg_out, pos_out)
    test_utils.assert_bitwise_equal(neg_vjp(cot_1d)[0], pos_vjp(cot_1d)[0])

    # Zero cotangent preserves -0.0 sign bits on non-owning TP shards (col 0).
    zero_cot = jnp.zeros((m,), jnp.float32)
    _, single_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, pos_tokens, interpret=True
        ),
        logits_bf16,
    )
    single_zero_grad = single_vjp(zero_cot)[0]
    mesh = test_utils.cpu_mesh((tp_size,), ("tp",))
    with mesh:
      _, vp_vjp = jax.vjp(
          lambda x: canonical_logsoftmax.vocab_parallel_token_logprobs(
              x,
              pos_tokens,
              mesh=mesh,
              tp_axis="tp",
              tp_size=tp_size,
              interpret=True,
          ),
          logits_bf16,
      )
      vp_zero_grad = vp_vjp(zero_cot)[0]
    test_utils.assert_bitwise_equal(vp_zero_grad, single_zero_grad)

  @parameterized.parameters(6, 13)
  def test_vocab_parallel_with_data_axes_matches_unsharded_bitwise(
      self, m: int
  ):
    vocab, fsdp, tp_size = 3000, 2, 2  # v_local = 1500 (non-aligned + tail)
    mesh = test_utils.cpu_mesh((fsdp, tp_size), ("fsdp", "tp"))
    logits_f32 = _logits(700 + m, m, vocab)
    logits_bf16 = logits_f32.astype(jnp.bfloat16)
    tokens = _tokens(700 + m, m, vocab)
    cot_1d = _logits(800 + m, m, 1, scale=1.0)[:, 0]
    cot_2d = _logits(900 + m, m, vocab, scale=1.0)

    ref_lp, ref_lp_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, tokens, interpret=True
        ),
        logits_bf16,
    )
    (ref_grad_lp,) = ref_lp_vjp(cot_1d)
    ref_ls, ref_ls_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.log_softmax(x, interpret=True),
        logits_f32,
    )
    (ref_grad_ls,) = ref_ls_vjp(cot_2d)

    with mesh:
      # Omit `num_shards` so `_resolve_row_sharding` derives `fsdp=2` from mesh.
      vp_lp, vp_lp_vjp = jax.vjp(
          lambda x: canonical_logsoftmax.vocab_parallel_token_logprobs(
              x,
              tokens,
              mesh=mesh,
              tp_axis="tp",
              tp_size=tp_size,
              data_axes=("fsdp",),
              interpret=True,
          ),
          logits_bf16,
      )
      (vp_grad_lp,) = vp_lp_vjp(cot_1d)
      vp_ls, vp_ls_vjp = jax.vjp(
          lambda x: canonical_logsoftmax.vocab_parallel_log_softmax(
              x,
              mesh=mesh,
              tp_axis="tp",
              tp_size=tp_size,
              data_axes=("fsdp",),
              interpret=True,
          ),
          logits_f32,
      )
      (vp_grad_ls,) = vp_ls_vjp(cot_2d)

    test_utils.assert_bitwise_equal(vp_lp, ref_lp)
    test_utils.assert_bitwise_equal(vp_grad_lp, ref_grad_lp)
    test_utils.assert_bitwise_equal(vp_ls, ref_ls)
    np.testing.assert_allclose(
        np.asarray(vp_grad_ls), np.asarray(ref_grad_ls), rtol=1e-5, atol=1e-5
    )

  def test_vocab_parallel_rejects_mismatched_tokens_and_num_shards(self):
    mesh = test_utils.cpu_mesh((2, 2), ("fsdp", "tp"))
    logits = _logits(11, 6, 4096).astype(jnp.bfloat16)
    with mesh:
      for bad_tokens in (
          jnp.zeros((1,), jnp.int32),
          jnp.zeros((6, 1), jnp.int32),
      ):
        with self.assertRaises(canonical_logsoftmax.CanonicalLogSoftmaxError):
          canonical_logsoftmax.vocab_parallel_token_logprobs(
              logits,
              bad_tokens,
              mesh=mesh,
              tp_axis="tp",
              tp_size=2,
              interpret=True,
          )
      with self.assertRaisesRegex(ValueError, "num_shards=1 does not match"):
        canonical_logsoftmax.vocab_parallel_log_softmax(
            logits,
            mesh=mesh,
            tp_axis="tp",
            tp_size=2,
            data_axes=("fsdp",),
            num_shards=1,
            interpret=True,
        )

  @parameterized.named_parameters(
      ("aligned_4096_tp4_f32", 4096, 4, jnp.float32),
      ("unpadded_8192_tp4_f32", 8192, 4, jnp.float32),
      ("non_tile_aligned_6144_tp4_bf16", 6144, 4, jnp.bfloat16),
      ("partial_tail_5000_tp4_bf16", 5000, 4, jnp.bfloat16),
      ("multistep_shifted_18000_tp2_f32", 18000, 2, jnp.float32),
  )
  def test_vocab_parallel_neginf_matches_unsharded_bitwise(
      self, vocab: int, tp_size: int, dtype
  ):
    mesh = test_utils.cpu_mesh((tp_size,), ("tp",))
    lg = _neginf_masked_logits(vocab, dtype)
    tokens = jnp.asarray([19, 100, 2500, 0], dtype=jnp.int32)
    cot_1d = _logits(vocab + 81, 4, 1, scale=1.0)[:, 0]
    cot_2d = _logits(vocab + 82, 4, vocab, scale=1.0)

    ref_norm = canonical_logsoftmax._pallas_normalizer(lg, interpret=True)
    ref_ls, ref_ls_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.log_softmax(x, interpret=True), lg
    )
    (ref_grad_ls,) = ref_ls_vjp(cot_2d)
    ref_lp, ref_lp_vjp = jax.vjp(
        lambda x: canonical_logsoftmax.token_logprobs(
            x, tokens, interpret=True
        ),
        lg,
    )
    (ref_grad_lp,) = ref_lp_vjp(cot_1d)

    with mesh:
      vp_norm = jax.shard_map(
          lambda x: canonical_logsoftmax.vocab_parallel_normalizer(
              x, tp_axis="tp", tp_size=tp_size, interpret=True
          ),
          mesh=mesh,
          in_specs=(jax.sharding.PartitionSpec(None, "tp"),),
          out_specs=jax.sharding.PartitionSpec(None),
          check_vma=False,
      )(lg)
      vp_ls, vp_ls_vjp = jax.vjp(
          lambda x: canonical_logsoftmax.vocab_parallel_log_softmax(
              x, mesh=mesh, tp_axis="tp", tp_size=tp_size, interpret=True
          ),
          lg,
      )
      (vp_grad_ls,) = vp_ls_vjp(cot_2d)
      vp_lp, vp_lp_vjp = jax.vjp(
          lambda x: canonical_logsoftmax.vocab_parallel_token_logprobs(
              x,
              tokens,
              mesh=mesh,
              tp_axis="tp",
              tp_size=tp_size,
              interpret=True,
          ),
          lg,
      )
      (vp_grad_lp,) = vp_lp_vjp(cot_1d)

    self.assertEqual(float(vp_norm[3]), 0.0)
    test_utils.assert_bitwise_equal(vp_norm, ref_norm)
    test_utils.assert_bitwise_equal(vp_ls, ref_ls)
    test_utils.assert_bitwise_equal(vp_lp, ref_lp)
    test_utils.assert_bitwise_equal(vp_grad_lp, ref_grad_lp)
    self.assertTrue(
        np.all(np.isfinite(np.asarray(vp_grad_ls, dtype=np.float32)))
    )
    np.testing.assert_allclose(
        np.asarray(vp_grad_ls, dtype=np.float32),
        np.asarray(ref_grad_ls, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


if __name__ == "__main__":
  absltest.main()
