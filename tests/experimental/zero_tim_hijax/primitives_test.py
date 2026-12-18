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
"""TPU tests for the canonical ops."""

from __future__ import annotations

import math
import re

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.experimental.zero_tim_hijax import canon_dot
from tunix.experimental.zero_tim_hijax import primitives
from tunix.experimental.zero_tim_hijax import test_utils


def setUpModule():
  test_utils.configure_cpu(8)


def _one_chip(x: jax.Array, w: jax.Array) -> jax.Array:
  """One chip's canonical contraction over all of K: every layout's bits."""
  return jax.jit(lambda a, b: canon_dot._local_dot(a, b, jnp.bfloat16))(x, w)


def _largest_relayout(hlo: str) -> int:
  """The most elements any `copy` or `transpose` in `hlo` writes."""
  sizes = [
      math.prod(int(d) for d in dims.split(',') if d)
      for dims in re.findall(r'= \w+\[([\d,]*)\]\S* (?:copy|transpose)\(', hlo)
  ]
  return max(sizes, default=0)


def _canon_dot(a, b, *, out_dtype=None, w_nk=False, x_spec=None, w_spec=None):
  dn = (((1,), (1 if w_nk else 0,)), ((), ()))
  return primitives.canon_dot_general(
      a,
      b,
      dn,
      preferred_element_type=out_dtype,
      lhs_spec=x_spec,
      rhs_spec=w_spec,
  )


class PrimitivesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu':
      self.skipTest('Requires TPU backend.')

  @parameterized.named_parameters(
      ('fsdp_k_decode_m8', 8, ('fsdp', None)),
      ('fsdp_k_train_m64', 64, ('fsdp', None)),
      ('fsdp_n_decode_m8', 8, (None, 'fsdp')),
      ('fsdp_n_train_m64', 64, (None, 'fsdp')),
      ('unsharded_m32', 32, (None, None)),
  )
  def test_canon_dot_2d_matches_one_chip(
      self, m: int, w_spec: tuple[str | None, str | None]
  ):
    rng = np.random.default_rng(200 + m)
    k, n = 512, 256
    x_np = test_utils.random_bf16(rng, (m, k))
    w_np = test_utils.random_bf16(rng, (k, n))
    mesh = test_utils.mesh((4,), ('fsdp',))
    with jax.set_mesh(mesh):
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P(*w_spec)))
      actual = jax.jit(
          lambda a, b: _canon_dot(
              a,
              b,
              out_dtype=jnp.bfloat16,
              x_spec=(None, None),
              w_spec=w_spec,
          )
      )(x, w)
    test_utils.assert_bitwise_equal(actual, _one_chip(x_np, w_np))

  def test_canon_multi_dot_matches_one_chip(self):
    rng = np.random.default_rng(404)
    m, k, n1, n2 = 16, 512, 256, 384
    x_np = test_utils.random_bf16(rng, (m, k))
    w1_np = test_utils.random_bf16(rng, (k, n1))
    w2_np = test_utils.random_bf16(rng, (k, n2))
    mesh = test_utils.mesh((4,), ('fsdp',))
    with jax.set_mesh(mesh):
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w1 = jax.device_put(w1_np, NamedSharding(mesh, P('fsdp', None)))
      w2 = jax.device_put(w2_np, NamedSharding(mesh, P('fsdp', None)))
      out1, out2 = jax.jit(
          lambda a, b1, b2: (
              _canon_dot(
                  a, b1, out_dtype=jnp.bfloat16, x_spec=(None, None), w_spec=('fsdp', None)
              ),
              _canon_dot(
                  a, b2, out_dtype=jnp.bfloat16, x_spec=(None, None), w_spec=('fsdp', None)
              ),
          )
      )(x, w1, w2)
    test_utils.assert_bitwise_equal(out1, _one_chip(x_np, w1_np))
    test_utils.assert_bitwise_equal(out2, _one_chip(x_np, w2_np))

  @parameterized.named_parameters(
      ('fsdp8_k', (8, 1), ('fsdp', None)),
      ('fsdp4_k', (4, 2), ('fsdp', None)),
      ('tp2_k', (4, 2), ('tp', None)),
      ('tp2_k_fsdp4_n', (4, 2), ('tp', 'fsdp')),
      ('tp4_k', (2, 4), ('tp', None)),
      ('fsdp8_n', (8, 1), (None, 'fsdp')),
      ('unsharded', (8, 1), (None, None)),
  )
  def test_canon_dot_2d_every_mesh_matches_one_chip(
      self, mesh_shape: tuple[int, int], w_spec: tuple[str | None, ...]
  ):
    # The trainer and the sampler may shard K differently (e.g. a (4, 2)
    # trainer, K over fsdp=4 or tp=2, and an 8-way or unsharded sampler). The
    # K_BLOCKS contraction gives every row the same bits on all of them, in
    # the decode (few rows) and the training (many rows) layouts alike. Auto
    # axes and declared weight specs, as `RLEngine` runs the models.
    rng = np.random.default_rng(300)
    k, n = 1024, 512
    mesh = test_utils.mesh(mesh_shape, ('fsdp', 'tp'))
    for m in (8, 64, 1024):
      x_np = test_utils.random_bf16(rng, (m, k))
      w_np = test_utils.random_bf16(rng, (k, n))
      with mesh:
        x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
        w = jax.device_put(w_np, NamedSharding(mesh, P(*w_spec)))
        actual = jax.jit(
            lambda a, b: _canon_dot(
                a,
                b,
                out_dtype=jnp.bfloat16,
                x_spec=(None, None),
                w_spec=w_spec,
            )
        )(x, w)
      test_utils.assert_bitwise_equal(actual, _one_chip(x_np, w_np))

  @parameterized.named_parameters(
      ('tp2_heads_fsdp4_d', (4, 2), ('tp', None, 'fsdp')),
      ('tp4_heads', (2, 4), ('tp', None, None)),
      ('fsdp8_d', (8, 1), ('tp', None, 'fsdp')),
  )
  def test_attention_output_projection_every_mesh_matches_one_chip(
      self, mesh_shape: tuple[int, int], w_spec: tuple[str | None, ...]
  ):
    # `[M, N, H] @ [N, H, D]` with the heads over tp: each TP shard's heads
    # are consecutive K blocks, summed with its peers' by the tree.
    rng = np.random.default_rng(301)
    m, heads, head_dim, d = 64, 8, 128, 512
    x_np = test_utils.random_bf16(rng, (m, heads, head_dim))
    w_np = test_utils.random_bf16(rng, (heads, head_dim, d))
    expected = _one_chip(
        x_np.reshape(m, heads * head_dim), w_np.reshape(heads * head_dim, d)
    )
    mesh = test_utils.mesh(mesh_shape, ('fsdp', 'tp'))
    with mesh:
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P(*w_spec)))
      actual = jax.jit(
          lambda a, b: primitives.canon_dot_general(
              a,
              b,
              (((1, 2), (0, 1)), ((), ())),
              preferred_element_type=jnp.bfloat16,
              lhs_spec=(None, None, None),
              rhs_spec=w_spec,
          )
      )(x, w)
    test_utils.assert_bitwise_equal(actual, expected)

  def test_k_major_weight_sharded_on_an_inner_trailing_axis(self):
    # `einsum('md,cndh->mcnh')` lowers to a `[K, C, N, H]` weight contracting
    # on axis 0 (e.g. Gemma 4 26B's stacked k/v projection) with its heads
    # (axis 2) over tp. The canonical dot must keep the heads sharding
    # rather than shard the flattened `C * N * H` axis along C.
    rng = np.random.default_rng(302)
    m, k, c, n, h = 16, 1024, 2, 4, 256
    x_np = test_utils.random_bf16(rng, (m, k))
    w_np = test_utils.random_bf16(rng, (k, c, n, h))
    expected = _one_chip(x_np, w_np.reshape(k, c * n * h)).reshape(m, c, n, h)
    mesh = test_utils.mesh((4, 2), ('dp', 'tp'))
    spec = (None, None, 'tp', None)
    with mesh:
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P(*spec)))
      fn = jax.jit(
          lambda a, b: primitives.canon_dot_general(
              a,
              b,
              (((1,), (0,)), ((), ())),
              preferred_element_type=jnp.bfloat16,
              rhs_spec=spec,
          )
      )
      actual = fn(x, w)
      hlo = fn.lower(x, w).compile().as_text() or ''
    test_utils.assert_bitwise_equal(actual, expected)
    # No full gather of the weight (it is 4 MiB; a column shard is 2 MiB).
    self.assertNotIn(f'bf16[{k},{c},{n},{h}]', hlo.split('ENTRY')[-1])

  @parameterized.named_parameters(
      ('n_sharded_decode', 16, ('tp', None)),
      ('replicated', 16, (None, None)),
      ('fsdp_k_decode', 8, (None, 'fsdp')),
      ('fsdp_k_train', 64, (None, 'fsdp')),
  )
  def test_nk_weight_is_read_as_stored(self, m, spec):
    # `x @ w.T` with an `[N, K]` weight (e.g. tied embedding logits) must give
    # the bits of `x @ (w.T)` without copying the weight into `[K, N]` first.
    rng = np.random.default_rng(304)
    k, n = 2816, 1024  # K blocks of 352: unaligned group_size streamed in VMEM.
    x_np = test_utils.random_bf16(rng, (m, k))
    w_np = test_utils.random_bf16(rng, (n, k))
    expected = _one_chip(x_np, jnp.asarray(w_np).T)
    axes = ('fsdp', 'tp') if 'fsdp' in spec else ('dp', 'tp')
    mesh = test_utils.mesh((4, 2) if 'tp' in spec else (8, 1), axes)
    with mesh:
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P(*spec)))
      fn = jax.jit(
          lambda a, b: _canon_dot(
              a,
              b,
              out_dtype=jnp.bfloat16,
              w_nk=True,
              x_spec=(None, None),
              w_spec=spec,
          )
      )
      actual = fn(x, w)
      hlo = fn.lower(x, w).compile().as_text() or ''
    test_utils.assert_bitwise_equal(actual, expected)
    # No copy or transpose as large as the weight.
    bound = n * k // 4 if m < k and 'fsdp' in spec else n * k // 8
    self.assertLess(_largest_relayout(hlo), bound)

  def test_lead_weight_sharded_on_an_inner_lead_axis(self):
    # `einsum('md,cndh->mcnh')` with a `[C, N, K, H]` weight contracting on
    # axis -2 (Gemma 4 26B's stacked k/v projection in the sampler) with its
    # heads (axis 1) over tp. Flattening `(C, N, H)` must keep the heads
    # sharding rather than shard it along C (a full rematerialization).
    rng = np.random.default_rng(303)
    m, k, c, n, h = 16, 1024, 2, 4, 256
    x_np = test_utils.random_bf16(rng, (m, k))
    w_np = test_utils.random_bf16(rng, (c, n, k, h))
    w_kn = jnp.moveaxis(w_np, 2, 0).reshape(k, c * n * h)
    expected = _one_chip(x_np, w_kn).reshape(m, c, n, h)
    mesh = test_utils.mesh((4, 2), ('dp', 'tp'))
    spec = (None, 'tp', None, None)
    with mesh:
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P(*spec)))
      fn = jax.jit(
          lambda a, b: primitives.canon_dot_general(
              a,
              b,
              (((1,), (2,)), ((), ())),
              preferred_element_type=jnp.bfloat16,
              rhs_spec=spec,
          )
      )
      actual = fn(x, w)
      hlo = fn.lower(x, w).compile().as_text() or ''
    test_utils.assert_bitwise_equal(actual, expected)
    entry = hlo.split('ENTRY')[-1]
    self.assertNotIn(f'bf16[{c},{n},{k},{h}]', entry)
    self.assertNotIn(f'bf16[{k},{c},{n},{h}]', entry)

  @parameterized.parameters(64, 4096)
  def test_large_k_streaming_and_f32_weight_tp_parity(self, n: int):
    # Large K=12288 (e.g. Qwen3-8B MLP down_proj) with f32 LoRA/weight and
    # bf16 activation must fit VMEM via K-streaming and match across TP.
    rng = np.random.default_rng(305 + n)
    m, k = 64, 12288
    x_np = test_utils.random_bf16(rng, (m, k))
    w_np = jnp.asarray(rng.standard_normal((k, n)) * 0.02, jnp.float32)
    expected = jax.jit(
        lambda a, b: _canon_dot(a, b, out_dtype=jnp.bfloat16)
    )(x_np, w_np)
    mesh = test_utils.mesh((2, 4), ('fsdp', 'tp'))
    with mesh:
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P('tp', None)))
      actual = jax.jit(
          lambda a, b: _canon_dot(
              a,
              b,
              out_dtype=jnp.bfloat16,
              x_spec=(None, None),
              w_spec=('tp', None),
          )
      )(x, w)
    test_utils.assert_bitwise_equal(actual, expected)
    ref = jnp.dot(x_np.astype(jnp.float32), w_np)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        np.asarray(ref, np.float32),
        atol=3e-2 * np.abs(np.asarray(ref, np.float32)).max(),
    )

  @parameterized.named_parameters(
      ('dot_k_256', 2048, 512),  # group_k=256 -> dot_k=256
      ('dot_k_128', 1024, 512),  # group_k=128 -> dot_k=128
  )
  def test_decode_block_m_8_matches_train_block_m_256_bitwise(
      self, k: int, n: int
  ):
    # Verify bitwise parity on TPU v6e between decode `m=8` (`block_m=8`) and
    # train `m=256` (both through `_canon_dot` and directly at `block_m=256`).
    rng = np.random.default_rng(306 + k)
    x_np = test_utils.random_bf16(rng, (256, k))
    w_np = test_utils.random_bf16(rng, (k, n))
    fn = jax.jit(lambda a, b: _canon_dot(a, b, out_dtype=jnp.bfloat16))
    full = fn(x_np, w_np)
    decode = fn(x_np[:8], w_np)
    test_utils.assert_bitwise_equal(decode, full[:8])

  @parameterized.parameters(1, 10, 300)
  def test_ragged_m_matches_aligned_bitwise(self, m: int):
    rng = np.random.default_rng(308 + m)
    k, n = 1536, 300
    x_np = test_utils.random_bf16(rng, (512, k))
    w_np = test_utils.random_bf16(rng, (k, n))
    fn = jax.jit(lambda a, b: _canon_dot(a, b, out_dtype=jnp.bfloat16))
    full = fn(x_np, w_np)
    part = fn(x_np[:m], w_np)
    test_utils.assert_bitwise_equal(part, full[:m])

  @parameterized.parameters(300, 3)
  def test_w_nk_ragged_n_and_1d_rhs_parity(self, n: int):
    rng = np.random.default_rng(307 + n)
    k = 512
    x_np = test_utils.random_bf16(rng, (256, k))
    w_np = test_utils.random_bf16(rng, (n, k))
    fn_nk = jax.jit(
        lambda a, b: _canon_dot(a, b, out_dtype=jnp.bfloat16, w_nk=True)
    )
    full = fn_nk(x_np, w_np)
    decode = fn_nk(x_np[:8], w_np)
    test_utils.assert_bitwise_equal(decode, full[:8])
    ref = jnp.dot(x_np.astype(jnp.float32), w_np.astype(jnp.float32).T)
    np.testing.assert_allclose(
        np.asarray(full, np.float32),
        np.asarray(ref, np.float32),
        atol=3e-2 * np.abs(np.asarray(ref, np.float32)).max(),
    )
    # 1D rhs (`n_total=1`, ragged N).
    w_1d = test_utils.random_bf16(rng, (k,))
    fn_1d = jax.jit(
        lambda a, b: primitives.canon_dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.bfloat16
        )
    )
    full_1d = fn_1d(x_np, w_1d)
    decode_1d = fn_1d(x_np[:8], w_1d)
    test_utils.assert_bitwise_equal(decode_1d, full_1d[:8])
    ref_1d = jnp.dot(x_np.astype(jnp.float32), w_1d.astype(jnp.float32))
    np.testing.assert_allclose(
        np.asarray(full_1d, np.float32),
        np.asarray(ref_1d, np.float32),
        atol=3e-2 * np.abs(np.asarray(ref_1d, np.float32)).max(),
    )

  def test_canon_dot_2d_jvp_and_vmap_of_grad(self):
    rng = np.random.default_rng(606)
    k, n = 256, 128
    x = test_utils.random_bf16(rng, (8, k))
    w = test_utils.random_bf16(rng, (k, n))
    dx = test_utils.random_bf16(rng, (8, k))
    dw = test_utils.random_bf16(rng, (k, n))

    def dot(a, b):
      return _canon_dot(a, b, out_dtype=jnp.bfloat16)

    y, dy = jax.jvp(dot, (x, w), (dx, dw))
    test_utils.assert_bitwise_equal(y, _one_chip(x, w))
    ref_dy = (
        jnp.dot(dx.astype(jnp.float32), w.astype(jnp.float32))
        + jnp.dot(x.astype(jnp.float32), dw.astype(jnp.float32))
    )
    np.testing.assert_allclose(
        np.asarray(dy, np.float32),
        np.asarray(ref_dy, np.float32),
        atol=3e-2 * np.abs(np.asarray(ref_dy, np.float32)).max(),
    )

    # Also test w_nk=True JVP.
    w_t = jnp.swapaxes(w, 0, 1)
    dw_t = jnp.swapaxes(dw, 0, 1)
    _, dy_nk = jax.jvp(
        lambda a, b: _canon_dot(
            a, b, out_dtype=jnp.bfloat16, w_nk=True
        ),
        (x, w_t),
        (dx, dw_t),
    )
    np.testing.assert_allclose(
        np.asarray(dy_nk, np.float32),
        np.asarray(ref_dy, np.float32),
        atol=3e-2 * np.abs(np.asarray(ref_dy, np.float32)).max(),
    )

    xs = test_utils.random_bf16(rng, (3, 8, k))
    grads = jax.jit(
        jax.vmap(
            jax.grad(lambda a, b: jnp.sum(dot(a, b).astype(jnp.float32))),
            in_axes=(0, None),
        )
    )(xs, w)
    ref_grads = jax.jit(
        jax.vmap(
            jax.grad(
                lambda a, b: jnp.sum(
                    jnp.dot(
                        a, b, preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16).astype(jnp.float32)
                )
            ),
            in_axes=(0, None),
        )
    )(xs, w)
    np.testing.assert_allclose(
        np.asarray(grads, np.float32),
        np.asarray(ref_grads, np.float32),
        atol=2e-2 * np.abs(np.asarray(ref_grads, np.float32)).max(),
    )

  def test_explicit_mesh_raises(self):
    # The canonical ops shard via `jax.shard_map` on Auto axes only.
    x = jnp.zeros((8, 256), jnp.bfloat16)
    w = jnp.zeros((256, 128), jnp.bfloat16)
    mesh = test_utils.mesh((4,), ('fsdp',), jax.sharding.AxisType.Explicit)
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, 'Auto axes only'):
        _canon_dot(x, w)

  def test_canon_sum_rows_do_not_depend_on_the_batch(self):
    rng = np.random.default_rng(707)
    x = jnp.asarray(rng.standard_normal((64, 1536)), jnp.float32)
    canon_sum = jax.jit(primitives.canon_sum)
    test_utils.assert_bitwise_equal(canon_sum(x[:8]), canon_sum(x)[:8])
    np.testing.assert_allclose(canon_sum(x), x.sum(axis=-1), atol=1e-4)

  @parameterized.parameters(
      (jnp.float32, (1,)),
      (jnp.bfloat16, (1, 3)),
      (jnp.float16, (2,)),
  )
  def test_canon_sum_arbitrary_axes_and_float_dtypes(self, dtype, axes):
    rng = np.random.default_rng(708)
    x = jnp.asarray(rng.standard_normal((16, 8, 4, 16)), dtype)
    canon_sum = jax.jit(lambda a: primitives.canon_sum(a, axes=axes))
    test_utils.assert_bitwise_equal(canon_sum(x[:4]), canon_sum(x)[:4])
    tol = 0.25 if dtype == jnp.bfloat16 else 1e-2
    np.testing.assert_allclose(
        canon_sum(x), x.sum(axis=axes), rtol=tol, atol=tol
    )
    g = jax.jit(jax.grad(lambda a: canon_sum(a).sum()))(x)
    np.testing.assert_allclose(g, jnp.ones_like(x), atol=0.0)

  def test_canon_div_rounds_like_a_division_by_a_runtime_value(self):
    rng = np.random.default_rng(808)
    x = jnp.asarray(rng.standard_normal((8, 128)), jnp.float32)
    runtime = jax.jit(lambda a, d: a / d)(x, jnp.float32(30.0))
    canon = jax.jit(lambda a: primitives.canon_div(a, 30.0))
    test_utils.assert_bitwise_equal(canon(x), runtime)
    self.assertIn('opt-barrier', canon.lower(x).as_text(dialect='hlo'))


class KBlocksTest(parameterized.TestCase):

  @parameterized.parameters(
      # Gemma 4 E2B: every contraction keeps 8 blocks.
      (256, 8),
      (1536, 8),
      (2048, 8),
      (6144, 8),
      (12288, 8),
      # Gemma 4 26B: embed dim keeps 8; dense MLP and expert K take 4.
      (2816, 8),
      (2112, 4),
      (704, 4),
      # Too small or unaligned for any power-of-two split.
      (8, None),
      (24, None),
  )
  def test_k_blocks(self, k: int, expected: int | None):
    self.assertEqual(canon_dot._k_blocks(k), expected)


class FourKBlocksTest(parameterized.TestCase):
  """Contractions whose K takes 4 blocks (Gemma 4 26B's K=2112 and K=704)."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu':
      self.skipTest('Requires TPU backend.')

  @parameterized.named_parameters(
      # FSDP over 8 does not divide 4 blocks: the local (gathered) layout with
      # replicated rows (`x_spec=(None, None)`).
      ('fsdp8_k', (8, 1), ('fsdp', None)),
      ('fsdp4_k', (4, 2), ('fsdp', None)),
      ('tp2_k', (4, 2), ('tp', None)),
      ('tp4_k', (2, 4), ('tp', None)),
      ('unsharded', (8, 1), (None, None)),
  )
  def test_canon_dot_2d_every_mesh_matches_one_chip(
      self, mesh_shape: tuple[int, int], w_spec: tuple[str | None, ...]
  ):
    rng = np.random.default_rng(310)
    n = 256
    mesh = test_utils.mesh(mesh_shape, ('fsdp', 'tp'))
    for k in (2112, 704):
      for m in (4, 64, 2112):
        x_np = test_utils.random_bf16(rng, (m, k))
        w_np = test_utils.random_bf16(rng, (k, n))
        with mesh:
          x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
          w = jax.device_put(w_np, NamedSharding(mesh, P(*w_spec)))
          actual = jax.jit(
              lambda a, b: _canon_dot(
                  a,
                  b,
                  out_dtype=jnp.bfloat16,
                  x_spec=(None, None),
                  w_spec=w_spec,
              )
          )(x, w)
        test_utils.assert_bitwise_equal(actual, _one_chip(x_np, w_np))

  def test_split_k_with_unaligned_n_matches_one_chip(self):
    # Gemma 4 26B's dense MLP gate/up: `[2816] @ [2816, 2112]` with K over
    # FSDP and N (2112, not a multiple of 128) unsharded, in the decode
    # (distributed) and training (local) layouts.
    rng = np.random.default_rng(311)
    k, n = 2816, 2112
    mesh = test_utils.mesh((8, 1), ('fsdp', 'tp'))
    w_np = test_utils.random_bf16(rng, (k, n))
    for m, x_spec in ((8, (None, None)), (4096, ('fsdp', None))):
      x_np = test_utils.random_bf16(rng, (m, k))
      with mesh:
        x = jax.device_put(x_np, NamedSharding(mesh, P(*x_spec)))
        w = jax.device_put(w_np, NamedSharding(mesh, P('fsdp', 'tp')))
        actual = jax.jit(
            lambda a, b, xs=x_spec: _canon_dot(
                a,
                b,
                out_dtype=jnp.bfloat16,
                x_spec=xs,
                w_spec=('fsdp', 'tp'),
            )
        )(x, w)
      test_utils.assert_bitwise_equal(actual, _one_chip(x_np, w_np))

  def test_scatter_reduce_large_m_matches_one_chip(self):
    # M >= 4096 with k_axes=('tp',) exercises the `all_to_all` scatter-reduce
    # branch in `_fixed_order_gather_sum`.
    rng = np.random.default_rng(312)
    m, k, n = 4096, 256, 256
    mesh = test_utils.mesh((2, 4), ('fsdp', 'tp'))
    x_np = test_utils.random_bf16(rng, (m, k))
    w_np = test_utils.random_bf16(rng, (k, n))
    with mesh:
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P('tp', None)))
      actual = jax.jit(
          lambda a, b: _canon_dot(
              a, b, out_dtype=jnp.bfloat16, x_spec=(None, None), w_spec=('tp', None)
          )
      )(x, w)
    test_utils.assert_bitwise_equal(actual, _one_chip(x_np, w_np))


class BatchedWeightedSumTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu':
      self.skipTest('Requires TPU backend.')

  def test_expert_combine_rows_do_not_depend_on_the_batch(self):
    # `einsum('blkd,blk->bld', expert_out, weights)`, Gemma 4's MoE combine.
    rng = np.random.default_rng(700)
    out = test_utils.random_bf16(rng, (4, 16, 8, 256))
    weights = test_utils.random_bf16(rng, (4, 16, 8))

    def combine(a, b):
      return primitives.canon_dot_general(
          a,
          b,
          (((2,), (2,)), ((0, 1), (0, 1))),
          preferred_element_type=jnp.bfloat16,
      )

    full = jax.jit(combine)(out, weights)
    test_utils.assert_bitwise_equal(
        jax.jit(combine)(out[1:2, 3:5], weights[1:2, 3:5]), full[1:2, 3:5]
    )
    ref = np.asarray(
        jnp.einsum(
            'blkd,blk->bld', out, weights, preferred_element_type=jnp.float32
        )
    )
    np.testing.assert_allclose(
        np.asarray(full, np.float32), ref, atol=2e-2 * np.abs(ref).max()
    )


class Fp8PrimitivesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu':
      self.skipTest('Requires TPU backend.')

  def test_canon_dot_fp8_batch_invariant_and_grad(self):
    rng = np.random.default_rng(801)
    x = jnp.asarray(rng.standard_normal((16, 256)), jnp.float8_e4m3fn)
    w = jnp.asarray(rng.standard_normal((256, 128)), jnp.float8_e4m3fn)

    def dot_fn(a, b):
      return primitives.canon_dot_general(
          a,
          b,
          (((1,), (0,)), ((), ())),
          preferred_element_type=jnp.bfloat16,
      )

    full = jax.jit(dot_fn)(x, w)
    single = jax.jit(dot_fn)(x[:1], w)
    test_utils.assert_bitwise_equal(single, full[:1])
    ref = jnp.dot(
        x.astype(jnp.float32), w.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(full, np.float32),
        np.asarray(ref, np.float32),
        atol=2e-2 * np.abs(np.asarray(ref, np.float32)).max(),
    )
    # Backward computes contractions in at least bf16 precision and returns
    # cotangents in the primal dtypes.
    x_bf16 = test_utils.random_bf16(rng, (16, 256))
    w_bf16 = test_utils.random_bf16(rng, (256, 128))
    dx, dw = jax.jit(
        jax.grad(
            lambda a, b: jnp.sum(
                dot_fn(
                    a.astype(jnp.float8_e4m3fn), b.astype(jnp.float8_e4m3fn)
                ).astype(jnp.float32)
            ),
            argnums=(0, 1),
        )
    )(x_bf16, w_bf16)
    ref_dx, ref_dw = jax.jit(
        jax.grad(
            lambda a, b: jnp.sum(
                jnp.dot(
                    a.astype(jnp.float8_e4m3fn),
                    b.astype(jnp.float8_e4m3fn),
                    preferred_element_type=jnp.bfloat16,
                ).astype(jnp.float32)
            ),
            argnums=(0, 1),
        )
    )(x_bf16, w_bf16)
    # e4m3fn has 3 mantissa bits (12.5% ULP), so 1-ULP rounding is <= 15%.
    np.testing.assert_allclose(
        np.asarray(dx, np.float32),
        np.asarray(ref_dx, np.float32),
        rtol=0.15,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(dw, np.float32),
        np.asarray(ref_dw, np.float32),
        rtol=0.15,
        atol=1e-2,
    )


if __name__ == '__main__':
  absltest.main()
