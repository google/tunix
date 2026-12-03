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
"""Tests for `canonicalize_fn` (CPU in Pallas interpret mode, or TPU)."""

from __future__ import annotations

from collections.abc import Callable
import math
import re
import types
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax import numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.models.gemma4 import layers as gemma4_layers
from tunix.experimental.zero_tim_hijax import intercept
from tunix.experimental.zero_tim_hijax import test_utils
from tunix.experimental.zero_tim_hijax.utils import dot_utils


def setUpModule():
  test_utils.configure_cpu(8)


def _canonicalize(fn: Callable[..., Any]) -> Callable[..., Any]:
  return intercept.canonicalize_fn(fn, is_zero_tim=True)


def _one_chip(x: jax.Array, w: jax.Array) -> jax.Array:
  """One chip's canonical contraction over all of K: every layout's bits."""
  return jax.jit(lambda a, b: dot_utils.local_dot(a, b, jnp.bfloat16))(x, w)


def _jax_rmsnorm(
    x: jax.Array, scale: jax.Array | None = None, eps: float = 1e-6
) -> jax.Array:
  """Standard JAX RMSNorm."""
  xf = jnp.astype(x, jnp.float32)
  var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
  normed = xf * jax.lax.rsqrt(var + eps).astype(xf.dtype)
  if scale is not None:
    normed = normed * jnp.astype(scale, xf.dtype)
  return normed.astype(x.dtype)


class InterceptTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu':
      self.skipTest('Requires TPU backend.')

  def test_rmsnorm_sharded_decode_matches_replicated_bitwise(self):
    rng = np.random.default_rng(505)
    m, f = 8, 1536
    x_np = test_utils.random_bf16(rng, (m, f))
    scale_np = test_utils.random_bf16(rng, (f,))
    canon_rmsnorm = jax.jit(_canonicalize(_jax_rmsnorm))

    # The legacy `with mesh:` context `RLEngine` runs the models under.
    mesh = test_utils.mesh((8,), ('fsdp',))
    with mesh:
      x_rep = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      x_sharded = jax.device_put(x_np, NamedSharding(mesh, P(None, 'fsdp')))
      scale = jax.device_put(scale_np, NamedSharding(mesh, P(None)))
      out_rep = canon_rmsnorm(x_rep, scale)
      out_sharded = canon_rmsnorm(x_sharded, scale)
      hlo = canon_rmsnorm.lower(x_sharded, scale).compile().as_text()

    test_utils.assert_bitwise_equal(out_sharded, out_rep)
    # On TPU the sum gathers the feature axis first, so a feature-sharded
    # input needs no collective-permute per tree level.
    assert hlo is not None
    self.assertNotIn('collective-permute', hlo)

  def test_dot_reads_a_transposed_weight_as_stored(self):
    # Tied embedding logits `x @ w.T` (gemma4's `Embedder.decode`): the
    # canonical dot must read the `[V, D]` table through the transpose, not
    # copy it into `[D, V]` on every call, and still give one chip's bits.
    rng = np.random.default_rng(507)
    m, d, v = 16, 2816, 2048
    x_np = test_utils.random_bf16(rng, (m, d))
    w_np = test_utils.random_bf16(rng, (v, d))
    expected = _one_chip(x_np, jnp.asarray(w_np).T)
    logits = jax.jit(_canonicalize(lambda x, w: jnp.dot(x, w.T)))
    mesh = test_utils.mesh((8,), ('fsdp',))
    with mesh:
      x = jax.device_put(x_np, NamedSharding(mesh, P(None, None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P(None, None)))
      actual = logits(x, w)
      hlo = logits.lower(x, w).compile().as_text() or ''
    test_utils.assert_bitwise_equal(actual, expected)
    self.assertNotRegex(hlo, rf'= bf16\[{d},{v}\]\S* (copy|transpose)\(')

  def test_keeps_sharding_constraints_under_legacy_mesh(self):
    # `RLEngine` runs the trainer, and the sampler its steps, under the
    # legacy `with mesh:` context, where models' `shard()` calls trace
    # `sharding_constraint`s into the canonicalized functions. Rebinding one
    # must keep its sharding.
    rng = np.random.default_rng(506)
    x_np = test_utils.random_bf16(rng, (16, 256))
    scale_np = test_utils.random_bf16(rng, (256,))
    mesh = test_utils.mesh((8,), ('fsdp',))
    sharding = NamedSharding(mesh, P('fsdp', None))

    def rmsnorm_constrained(x, scale):
      x = jax.lax.with_sharding_constraint(x, sharding)
      return _jax_rmsnorm(x, scale)

    with mesh:
      x = jax.device_put(x_np, sharding)
      scale = jax.device_put(scale_np, NamedSharding(mesh, P(None)))
      out = jax.jit(_canonicalize(rmsnorm_constrained))(x, scale)
      ref = jax.jit(_canonicalize(_jax_rmsnorm))(x, scale)
    test_utils.assert_bitwise_equal(out, ref)

  def test_sharded_weights_under_auto_mesh_match_one_chip(self):
    # Under the Auto axes `RLEngine` runs the models on, XLA shards the
    # canonical dots from the weights' actual layouts, and every layout gives
    # one chip's bits. Shaped like gemma4: an MLP canonicalized inside a
    # canonicalized block, and the tied output layer.
    d, f, v, m = 512, 1024, 1024, 64

    class Mlp(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        def linear(d_in, d_out, out_sharding):
          return nnx.Linear(
              d_in,
              d_out,
              use_bias=False,
              kernel_init=nnx.with_partitioning(
                  nnx.initializers.normal(0.02), out_sharding
              ),
              dtype=jnp.bfloat16,
              param_dtype=jnp.float32,
              rngs=rngs,
          )

        self.gate_proj = linear(d, f, ('fsdp', 'tp'))
        self.up_proj = linear(d, f, ('fsdp', 'tp'))
        self.down_proj = linear(f, d, ('tp', 'fsdp'))

      @_canonicalize
      def block(self, x):
        return self.down_proj(nnx.gelu(self.gate_proj(x)) * self.up_proj(x))

    class Model(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.mlp = Mlp(rngs)
        self.embedding = nnx.Param(
            nnx.initializers.normal(0.02)(rngs.params(), (v, d), jnp.float32),
            out_sharding=('tp', 'fsdp'),
        )

      @_canonicalize
      def post_attention(self, x):
        return self.mlp.block(x) + x

      @_canonicalize
      def logits(self, x):
        w = jnp.astype(self.embedding[...], jnp.bfloat16)
        return jnp.dot(x, w.T)

    with jax.set_mesh(test_utils.mesh((1, 1), ('fsdp', 'tp'))):
      graphdef, state = nnx.split(Model(nnx.Rngs(0)))
      variables = jax.tree.leaves(
          state, is_leaf=lambda leaf: isinstance(leaf, nnx.Variable)
      )

    def step(params, x):
      model = nnx.merge(graphdef, params)
      return model.logits(model.post_attention(x))

    x_np = test_utils.random_bf16(np.random.default_rng(507), (m, d))
    expected = jax.jit(step)(variables, x_np)
    mesh = test_utils.mesh((8, 1), ('fsdp', 'tp'))
    with jax.set_mesh(mesh):
      params = [
          jax.tree.map(
              lambda a, spec=var.get_metadata('out_sharding'): jax.device_put(
                  a, NamedSharding(mesh, P(*spec))
              ),
              var,
          )
          for var in variables
      ]
      x = jax.device_put(x_np, NamedSharding(mesh, P('fsdp', None)))
      actual = jax.jit(step)(params, x)
    test_utils.assert_bitwise_equal(actual, expected)

  def test_stock_rope_decode_matches_prefill_bitwise(self):
    # Gemma 4's stock RoPE divides the positions by timescales computed from
    # constants, which XLA may rewrite per program as a multiplication by
    # their rounded reciprocals; behind a barrier it divides in both.
    rng = np.random.default_rng(509)
    batch, seq, heads, head_dim = 2, 32, 4, 256
    x = test_utils.random_bf16(rng, (batch, seq, heads, head_dim))
    positions = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (batch, seq))
    rope = jax.jit(
        _canonicalize(
            lambda a, p: gemma4_layers.apply_rope(
                a, p, base_frequency=1_000_000
            )
        )
    )
    counts = test_utils.count_primitives(
        _canonicalize(
            lambda a, p: gemma4_layers.apply_rope(
                a, p, base_frequency=1_000_000
            )
        ),
        x,
        positions,
    )
    self.assertIn('optimization_barrier', counts)
    prefill = rope(x, positions)
    for p in (0, 7, seq - 1):
      decode = rope(x[:, p : p + 1], positions[:, p : p + 1])
      test_utils.assert_bitwise_equal(decode, prefill[:, p : p + 1])

  def test_canonicalizes_remat_scan_and_cond_bodies(self):
    rng = np.random.default_rng(510)
    chunks, m, k, n = 3, 8, 256, 128
    x = test_utils.random_bf16(rng, (chunks, m, k))
    w = test_utils.random_bf16(rng, (k, n))

    def f(x, w):
      _, scanned = jax.lax.scan(lambda c, xc: (c, jnp.dot(xc, w)), 0, x)
      remat = jax.checkpoint(lambda a: jnp.dot(a, w))(x[0])
      cond = jax.lax.cond(
          jnp.sum(x[1, 0].astype(jnp.float32)) > -1e9,
          lambda a: jnp.dot(a, w),
          lambda a: jnp.zeros((m, n), a.dtype),
          x[1],
      )
      return scanned, remat, cond

    counts = test_utils.count_primitives(_canonicalize(f), x, w)
    self.assertNotIn('raw_dot_general', counts)
    self.assertEqual(counts.get('CanonDot'), 3)
    scanned, remat, cond = jax.jit(_canonicalize(f))(x, w)
    for c in range(chunks):
      test_utils.assert_bitwise_equal(scanned[c], _one_chip(x[c], w))
    test_utils.assert_bitwise_equal(remat, _one_chip(x[0], w))
    test_utils.assert_bitwise_equal(cond, _one_chip(x[1], w))

  def test_logsumexp_is_canonical_and_differentiable(self):
    # `jax.nn.logsumexp` is a custom JVP, whose rule computes the primal under
    # autodiff; its canonical body is differentiated instead.
    rng = np.random.default_rng(511)
    logits = jnp.asarray(rng.standard_normal((64, 2048)), jnp.float32)
    lse = _canonicalize(lambda a: jax.nn.logsumexp(a, axis=-1))
    counts = test_utils.count_primitives(lse, logits)
    self.assertNotIn('reduce_sum', counts)
    self.assertNotIn('custom_jvp_call', counts)
    test_utils.assert_bitwise_equal(
        jax.jit(lse)(logits[:8]), jax.jit(lse)(logits)[:8]
    )
    grad = jax.jit(jax.grad(lambda a: jnp.sum(lse(a))))(logits)
    np.testing.assert_allclose(
        grad, jax.nn.softmax(logits, axis=-1), rtol=1e-5, atol=1e-7
    )

  def test_grad_through_checkpoint_with_declared_weight(self):
    rng = np.random.default_rng(606)
    m, k, n = 16, 256, 128
    x_np = test_utils.random_bf16(rng, (m, k))
    w_np = jnp.asarray(rng.standard_normal((k, n)), jnp.float32)
    scale_np = test_utils.random_bf16(rng, (k,))

    @_canonicalize
    def forward(a, b, s):
      return jnp.einsum('mk,kn->mn', _jax_rmsnorm(a, s), b[...])

    def loss(a, b, s):
      # Declares `b`'s K-sharded layout (it is laid out so already), which
      # the dot takes as its weight spec.
      b = nnx.Param(b, out_sharding=('fsdp', None), eager_sharding=False)
      return jnp.sum(forward(a, b, s).astype(jnp.float32))

    mesh = test_utils.mesh((4,), ('fsdp',))
    with jax.set_mesh(mesh):
      x = jax.device_put(x_np, NamedSharding(mesh, P('fsdp', None)))
      w = jax.device_put(w_np, NamedSharding(mesh, P('fsdp', None)))
      scale = jax.device_put(scale_np, NamedSharding(mesh, P(None)))
      dx, dw, ds = jax.jit(jax.grad(jax.checkpoint(loss), argnums=(0, 1, 2)))(
          x, w, scale
      )
    self.assertEqual(dx.shape, x.shape)
    self.assertEqual((dw.shape, dw.dtype), (w.shape, jnp.float32))
    self.assertEqual(ds.shape, scale.shape)

  def test_decoder_block_decode_matches_train_bitwise(self):
    rng = np.random.default_rng(707)
    # A Gemma 4 shaped miniature block on FSDP 8.
    d_model, n_heads, head_dim, mlp_ffw, vocab_size = 1024, 4, 256, 1024, 2048
    param_specs = {
        'pre_attn_scale': (None,),
        'w_q': (None, 'fsdp', None),
        'w_k': (None, 'fsdp', None),
        'w_v': (None, 'fsdp', None),
        'q_scale': (None,),
        'k_scale': (None,),
        'w_o': (None, None, 'fsdp'),
        'pre_ffw_scale': (None,),
        'w_gate': ('fsdp', None),
        'w_up': ('fsdp', None),
        'w_down': ('fsdp', None),
        'final_scale': (None,),
        'w_lm': (None, 'fsdp'),
    }
    shapes = {
        'pre_attn_scale': (d_model,),
        'w_q': (n_heads, d_model, head_dim),
        'w_k': (1, d_model, head_dim),
        'w_v': (1, d_model, head_dim),
        'q_scale': (head_dim,),
        'k_scale': (head_dim,),
        'w_o': (n_heads, head_dim, d_model),
        'pre_ffw_scale': (d_model,),
        'w_gate': (d_model, mlp_ffw),
        'w_up': (d_model, mlp_ffw),
        'w_down': (mlp_ffw, d_model),
        'final_scale': (d_model,),
        'w_lm': (d_model, vocab_size),
    }
    params_np = {
        name: test_utils.random_bf16(rng, shape)
        for name, shape in shapes.items()
    }

    # Ordinary JAX ops, with no layouts, meshes or canonical ops in sight.
    @_canonicalize
    def forward_token_step(x, pos, target_ids, p):
      p = {name: param[...] for name, param in p.items()}
      h = _jax_rmsnorm(x, p['pre_attn_scale'])
      # Shared-input projections: fused into one CanonDot.
      q = jnp.einsum('btd,ndh->btnh', h, p['w_q'])
      k = jnp.einsum('btd,kdh->btkh', h, p['w_k'])
      v = jnp.einsum('btd,kdh->btkh', h, p['w_v'])
      q = gemma4_layers.apply_rope(
          _jax_rmsnorm(q, p['q_scale']), pos, base_frequency=10_000
      )
      k = gemma4_layers.apply_rope(
          _jax_rmsnorm(k, p['k_scale']), pos, base_frequency=10_000
      )
      v = _jax_rmsnorm(v)
      # A per-position score, so decode (T=1) and train (T=32) compute the
      # same per-token function.
      scores = jnp.sum(
          q.astype(jnp.float32) * k.astype(jnp.float32), axis=-1, keepdims=True
      )
      weights = jax.nn.sigmoid(scores / 16.0).astype(jnp.bfloat16)
      x = x + jnp.einsum('btnh,nhd->btd', weights * v, p['w_o'])

      h2 = _jax_rmsnorm(x, p['pre_ffw_scale'])
      # Gate and up: one CanonDot, with scattered rows, since they only
      # feed the elementwise GeGLU into down.
      gate = jnp.einsum('btd,df->btf', h2, p['w_gate'])
      up = jnp.einsum('btd,df->btf', h2, p['w_up'])
      act = jax.nn.gelu(gate, approximate=True) * up
      x = x + jnp.einsum('btf,fd->btd', act, p['w_down'])

      logits = jnp.einsum(
          'btd,dv->btv', _jax_rmsnorm(x, p['final_scale']), p['w_lm']
      ).astype(jnp.float32)
      target = jnp.take_along_axis(logits, target_ids[..., None], axis=-1)
      return target[..., 0] - jax.nn.logsumexp(logits, axis=-1)

    x_np = test_utils.random_bf16(rng, (8, 32, d_model))
    pos_np = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32), (8, 32))
    tok_np = jnp.asarray(rng.integers(0, vocab_size, (8, 32)), jnp.int32)
    # Gemma 4's own layouts: heads and FFW columns over tp (sampler), K over
    # fsdp (trainer).
    tp_specs = {
        'w_q': ('tp', None, None),
        'w_k': (None, None, None),
        'w_v': (None, None, None),
        'w_o': ('tp', None, None),
        'w_gate': (None, 'tp'),
        'w_up': (None, 'tp'),
        'w_down': ('tp', None),
        'w_lm': (None, 'tp'),
    }
    outs = []
    for mesh_shape, axes, specs, x_spec in (
        ((8,), ('fsdp',), param_specs, ('fsdp', None, None)),
        ((4, 2), ('dp', 'tp'), {**param_specs, **tp_specs}, ('dp', None, None)),
    ):
      if 'dp' in axes:
        specs = {
            n: tuple(None if a == 'fsdp' else a for a in sp)
            for n, sp in specs.items()
        }
      mesh = test_utils.mesh(mesh_shape, axes)
      with jax.set_mesh(mesh):
        params = {
            name: nnx.Param(
                jax.device_put(v, NamedSharding(mesh, P(*specs[name]))),
                out_sharding=specs[name],
                eager_sharding=False,
            )
            for name, v in params_np.items()
        }
        replicated = NamedSharding(mesh, P())
        decode_args = [
            jax.device_put(a[:, :1], replicated)
            for a in (x_np, pos_np, tok_np)
        ]
        train_args = [
            jax.device_put(x_np, NamedSharding(mesh, P(*x_spec))),
            jax.device_put(pos_np, replicated),
            jax.device_put(tok_np, replicated),
        ]
        counts = test_utils.count_primitives(
            forward_token_step, *decode_args, params
        )
        self.assertNotIn('raw_dot_general', counts)
        self.assertEqual(counts.get('CanonDot'), 8)
        logp_decode = jax.jit(forward_token_step)(*decode_args, params)
        logp_train = jax.jit(forward_token_step)(*train_args, params)
      test_utils.assert_bitwise_equal(logp_decode[:, 0], logp_train[:, 0])
      outs.append(logp_train)
    test_utils.assert_bitwise_equal(outs[0], outs[1])

  def test_canonicalizes_custom_vjp_body(self):
    @jax.custom_vjp
    def dot(x, w):
      return jnp.dot(x, w)

    dot.defvjp(lambda x, w: (dot(x, w), (x, w)), lambda res, g: (g, g))
    rng = np.random.default_rng(808)
    x = test_utils.random_bf16(rng, (8, 256))
    w = test_utils.random_bf16(rng, (256, 128))
    counts = test_utils.count_primitives(_canonicalize(dot), x, w)
    self.assertNotIn('raw_dot_general', counts)
    self.assertEqual(counts.get('CanonDot'), 1)
    test_utils.assert_bitwise_equal(
        jax.jit(_canonicalize(dot))(x, w), _one_chip(x, w)
    )

  def test_cumsum_rows_do_not_depend_on_the_batch(self):
    # Top-p sampling's cumulative probabilities: a fixed-order scan, so a row
    # gets the same bits in a 2-row and a 64-row batch.
    rng = np.random.default_rng(510)
    x = jnp.asarray(rng.standard_normal((64, 1000)), jnp.float32)
    canon_cumsum = jax.jit(_canonicalize(lambda a: jnp.cumsum(a, axis=-1)))
    test_utils.assert_bitwise_equal(canon_cumsum(x[:2]), canon_cumsum(x)[:2])
    np.testing.assert_allclose(canon_cumsum(x), jnp.cumsum(x, axis=-1), atol=1e-3)

  @parameterized.named_parameters(
      ('scatter_add', lambda x: x.at[jnp.array([0, 0, 1])].add(x[:3])),
      ('cumprod', lambda x: jnp.cumprod(x, axis=-1)),
  )
  def test_order_sensitive_float_op_without_a_rule_raises(self, fn):
    x = jnp.ones((8, 8), jnp.float32)
    with self.assertRaises(NotImplementedError):
      jax.jit(_canonicalize(fn))(x)

  def test_batched_dot_raises(self):
    x = jnp.ones((2, 16, 256), jnp.bfloat16)
    w = jnp.ones((2, 256, 128), jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      jax.jit(_canonicalize(lambda a, b: jnp.einsum('bmk,bkn->bmn', a, b)))(
          x, w
      )

  def test_canon_dot_vmapped_over_its_weights_raises(self):
    # A vmap outside the canonicalized function batches `CanonDot` itself.
    x = jnp.ones((16, 256), jnp.bfloat16)
    w = jnp.ones((2, 256, 128), jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      jax.jit(jax.vmap(_canonicalize(jnp.dot), (None, 0)))(x, w)

  def test_integer_scatter_add_is_evaluated_as_is(self):
    # Integer additions are exact in any order.
    x = jnp.arange(8, dtype=jnp.int32)
    out = jax.jit(_canonicalize(lambda a: a.at[jnp.array([0, 0, 1])].add(a[:3])))(x)
    np.testing.assert_array_equal(out, x.at[jnp.array([0, 0, 1])].add(x[:3]))

  def test_embed_lookup_matches_across_meshes_and_batch_sizes(self):
    # Stock `lax.gather` on a vocab-sharded table adds exact zeros from
    # non-owning chips, so it is bit-exact across meshes and batch sizes
    # without any custom gather canonicalization.
    rng = np.random.default_rng(511)
    table_np = test_utils.random_bf16(rng, (64, 256))
    ids_np = jnp.asarray(rng.integers(0, 64, size=(8, 32)), jnp.int32)

    @_canonicalize
    def lookup(tab, idx):
      return tab[idx]

    for mesh_shape, axes, spec in (
        ((4, 2), ('data', 'model'), ('model', 'data')),
        ((4, 2), ('fsdp', 'tp'), ('tp', None)),
        ((2, 4), ('fsdp', 'tp'), ('tp', 'fsdp')),
        ((8,), ('fsdp',), (None, 'fsdp')),
    ):
      mesh = test_utils.mesh(mesh_shape, axes)
      with jax.set_mesh(mesh):
        table = jax.device_put(table_np, NamedSharding(mesh, P(*spec)))
        ids_train = jax.device_put(ids_np, NamedSharding(mesh, P()))
        ids_decode = jax.device_put(ids_np[:, :1], NamedSharding(mesh, P()))
        out_train = jax.jit(lookup)(table, ids_train)
        out_decode = jax.jit(lookup)(table, ids_decode)
      test_utils.assert_bitwise_equal(out_train, table_np[ids_np])
      test_utils.assert_bitwise_equal(out_decode[:, 0], out_train[:, 0])

  def test_custom_vjp_ste_preserved_with_canonical_forward(self):
    # FP8 / Qwix STE pattern: custom_vjp quantizes in forward and passes
    # straight-through gradients in backward. `canonicalize_fn` must keep
    # forward canonical AND preserve the custom_vjp backward rule.
    rng = np.random.default_rng(512)
    x = test_utils.random_bf16(rng, (16, 256))
    w = test_utils.random_bf16(rng, (256, 128))
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)

    @jax.custom_vjp
    def ste_quant_matmul(a, b):
      a_scale = jnp.maximum(jnp.max(jnp.abs(a), axis=-1, keepdims=True), 1e-7) / fp8_max
      b_scale = jnp.maximum(jnp.max(jnp.abs(b), axis=0, keepdims=True), 1e-7) / fp8_max
      aq = (a / a_scale).astype(jnp.float8_e4m3fn)
      bq = (b / b_scale).astype(jnp.float8_e4m3fn)
      out = jax.lax.dot_general(
          aq, bq, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
      )
      return (out * (a_scale * b_scale)).astype(jnp.bfloat16)

    def ste_fwd(a, b):
      return ste_quant_matmul(a, b), (a, b)

    def ste_bwd(res, g):
      a, b = res
      da = jnp.dot(g, b.T, preferred_element_type=jnp.float32).astype(a.dtype)
      db = jnp.dot(a.T, g, preferred_element_type=jnp.float32).astype(b.dtype)
      return da, db

    ste_quant_matmul.defvjp(ste_fwd, ste_bwd)

    @_canonicalize
    def forward(a, b):
      return ste_quant_matmul(a, b)

    # Forward is batch-invariant (T=1 matches T=16 bitwise).
    full = jax.jit(forward)(x, w)
    single = jax.jit(forward)(x[:1], w)
    test_utils.assert_bitwise_equal(single, full[:1])

    # Backward uses the preserved STE custom_vjp (non-zero, matches reference).
    (val, (da, db)) = jax.jit(
        jax.value_and_grad(
            lambda a, b: jnp.sum(forward(a, b).astype(jnp.float32)),
            argnums=(0, 1),
        )
    )(x, w)
    test_utils.assert_bitwise_equal(val, jnp.sum(full.astype(jnp.float32)))
    da_ref, db_ref = jax.grad(
        lambda a, b: jnp.sum(ste_quant_matmul(a, b).astype(jnp.float32)),
        argnums=(0, 1),
    )(x, w)
    np.testing.assert_allclose(
        np.asarray(da, np.float32), np.asarray(da_ref, np.float32), atol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(db, np.float32), np.asarray(db_ref, np.float32), atol=1e-2
    )
    self.assertGreater(float(jnp.max(jnp.abs(da))), 0.0)
    self.assertGreater(float(jnp.max(jnp.abs(db))), 0.0)

  def test_explicit_mesh_raises(self):
    x = jnp.zeros((8, 256), jnp.bfloat16)
    w = jnp.zeros((256, 128), jnp.bfloat16)
    mesh = test_utils.mesh((4,), ('fsdp',), jax.sharding.AxisType.Explicit)
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, 'Auto axes only'):
        _canonicalize(jnp.dot)(x, w)


if __name__ == '__main__':
  absltest.main()
