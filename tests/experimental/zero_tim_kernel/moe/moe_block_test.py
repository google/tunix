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
"""Zero-TIM MoE block gates: router / dispatch / experts / combine.

Bitwise on TPU (closeness in CPU interpret mode, see `_assert_same_bits`):
`B=1` rows equal their rows in a `B=N` call, a row's result does not
depend on its tile mates or on the tile size, expert parallelism equals the
single-device call on every schedule, masked rows do not route, routing
ties take the lowest expert index, and the VJP is finite and close to the
plain-JAX reference's. The attention half and the full layer are tested
with the megakernel (`megakernel/zerotim_moe_test.py`).
"""

import functools
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import mesh as mesh_lib
from tunix.experimental.zero_tim_kernel.moe import dispatch
from tunix.experimental.zero_tim_kernel.moe import expert_ffn
from tunix.experimental.zero_tim_kernel.moe import moe_block
from tunix.experimental.zero_tim_kernel.moe import moe_bwd
from tunix.experimental.zero_tim_kernel.moe import moe_decode
from tunix.experimental.zero_tim_kernel.moe import moe_params
from tunix.experimental.zero_tim_kernel.moe import router

# Small geometry (CPU-friendly) and the Qwen3-30B-A3B expert geometry with a
# few experts (TPU: production D / F / heads, fewer experts and layers).
SMALL = dict(d=256, qh=4, kh=2, e=8, f=256, k=2)
REAL = dict(d=2048, qh=32, kh=4, e=16, f=768, k=8)


def setUpModule():
  if '--xla_force_host_platform_device_count' not in os.environ.get(
      'XLA_FLAGS', ''
  ):
    try:
      jax.config.update('jax_num_cpu_devices', 2)
    except RuntimeError:
      # Shared pytest processes may already have initialized the CPU backend;
      # multi-device assertions skip if fewer than 2 devices exist.
      pass


def _interpret() -> bool:
  return jax.default_backend() != 'tpu'


_UINT_BY_ITEMSIZE = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _assert_same_bits(actual, desired):
  """Bitwise on TPU.

  Interpret mode only checks closeness: XLA:CPU rounding depends on how the
  (differently structured) kernels get fused, so CPU runs cannot certify
  bitwise identity across loop structures.

  Args:
    actual: The array under test.
    desired: The reference array.
  """
  actual, desired = np.asarray(actual), np.asarray(desired)
  if _interpret():
    np.testing.assert_allclose(
        actual.astype(np.float32),
        desired.astype(np.float32),
        rtol=5e-2,
        atol=5e-2,
    )
  else:
    if actual.dtype != desired.dtype:
      raise AssertionError(f'dtype {actual.dtype} != {desired.dtype}')
    if actual.shape != desired.shape:
      raise AssertionError(f'shape {actual.shape} != {desired.shape}')
    uint = _UINT_BY_ITEMSIZE[actual.dtype.itemsize]
    np.testing.assert_array_equal(actual.view(uint), desired.view(uint))


def moe_weights(key, d, e, f) -> moe_params.MoeParams:
  ks = jax.random.split(key, 4)
  w = lambda k, shape, scale: (
      jax.random.normal(k, shape, jnp.float32) * scale
  ).astype(jnp.bfloat16)
  return moe_params.MoeParams(
      w_router=w(ks[0], (d, e), d**-0.5),
      w_gate=w(ks[1], (e, d, f), d**-0.5),
      w_up=w(ks[2], (e, d, f), d**-0.5),
      w_down=w(ks[3], (e, f, d), f**-0.5),
  )


class MoeBlockTest(parameterized.TestCase):

  def _geom(self, name):
    g = dict(SMALL if name == 'small' else REAL)
    if name == 'real' and _interpret():
      self.skipTest('real geometry on TPU only')
    return g

  @parameterized.parameters('small', 'real')
  def test_moe_block_matches_reference_and_batch_invariant(self, name):
    g = self._geom(name)
    d, e, f, k = g['d'], g['e'], g['f'], g['k']
    mp = moe_weights(jax.random.PRNGKey(5), d, e, f)
    b, t = 4, 48
    x_mid = jax.random.normal(jax.random.PRNGKey(6), (b, t, d), jnp.float32)
    h2 = jax.random.normal(jax.random.PRNGKey(7), (b, t, d)).astype(
        jnp.bfloat16
    )
    fn = jax.jit(
        functools.partial(moe_block.moe_block, top_k=k, interpret=_interpret())
    )
    out = fn(x_mid, h2, mp)
    ref = moe_block.moe_block_reference(x_mid, h2, mp, top_k=k)
    np.testing.assert_allclose(
        np.asarray(out, np.float32),
        np.asarray(ref, np.float32),
        rtol=3e-2,
        atol=3e-2,
    )
    # L2: one row's result does not depend on its batch mates.
    out1 = fn(x_mid[:1], h2[:1], mp)
    _assert_same_bits(out1, out[:1])
    out_b = fn(x_mid[2:3], h2[2:3], mp)
    _assert_same_bits(out_b, out[2:3])
    # Tile size is schedule: the same bits at another row tile.
    out_tm = jax.jit(
        functools.partial(
            moe_block.moe_block, top_k=k, tm=128, interpret=_interpret()
        )
    )(x_mid, h2, mp)
    _assert_same_bits(out_tm, out)

  @parameterized.parameters('small', 'real')
  def test_moe_block_ep_equals_single_device(self, name):
    if _interpret():
      self.skipTest('ragged_all_to_all needs TPU devices')
    if jax.device_count() < 4:
      self.skipTest('needs 4 devices')
    g = self._geom(name)
    d, e, f, k = g['d'], g['e'], g['f'], g['k']
    mp = moe_weights(jax.random.PRNGKey(11), d, e, f)
    b, t = 3, 41  # 123 rows: not a multiple of 4 devices (padding path)
    x_mid = jax.random.normal(jax.random.PRNGKey(12), (b, t, d), jnp.float32)
    h2 = jax.random.normal(jax.random.PRNGKey(13), (b, t, d)).astype(
        jnp.bfloat16
    )
    fn = functools.partial(moe_block.moe_block, top_k=k)
    ref = jax.jit(fn)(x_mid, h2, mp)
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:4]).reshape(2, 2), ('fsdp', 'tp')
    )
    mesh1 = jax.sharding.Mesh(
        np.asarray(jax.devices()[:4]).reshape(1, 4), ('fsdp', 'tp')
    )
    meshes = [mesh, mesh1]
    n_all = jax.device_count()
    if n_all >= 8 and n_all % 2 == 0 and e % n_all == 0:
      # Every device (on a Pathways 2x2x2 slice: EP=8 across two hosts, eight
      # row segments per expert), the production sampler / trainer geometry.
      meshes.append(
          jax.sharding.Mesh(
              np.asarray(jax.devices()).reshape(2, n_all // 2), ('fsdp', 'tp')
          )
      )
    # Both EP schedules (replicated rows + one-hot psum for small steps,
    # ragged all-to-all exchange otherwise) must equal the single-device bits.
    # The schedule knobs are module globals read at trace time, so the trace
    # caches are cleared whenever one changes.
    orig = moe_block.REPLICATE_MAX_ENTRIES
    # Pre-routed rows (the attention half's fused router): both EP schedules
    # on `routing=` (padding rows idle) must give the same bits, with and
    # without a row mask.
    idx_r, w_r = router.route_rows(h2.reshape(-1, d), mp.w_router, k)
    routing = (idx_r.reshape(b, t, k), w_r.reshape(b, t, k))
    mask = jax.random.bernoulli(jax.random.PRNGKey(14), 0.6, (b, t))
    mask = mask.at[0, 0].set(True).at[2, 7].set(False)
    ref_masked = jax.jit(functools.partial(fn, row_mask=mask))(x_mid, h2, mp)
    try:
      for limit in (orig, 0):
        moe_block.REPLICATE_MAX_ENTRIES = limit
        jax.clear_caches()
        for m in meshes:
          with m:
            out = jax.jit(fn)(x_mid, h2, mp)
            out_r = jax.jit(functools.partial(fn, routing=routing))(
                x_mid, h2, mp
            )
            out_rm = jax.jit(
                functools.partial(fn, routing=routing, row_mask=mask)
            )(x_mid, h2, mp)
          _assert_same_bits(out, ref)
          _assert_same_bits(out_r, ref)
          _assert_same_bits(out_rm, ref_masked)
      # The exchange with the expert outputs returned by a separate kernel
      # instead of by the expert kernel itself: the same bits.
      moe_block.REPLICATE_MAX_ENTRIES = 0
      fused = expert_ffn.FUSED_RETURN
      try:
        expert_ffn.FUSED_RETURN = False
        jax.clear_caches()
        with mesh:
          out_sep = jax.jit(fn)(x_mid, h2, mp)
          out_sep_rm = jax.jit(
              functools.partial(fn, routing=routing, row_mask=mask)
          )(x_mid, h2, mp)
        _assert_same_bits(out_sep, ref)
        _assert_same_bits(out_sep_rm, ref_masked)
      finally:
        expert_ffn.FUSED_RETURN = fused
        jax.clear_caches()
      # Exchange path with every row routed to the first K experts (one
      # owner receives everything): bitwise at the worst-case capacity, and
      # a loud NaN poison when the sized-down receive buffer overflows.
      moe_block.REPLICATE_MAX_ENTRIES = 0
      # Positive rows and a large positive bias on the first K router columns
      # make those K logits dominate every row.
      h_hot = jnp.abs(h2)
      w_hot = mp.w_router.at[:, :k].add(jnp.bfloat16(64.0))
      mp_hot = moe_params.MoeParams(w_hot, mp.w_gate, mp.w_up, mp.w_down)
      idx_hot, _ = router.route_rows(h_hot.reshape(-1, d), w_hot, k)
      np.testing.assert_array_equal(
          np.sort(np.asarray(idx_hot), axis=1),
          np.broadcast_to(np.arange(k)[None], idx_hot.shape),
      )
      ref_hot = jax.jit(fn)(x_mid, h_hot, mp_hot)
      factor, min_rows = (
          dispatch.RECV_CAPACITY_FACTOR,
          dispatch.RECV_CAPACITY_MIN_ROWS,
      )
      try:
        dispatch.RECV_CAPACITY_FACTOR = None
        jax.clear_caches()
        with mesh:
          out_hot = jax.jit(fn)(x_mid, h_hot, mp_hot)
        _assert_same_bits(out_hot, ref_hot)
        # Capacity for a balanced routing only: the hot routing overflows.
        dispatch.RECV_CAPACITY_FACTOR, dispatch.RECV_CAPACITY_MIN_ROWS = 1.0, 0
        jax.clear_caches()
        with mesh:
          out_over = jax.jit(fn)(x_mid, h_hot, mp_hot)
        self.assertTrue(bool(jnp.all(jnp.isnan(out_over.astype(jnp.float32)))))
      finally:
        dispatch.RECV_CAPACITY_FACTOR = factor
        dispatch.RECV_CAPACITY_MIN_ROWS = min_rows
    finally:
      moe_block.REPLICATE_MAX_ENTRIES = orig
      jax.clear_caches()

    # Gradients: EP backward (ragged exchanges + grouped matmuls on the
    # owners) close to the single-device backward.
    def loss(a, hh, m):
      return jnp.sum(fn(a, hh, m).astype(jnp.float32) ** 2)

    g_ref = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
    with mesh:
      g_ep = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)

    def check_close(g, ref, what):
      for ga, gb in zip(
          jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(ref)
      ):
        na, nb = np.asarray(ga, np.float32), np.asarray(gb, np.float32)
        self.assertTrue(np.all(np.isfinite(na)), msg=f'{what} {ga.shape}')
        cos = float(
            np.sum(na * nb) / (np.linalg.norm(na) * np.linalg.norm(nb) + 1e-12)
        )
        self.assertGreater(cos, 0.99, msg=f'{what} {ga.shape}: cos={cos}')

    check_close(g_ep, g_ref, 'ep')

    # On pre-routed rows the EP backward recomputes the routing from `h2` and
    # the router weight as without `routing=`: the same gradients.
    def loss_routed(a, hh, m):
      return jnp.sum(fn(a, hh, m, routing=routing).astype(jnp.float32) ** 2)

    with mesh:
      g_ep_routed = jax.jit(jax.grad(loss_routed, argnums=(0, 1, 2)))(
          x_mid, h2, mp
      )
    for ga, gb in zip(
        jax.tree_util.tree_leaves(g_ep_routed), jax.tree_util.tree_leaves(g_ep)
    ):
      np.testing.assert_allclose(
          np.asarray(ga, np.float32),
          np.asarray(gb, np.float32),
          rtol=1e-3,
          atol=1e-3,
      )
    # Saved residuals (`SAVE_RESIDUALS`): the single-device, the replicated
    # and the exchange backward run on the forward's `(idx, w, back, layout)`
    # instead of recomputing them; same gradients within rounding of the
    # XLA glue (the Pallas kernels see identical inputs).
    orig_save = moe_block.SAVE_RESIDUALS
    try:
      moe_block.SAVE_RESIDUALS = True
      jax.clear_caches()
      g_saved = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
      for ga, gb in zip(
          jax.tree_util.tree_leaves(g_saved), jax.tree_util.tree_leaves(g_ref)
      ):
        np.testing.assert_allclose(
            np.asarray(ga, np.float32),
            np.asarray(gb, np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
      for limit in (orig, 0):
        moe_block.REPLICATE_MAX_ENTRIES = limit
        jax.clear_caches()
        with mesh:
          g_ep_saved = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
        check_close(g_ep_saved, g_ref, f'ep saved (replicate limit {limit})')
      # The exchange backward with the input cotangents returned by a separate
      # kernel instead of by the expert backward kernel: the same bits.
      fused = expert_ffn.FUSED_RETURN
      try:
        expert_ffn.FUSED_RETURN = False
        jax.clear_caches()
        with mesh:
          g_ep_sep = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
      finally:
        expert_ffn.FUSED_RETURN = fused
        jax.clear_caches()
      for ga, gb in zip(
          jax.tree_util.tree_leaves(g_ep_sep),
          jax.tree_util.tree_leaves(g_ep_saved),
      ):
        _assert_same_bits(ga, gb)
      # Backward overflow: every cotangent leaf is NaN, not a finite zero.
      moe_block.REPLICATE_MAX_ENTRIES = 0
      dispatch.RECV_CAPACITY_FACTOR, dispatch.RECV_CAPACITY_MIN_ROWS = 1.0, 0
      jax.clear_caches()
      with mesh:
        g_over = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(
            x_mid, h_hot, mp_hot
        )
      for ga in jax.tree_util.tree_leaves(g_over):
        self.assertTrue(
            bool(jnp.all(jnp.isnan(ga.astype(jnp.float32)))), msg=str(ga.shape)
        )
    finally:
      moe_block.SAVE_RESIDUALS = orig_save
      moe_block.REPLICATE_MAX_ENTRIES = orig
      dispatch.RECV_CAPACITY_FACTOR = factor
      dispatch.RECV_CAPACITY_MIN_ROWS = min_rows
      jax.clear_caches()

  @parameterized.parameters('small', 'real')
  def test_moe_block_row_mask(self, name):
    # Masked rows (the sampler's idle decode rows, prefill slot padding, and
    # the trainer's sequence padding) route to no expert: live rows keep their
    # bits, masked rows come out as bf16(x_mid) with exact VJP (d_x_mid = ct,
    # d_h2 = 0, zero d_params contribution even when h2[~mask] is NaN), and
    # identical hot-routed padding rows no longer overflow one owner's receive
    # capacity in forward or backward.
    g = self._geom(name)
    d, e, f, k = g['d'], g['e'], g['f'], g['k']
    mp = moe_weights(jax.random.PRNGKey(21), d, e, f)
    b, t = 3, 41
    x_mid = jax.random.normal(jax.random.PRNGKey(22), (b, t, d), jnp.float32)
    h2 = jax.random.normal(jax.random.PRNGKey(23), (b, t, d)).astype(
        jnp.bfloat16
    )
    ct = jax.random.normal(jax.random.PRNGKey(25), (b, t, d), jnp.float32)
    mask = jax.random.bernoulli(jax.random.PRNGKey(24), 0.4, (b, t))
    mask = mask.at[0, 0].set(True).at[1, 3].set(False)
    # A masked `-0.0` must stay `-0.0` on every schedule (the idle slots read
    # `-0.0`, the two-sided additive identity, like the replicated path).
    x_mid = x_mid.at[1, 3, 0].set(-0.0).at[1, 3, 1].set(0.0)
    # Masked h2 rows may even hold NaN without poisoning forward or backward.
    h2_nan = jnp.where(mask[:, :, None], h2, jnp.bfloat16(jnp.nan))
    interp = _interpret()
    fn = functools.partial(moe_block.moe_block, top_k=k, interpret=interp)
    fn_m = functools.partial(fn, row_mask=mask)
    ref = jax.jit(fn)(x_mid, h2, mp)
    x_bits = np.asarray(x_mid.astype(jnp.bfloat16)).view(np.uint16)
    m = np.asarray(mask)

    def check(out):
      o = np.asarray(out).view(np.uint16)
      np.testing.assert_array_equal(o[m], np.asarray(ref).view(np.uint16)[m])
      np.testing.assert_array_equal(o[~m], x_bits[~m])

    check(jax.jit(fn_m)(x_mid, h2_nan, mp))

    def ref_masked_loss(xm, hh, p):
      y = jnp.where(mask[:, :, None], fn(xm, hh, p), xm.astype(jnp.bfloat16))
      return jnp.sum(y.astype(jnp.float32) * ct)

    def masked_loss(xm, hh, p):
      return jnp.sum(fn_m(xm, hh, p).astype(jnp.float32) * ct)

    g_ref = jax.jit(jax.grad(ref_masked_loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
    orig_save = moe_block.SAVE_RESIDUALS
    try:
      for save_res in (False, True):
        moe_block.SAVE_RESIDUALS = save_res
        jax.clear_caches()
        g_got = jax.jit(jax.grad(masked_loss, argnums=(0, 1, 2)))(
            x_mid, h2_nan, mp
        )
        np.testing.assert_array_equal(
            np.asarray(g_got[0]), np.asarray(g_ref[0])
        )
        np.testing.assert_array_equal(
            np.asarray(g_got[0]),
            np.asarray(ct.astype(jnp.bfloat16), np.float32),
        )
        np.testing.assert_array_equal(np.asarray(g_got[1], np.float32)[~m], 0.0)
        np.testing.assert_allclose(
            np.asarray(g_got[1], np.float32)[m],
            np.asarray(g_ref[1], np.float32)[m],
            rtol=2e-2,
            atol=2e-2,
        )
        for ga, gb in zip(
            jax.tree_util.tree_leaves(g_got[2]),
            jax.tree_util.tree_leaves(g_ref[2]),
        ):
          np.testing.assert_allclose(
              np.asarray(ga, np.float32),
              np.asarray(gb, np.float32),
              rtol=2e-2,
              atol=2e-2,
          )
    finally:
      moe_block.SAVE_RESIDUALS = orig_save
      jax.clear_caches()

    if _interpret() or jax.device_count() < 4:
      return
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:4]).reshape(2, 2), ('fsdp', 'tp')
    )
    orig = moe_block.REPLICATE_MAX_ENTRIES
    factor, min_rows = (
        dispatch.RECV_CAPACITY_FACTOR,
        dispatch.RECV_CAPACITY_MIN_ROWS,
    )
    try:
      for limit in (orig, 0):
        moe_block.REPLICATE_MAX_ENTRIES = limit
        jax.clear_caches()
        with mesh:
          check(jax.jit(fn_m)(x_mid, h2_nan, mp))
      # Every row hot-routed to the first K experts with a receive capacity
      # for a balanced routing: unmasked it overflows (NaN poison, see
      # `test_moe_block_ep_equals_single_device`); masking all but a few rows
      # leaves an exchange that fits in both forward and backward.
      moe_block.REPLICATE_MAX_ENTRIES = 0
      dispatch.RECV_CAPACITY_FACTOR, dispatch.RECV_CAPACITY_MIN_ROWS = 1.0, 0
      jax.clear_caches()
      h_hot = jnp.abs(h2)
      w_hot = mp.w_router.at[:, :k].add(jnp.bfloat16(64.0))
      mp_hot = moe_params.MoeParams(w_hot, mp.w_gate, mp.w_up, mp.w_down)
      few = jnp.zeros((b, t), jnp.bool_).at[0, :3].set(True).at[2, 40].set(True)
      fm = np.asarray(few)
      ref_hot = jax.jit(fn)(x_mid, h_hot, mp_hot)
      fn_few = functools.partial(fn, row_mask=few)
      with mesh:
        out_hot = jax.jit(fn_few)(x_mid, h_hot, mp_hot)
      o, r = np.asarray(out_hot).view(np.uint16), np.asarray(ref_hot).view(
          np.uint16
      )
      np.testing.assert_array_equal(o[fm], r[fm])
      np.testing.assert_array_equal(o[~fm], x_bits[~fm])

      def ref_hot_loss(xm, hh, p):
        y = jnp.where(few[:, :, None], fn(xm, hh, p), xm.astype(jnp.bfloat16))
        return jnp.sum(y.astype(jnp.float32) * ct)

      def ep_hot_loss(xm, hh, p):
        return jnp.sum(fn_few(xm, hh, p).astype(jnp.float32) * ct)

      g_hot_ref = jax.jit(jax.grad(ref_hot_loss, argnums=(0, 1, 2)))(
          x_mid, h_hot, mp_hot
      )
      for save_res in (False, True):
        moe_block.SAVE_RESIDUALS = save_res
        jax.clear_caches()
        with mesh:
          g_hot_ep = jax.jit(jax.grad(ep_hot_loss, argnums=(0, 1, 2)))(
              x_mid, h_hot, mp_hot
          )
        np.testing.assert_array_equal(
            np.asarray(g_hot_ep[0]), np.asarray(g_hot_ref[0])
        )
        self.assertTrue(
            np.all(np.isfinite(np.asarray(g_hot_ep[1], np.float32)))
        )
        np.testing.assert_array_equal(
            np.asarray(g_hot_ep[1], np.float32)[~fm], 0.0
        )
        for ga, gb in zip(
            jax.tree_util.tree_leaves(g_hot_ep[2]),
            jax.tree_util.tree_leaves(g_hot_ref[2]),
        ):
          na, nb = np.asarray(ga, np.float32), np.asarray(gb, np.float32)
          self.assertTrue(np.all(np.isfinite(na)), msg=str(ga.shape))
          nrm = float(np.linalg.norm(nb))
          if nrm > 0.0:
            cos = float(np.sum(na * nb) / (np.linalg.norm(na) * nrm + 1e-12))
            self.assertGreater(cos, 0.99, msg=f'{ga.shape}: cos={cos}')
    finally:
      moe_block.SAVE_RESIDUALS = orig_save
      moe_block.REPLICATE_MAX_ENTRIES = orig
      dispatch.RECV_CAPACITY_FACTOR = factor
      dispatch.RECV_CAPACITY_MIN_ROWS = min_rows
      jax.clear_caches()

  @parameterized.parameters('small', 'real')
  def test_moe_decode_fast_edge_cases(self, name):
    # `DECODE_FAST=True` (`moe_decode`) vs `DECODE_FAST=False` (`send_layout` +
    # `expert_ffn`): exact uint16 parity on both CPU interpret and TPU across
    # odd row counts, `-0.0` live/masked rows, NaN masked `h2`, all-masked steps
    # (`nt == 0` on every expert), 100% hot routing (worst-case `cap_loc` on one
    # owner, empty experts on peers), stacked `layer=`, pre-routed `routing=`
    # (including duplicate expert ids), and multi-axis meshes.
    g = self._geom(name)
    d, e, f, k = g['d'], g['e'], g['f'], g['k']
    interp = _interpret()
    mp = moe_weights(jax.random.PRNGKey(31), d, e, f)
    mp2 = moe_weights(jax.random.PRNGKey(32), d, e, f)

    def same_uint16(a, b, msg=''):
      np.testing.assert_array_equal(
          np.asarray(a).view(np.uint16),
          np.asarray(b).view(np.uint16),
          err_msg=msg,
      )

    def run_ab(xm, hh, p, **kw):
      orig_fast = moe_block.DECODE_FAST
      try:
        outs = []
        for fast in (False, True):
          moe_block.DECODE_FAST = fast
          jax.clear_caches()
          outs.append(
              jax.jit(
                  functools.partial(
                      moe_block.moe_block, top_k=k, interpret=interp, **kw
                  )
              )(xm, hh, p)
          )
        return outs[0], outs[1]
      finally:
        moe_block.DECODE_FAST = orig_fast
        jax.clear_caches()

    # 1. Single-row, odd-row, signed-zero live & masked rows, NaN masked h2,
    #    all-False mask (`nt == 0` everywhere), hot routing, stacked `layer=`,
    #    and duplicate synthetic `routing=` ids.
    for b, t in ((1, 1), (1, 17), (3, 19)):
      xm = jax.random.normal(
          jax.random.PRNGKey(100 + b * t), (b, t, d), jnp.float32
      )
      hh = jax.random.normal(jax.random.PRNGKey(200 + b * t), (b, t, d)).astype(
          jnp.bfloat16
      )
      hh = hh.at[0, 0, :].set(jnp.bfloat16(-0.0))  # live all-`-0.0` row
      want, got = run_ab(xm, hh, mp)
      same_uint16(got, want, f'local ({b}, {t})')

    b, t = 2, 19
    xm = jax.random.normal(jax.random.PRNGKey(301), (b, t, d), jnp.float32)
    xm = xm.at[0, 1, 0].set(-0.0).at[1, 2, :8].set(-0.0)
    hh = jax.random.normal(jax.random.PRNGKey(302), (b, t, d)).astype(
        jnp.bfloat16
    )
    mask = jax.random.bernoulli(jax.random.PRNGKey(303), 0.5, (b, t))
    mask = mask.at[0, 0].set(True).at[0, 1].set(False).at[1, 2].set(False)
    hh_nan = jnp.where(mask[:, :, None], hh, jnp.bfloat16(jnp.nan))
    want_mask, got = run_ab(xm, hh_nan, mp, row_mask=mask)
    same_uint16(got, want_mask, 'masked + NaN + -0.0')

    # All-False mask: every expert on every core has `nt == 0`.
    zero_mask = jnp.zeros((b, t), jnp.bool_)
    want_zero, got = run_ab(xm, hh_nan, mp, row_mask=zero_mask)
    same_uint16(got, want_zero, 'all-False mask')
    same_uint16(got, xm.astype(jnp.bfloat16), 'all-False mask == bf16(x_mid)')

    # 100% hot routing to first K experts + stacked `layer=1`.
    hh_hot = jnp.abs(hh)
    w_hot = mp2.w_router.at[:, :k].add(jnp.bfloat16(64.0))
    mp2_hot = moe_params.MoeParams(w_hot, mp2.w_gate, mp2.w_up, mp2.w_down)
    mp_stack_hot = moe_params.MoeParams(*[
        jnp.stack([getattr(mp, nm), getattr(mp2_hot, nm)])
        for nm in ('w_router', 'w_gate', 'w_up', 'w_down')
    ])
    want_hot, got = run_ab(xm, hh_hot, mp_stack_hot, layer=jnp.int32(1))
    same_uint16(got, want_hot, 'hot + stacked layer=1')

    # Pre-routed `routing=` including duplicate expert ids on row 0 and NaN
    # weights on masked rows (must stay masked to `bf16(x_mid)`).
    idx_r, w_r = router.route_rows(
        hh.reshape(-1, d), mp.w_router, k, interpret=interp
    )
    idx_dup = idx_r.at[0, :].set(idx_r[0, 0]).reshape(b, t, k)
    w_nan = jnp.where(
        mask[:, :, None], w_r.reshape(b, t, k), jnp.float32(jnp.nan)
    )
    rt_dup = (idx_dup, w_nan)
    want_dup, got = run_ab(xm, hh_nan, mp, routing=rt_dup, row_mask=mask)
    same_uint16(got, want_dup, 'duplicate routing ids + NaN masked weights')
    xm_bf16 = xm.astype(jnp.bfloat16)
    mask_np = np.asarray(mask)
    same_uint16(
        np.asarray(got)[~mask_np],
        np.asarray(xm_bf16)[~mask_np],
        'NaN masked routing weights == bf16(x_mid)',
    )

    if interp or jax.device_count() < 4:
      return
    mesh2 = jax.sharding.Mesh(
        np.asarray(jax.devices()[:4]).reshape(2, 2), ('fsdp', 'tp')
    )
    mesh4 = jax.sharding.Mesh(
        np.asarray(jax.devices()[:4]).reshape(1, 2, 1, 2),
        ('dp', 'attn_dp', 'ep_extra', 'model'),
    )
    for m in (mesh2, mesh4):
      with m:
        want, got = run_ab(xm, hh_nan, mp, row_mask=mask)
        same_uint16(got, want, f'mesh {m.axis_names} masked')
        same_uint16(got, want_mask, f'mesh {m.axis_names} masked vs local')
        want, got = run_ab(xm, hh_nan, mp, row_mask=zero_mask)
        same_uint16(got, want, f'mesh {m.axis_names} all-False')
        same_uint16(got, want_zero, f'mesh {m.axis_names} all-False vs local')
        want, got = run_ab(xm, hh_hot, mp_stack_hot, layer=jnp.int32(1))
        same_uint16(got, want, f'mesh {m.axis_names} hot + stacked')
        same_uint16(
            got, want_hot, f'mesh {m.axis_names} hot + stacked vs local'
        )
        want, got = run_ab(xm, hh_nan, mp, routing=rt_dup, row_mask=mask)
        same_uint16(got, want, f'mesh {m.axis_names} dup routing')
        same_uint16(got, want_dup, f'mesh {m.axis_names} dup routing vs local')
    # `_forward_ep` with NaN weights on masked rows (force non-replicated EP).
    with mesh2:
      orig_rep = moe_block.REPLICATE_MAX_ENTRIES
      try:
        moe_block.REPLICATE_MAX_ENTRIES = 0
        jax.clear_caches()
        got_ep = jax.jit(
            functools.partial(
                moe_block.moe_block,
                top_k=k,
                interpret=interp,
                routing=rt_dup,
                row_mask=mask,
            )
        )(xm, hh_nan, mp)
      finally:
        moe_block.REPLICATE_MAX_ENTRIES = orig_rep
        jax.clear_caches()
      same_uint16(got_ep, want_dup, 'mesh2 _forward_ep dup routing')
      same_uint16(
          np.asarray(got_ep)[~mask_np],
          np.asarray(xm_bf16)[~mask_np],
          'mesh2 _forward_ep NaN masked weights == bf16(x_mid)',
      )
    # Decode boundary shapes on 4 devices: 64, 512, and 1024
    # (`DECODE_MAX_ROWS`).
    with mesh2:
      for n_rows in (64, 512, 1024):
        xm_n = jax.random.normal(
            jax.random.PRNGKey(400 + n_rows), (1, n_rows, d), jnp.float32
        )
        hh_n = jax.random.normal(
            jax.random.PRNGKey(500 + n_rows), (1, n_rows, d)
        ).astype(jnp.bfloat16)
        idx_n, w_n = router.route_rows(hh_n.reshape(-1, d), mp.w_router, k)
        rt_n = (idx_n.reshape(1, n_rows, k), w_n.reshape(1, n_rows, k))
        want, got = run_ab(xm_n, hh_n, mp, routing=rt_n)
        same_uint16(got, want, f'mesh2 n_rows={n_rows}')

  def test_expert_row_buckets_bitwise(self):
    """Row buckets are schedule: a tile computes only the rows it needs.

    The experts' last tiles land in every bucket of a 256-row tile (64, 128
    and 256 rows), next to full tiles and an empty expert; the outputs equal
    those of computing every tile in full.
    """
    self.assertEqual(expert_ffn.row_buckets(256), (64, 128, 256))
    self.assertEqual(expert_ffn.row_buckets(128), (32, 64, 128))
    self.assertEqual(expert_ffn.row_buckets(48), (48,))
    self.assertEqual(expert_ffn.row_buckets(16), (16,))
    d, f, tm = 256, 256, 256
    lens = [16, 80, 144, 272, 0, 512, 48, 336]
    seg_len = jnp.asarray(lens, jnp.int32)[:, None]
    seg_start = (jnp.cumsum(seg_len, axis=0) - seg_len).astype(jnp.int32)
    mp = moe_weights(jax.random.PRNGKey(41), d, len(lens), f)
    xs = jax.random.normal(jax.random.PRNGKey(42), (sum(lens), d)).astype(
        jnp.bfloat16
    )

    def run(buckets):
      orig = expert_ffn.ROW_BUCKETS
      expert_ffn.ROW_BUCKETS = buckets
      jax.clear_caches()
      try:
        return jax.jit(
            lambda x: expert_ffn.expert_ffn(
                x,
                seg_start,
                seg_len,
                mp.w_gate,
                mp.w_up,
                mp.w_down,
                tm=tm,
                interpret=_interpret(),
            )
        )(xs)
      finally:
        expert_ffn.ROW_BUCKETS = orig
        jax.clear_caches()

    full, bucketed = run(1), run(3)
    self.assertTrue(bool(jnp.all(jnp.isfinite(bucketed.astype(jnp.float32)))))
    _assert_same_bits(bucketed, full)

  def test_routing_ties_take_lowest_index(self):
    # Exact logit ties (one-hot rows pick one router weight row): the kernel's
    # top-k must take the lower expert index, and the weights renormalise.
    d, e = 128, 4
    h2 = jnp.zeros((2, d), jnp.bfloat16).at[0, 0].set(1.0).at[1, 1].set(1.0)
    w_r = jnp.zeros((d, e), jnp.bfloat16)
    w_r = w_r.at[0].set(jnp.array([1.0, 2.0, 2.0, 0.5], jnp.bfloat16))
    w_r = w_r.at[1].set(jnp.array([3.0, 3.0, 3.0, 3.0], jnp.bfloat16))
    idx, w = router.route_rows(h2, w_r, 2, interpret=_interpret())
    np.testing.assert_array_equal(np.asarray(idx), [[1, 2], [0, 1]])
    np.testing.assert_allclose(np.asarray(w), [[0.5, 0.5], [0.5, 0.5]])
    # Row 0 picks expert 1 (and row 1 picks expert 0) when K = 1.
    idx1, w1 = router.route_rows(h2, w_r, 1, interpret=_interpret())
    np.testing.assert_array_equal(np.asarray(idx1), [[1], [0]])
    np.testing.assert_allclose(np.asarray(w1), [[1.0], [1.0]])

  def test_moe_block_vjp_matches_reference(self):
    g = self._geom('small')
    d, e, f, k = g['d'], g['e'], g['f'], g['k']
    interp = _interpret()
    mp = moe_weights(jax.random.PRNGKey(61), d, e, f)
    b, t = 2, 16
    x_mid = jax.random.normal(jax.random.PRNGKey(62), (b, t, d), jnp.float32)
    h2 = jax.random.normal(jax.random.PRNGKey(63), (b, t, d)).astype(
        jnp.bfloat16
    )
    ct = jax.random.normal(jax.random.PRNGKey(64), (b, t, d), jnp.float32)

    def loss(xm, hh, p):
      y = moe_block.moe_block(xm, hh, p, top_k=k, interpret=interp)
      return jnp.sum(y.astype(jnp.float32) * ct)

    def ref_loss(xm, hh, p):
      y = moe_block.moe_block_reference(xm, hh, p, top_k=k)
      return jnp.sum(y.astype(jnp.float32) * ct)

    g_ref = jax.jit(jax.grad(ref_loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
    orig_save = moe_block.SAVE_RESIDUALS
    try:
      for save_res in (False, True):
        moe_block.SAVE_RESIDUALS = save_res
        jax.clear_caches()
        g_got = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
        np.testing.assert_array_equal(
            np.asarray(g_got[0]), np.asarray(g_ref[0])
        )
        for label, ga, gb in zip(
            ('h2', 'w_router', 'w_gate', 'w_up', 'w_down'),
            (g_got[1], *jax.tree_util.tree_leaves(g_got[2])),
            (g_ref[1], *jax.tree_util.tree_leaves(g_ref[2])),
            strict=True,
        ):
          na, nb = np.asarray(ga, np.float32), np.asarray(gb, np.float32)
          self.assertTrue(np.all(np.isfinite(na)), msg=label)
          cos = float(
              np.sum(na * nb)
              / (np.linalg.norm(na) * np.linalg.norm(nb) + 1e-12)
          )
          rel_l2 = float(np.linalg.norm(na - nb) / (np.linalg.norm(nb) + 1e-12))
          self.assertGreater(
              cos, 0.99, msg=f'{label} (save={save_res}): cos={cos}'
          )
          self.assertLess(
              rel_l2, 0.05, msg=f'{label} (save={save_res}): rel_l2={rel_l2}'
          )
    finally:
      moe_block.SAVE_RESIDUALS = orig_save
      jax.clear_caches()

  @parameterized.named_parameters(
      ('recompute', False),
      ('saved_residuals', True),
  )
  def test_moe_block_float32_master_weights_fwd_and_vjp(self, save_res):
    g = self._geom('small')
    d, e, f, k = g['d'], g['e'], g['f'], g['k']
    interp = _interpret()
    ks = jax.random.split(jax.random.PRNGKey(65), 4)
    mp_f32 = moe_params.MoeParams(
        w_router=jax.random.normal(ks[0], (d, e), jnp.float32) * (d**-0.5),
        w_gate=jax.random.normal(ks[1], (e, d, f), jnp.float32) * (d**-0.5),
        w_up=jax.random.normal(ks[2], (e, d, f), jnp.float32) * (d**-0.5),
        w_down=jax.random.normal(ks[3], (e, f, d), jnp.float32) * (f**-0.5),
    )
    mp_bf16 = jax.tree_util.tree_map(
        lambda a: a.astype(jnp.bfloat16), mp_f32
    )
    b, t = 2, 16
    x_mid = jax.random.normal(jax.random.PRNGKey(66), (b, t, d), jnp.float32)
    h2 = jax.random.normal(jax.random.PRNGKey(67), (b, t, d)).astype(
        jnp.bfloat16
    )
    ct = jax.random.normal(jax.random.PRNGKey(68), (b, t, d), jnp.float32)

    y_f32 = jax.jit(
        lambda p: moe_block.moe_block(x_mid, h2, p, top_k=k, interpret=interp)
    )(mp_f32)
    y_bf16 = jax.jit(
        lambda p: moe_block.moe_block(x_mid, h2, p, top_k=k, interpret=interp)
    )(mp_bf16)
    y_ref = jax.jit(
        lambda p: moe_block.moe_block_reference(x_mid, h2, p, top_k=k)
    )(mp_f32)
    self.assertEqual(y_f32.dtype, jnp.bfloat16)
    _assert_same_bits(y_f32, y_bf16)
    np.testing.assert_allclose(
        np.asarray(y_f32, np.float32),
        np.asarray(y_ref, np.float32),
        rtol=5e-2,
        atol=5e-2,
    )

    def loss(xm, hh, p):
      y = moe_block.moe_block(xm, hh, p, top_k=k, interpret=interp)
      return jnp.sum(y.astype(jnp.float32) * ct)

    def ref_loss(xm, hh, p):
      y = moe_block.moe_block_reference(xm, hh, p, top_k=k)
      return jnp.sum(y.astype(jnp.float32) * ct)

    g_ref = jax.jit(jax.grad(ref_loss, argnums=(0, 1, 2)))(x_mid, h2, mp_f32)
    orig_save = moe_block.SAVE_RESIDUALS
    try:
      moe_block.SAVE_RESIDUALS = save_res
      jax.clear_caches()
      g_got = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp_f32)
      np.testing.assert_array_equal(np.asarray(g_got[0]), np.asarray(g_ref[0]))
      for leaf_name, leaf_grad in zip(
          ('w_router', 'w_gate', 'w_up', 'w_down'),
          g_got[2].as_tuple(),
          strict=True,
      ):
        self.assertEqual(
            leaf_grad.dtype,
            jnp.float32,
            msg=f'{leaf_name} (save={save_res}) dtype',
        )
      for label, ga, gb in zip(
          ('h2', 'w_router', 'w_gate', 'w_up', 'w_down'),
          (g_got[1], *g_got[2].as_tuple()),
          (g_ref[1], *g_ref[2].as_tuple()),
          strict=True,
      ):
        na, nb = np.asarray(ga, np.float32), np.asarray(gb, np.float32)
        self.assertTrue(np.all(np.isfinite(na)), msg=label)
        cos = float(
            np.sum(na * nb)
            / (np.linalg.norm(na) * np.linalg.norm(nb) + 1e-12)
        )
        rel_l2 = float(np.linalg.norm(na - nb) / (np.linalg.norm(nb) + 1e-12))
        self.assertGreater(
            cos, 0.99, msg=f'{label} (save={save_res}): cos={cos}'
        )
        self.assertLess(
            rel_l2, 0.05, msg=f'{label} (save={save_res}): rel_l2={rel_l2}'
        )
    finally:
      moe_block.SAVE_RESIDUALS = orig_save
      jax.clear_caches()

  def test_ep_plan_cpu(self):
    # `ep_plan` is pure index arithmetic and runs on CPU TAP presubmits.
    # 2 devices, 2 local experts per device (4 global experts).
    all_sizes = jnp.array([[3, 17, 0, 16], [16, 1, 32, 5]], dtype=jnp.int32)
    # Padded counts (ALIGN=16): dev0 -> [16, 32, 0, 16],
    # dev1 -> [16, 16, 32, 16].
    # Owner 0 gets 48 from dev0 + 32 from dev1 = 80 rows.
    # Owner 1 gets 16 from dev0 + 48 from dev1 = 64 rows.
    plan0 = dispatch.ep_plan(
        all_sizes, me=jnp.int32(0), n_dev=2, e_loc=2, recv_max=96
    )
    self.assertFalse(bool(plan0.overflow))
    np.testing.assert_array_equal(np.asarray(plan0.send), [[48, 16], [32, 48]])
    np.testing.assert_array_equal(
        np.asarray(plan0.seg_len), [[16, 16], [32, 16]]
    )
    np.testing.assert_array_equal(
        np.asarray(plan0.seg_start), [[0, 48], [16, 64]]
    )
    np.testing.assert_array_equal(
        np.asarray(plan0.back_start), [[0, 0], [16, 16]]
    )
    # Non-zero `me=1` exercises non-zero `sent_from` in `back_start`.
    plan1 = dispatch.ep_plan(
        all_sizes, me=jnp.int32(1), n_dev=2, e_loc=2, recv_max=96
    )
    self.assertFalse(bool(plan1.overflow))
    np.testing.assert_array_equal(
        np.asarray(plan1.seg_len), [[0, 32], [16, 16]]
    )
    np.testing.assert_array_equal(
        np.asarray(plan1.seg_start), [[0, 16], [0, 48]]
    )
    np.testing.assert_array_equal(
        np.asarray(plan1.back_start), [[48, 32], [48, 64]]
    )
    val = jnp.ones((4,), jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(dispatch.nan_on_overflow(plan0, val)), np.ones((4,))
    )

    # Tight recv_max triggers overflow and poisons values with NaN.
    plan_ovf = dispatch.ep_plan(
        all_sizes, me=jnp.int32(0), n_dev=2, e_loc=2, recv_max=64
    )
    self.assertTrue(bool(plan_ovf.overflow))
    np.testing.assert_array_equal(np.asarray(plan_ovf.send), [[0, 0], [0, 0]])
    np.testing.assert_array_equal(
        np.asarray(plan_ovf.seg_len), [[0, 0], [0, 0]]
    )
    np.testing.assert_array_equal(
        np.asarray(plan_ovf.padded), np.zeros((2, 4), dtype=np.int32)
    )
    self.assertTrue(
        bool(jnp.all(jnp.isnan(dispatch.nan_on_overflow(plan_ovf, val))))
    )

  def test_active_mesh_contexts(self):
    self.assertIsNone(mesh_lib.active_mesh())
    with jax.sharding.use_abstract_mesh(
        jax.sharding.AbstractMesh((1,), ('tp',))
    ):
      self.assertIsNone(mesh_lib.active_mesh())
    multi_abstract = jax.sharding.AbstractMesh((2, 2), ('fsdp', 'tp'))
    with jax.sharding.use_abstract_mesh(multi_abstract):
      self.assertEqual(mesh_lib.active_mesh(), multi_abstract)

    devs = jax.devices()
    single_concrete = jax.sharding.Mesh(np.asarray(devs[:1]), ('tp',))
    with jax.set_mesh(single_concrete):
      self.assertIsNone(mesh_lib.active_mesh())

    if len(devs) < 2:
      self.skipTest('needs at least 2 devices for concrete multi-device mesh')

    outer_mesh = jax.sharding.Mesh(np.asarray(devs[:2]), ('outer',))
    inner_mesh = jax.sharding.Mesh(np.asarray(devs[:2]), ('inner',))

    def _capture_in_jit():
      seen = []

      @jax.jit
      def _f(x):
        seen.append(mesh_lib.active_mesh())
        return x

      _f(jnp.zeros((1,), jnp.float32)).block_until_ready()
      return seen[0]

    # `jax.set_mesh`: concrete `Mesh` outside jit, `AbstractMesh` inside jit.
    with jax.set_mesh(inner_mesh):
      eager = mesh_lib.active_mesh()
      self.assertIsInstance(eager, jax.sharding.Mesh)
      self.assertEqual(eager, inner_mesh)
      self.assertEqual(_capture_in_jit(), inner_mesh.abstract_mesh)

    # Legacy `with mesh:` still resolves when no `jax.set_mesh` is active.
    with outer_mesh:
      self.assertEqual(mesh_lib.active_mesh(), outer_mesh)
      self.assertEqual(_capture_in_jit(), outer_mesh)
      # Nested `jax.set_mesh` takes precedence over outer `with mesh:`.
      with jax.set_mesh(inner_mesh):
        eager_nested = mesh_lib.active_mesh()
        self.assertIsInstance(eager_nested, jax.sharding.Mesh)
        self.assertEqual(eager_nested, inner_mesh)
        self.assertEqual(_capture_in_jit(), inner_mesh.abstract_mesh)
      # Inner 1-device `jax.set_mesh` overrides outer multi-device `with mesh:`.
      with jax.set_mesh(single_concrete):
        self.assertIsNone(mesh_lib.active_mesh())
        self.assertIsNone(_capture_in_jit())

  def test_moe_block_vjp_preserves_bf16_x_mid_dtype(self):
    g = self._geom('small')
    d, e, f, k = g['d'], g['e'], g['f'], g['k']
    interp = _interpret()
    mp = moe_weights(jax.random.PRNGKey(51), d, e, f)
    b, t = 2, 16
    x_mid = jax.random.normal(jax.random.PRNGKey(52), (b, t, d)).astype(
        jnp.bfloat16
    )
    h2 = jax.random.normal(jax.random.PRNGKey(53), (b, t, d)).astype(
        jnp.bfloat16
    )
    ct = jax.random.normal(jax.random.PRNGKey(54), (b, t, d), jnp.float32)

    def loss(xm, hh, p):
      y = moe_block.moe_block(xm, hh, p, top_k=k, interpret=interp)
      return jnp.sum(y.astype(jnp.float32) * ct)

    def ref_loss(xm, hh, p):
      y = moe_block.moe_block_reference(xm, hh, p, top_k=k)
      return jnp.sum(y.astype(jnp.float32) * ct)

    g_ref = jax.jit(jax.grad(ref_loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
    orig_save = moe_block.SAVE_RESIDUALS
    orig_rep = moe_block.REPLICATE_MAX_ENTRIES
    try:
      for save_res in (False, True):
        moe_block.SAVE_RESIDUALS = save_res
        moe_block.REPLICATE_MAX_ENTRIES = orig_rep
        jax.clear_caches()
        g_loc = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
        self.assertEqual(g_loc[0].dtype, jnp.bfloat16)
        self.assertEqual(g_loc[1].dtype, jnp.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(g_loc[0]).view(np.uint16),
            np.asarray(g_ref[0]).view(np.uint16),
        )
        if not interp and jax.device_count() >= 4:
          mesh = jax.sharding.Mesh(
              np.asarray(jax.devices()[:4]).reshape(2, 2), ('fsdp', 'tp')
          )
          # Exercise both replicated and full-EP (`moe_bwd_ep` /
          # `moe_bwd_ep_saved`) backward paths.
          for rep_max in (orig_rep, 0):
            moe_block.REPLICATE_MAX_ENTRIES = rep_max
            jax.clear_caches()
            with mesh:
              g_ep = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
            self.assertEqual(g_ep[0].dtype, jnp.bfloat16)
            self.assertEqual(g_ep[1].dtype, jnp.bfloat16)
            np.testing.assert_array_equal(
                np.asarray(g_ep[0]).view(np.uint16),
                np.asarray(g_ref[0]).view(np.uint16),
            )
    finally:
      moe_block.SAVE_RESIDUALS = orig_save
      moe_block.REPLICATE_MAX_ENTRIES = orig_rep
      jax.clear_caches()

  @parameterized.named_parameters(
      ('unset', None, True),
      ('zero', '0', False),
      ('one', '1', True),
  )
  def test_decode_fast_env_valid(self, env_val, expected):
    with mock.patch.dict(os.environ, {}, clear=False):
      if env_val is None:
        os.environ.pop('ZEROTIM_MOE_DECODE_FAST', None)
      else:
        os.environ['ZEROTIM_MOE_DECODE_FAST'] = env_val
      self.assertEqual(moe_block._decode_fast_default(), expected)

  @parameterized.named_parameters(
      ('empty', ''),
      ('true', 'true'),
      ('two', '2'),
  )
  def test_decode_fast_env_invalid(self, bad):
    with mock.patch.dict(os.environ, {'ZEROTIM_MOE_DECODE_FAST': bad}):
      with self.assertRaisesRegex(ValueError, 'ZEROTIM_MOE_DECODE_FAST'):
        moe_block._decode_fast_default()

  @parameterized.named_parameters(
      ('zero', 0),
      ('negative', -16),
      ('unaligned', 8),
  )
  def test_check_segments_rejects_invalid_tm(self, tm):
    e = SMALL['e']
    zeros = jnp.zeros((e, 1), jnp.int32)
    with self.assertRaisesRegex(ValueError, 'positive multiple'):
      expert_ffn.check_segments(zeros, zeros, e, tm=tm)

  @parameterized.named_parameters(
      ('tm_zero', 0, 16, 'tm=.*positive multiple'),
      ('tm_negative', -16, 16, 'tm=.*positive multiple'),
      ('cap_loc_zero', 16, 0, 'cap_loc=.*positive multiple'),
      ('cap_loc_negative', 16, -16, 'cap_loc=.*positive multiple'),
  )
  def test_moe_decode_ffn_rejects_non_positive_tile_or_cap(
      self, tm, cap_loc, msg_re
  ):
    d, e, f = SMALL['d'], SMALL['e'], SMALL['f']
    h_all = jnp.zeros((16, d), jnp.bfloat16)
    rank = jnp.full((e, 16), -1, jnp.int32)
    padded = jnp.zeros((e,), jnp.int32)
    out_off = jnp.zeros((e,), jnp.int32)
    mp = moe_weights(jax.random.PRNGKey(70), d, e, f)
    with self.assertRaisesRegex(ValueError, msg_re):
      moe_decode.moe_decode_ffn(
          h_all,
          rank,
          padded,
          out_off,
          mp.w_gate,
          mp.w_up,
          mp.w_down,
          cap_loc=cap_loc,
          tm=tm,
          interpret=_interpret(),
      )

  @parameterized.named_parameters(
      ('d_mismatch', 'd'),
      ('w_up_mismatch', 'w_up'),
      ('w_down_mismatch', 'w_down'),
  )
  def test_expert_table_shape_guards(self, bad_field):
    d, e, f, k = SMALL['d'], SMALL['e'], SMALL['f'], SMALL['k']
    interp = _interpret()
    mp = moe_weights(jax.random.PRNGKey(71), d, e, f)
    if bad_field == 'd':
      bad_mp = moe_params.MoeParams(
          mp.w_router, mp.w_gate[:, :-1, :], mp.w_up[:, :-1, :], mp.w_down
      )
    elif bad_field == 'w_up':
      bad_mp = moe_params.MoeParams(
          mp.w_router, mp.w_gate, mp.w_up[:, :, :-1], mp.w_down
      )
    else:
      bad_mp = moe_params.MoeParams(
          mp.w_router, mp.w_gate, mp.w_up, mp.w_down[:, :-1, :]
      )
    xm = jnp.zeros((2, 4, d), jnp.float32)
    hh = jnp.zeros((2, 4, d), jnp.bfloat16)
    orig_fast = moe_block.DECODE_FAST
    try:
      for fast in (True, False):
        moe_block.DECODE_FAST = fast
        with self.assertRaisesRegex(ValueError, 'expert table shape mismatch'):
          moe_block.moe_block(xm, hh, bad_mp, top_k=k, interpret=interp)
    finally:
      moe_block.DECODE_FAST = orig_fast
    xs = jnp.zeros((16, d), jnp.bfloat16)
    segs = jnp.zeros((e, 1), jnp.int32)
    with self.assertRaisesRegex(ValueError, 'expert table shape mismatch'):
      moe_bwd.expert_bwd(
          xs,
          xs,
          segs,
          segs,
          bad_mp.w_gate,
          bad_mp.w_up,
          bad_mp.w_down,
          interpret=interp,
      )

  def test_input_shape_and_top_k_guards(self):
    d, e, f, k = SMALL['d'], SMALL['e'], SMALL['f'], SMALL['k']
    interp = _interpret()
    mp = moe_weights(jax.random.PRNGKey(72), d, e, f)
    xm = jnp.zeros((2, 4, d), jnp.float32)
    hh_bad = jnp.zeros((4, 2, d), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, 'top_k=0'):
      router.route_rows(hh_bad.reshape(-1, d), mp.w_router, 0, interpret=interp)
    with self.assertRaisesRegex(ValueError, 'h2 must match x_mid shape'):
      moe_block.moe_block(xm, hh_bad, mp, top_k=k, interpret=interp)
    with self.assertRaisesRegex(ValueError, 'h2 must match x_mid shape'):
      moe_block.moe_block_reference(xm, hh_bad, mp, top_k=k)


if __name__ == '__main__':
  absltest.main()
