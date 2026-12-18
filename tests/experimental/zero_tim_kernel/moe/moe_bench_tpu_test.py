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
"""TPU-only attribution benchmark of the MoE block (`moe_block`).

Times one Qwen3-30B-A3B MoE layer (`D=2048, F=768, E=128, K=8`) on 4 chips
(`EP=4`, `Mesh(2, 2)`) at the three row counts the stacks run it with, and
breaks the forward into its stages by timing partial pipelines:

* `router`: `route_rows` alone (per-device rows).
* `glue`: router + sorts + `all_gather(sizes)` + the row exchanges + every
  gather / scatter, with the expert kernel replaced by the identity.
* `experts`: the expert kernel alone on one device, random routing over the
  local experts in the padded send layout (`dispatch.send_layout` +
  `dispatch.send_rows`).
* `full`: the production `moe_block`.
* `fwd_bwd`: `jax.grad` through the custom VJP (training shape only).

Numbers are printed; read them from the shard logs. Pure measurement: no
assertion depends on the timings. The run also prints digests of the block's
outputs and gradients (`[moe-digest ...]`) to compare before and after a
change; the inputs are drawn on the host (`_inputs`), so the digests do not
depend on `jax.random`.
"""

import contextlib
import functools
import glob
import hashlib
import os
import time
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.moe import dispatch
from tunix.experimental.zero_tim_kernel.moe import expert_ffn
from tunix.experimental.zero_tim_kernel.moe import moe_block
from tunix.experimental.zero_tim_kernel.moe import moe_bwd
from tunix.experimental.zero_tim_kernel.moe import moe_decode
from tunix.experimental.zero_tim_kernel.moe import moe_params
from tunix.experimental.zero_tim_kernel.moe import router

D, F, E, K = 2048, 768, 128, 8
N_DEV = 4
# (name, total rows): decode (16 rows / device on 2x2x2), the production
# decode step at `max_num_seqs=128 x attn_dp=4` (512 rows), serving prefill
# (8 x 1024 slots + decode rows per 2x2x2 device), training (8 x 4096 / 8).
SHAPES = (
    ('decode', 64),
    ('decode512', 512),
    ('prefill', 4160),
    ('train', 16384),
)


def setUpModule():
  if (
      'ZEROTIM_RUN_BENCH' not in os.environ
      or os.environ['ZEROTIM_RUN_BENCH'] != '1'
  ):
    raise absltest.SkipTest('Set ZEROTIM_RUN_BENCH=1 to run TPU benchmarks.')
  test_utils.configure_cpu(num_devices=N_DEV)


def _digest(x) -> str:
  """Short sha256 of an array's bytes (before / after bit comparisons)."""
  return hashlib.sha256(
      np.ascontiguousarray(np.asarray(x)).tobytes()
  ).hexdigest()[:16]


@contextlib.contextmanager
def _knob(module, name: str, value):
  """Sets a module-level schedule knob (read at trace time) for the block."""
  orig = getattr(module, name)
  setattr(module, name, value)
  jax.clear_caches()
  try:
    yield
  finally:
    setattr(module, name, orig)
    jax.clear_caches()


def _bench_loop(step, carry, *consts, reps_in=8, reps=5):
  """Device time per `step`: `reps_in` chained calls inside one jit.

  `step(carry, *consts) -> carry` (same shape / dtype), so the loop cannot be
  dead-code-eliminated and one host dispatch covers `reps_in` calls.
  """
  run = jax.jit(
      lambda c, *k: jax.lax.fori_loop(0, reps_in, lambda _, cc: step(cc, *k), c)
  )
  jax.block_until_ready(run(carry, *consts))
  t0 = time.perf_counter()
  for _ in range(reps):
    jax.block_until_ready(run(carry, *consts))
  return (time.perf_counter() - t0) / reps / reps_in * 1e3


def _host_normal(rng: np.random.RandomState, shape, scale: float = 1.0):
  """`shape` f32 normals drawn on the host from `rng`."""
  return (rng.standard_normal(size=shape) * scale).astype(np.float32)


def _inputs(n_rows: int):
  """`(params bf16, x_mid [1, n_rows, D] f32, h2 [1, n_rows, D] bf16)`.

  Drawn on the host with `numpy.random.RandomState`, whose bit stream is
  frozen, so the digests of the block's outputs move only when the kernels'
  bits move. `jax.random.normal` is not stable across JAX versions (its
  `erf_inv` changed between 0.12.1 and 0.12.2).
  """
  bf16 = jnp.bfloat16
  rng = np.random.RandomState(1)
  mp = moe_params.MoeParams(
      w_router=jnp.asarray(_host_normal(rng, (D, E), D**-0.5).astype(bf16)),
      w_gate=jnp.asarray(_host_normal(rng, (E, D, F), D**-0.5).astype(bf16)),
      w_up=jnp.asarray(_host_normal(rng, (E, D, F), D**-0.5).astype(bf16)),
      w_down=jnp.asarray(_host_normal(rng, (E, F, D), F**-0.5).astype(bf16)),
  )
  x_mid = _host_normal(np.random.RandomState(2), (1, n_rows, D))
  h2 = _host_normal(np.random.RandomState(3), (1, n_rows, D)).astype(bf16)
  return mp, jnp.asarray(x_mid), jnp.asarray(h2)


class MoeBenchTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu' or jax.device_count() < N_DEV:
      self.skipTest('TPU benchmark on 4 chips.')
    self.mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:N_DEV]).reshape(2, 2), ('fsdp', 'tp')
    )

  def _place(self, mp, x_mid, h2):
    p = jax.sharding.PartitionSpec
    ns = lambda spec: jax.sharding.NamedSharding(self.mesh, spec)
    ep = p(('fsdp', 'tp'), None, None)
    mp = moe_params.MoeParams(
        w_router=jax.device_put(mp.w_router, ns(p(None, None))),
        w_gate=jax.device_put(mp.w_gate, ns(ep)),
        w_up=jax.device_put(mp.w_up, ns(ep)),
        w_down=jax.device_put(mp.w_down, ns(ep)),
    )
    rows = ns(p(None, ('fsdp', 'tp'), None))
    return mp, jax.device_put(x_mid, rows), jax.device_put(h2, rows)

  @parameterized.named_parameters(*((n, n, r) for n, r in SHAPES))
  def test_moe_block_attribution(self, name, n_rows):
    mp, x_mid, h2 = _inputs(n_rows)
    print(
        f'[moe-digest {name}] inputs: x_mid={_digest(x_mid)} h2={_digest(h2)}'
        f' w_router={_digest(mp.w_router)} w_gate={_digest(mp.w_gate)}'
        f' w_up={_digest(mp.w_up)} w_down={_digest(mp.w_down)}'
    )
    mp0, x0, h0 = mp, x_mid, h2  # single-device copies (all experts local)
    mp, x_mid, h2 = self._place(mp, x_mid, h2)
    n_loc = n_rows // N_DEV
    e_loc = E // N_DEV
    send_max = dispatch.send_capacity(n_loc, K, E)
    recv_max = dispatch.recv_capacity(n_loc, K, e_loc, N_DEV)
    print(
        f'[moe-bench {name}] rows/device={n_loc} expert-rows/device='
        f'{n_loc * K} send_max={send_max} ({send_max * D * 2 / 2**20:.0f}'
        f' MiB) recv_max={recv_max} ({recv_max * D * 2 / 2**20:.0f} MiB)'
    )

    def full_step(hh, a, m):
      return moe_block.moe_block(a, hh, m, top_k=K)

    # Output digests: the single-device call and the EP call must agree, and
    # a schedule change must leave both digests unchanged.
    out_loc = jax.jit(full_step)(h0, x0, mp0)
    with self.mesh:
      out_ep = jax.jit(full_step)(h2, x_mid, mp)
    same = np.array_equal(
        np.asarray(out_loc).view(np.uint16), np.asarray(out_ep).view(np.uint16)
    )
    print(
        f'[moe-digest {name}] fwd local={_digest(out_loc)}'
        f' ep={_digest(out_ep)} ep==local: {bool(same)}'
    )

    with self.mesh:
      ms_full = _bench_loop(full_step, h2, x_mid, mp)
      # Row buckets off (every tile computes all `tm` rows): time and bits.
      with _knob(expert_ffn, 'ROW_BUCKETS', 1):
        ms_full_1b = _bench_loop(full_step, h2, x_mid, mp)
        out_1b = jax.jit(full_step)(h2, x_mid, mp)
      print(
          f'[moe-buckets {name}] full: ROW_BUCKETS={expert_ffn.ROW_BUCKETS}'
          f' {ms_full:.3f} ms | ROW_BUCKETS=1 {ms_full_1b:.3f} ms'
          f' (digest {_digest(out_1b)})'
      )
      # Return exchange as its own kernel instead of fused into the experts.
      with _knob(expert_ffn, 'FUSED_RETURN', False):
        ms_full_sep = _bench_loop(full_step, h2, x_mid, mp)
        out_sep = jax.jit(full_step)(h2, x_mid, mp)
      print(
          f'[moe-fused {name}] full: fused return {ms_full:.3f} ms |'
          f' separate return {ms_full_sep:.3f} ms (digest {_digest(out_sep)})'
      )
      # Glue only: identity instead of the expert kernel (same sorts / masks,
      # collectives, gathers and combine as production).
      orig = expert_ffn.expert_ffn
      orig_dec = moe_decode.moe_decode_ffn
      expert_ffn.expert_ffn = lambda xs, *a, **k: xs
      moe_decode.moe_decode_ffn = (
          lambda h_all, *a, cap_loc, **k: jnp.broadcast_to(
              h_all[:1], (cap_loc, int(h_all.shape[1]))
          )
      )
      jax.clear_caches()  # module-level knobs are read at trace time
      try:
        # The stub returns rows in the owners' layout: keep the return exchange.
        with _knob(expert_ffn, 'FUSED_RETURN', False):
          ms_glue = _bench_loop(full_step, h2, x_mid, mp)
      finally:
        expert_ffn.expert_ffn = orig
        moe_decode.moe_decode_ffn = orig_dec
        jax.clear_caches()

      if n_rows <= moe_decode.DECODE_MAX_ROWS:
        # Also attribute the fused-router (`routing=`) path and compare against
        # `DECODE_FAST=False` (`send_layout` + `send_rows` replicated baseline).
        rows_spec = jax.sharding.NamedSharding(
            self.mesh, jax.sharding.PartitionSpec(None, ('fsdp', 'tp'), None)
        )
        idx_host, w_host = router.route_rows(
            jnp.asarray(np.asarray(h2)[0]),
            jnp.asarray(np.asarray(mp.w_router)),
            K,
        )
        rt = (
            jax.device_put(idx_host.reshape(1, n_rows, K), rows_spec),
            jax.device_put(w_host.reshape(1, n_rows, K), rows_spec),
        )

        mask_spec = jax.sharding.NamedSharding(
            self.mesh, jax.sharding.PartitionSpec(None, ('fsdp', 'tp'))
        )
        rm = jax.device_put(jnp.ones((1, n_rows), jnp.bool_), mask_spec)

        def pre_step(hh, a, m, r):
          return moe_block.moe_block(a, hh, m, top_k=K, routing=r)

        def pre_mask_step(hh, a, m, r, mask):
          return moe_block.moe_block(
              a, hh, m, top_k=K, routing=r, row_mask=mask
          )

        ms_pre_full = _bench_loop(pre_step, h2, x_mid, mp, rt)
        ms_pre_mask = _bench_loop(pre_mask_step, h2, x_mid, mp, rt, rm)
        moe_decode.moe_decode_ffn = (
            lambda h_all, *a, cap_loc, **k: jnp.broadcast_to(
                h_all[:1], (cap_loc, int(h_all.shape[1]))
            )
        )
        jax.clear_caches()
        try:
          ms_pre_glue = _bench_loop(pre_step, h2, x_mid, mp, rt)
        finally:
          moe_decode.moe_decode_ffn = orig_dec
          jax.clear_caches()

        orig_fast = moe_block.DECODE_FAST
        moe_block.DECODE_FAST = False
        jax.clear_caches()
        try:
          ms_leg_full = _bench_loop(full_step, h2, x_mid, mp)
          ms_leg_pre = _bench_loop(pre_step, h2, x_mid, mp, rt)
          ms_leg_pre_mask = _bench_loop(pre_mask_step, h2, x_mid, mp, rt, rm)
          expert_ffn.expert_ffn = lambda xs, *a, **k: xs
          jax.clear_caches()
          try:
            ms_leg_glue = _bench_loop(full_step, h2, x_mid, mp)
            ms_leg_pre_glue = _bench_loop(pre_step, h2, x_mid, mp, rt)
          finally:
            expert_ffn.expert_ffn = orig
            jax.clear_caches()
        finally:
          moe_block.DECODE_FAST = orig_fast
          jax.clear_caches()
        cap_loc = moe_decode.decode_capacity(n_rows, K, e_loc)

        def layout_step(ii):
          rk, pd, oo, sk = moe_decode.decode_local_layout(ii, 0, e_loc, cap_loc)
          keep = (
              (rk[0, 0] + pd[0] + oo[0] + sk[0]) == jnp.int32(1 << 30)
          ).astype(jnp.int32)
          return ii ^ keep.reshape(1, 1)

        ms_dec_layout = _bench_loop(layout_step, idx_host)
        print(
            f'[moe-bench {name} A/B] DECODE_FAST=True: full={ms_full:.3f} ms'
            f' (glue={ms_glue:.3f} ms), prerouted={ms_pre_full:.3f} ms'
            f' (glue={ms_pre_glue:.3f} ms, masked={ms_pre_mask:.3f} ms,'
            f' layout={ms_dec_layout:.3f} ms) |'
            f' DECODE_FAST=False: full={ms_leg_full:.3f} ms'
            f' (glue={ms_leg_glue:.3f} ms), prerouted={ms_leg_pre:.3f} ms'
            f' (glue={ms_leg_pre_glue:.3f} ms, masked={ms_leg_pre_mask:.3f} ms)'
        )
    # Router alone on one device's rows.
    h_loc = jnp.asarray(np.asarray(h2)[0, :n_loc])
    w_r = jnp.asarray(np.asarray(mp.w_router))
    ms_router = _bench_loop(
        lambda hh, wr: hh
        + router.route_rows(hh, wr, K)[1][:, :1].astype(hh.dtype),
        h_loc,
        w_r,
    )
    # Sorts and the inverse permutation on one device's keys.
    keys = jax.random.randint(jax.random.PRNGKey(4), (n_loc * K,), 0, E)
    ms_sort = _bench_loop(lambda kk: jnp.argsort(kk, stable=True), keys)
    order = jnp.argsort(keys, stable=True)
    ms_inv_sort = _bench_loop(lambda o: jnp.argsort(o), order)
    ms_inv_scatter = _bench_loop(
        lambda o: jnp.zeros_like(o)
        .at[o]
        .set(jnp.arange(o.shape[0], dtype=o.dtype)),
        order,
    )
    # Row passes: one gather with fill at the send size and at the (old)
    # worst-case receive size, and the receive-buffer zero fill.
    src = jax.random.randint(jax.random.PRNGKey(5), (send_max,), 0, send_max)
    buf = jnp.zeros((send_max, D), jnp.bfloat16)
    ms_gather = _bench_loop(
        lambda b, s: b.at[s].get(mode='fill', fill_value=0), buf, src
    )
    src_big = jax.random.randint(
        jax.random.PRNGKey(6), (recv_max,), 0, recv_max
    )
    buf_big = jnp.zeros((recv_max, D), jnp.bfloat16)
    ms_gather_big = _bench_loop(
        lambda b, s: b.at[s].get(mode='fill', fill_value=0), buf_big, src_big
    )
    ms_zeros = _bench_loop(lambda b: jnp.zeros_like(b) + b[:1, :1], buf_big)
    # Expert kernel alone on one device: random routing over the local
    # experts (S = 1 segment per expert) in the padded send layout.
    w_loc = jax.tree_util.tree_map(
        lambda a: jnp.asarray(np.asarray(a)[:e_loc]),
        (mp.w_gate, mp.w_up, mp.w_down),
    )
    flat_loc = jax.random.randint(
        jax.random.PRNGKey(7), (n_loc * K,), 0, e_loc, dtype=jnp.int32
    )
    layout = dispatch.send_layout(flat_loc, n_loc, K, e_loc)
    seg_start, seg_len = dispatch.local_segments(layout)
    xs = dispatch.send_rows(h_loc, layout)
    ms_ffn = _bench_loop(
        lambda xp, s0, sl, wg, wu, wd: expert_ffn.expert_ffn(
            xp, s0, sl, wg, wu, wd
        ),
        xs,
        seg_start,
        seg_len,
        *w_loc,
    )
    w_bytes = 3 * e_loc * D * F * 2
    print(
        f'[moe-bench {name}] full={ms_full:.3f} ms glue(no experts)='
        f'{ms_glue:.3f} ms expert_ffn kernel(1 dev, S=1)={ms_ffn:.3f} ms'
        f' ({w_bytes / ms_ffn / 1e9 * 1e3:.0f} GB/s weight stream,'
        f' rows={int(xs.shape[0])})'
    )
    print(
        f'[moe-bench {name}] router={ms_router:.3f} ms argsort({n_loc * K})='
        f'{ms_sort:.3f} ms inverse: argsort={ms_inv_sort:.3f} ms scatter='
        f'{ms_inv_scatter:.3f} ms | gather(send_max rows)={ms_gather:.3f} ms'
        f' gather(recv_max rows)={ms_gather_big:.3f} ms'
        f' zeros(recv_max)={ms_zeros:.3f} ms'
    )
    if name != 'train':
      return

    # Training: forward + backward through the custom VJP (bf16 and f32
    # master parameters), and the expert backward kernel alone.
    def loss(a, hh, m):
      return jnp.sum(moe_block.moe_block(a, hh, m, top_k=K).astype(jnp.float32))

    def fb_step(hh, a, m):
      return jax.grad(loss, argnums=1)(a, hh, m).astype(hh.dtype)

    def grad_digests(tag):
      grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x_mid, h2, mp)
      print(
          f'[moe-digest {name}] grads {tag}: d_x_mid={_digest(grads[0])}'
          f' d_h2={_digest(grads[1])} d_w_router={_digest(grads[2].w_router)}'
          f' d_w_gate={_digest(grads[2].w_gate)}'
          f' d_w_up={_digest(grads[2].w_up)}'
          f' d_w_down={_digest(grads[2].w_down)}'
      )

    with self.mesh:
      grad_digests('ep')
      ms_fb = _bench_loop(fb_step, h2, x_mid, mp)
      with _knob(expert_ffn, 'FUSED_RETURN', False):
        grad_digests('ep separate return')
        ms_fb_sep = _bench_loop(fb_step, h2, x_mid, mp)
      print(
          f'[moe-fused {name}] fwd+bwd: fused return {ms_fb:.3f} ms |'
          f' separate return {ms_fb_sep:.3f} ms'
      )
      mp32 = jax.tree_util.tree_map(lambda a: a.astype(jnp.float32), mp)
      ms_fb32 = _bench_loop(fb_step, h2, x_mid, mp32)
      # Backward alone: one forward (`jax.vjp` inside the jit, so the
      # residuals are not captured as constants) and `reps_in` chained
      # backward calls; with and without the saved residuals.
      reps_in = 8

      def fwd_then_bwds(c, a, hh, m):
        _, vjp = jax.vjp(
            lambda aa, hhh, mm: moe_block.moe_block(aa, hhh, mm, top_k=K),
            a,
            hh,
            m,
        )
        return jax.lax.fori_loop(
            0, reps_in, lambda _, cc: vjp(cc)[1].astype(cc.dtype), c
        )

      for flag in (True, False):
        with _knob(moe_block, 'SAVE_RESIDUALS', flag):
          run = jax.jit(fwd_then_bwds)
          ct = jnp.ones_like(h2)
          jax.block_until_ready(run(ct, x_mid, h2, mp))
          t0 = time.perf_counter()
          for _ in range(5):
            jax.block_until_ready(run(ct, x_mid, h2, mp))
          ms_run = (time.perf_counter() - t0) / 5 * 1e3
          ms_fb_flag = _bench_loop(fb_step, h2, x_mid, mp)
          print(
              f'[moe-bench {name}] SAVE_RESIDUALS={flag}: fwd+bwd='
              f'{ms_fb_flag:.3f} ms bwd-only~='
              f'{(ms_run - ms_full) / reps_in:.3f} ms'
          )
      # Backward glue: the expert backward kernel replaced by a stub.
      orig_bwd = moe_bwd.expert_bwd

      def stub_bwd(xp, dy, s0, sl, wg, wu, wd, **kw):
        del dy, s0, sl, kw
        return (
            xp,
            jnp.zeros(wg.shape, jnp.float32),
            jnp.zeros(wu.shape, jnp.float32),
            jnp.zeros(wd.shape, jnp.float32),
        )

      moe_bwd.expert_bwd = stub_bwd
      jax.clear_caches()
      try:
        # The stub returns rows in the owners' layout: keep the exchange.
        with _knob(expert_ffn, 'FUSED_RETURN', False):
          run = jax.jit(fwd_then_bwds)
          jax.block_until_ready(run(ct, x_mid, h2, mp))
          t0 = time.perf_counter()
          for _ in range(5):
            jax.block_until_ready(run(ct, x_mid, h2, mp))
          ms_run = (time.perf_counter() - t0) / 5 * 1e3
      finally:
        moe_bwd.expert_bwd = orig_bwd
        jax.clear_caches()
      print(
          f'[moe-bench {name}] bwd-only glue (no expert_bwd kernel)~='
          f'{(ms_run - ms_full_sep) / reps_in:.3f} ms'
      )
    ms_bwd = _bench_loop(
        lambda xp, s0, sl, wg, wu, wd: moe_bwd.expert_bwd(
            xp, xp, s0, sl, wg, wu, wd
        )[0].astype(xp.dtype),
        xs,
        seg_start,
        seg_len,
        *w_loc,
    )
    print(
        f'[moe-bench {name}] fwd+bwd bf16 params={ms_fb:.3f} ms f32 params='
        f'{ms_fb32:.3f} ms (fwd={ms_full:.3f} ms) expert_bwd(1 dev, S=1)='
        f'{ms_bwd:.3f} ms'
    )


class ExchangeBenchTest(absltest.TestCase):
  """Round trip of the EP row exchange alone (training shape, `Mesh(2, 2)`).

  Chains `dispatch` + `collect` pairs inside one jit and times a pair. The
  round trip must return every sent row unchanged.
  """

  def test_exchange_round_trip(self):
    if jax.default_backend() != 'tpu' or jax.device_count() < N_DEV:
      self.skipTest('TPU benchmark on 4 chips.')
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:N_DEV]).reshape(2, 2), ('fsdp', 'tp')
    )
    axes = ('fsdp', 'tp')
    n_rows = 16384
    n_loc, e_loc = n_rows // N_DEV, E // N_DEV
    send_max = dispatch.send_capacity(n_loc, K, E)
    recv_max = dispatch.recv_capacity(n_loc, K, e_loc, N_DEV)
    p = jax.sharding.PartitionSpec
    rows = jax.sharding.NamedSharding(mesh, p(axes, None))
    h = jax.device_put(
        jax.random.normal(jax.random.PRNGKey(3), (n_rows, D)).astype(
            jnp.bfloat16
        ),
        rows,
    )
    idx = jax.device_put(
        jax.random.randint(jax.random.PRNGKey(4), (n_rows, K), 0, E, jnp.int32),
        rows,
    )

    def local(hh, ii, reps):
      me = jax.lax.axis_index(axes)
      layout = dispatch.send_layout(ii.reshape(-1), n_loc, K, E)
      all_sizes = jax.lax.all_gather(layout.sizes, axes, tiled=False)
      plan = dispatch.ep_plan(all_sizes, me, N_DEV, e_loc, recv_max)
      xs = dispatch.send_rows(hh, layout)

      def pair(_, cur):
        recv = dispatch.dispatch(cur, plan, me, recv_max, axes, interpret=False)
        return dispatch.collect(recv, plan, me, send_max, axes, interpret=False)

      back = jax.lax.fori_loop(0, reps, pair, xs)
      valid = (layout.flat_of_slot < n_loc * K)[:, None]
      zero = jnp.zeros((), xs.dtype)
      return jnp.where(valid, xs, zero), jnp.where(valid, back, zero)

    def run(reps):
      return jax.jit(
          jax.shard_map(
              functools.partial(local, reps=reps),
              mesh=mesh,
              in_specs=(p(axes, None), p(axes, None)),
              out_specs=(p(axes, None), p(axes, None)),
              axis_names=set(axes),
              check_vma=False,
          )
      )

    def timed(reps):
      fn = run(reps)
      sent, back = fn(h, idx)
      jax.block_until_ready(back)
      t0 = time.perf_counter()
      for _ in range(5):
        jax.block_until_ready(fn(h, idx))
      return (time.perf_counter() - t0) / 5 * 1e3, sent, back

    ms_a, _, _ = timed(4)
    ms_b, sent, back = timed(20)
    print(
        f'[moe-exchange] pair={(ms_b - ms_a) / 16:.3f} ms one exchange~='
        f'{(ms_b - ms_a) / 32:.3f} ms (send_max={send_max},'
        f' recv_max={recv_max})'
    )
    np.testing.assert_array_equal(
        np.asarray(back).view(np.uint16), np.asarray(sent).view(np.uint16)
    )


class MoeProfileTest(absltest.TestCase):
  """XProf trace capture of the training-shape forward and backward.

  Traces one jit of `reps_in` chained forwards and one of a forward plus
  `reps_in` chained backwards on `Mesh(2, 2)` via `jax.profiler.trace` under
  `TEST_UNDECLARED_OUTPUTS_DIR`, and prints the resulting `.xplane.pb` paths
  for offline XProf inspection.
  """

  def test_hlo_stats_train(self):
    out_dir = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
    if jax.default_backend() != 'tpu' or jax.device_count() < N_DEV:
      self.skipTest('TPU profile on 4 chips.')
    if not out_dir:
      self.skipTest('needs TEST_UNDECLARED_OUTPUTS_DIR')
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:N_DEV]).reshape(2, 2), ('fsdp', 'tp')
    )
    n_rows = 16384
    mp, x_mid, h2 = _inputs(n_rows)
    p = jax.sharding.PartitionSpec
    ns = lambda spec: jax.sharding.NamedSharding(mesh, spec)
    ep = p(('fsdp', 'tp'), None, None)
    mp = moe_params.MoeParams(
        w_router=jax.device_put(mp.w_router, ns(p(None, None))),
        w_gate=jax.device_put(mp.w_gate, ns(ep)),
        w_up=jax.device_put(mp.w_up, ns(ep)),
        w_down=jax.device_put(mp.w_down, ns(ep)),
    )
    rows = ns(p(None, ('fsdp', 'tp'), None))
    x_mid, h2 = jax.device_put(x_mid, rows), jax.device_put(h2, rows)
    reps_in = 4

    def fwd_loop(hh, a, m):
      return jax.lax.fori_loop(
          0,
          reps_in,
          lambda _, c: moe_block.moe_block(a, c, m, top_k=K),
          hh,
      )

    def fwd_then_bwds(c, a, hh, m):
      _, vjp = jax.vjp(
          lambda aa, hhh, mm: moe_block.moe_block(aa, hhh, mm, top_k=K),
          a,
          hh,
          m,
      )
      return jax.lax.fori_loop(
          0, reps_in, lambda _, cc: vjp(cc)[1].astype(cc.dtype), c
      )

    with mesh:
      f_fwd = jax.jit(fwd_loop)
      f_fb = jax.jit(fwd_then_bwds)
      ct = jnp.ones_like(h2)
      jax.block_until_ready(f_fwd(h2, x_mid, mp))
      jax.block_until_ready(f_fb(ct, x_mid, h2, mp))
      for name, fn, args in (
          ('fwd', f_fwd, (h2, x_mid, mp)),
          ('fwd_bwd', f_fb, (ct, x_mid, h2, mp)),
      ):
        log_dir = os.path.join(out_dir, f'xprof_moe_{name}')
        with jax.profiler.trace(log_dir):
          jax.block_until_ready(fn(*args))
        planes = glob.glob(
            os.path.join(log_dir, '**', '*.xplane.pb'), recursive=True
        )
        print(f'[moe-prof {name}] {reps_in} calls; xplanes: {planes}')


class MoeTileSweepTest(absltest.TestCase):
  """Training-shape forward and forward+backward across the expert tiles.

  Sweeps the forward tile cap (`expert_ffn.TM`, which `auto_tm` saturates at)
  and the backward tile (`moe_bwd.TM_BWD`) on `Mesh(2, 2)`; module knobs are
  restored and the trace caches cleared between points.
  """

  def test_tile_sweep_train(self):
    if jax.default_backend() != 'tpu' or jax.device_count() < N_DEV:
      self.skipTest('TPU benchmark on 4 chips.')
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:N_DEV]).reshape(2, 2), ('fsdp', 'tp')
    )
    n_rows = 16384
    mp, x_mid, h2 = _inputs(n_rows)
    p = jax.sharding.PartitionSpec
    ns = lambda spec: jax.sharding.NamedSharding(mesh, spec)
    ep = p(('fsdp', 'tp'), None, None)
    mp = moe_params.MoeParams(
        w_router=jax.device_put(mp.w_router, ns(p(None, None))),
        w_gate=jax.device_put(mp.w_gate, ns(ep)),
        w_up=jax.device_put(mp.w_up, ns(ep)),
        w_down=jax.device_put(mp.w_down, ns(ep)),
    )
    rows = ns(p(None, ('fsdp', 'tp'), None))
    x_mid, h2 = jax.device_put(x_mid, rows), jax.device_put(h2, rows)

    def loss(a, hh, m):
      return jnp.sum(moe_block.moe_block(a, hh, m, top_k=K).astype(jnp.float32))

    def fb_step(hh, a, m):
      return jax.grad(loss, argnums=1)(a, hh, m).astype(hh.dtype)

    def fwd_step(hh, a, m):
      return moe_block.moe_block(a, hh, m, top_k=K)

    tm_fwd0, tm_bwd0 = expert_ffn.TM, moe_bwd.TM_BWD
    try:
      with mesh:
        for tm_fwd in (128, 256, 512):
          expert_ffn.TM = tm_fwd
          moe_bwd.TM_BWD = tm_bwd0
          jax.clear_caches()
          ms_fwd = _bench_loop(fwd_step, h2, x_mid, mp)
          print(f'[moe-sweep train] fwd tm_cap={tm_fwd}: fwd={ms_fwd:.3f} ms')
        expert_ffn.TM = tm_fwd0
        for tm_bwd in (64, 128, 256, 512):
          moe_bwd.TM_BWD = tm_bwd
          jax.clear_caches()
          ms_fb = _bench_loop(fb_step, h2, x_mid, mp)
          print(f'[moe-sweep train] TM_BWD={tm_bwd}: fwd+bwd={ms_fb:.3f} ms')
    finally:
      expert_ffn.TM, moe_bwd.TM_BWD = tm_fwd0, tm_bwd0
      jax.clear_caches()


if __name__ == '__main__':
  absltest.main()
