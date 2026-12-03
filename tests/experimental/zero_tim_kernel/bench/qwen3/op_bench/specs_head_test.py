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
"""CPU smoke test of `specs_head` (interpret mode, 4 CPU devices, tiny dims)."""

import functools
import re

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib as lib
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import specs_head

# 8: padded row bucket; 300: > FIXED_M = 256, the chunked `lax.map` head.
_MS = (8, 300)
# Normwise relative errors (max |a - b| / max |b|).
_FWD_RTOL = 2e-2
_GRAD_RTOL = 5e-2
_REF_RTOL = 2e-2


def setUpModule():
  test_utils.configure_cpu(num_devices=4)


class _ReferenceCeOp:
  """jnp stand-in with the tokamax linear+CE Op calling convention."""

  def __call__(self, x, labels, w, *, reduction, return_residuals):
    assert reduction == 'none' and return_residuals
    logits = jnp.dot(x, w, preferred_element_type=jnp.float32)
    lse = jax.nn.logsumexp(logits, axis=-1)
    onehot = jax.nn.one_hot(labels, w.shape[1], dtype=jnp.float32)
    return lse - jnp.sum(onehot * logits, axis=-1), (lse,)

  def vjp(self, residuals, out, dout, x, labels, w, *, reduction):
    del out
    assert reduction == 'none'
    (lse,) = residuals
    logits = jnp.dot(x, w, preferred_element_type=jnp.float32)
    onehot = jax.nn.one_hot(labels, w.shape[1], dtype=jnp.float32)
    s = (jnp.exp(logits - lse[:, None]) - onehot) * dout[:, None]
    dx = jnp.dot(s, w.astype(jnp.float32).T)
    dw = jnp.dot(x.astype(jnp.float32).T, s)
    return dx, jnp.zeros_like(labels), dw


class SpecsHeadTest(parameterized.TestCase):

  def _check(self, case: lib.OpCase, impls: tuple[str, ...]):
    rows = lib.run_case(case, warmup=0, iters=1)
    print(lib.format_table(rows))
    self.assertEqual(tuple(r.impl for r in rows), impls)
    for r in rows:
      with self.subTest(r.impl):
        self.assertFalse(r.error, r.error)
        self.assertGreater(r.fwd_ms, 0.0)
        self.assertGreater(r.fwdbwd_ms, 0.0)
        self.assertLessEqual(r.fwd_max_rel, _FWD_RTOL)
        self.assertLessEqual(r.bwd_max_rel, _GRAD_RTOL)
        if case.reference is not None:
          self.assertLessEqual(r.ref_max_rel, _REF_RTOL)
    self.assertEqual(rows[0].fwd_max_abs, 0.0)
    return rows

  @parameterized.parameters(*_MS)
  def test_mesh_case(self, m):
    (case,) = specs_head.cases(
        ms=(m,), dims=specs_head.TINY, single_device=False, prepadded_w=False
    )
    self.assertEqual(case.op, 'lm_head_logprob')
    rows = self._check(
        case,
        (lib.ZERO_TIM, 'xla', 'zt_head+xla_logprob', 'xla_head+zt_logprob'),
    )
    self.assertEqual(rows[0].invariance, {'rows_1_and_half_vs_M': True})

  @parameterized.parameters(*_MS)
  def test_prepadded_w_case(self, m):
    _, case = specs_head.cases(
        ms=(m,), dims=specs_head.TINY, single_device=False
    )
    self.assertEqual(case.op, 'lm_head_logprob_prepadded_w')
    _, w, _ = case.make_args(jax.random.key(0))
    # 1100 -> 1280 columns per rank (256-column tile).
    self.assertEqual(w.shape, (specs_head.TINY.hidden, 4 * 1280))
    rows = self._check(case, (lib.ZERO_TIM,))
    self.assertEqual(rows[0].invariance, {'eq_unpadded_zero_tim': True})

  @parameterized.parameters(*_MS)
  def test_single_device_cases(self, m):
    cases = specs_head.cases(
        ms=(m,),
        dims=specs_head.TINY,
        mesh_case=False,
        full_v_max_m=max(_MS),
    )
    v = specs_head.TINY.vocab
    self.assertEqual(
        [c.op for c in cases],
        [f'lm_head_logprob_1dev_v{v // 4}', f'lm_head_logprob_1dev_v{v}'],
    )
    for case in cases:
      self._check(case, (lib.ZERO_TIM, 'xla', 'tokamax_chunked_xla'))

  def test_full_v_single_device_capped(self):
    ops = [
        c.op
        for c in specs_head.cases(
            ms=(8, 16), dims=specs_head.TINY, mesh_case=False, full_v_max_m=8
        )
    ]
    v = specs_head.TINY.vocab
    self.assertEqual(ops.count(f'lm_head_logprob_1dev_v{v}'), 1)
    self.assertEqual(ops.count(f'lm_head_logprob_1dev_v{v // 4}'), 2)

  def test_xla_baseline_keeps_logits_vocab_sharded(self):
    """GSPMD must not gather / all-reduce full `[M, V]` logits (fwd, fwd+bwd)."""
    dims = specs_head.TINY
    m = _MS[1]
    mesh = lib.tp_mesh(dims.tp)
    x, w, labels = specs_head.make_args(
        jax.random.key(1),
        m=m,
        hidden=dims.hidden,
        vocab=dims.vocab,
        mesh=mesh,
    )
    fn = functools.partial(specs_head.xla_logprobs, mesh=mesh)

    def fwdbwd(x_in, w_in):
      out, vjp = jax.vjp(lambda a, b: fn(a, b, labels), x_in, w_in)
      return out, vjp(jnp.ones_like(out))

    for prog in (jax.jit(fn).lower(x, w, labels), jax.jit(fwdbwd).lower(x, w)):
      hlo = prog.compile().as_text()
      assert hlo is not None
      collectives = re.findall(
          r'= (\S+) (all-gather|all-reduce|all-to-all)(?:-start)?\(', hlo
      )
      print('collective outputs:', collectives)
      for shape, _ in collectives:
        self.assertNotIn(f'[{m},{dims.vocab}]', shape)

  def test_vocab_parallel_tokamax_combine(self):
    """The TP combine + global-lse VJP equals the unsharded f32 log-softmax."""
    dims = specs_head.TINY
    mesh = lib.tp_mesh(dims.tp)
    x, w, labels = specs_head.make_args(
        jax.random.key(1),
        m=_MS[1],
        hidden=dims.hidden,
        vocab=dims.vocab,
        mesh=mesh,
    )
    cot = jax.random.normal(jax.random.key(2), (_MS[1],), jnp.float32)

    def expected(x_in, w_in):
      logits = jnp.dot(x_in, w_in, preferred_element_type=jnp.float32)
      logp = jax.nn.log_softmax(logits, axis=-1)
      return jnp.take_along_axis(logp, labels[:, None], axis=-1)[:, 0]

    def actual(x_in, w_in):
      return specs_head.tokamax_vocab_parallel_logprobs(
          x_in, w_in, labels, mesh=mesh, op=_ReferenceCeOp()
      )

    got, got_vjp = jax.vjp(jax.jit(actual), x, w)
    want, want_vjp = jax.vjp(jax.jit(expected), x, w)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    # Gradients are rounded to bf16 (the primal dtype) by both.
    for g, e in zip(got_vjp(cot), want_vjp(cot)):
      g = np.asarray(g, np.float32)
      e = np.asarray(e, np.float32)
      self.assertLessEqual(np.max(np.abs(g - e)), 1e-2 * np.max(np.abs(e)))
    # Labels are spread over all four vocab shards.
    self.assertLen(set(np.asarray(labels) // (dims.vocab // dims.tp)), 4)


if __name__ == '__main__':
  absltest.main()
