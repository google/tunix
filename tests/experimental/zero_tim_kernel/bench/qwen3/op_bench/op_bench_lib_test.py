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
"""CPU smoke test of `op_bench_lib` (Pallas interpret mode, tiny shapes)."""

import functools
import math
import os
import types
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib

_EPS = 1e-6


def setUpModule():
  test_utils.configure_cpu(num_devices=4)


def _zero_tim_rmsnorm(x, w):
  forward = functools.partial(
      pallas_rmsnorm.rmsnorm, epsilon=_EPS, interpret=True
  )
  return canonical_vjp.rmsnorm(x, w, epsilon=_EPS, forward=forward)


def _xla_rmsnorm(x, w):
  xf = x.astype(jnp.float32)
  inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
  return (xf * inv * w.astype(jnp.float32)).astype(jnp.bfloat16)


def _f64_rmsnorm(x, w):
  xf = np.asarray(x, np.float64)
  inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
  return xf * inv * np.asarray(w, np.float64)


def _broken(x, w):
  del w
  return x @ jnp.ones((3, 3), x.dtype)  # Shape error.


class OpBenchLibTest(absltest.TestCase):

  def test_rmsnorm_case_interpret(self):
    m, f = 16, 256

    def make_args(key):
      kx, kw = jax.random.split(key)
      return (
          op_bench_lib.random_bf16(kx, (m, f)),
          op_bench_lib.random_bf16(kw, (f,)),
      )

    def invariance(fn, key):
      args = make_args(key)
      return {'rows': op_bench_lib.rows_invariant(fn, args, (0,), (1, 8))}

    case = op_bench_lib.OpCase(
        op='rmsnorm',
        label='tiny_m16',
        make_args=make_args,
        impls=(
            op_bench_lib.Impl(op_bench_lib.ZERO_TIM, _zero_tim_rmsnorm),
            op_bench_lib.Impl('xla', _xla_rmsnorm),
            op_bench_lib.Impl('broken', _broken),
        ),
        grad_argnums=(0, 1),
        invariance=invariance,
        reference=_f64_rmsnorm,
    )
    rows = op_bench_lib.run_case(case, warmup=1, iters=2)
    self.assertEqual([r.impl for r in rows], ['zero_tim', 'xla', 'broken'])
    zt, xla, broken = rows
    for r in (zt, xla):
      self.assertEmpty(r.error)
      # CPU timings carry no signal (n=1 loop, difference may be <= 0).
      self.assertFalse(math.isnan(r.fwd_ms))
      self.assertFalse(math.isnan(r.fwdbwd_ms))
      self.assertFalse(math.isnan(r.floor_ms))
      self.assertGreater(r.fwd_io_mb, 0)
      self.assertGreater(r.fwdbwd_io_mb, r.fwd_io_mb)
      self.assertLess(r.ref_max_rel, 2e-2)
      self.assertIn('rows', r.invariance)
    self.assertEqual(zt.fwd_max_abs, 0.0)
    self.assertEqual(zt.bwd_max_abs, 0.0)
    self.assertTrue(zt.invariance['rows'])
    self.assertLess(xla.fwd_max_rel, 2e-2)
    self.assertLess(xla.bwd_max_rel, 5e-2)
    self.assertNotEmpty(broken.error)
    self.assertTrue(math.isnan(broken.fwd_ms))

    table = op_bench_lib.format_table(rows)
    self.assertIn('### rmsnorm', table)
    self.assertIn('| tiny_m16 | xla |', table)
    self.assertIn('rows=Y', table)

  def test_sharded_forward_only_case(self):
    mesh = test_utils.cpu_mesh((1, 4), ('fsdp', 'tp'))

    def make_args(key):
      x = op_bench_lib.random_bf16(key, (8, 512))
      return (op_bench_lib.put(x, mesh, None, 'tp'),)

    case = op_bench_lib.OpCase(
        op='scale',
        label='tiny',
        make_args=make_args,
        impls=(
            op_bench_lib.Impl(op_bench_lib.ZERO_TIM, lambda x: x * 2),
            op_bench_lib.Impl('xla', lambda x: x + x),
        ),
        mesh=mesh,
    )
    zt, xla = op_bench_lib.run_case(case, warmup=1, iters=2)
    # Per-device I/O: one (8, 128) bf16 shard in, one out.
    self.assertAlmostEqual(zt.fwd_io_mb, 2 * 8 * 128 * 2 / 2**20)
    self.assertTrue(math.isnan(zt.fwdbwd_ms))
    self.assertEqual(xla.fwd_max_abs, 0.0)

  def test_module_times_attributes_by_tag(self):
    ev = lambda name, start, end: types.SimpleNamespace(
        name=name, start_ns=start, end_ns=end, duration_ns=end - start
    )
    line = lambda name, events: types.SimpleNamespace(name=name, events=events)
    tpu0 = types.SimpleNamespace(
        name='/device:TPU:0',
        lines=[
            line(
                'XLA Modules',
                [
                    ev('jit_opbench_i1_fwd_end(7)', 0, 1000),
                    ev('jit_opbench_i10_fwd_end(8)', 2000, 5000),
                    ev('jit_opbench_i1_fwd_end(7)', 6000, 8000),
                ],
            ),
            line(
                'XLA Ops',
                [
                    ev('fusion', 100, 400),
                    ev('fusion.1', 500, 700),
                    ev('custom-call', 2100, 4900),
                    ev('while', 6100, 7600),
                    ev('fusion', 6100, 6600),  # Nested in the while.
                    ev('fusion.2', 7500, 7900),  # Overlaps its end.
                ],
            ),
        ],
    )
    tpu1 = types.SimpleNamespace(name='/device:TPU:1', lines=[])
    data = types.SimpleNamespace(planes=[tpu1, tpu0])
    got = op_bench_lib.module_times(
        data, ['opbench_i1_fwd_end', 'opbench_i10_fwd_end', 'opbench_x_end']
    )
    self.assertEqual(got['opbench_i1_fwd_end'], ([1e-3, 2e-3], [5e-4, 1.8e-3]))
    self.assertEqual(got['opbench_i10_fwd_end'], ([3e-3], [2.8e-3]))
    self.assertEqual(got['opbench_x_end'], ([], []))
    # XLA reused i1's executable (and module name) for program x: positional.
    got = op_bench_lib.module_times(
        data,
        ['opbench_i1_fwd_end', 'opbench_i10_fwd_end', 'opbench_x_end'],
        call_order=[
            'opbench_i1_fwd_end',
            'opbench_i10_fwd_end',
            'opbench_x_end',
        ],
    )
    self.assertEqual(got['opbench_i1_fwd_end'], ([1e-3], [5e-4]))
    self.assertEqual(got['opbench_x_end'], ([2e-3], [1.8e-3]))

  def test_ab_twin_rows(self):
    case = op_bench_lib.OpCase(
        op='scale',
        label='tiny',
        make_args=lambda key: (op_bench_lib.random_bf16(key, (8, 128)),),
        impls=(
            op_bench_lib.Impl(op_bench_lib.ZERO_TIM, lambda x: x * 2),
            op_bench_lib.Impl('xla', lambda x: x + x),
        ),
        grad_argnums=(0,),
    )
    env = {'OP_BENCH_AB_COMPILER_OPTIONS': '{}', 'OP_BENCH_AB_NAME': 'nocpp'}
    with mock.patch.dict(os.environ, env):
      rows = op_bench_lib.run_case(case, warmup=0, iters=1)
    self.assertEqual(
        [r.impl for r in rows],
        ['zero_tim', 'xla', 'zero_tim+nocpp', 'xla+nocpp'],
    )
    for r in rows:
      self.assertEmpty(r.error)
      self.assertEqual(r.fwd_max_abs, 0.0)
      self.assertEqual(r.bwd_max_abs, 0.0)
      self.assertIsNotNone(r.fwd_xprefetch)
    self.assertEqual(op_bench_lib._speedup(0.004, 0.009), '≈')
    self.assertEqual(op_bench_lib._speedup(0.04, 0.02), '2.00x')

  def test_m_sweep(self):
    self.assertEqual(
        [m for _, m in op_bench_lib.m_sweep()],
        [1, 8, 32, 128, 1024, 4096, 16384],
    )
    self.assertEqual(op_bench_lib.HIDDEN, 4096)
    self.assertEqual(op_bench_lib.INTERMEDIATE, 12288)
    self.assertEqual(op_bench_lib.VOCAB, 151936)

  def test_errors_propagate_nan(self):
    finite = jnp.array([1.0, 2.0], jnp.float32)
    nan_arr = jnp.array([math.nan, 2.0], jnp.float32)
    for actual, expected in (
        (nan_arr, finite),
        (finite, nan_arr),
        ((finite, nan_arr), (finite, finite)),
    ):
      d_abs, d_rel = op_bench_lib._errors_device(actual, expected)
      self.assertTrue(math.isnan(d_abs))
      self.assertTrue(math.isnan(d_rel))
      h_abs, h_rel = op_bench_lib._errors_host(
          actual, jax.tree.map(lambda x: np.asarray(x, np.float64), expected)
      )
      self.assertTrue(math.isnan(h_abs))
      self.assertTrue(math.isnan(h_rel))

  def test_errors_per_leaf_rel(self):
    big = jnp.array([100.0, 100.0], jnp.float32)
    small_ref = jnp.array([1.0, 1.0], jnp.float32)
    small_bad = jnp.array([1.5, 1.0], jnp.float32)
    d_abs, d_rel = op_bench_lib._errors_device(
        (big, small_bad), (big, small_ref)
    )
    self.assertAlmostEqual(d_abs, 0.5)
    self.assertAlmostEqual(d_rel, 0.5)
    h_abs, h_rel = op_bench_lib._errors_host(
        (big, small_bad),
        (np.asarray(big, np.float64), np.asarray(small_ref, np.float64)),
    )
    self.assertAlmostEqual(h_abs, 0.5)
    self.assertAlmostEqual(h_rel, 0.5)

  def test_memory_uses_arena_with_temp_fallback(self):
    mb = 1024 * 1024
    arena_compiled = types.SimpleNamespace(
        memory_analysis=lambda: types.SimpleNamespace(
            total_allocation_bytes=10 * mb,
            indefinite_allocations=4 * mb,
            temp_size_in_bytes=99 * mb,
        )
    )
    self.assertAlmostEqual(op_bench_lib._memory(arena_compiled), 6.0)
    fallback_compiled = types.SimpleNamespace(
        memory_analysis=lambda: types.SimpleNamespace(
            total_allocation_bytes=0,
            indefinite_allocations=0,
            temp_size_in_bytes=3 * mb,
        )
    )
    self.assertAlmostEqual(op_bench_lib._memory(fallback_compiled), 3.0)

  def test_chip_peaks(self):
    self.assertEqual(
        op_bench_lib.chip_peaks('TPU v5'), ('TPU v5', 459e12, 2765e9)
    )
    self.assertEqual(
        op_bench_lib.chip_peaks('TPU v5p'), ('TPU v5p', 459e12, 2765e9)
    )
    self.assertEqual(
        op_bench_lib.chip_peaks('TPU v5 lite'), ('TPU v5 lite', 197e12, 819e9)
    )
    self.assertEqual(
        op_bench_lib.chip_peaks('TPU v5e'), ('TPU v5e', 197e12, 819e9)
    )
    self.assertEqual(
        op_bench_lib.chip_peaks('TPU v6e'), ('TPU v6e', 918e12, 1640e9)
    )
    self.assertEqual(
        op_bench_lib.chip_peaks('TPU v4'), ('TPU v4', 275e12, 1228e9)
    )
    self.assertEqual(op_bench_lib.chip_peaks('cpu'), ('cpu', None, None))


if __name__ == '__main__':
  absltest.main()
