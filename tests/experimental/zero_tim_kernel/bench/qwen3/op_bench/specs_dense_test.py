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
"""CPU (interpret-mode) smoke test of the dense op cases at tiny shapes."""

from absl.testing import absltest
from absl.testing import parameterized
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import specs_dense

# bf16 output rounding of O(1)..O(10) values, plus accumulation-order noise.
_FWD_REL_TOL = 2e-2
_BWD_REL_TOL = 5e-2


def setUpModule():
  test_utils.configure_cpu()


def _tiny_cases():
  return specs_dense.cases(
      ms=(8, 24), residual_ms=(8,), dims=specs_dense.TINY_DIMS
  )


class SpecsDenseTest(parameterized.TestCase):

  def test_full_size_cases_build(self):
    cases = specs_dense.cases()
    ops = {c.op for c in cases}
    self.assertEqual(
        ops,
        {
            'rmsnorm',
            'norm_qkv',
            'gate_up_swiglu',
            'norm_gate_up_swiglu',
            'residual_add',
        },
    )
    labels = {c.label for c in cases if c.op == 'rmsnorm'}
    self.assertEqual(labels, {label for label, _ in op_bench_lib.m_sweep()})
    d = specs_dense.qwen3_8b_tp4_dims()
    self.assertEqual(
        (d.hidden, d.ffn_local, d.q_local, d.kv_local),
        (4096, 3072, 1024, 256),
    )

  @parameterized.named_parameters(
      (f'{c.op}_{c.label}', i) for i, c in enumerate(_tiny_cases())
  )
  def test_tiny_case_runs(self, index):
    case = _tiny_cases()[index]
    rows = op_bench_lib.run_case(case, warmup=1, iters=2)
    self.assertLen(rows, len(case.impls))
    for row in rows:
      with self.subTest(impl=row.impl):
        self.assertEqual(row.error, '')
        self.assertGreater(row.fwd_ms, 0.0)
        self.assertGreater(row.fwdbwd_ms, 0.0)
        self.assertLess(row.fwd_max_rel, _FWD_REL_TOL)
        self.assertLess(row.bwd_max_rel, _BWD_REL_TOL)
        if case.reference is not None:
          self.assertLess(row.ref_max_rel, _FWD_REL_TOL)
        if row.impl.startswith('zero_tim') and case.invariance is not None:
          self.assertTrue(row.invariance.get('batch_rows'), row.invariance)


if __name__ == '__main__':
  absltest.main()
