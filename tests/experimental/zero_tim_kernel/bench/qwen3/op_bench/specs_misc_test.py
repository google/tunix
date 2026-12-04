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
"""CPU smoke test of `specs_misc` (interpret mode, 4 CPU devices, M=8)."""

from absl.testing import absltest
from absl.testing import parameterized
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib as lib
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import specs_misc

_M = 8
# Normwise relative errors (max |a - b| / max |b|) at bf16 outputs.
_FWD_RTOL = 2e-2
_GRAD_RTOL = 5e-2
_REF_RTOL = 2e-2


def setUpModule():
  test_utils.configure_cpu(num_devices=4)


class SpecsMiscTest(parameterized.TestCase):

  def _check(self, case: lib.OpCase, impls: tuple[str, ...]):
    rows = lib.run_case(case, warmup=0, iters=1)
    print(lib.format_table(rows))
    self.assertEqual(tuple(r.impl for r in rows), impls)
    for r in rows:
      with self.subTest(r.impl):
        # Timing is the harness's (op_bench_lib_test); this checks the specs.
        self.assertFalse(r.error, r.error)
        self.assertLessEqual(r.fwd_max_rel, _FWD_RTOL)
        self.assertLessEqual(r.bwd_max_rel, _GRAD_RTOL)
        self.assertLessEqual(r.ref_max_rel, _REF_RTOL)
    zero_tim = rows[0]
    self.assertEqual(zero_tim.fwd_max_abs, 0.0)
    self.assertEqual(zero_tim.invariance, {'rows': True})

  @parameterized.parameters('decode_m8', 'train_m8')
  def test_qk_norm_rope(self, label):
    self._check(
        specs_misc.qk_norm_rope_case(label, _M),
        (lib.ZERO_TIM, 'zero_tim_glue', 'xla'),
    )

  @parameterized.parameters(
      ('o_proj', lib.HIDDEN), ('down_proj', lib.INTERMEDIATE)
  )
  def test_contract_parallel(self, op, k):
    case = specs_misc.contract_parallel_case(op, f'decode_m{_M}', _M, k=k)
    self.assertIn('mode=gather', case.note)
    self._check(case, (lib.ZERO_TIM, 'xla', 'xla_gspmd'))


if __name__ == '__main__':
  absltest.main()
