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
"""TPU v5p MoE op benchmark: Zero-TIM vs MegaBlox vs Tokamax GMM v1/v2."""

import dataclasses
import json
import os

from absl.testing import absltest
from absl.testing import parameterized
import jax
from tunix.experimental.zero_tim_kernel import test_utils  # pylint: disable=unused-import
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import specs_moe


def _write_outputs(stem: str, rows, table: str) -> None:
  out_dir = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
  if not out_dir:
    return
  with open(os.path.join(out_dir, f'{stem}.md'), 'w') as f:
    f.write(table)
  with open(os.path.join(out_dir, f'{stem}.json'), 'w') as f:
    json.dump([dataclasses.asdict(r) for r in rows], f, indent=1)


class SpecsMoeTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu':
      self.skipTest('TPU only')
    if len(jax.devices()) < specs_moe.MOE_EP:
      self.skipTest(f'need {specs_moe.MOE_EP} TPU devices')

  @parameterized.named_parameters(
      ('moe_expert_ffn', 'moe_expert_ffn'),
      ('moe_layer_ep4', 'moe_layer_ep4'),
  )
  def test_moe_op_bench(self, op_name: str):
    cases = [c for c in specs_moe.cases() if c.op == op_name]
    rows = op_bench_lib.run_cases(
        cases,
        warmup=int(os.environ.get('OP_BENCH_WARMUP', '3')),
        iters=int(os.environ.get('OP_BENCH_ITERS', '15')),
    )
    table = op_bench_lib.format_table(rows, op_bench_lib.case_notes(cases))
    devices = jax.devices()
    header = (
        f'Device: {len(devices)} x {devices[0].device_kind}, peak HBM BW'
        f' {op_bench_lib.peak_hbm_bw()} B/s (BW% per device).\n\n'
        f'{op_bench_lib.LEGEND}\n\n{table}'
    )
    print(f'\n[op_bench_moe] ===== {op_name} =====\n{header}', flush=True)
    _write_outputs(f'op_bench_{op_name}', rows, header)
    zt_errors = [
        f'{r.op}/{r.label}: {r.error}'
        for r in rows
        if r.impl == op_bench_lib.ZERO_TIM and r.error
    ]
    self.assertEmpty(zt_errors)


if __name__ == '__main__':
  absltest.main()
