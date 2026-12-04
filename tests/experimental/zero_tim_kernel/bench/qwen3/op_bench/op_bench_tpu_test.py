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
"""Op-level Zero-TIM vs native benchmark driver (4x TPU, Qwen3-8B, TP=4).

One test method per part of each registered spec module (`SPEC_MODULES`): it
runs its share of the module's `cases()` with `op_bench_lib.run_case` and
prints the markdown tables (also written, with a JSON of the rows, to
`$TEST_UNDECLARED_OUTPUTS_DIR`). Run one module with e.g.
`--test_filter=test_spec_module_specs_dense --test_sharding_strategy=disabled`
only if it fits 60 minutes; otherwise filter one part.

Environment knobs (all optional):
  OP_BENCH_OPS      comma-separated op names to keep (default: all).
  OP_BENCH_LABELS   comma-separated case labels to keep (default: all).
  OP_BENCH_WARMUP   warmup rounds (default 3).
  OP_BENCH_ITERS    timed rounds (default 20).
  OP_BENCH_TOP_OPS  print the top-k in-module XLA ops per program.
  OP_BENCH_COMPILER_OPTIONS / OP_BENCH_AB_COMPILER_OPTIONS / OP_BENCH_AB_NAME
                    JSON XLA compiler options for every program / for a twin
                    row per impl in the same trace (see op_bench_lib).
"""

import dataclasses
import importlib
import json
import os

from absl.testing import absltest
from absl.testing import parameterized
import jax
from tunix.experimental.zero_tim_kernel import test_utils  # pylint: disable=unused-import
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib

_PKG = 'tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench'

# Spec modules (each exposes `cases() -> list[op_bench_lib.OpCase]`) and the
# number of parts (test methods; case `i` runs in part `i % parts`) each is
# split into so one part fits the 60-minute test timeout. Add a module here
# and to the test's BUILD deps; keep the BUILD `shard_count` = 1 + total parts
# (`test_environment` takes one shard).
# Measured parts on 4x v5p (-c opt, iters 20): dense ~6 min, misc ~4 min,
# head ~15-20 min in one process.
SPEC_MODULES: dict[str, int] = {
    'specs_dense': 1,
    'specs_head': 2,
    'specs_misc': 1,
}


_PARTS = []
for _module, _parts in SPEC_MODULES.items():
  _PARTS.extend(
      (f'{_module}_part{k}', _module, k, _parts) for k in range(_parts)
  )


def _env_set(name: str) -> set[str] | None:
  value = os.environ.get(name, '').strip()
  return {v.strip() for v in value.split(',') if v.strip()} or None


def _select(cases):
  ops, labels = _env_set('OP_BENCH_OPS'), _env_set('OP_BENCH_LABELS')
  return [
      c
      for c in cases
      if (ops is None or c.op in ops) and (labels is None or c.label in labels)
  ]


def _write_outputs(stem: str, rows, table: str) -> None:
  out_dir = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
  if not out_dir:
    return
  with open(os.path.join(out_dir, f'{stem}.md'), 'w') as f:
    f.write(table)
  with open(os.path.join(out_dir, f'{stem}.json'), 'w') as f:
    json.dump([dataclasses.asdict(r) for r in rows], f, indent=1)


class OpBenchTpuTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.default_backend() != 'tpu':
      self.skipTest('TPU only')
    if len(jax.devices()) < op_bench_lib.TP:
      self.skipTest(f'need {op_bench_lib.TP} devices')
    self.assertIsNotNone(
        op_bench_lib.peak_hbm_bw(),
        f'no peak HBM BW for {jax.devices()[0].device_kind!r}',
    )

  def test_environment(self):
    devices = jax.devices()
    print(
        f'[op_bench] jax {jax.__version__}; {len(devices)} x'
        f' {devices[0].device_kind}; peak HBM BW'
        f' {op_bench_lib.peak_hbm_bw()} B/s; XLA_FLAGS='
        f'{os.environ.get("XLA_FLAGS", "")!r}'
    )

  @parameterized.named_parameters(_PARTS)
  def test_spec_module(self, module_name, part, parts):
    module = importlib.import_module(f'{_PKG}.{module_name}')
    cases = _select(module.cases())[part::parts]
    if not cases:
      self.skipTest('no cases selected')
    rows = op_bench_lib.run_cases(
        cases,
        warmup=int(os.environ.get('OP_BENCH_WARMUP', '3')),
        iters=int(os.environ.get('OP_BENCH_ITERS', '20')),
    )
    table = op_bench_lib.format_table(rows, op_bench_lib.case_notes(cases))
    devices = jax.devices()
    table = (
        f'Device: {len(devices)} x {devices[0].device_kind}, peak HBM BW'
        f' {op_bench_lib.peak_hbm_bw()} B/s (BW% per device).\n\n'
        f'{op_bench_lib.LEGEND}\n\n{table}'
    )
    print(f'\n[op_bench] ===== {module_name} {part}/{parts} =====\n{table}')
    _write_outputs(f'op_bench_{module_name}_part{part}', rows, table)
    zero_tim_errors = [
        f'{r.op}/{r.label}: {r.error}'
        for r in rows
        if r.impl == op_bench_lib.ZERO_TIM and r.error
    ]
    self.assertEmpty(zero_tim_errors)


if __name__ == '__main__':
  absltest.main()
