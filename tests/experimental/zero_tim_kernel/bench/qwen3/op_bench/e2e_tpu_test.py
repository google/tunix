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

"""TPU e2e benchmark: Qwen3-8B TP=4, Zero-TIM vs stock XLA vs stock+barriers.

One test method per program group; with `shard_count = 5` every group runs in
its own process (absltest assigns methods round-robin over the sorted names).
Prints the e2e latency table, the numerics / HBM / HLO check table and, per
program, the device time per op group and per op scope; writes JSON and the
xprof traces to `TEST_UNDECLARED_OUTPUTS_DIR`.

Environment overrides: `E2E_LAYERS` (default 36, the real Qwen3-8B depth),
`E2E_ITERS` (timed samples per variant, default 20), `E2E_PROGRAMS`
(comma-separated substrings of program labels to keep), `E2E_PROFILE=0` to
skip the traces.
"""

from __future__ import annotations

import json
import os

from absl.testing import absltest
import jax
import numpy as np
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_canon_benchmark as bench
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import e2e_bench

_TP = 4


def setUpModule():
  test_utils.configure_cpu()


def _env_int(name: str, default: int) -> int:
  value = os.environ.get(name, '').strip()
  return int(value) if value else default


class E2eTpuTest(absltest.TestCase):

  def _run(self, group: str, programs: tuple[e2e_bench.Program, ...]):
    if jax.default_backend() != 'tpu' or len(jax.devices()) < _TP:
      self.skipTest(f'needs {_TP} TPU devices')
    keep = [
        s.strip()
        for s in os.environ.get('E2E_PROGRAMS', '').split(',')
        if s.strip()
    ]
    if keep:
      programs = tuple(p for p in programs if any(k in p.label for k in keep))
    if not programs:
      self.skipTest('filtered out by E2E_PROGRAMS')
    config = bench.build_model_config('qwen3_8b', tp_size=_TP)
    config.num_layers = _env_int('E2E_LAYERS', config.num_layers)
    out_dir = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
    profile = os.environ.get('E2E_PROFILE', '1') != '0' and out_dir
    results = e2e_bench.run_programs(
        programs,
        config=config,
        tp_size=_TP,
        iters=_env_int('E2E_ITERS', 20),
        profile_dir=os.path.join(out_dir, 'xprof') if profile else None,
    )
    report = '\n\n'.join([
        f'=== e2e {group} ===',
        e2e_bench.format_e2e_table(results),
        e2e_bench.format_check_table(results),
        *(e2e_bench.format_group_table(r) for r in results),
        *(e2e_bench.format_scope_table(r) for r in results),
    ])
    print(report, flush=True)
    if out_dir:
      with open(os.path.join(out_dir, f'e2e_{group}.md'), 'w') as f:
        f.write(report)
      with open(os.path.join(out_dir, f'e2e_{group}.json'), 'w') as f:
        json.dump(e2e_bench.results_to_json(results), f, indent=1, default=str)
    for r in results:
      for name, v in r.variants.items():
        msg = f'{r.program.label} {name}'
        self.assertTrue(np.isfinite(v.median_ms), msg=msg)
        self.assertTrue(np.isfinite(v.max_abs_vs_xla), msg=msg)

  def test_a_prefill_t1024(self):
    self._run(
        'prefill_t1024',
        tuple(p for p in e2e_bench.PREFILL_PROGRAMS if p.seq == 1024),
    )

  def test_b_prefill_t4096(self):
    self._run(
        'prefill_t4096',
        tuple(p for p in e2e_bench.PREFILL_PROGRAMS if p.seq == 4096),
    )

  def test_c_decode_b1_b8(self):
    self._run(
        'decode_b1_b8',
        tuple(p for p in e2e_bench.DECODE_PROGRAMS if p.batch <= 8),
    )

  def test_d_decode_b32_b128(self):
    self._run(
        'decode_b32_b128',
        tuple(p for p in e2e_bench.DECODE_PROGRAMS if p.batch > 8),
    )

  def test_e_fwdbwd(self):
    self._run('fwdbwd', e2e_bench.FWDBWD_PROGRAMS)


if __name__ == '__main__':
  absltest.main()
