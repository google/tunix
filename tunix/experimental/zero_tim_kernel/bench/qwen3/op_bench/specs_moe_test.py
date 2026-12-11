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
"""CPU smoke test for `specs_moe` (interpret mode, tiny MoE dims, 4 CPU devs)."""

from absl.testing import absltest
from absl.testing import parameterized
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib as lib
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import specs_moe

test_utils.configure_cpu(num_devices=4)


class SpecsMoeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('ffn_fwd', False),
      ('ffn_fwdbwd', True),
  )
  def test_expert_ffn_smoke(self, with_bwd: bool):
    case = specs_moe.expert_ffn_case(
        'smoke_ffn',
        64,
        e_loc=4,
        d=128,
        f=128,
        with_bwd=with_bwd,
        interpret=True,
    )
    rows = lib.run_case(case, warmup=1, iters=1)
    for r in rows:
      self.assertEqual(r.error, '', f'{r.impl} failed: {r.error}')
      self.assertLess(r.fwd_max_rel, 2e-2, f'{r.impl} fwd rel={r.fwd_max_rel}')
      if with_bwd:
        self.assertLess(
            r.bwd_max_rel, 5e-2, f'{r.impl} bwd rel={r.bwd_max_rel}'
        )

  def test_moe_layer_ep4_smoke_fwd(self):
    # `moe_bwd_ep` uses `jax.lax.ragged_all_to_all`, which XLA:CPU does not
    # implement; full EP=4 fwd+bwd is verified on TPU in `specs_moe_tpu_test`.
    case = specs_moe.moe_layer_ep4_case(
        'smoke_ep4',
        16,
        mesh=specs_moe.ep_mesh(4),
        e=8,
        top_k=2,
        d=128,
        f=128,
        with_bwd=False,
        interpret=True,
    )
    rows = lib.run_case(case, warmup=1, iters=1)
    for r in rows:
      self.assertEqual(r.error, '', f'{r.impl} failed: {r.error}')
      self.assertLess(r.fwd_max_rel, 3e-2, f'{r.impl} fwd rel={r.fwd_max_rel}')


if __name__ == '__main__':
  absltest.main()
