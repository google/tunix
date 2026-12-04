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

"""CPU smoke test of `e2e_bench` (tiny Qwen3, TP=4, Pallas interpret mode)."""

from __future__ import annotations

import collections

from absl.testing import absltest
from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon as qwen3_canon
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import e2e_bench
from tunix.models.qwen3 import model as qwen3_stock

_TP = 4


def setUpModule():
  test_utils.configure_cpu(num_devices=_TP)


def _tiny_config() -> qwen3_stock.ModelConfig:
  """Tile-aligned tiny Qwen3 (the `mini_qwen3` preset of the bench at TP=4)."""
  bf16 = jnp.dtype(jnp.bfloat16)
  return qwen3_stock.ModelConfig(
      num_layers=2,
      vocab_size=1024 * _TP,
      embed_dim=256,
      hidden_dim=512,
      num_heads=2 * _TP,
      head_dim=128,
      num_kv_heads=_TP,
      norm_eps=1e-6,
      rope_theta=1_000_000,
      use_tied_embedding=False,
      shd_config=qwen3_canon.get_tp_sharding_config('tp'),
      dtype=bf16,
      param_dtype=bf16,
  )


class HloAnalysisTest(absltest.TestCase):

  def test_unscoped_ops_inherit_consumer_op_name(self):
    hlo = '\n'.join([
        'ENTRY %main.1 (w: bf16[4,4], x: bf16[1,4]) -> bf16[1,4] {',
        '  %w = bf16[4,4]{1,0} parameter(0)',
        '  %x = bf16[1,4]{1,0} parameter(1)',
        '  %copy-start.1 = (bf16[4,4]{1,0}, u32[]) copy-start(%w)',
        '  %copy-done.1 = bf16[4,4]{1,0} copy-done(%copy-start.1)',
        (
            '  ROOT %dot.2 = bf16[1,4]{1,0} dot(%x, %copy-done.1),'
            ' metadata={op_name="jit(f)/OP_down_proj/dot_general"}'
        ),
        '}',
    ])
    hlo += '\n' + '\n'.join([
        'ENTRY %main.2 (a: bf16[1,4]) -> bf16[1,4] {',
        '  %a = bf16[1,4]{1,0} parameter(0)',
        (
            '  %dot.5 = bf16[1,4]{1,0} dot(%a, %a),'
            ' metadata={op_name="jit(f)/OP_o_proj/dot_general"}'
        ),
        '  %all-reduce.6 = bf16[1,4]{1,0} all-reduce(%dot.5), to_apply=%sum',
        (
            '  ROOT %add.7 = bf16[1,4]{1,0} add(%all-reduce.6, %a),'
            ' metadata={op_name="jit(f)/OP_residual/add"}'
        ),
        '}',
    ])
    names = e2e_bench.hlo_op_names(hlo)
    # Producer first: the collective belongs to the matmul it reduces.
    self.assertEqual(names['all-reduce.6'], 'jit(f)/OP_o_proj/dot_general')
    self.assertEqual(names['copy-start.1'], 'jit(f)/OP_down_proj/dot_general')
    self.assertEqual(names['copy-done.1'], 'jit(f)/OP_down_proj/dot_general')
    self.assertEqual(names['dot.2'], 'jit(f)/OP_down_proj/dot_general')
    self.assertEqual(names['w'], 'jit(f)/OP_down_proj/dot_general')

  def test_scope_of_and_direction(self):
    self.assertEqual(
        e2e_bench.scope_of('jit(f)/jit(g)/OP_qkv_proj/einsum/dot_general'),
        'qkv_proj',
    )
    self.assertEqual(
        e2e_bench.scope_of('jit(f)/transpose(jvp(OP_down_proj))/dot'),
        'down_proj',
    )
    self.assertEqual(e2e_bench.scope_of('jit(f)/add'), e2e_bench.OTHER_SCOPE)
    self.assertTrue(e2e_bench.is_backward('jit(f)/transpose(jvp(OP_x))/mul'))
    self.assertFalse(e2e_bench.is_backward('jit(f)/OP_x/mul'))

  def test_fusion_scope_spans(self):
    hlo = '\n'.join([
        'HloModule jit_f, entry_computation_layout={()->()}',
        '%fused_computation.1 (p0: f32[2]) -> f32[2] {',
        '  %p0 = f32[2]{0} parameter(0)',
        (
            '  %a.1 = f32[2]{0} add(%p0, %p0),'
            ' metadata={op_name="jit(f)/OP_a/add"}'
        ),
        (
            '  ROOT %m.1 = f32[2]{0} multiply(%a.1, %a.1),'
            ' metadata={op_name="jit(f)/OP_b/mul"}'
        ),
        '}',
        '%fused_computation.2 (p0: f32[2]) -> f32[2] {',
        '  %p0 = f32[2]{0} parameter(0)',
        (
            '  ROOT %n.2 = f32[2]{0} negate(%p0),'
            ' metadata={op_name="jit(f)/OP_a/n"}'
        ),
        '}',
        'ENTRY %main.3 (x: f32[2]) -> f32[2] {',
        '  %x = f32[2]{0} parameter(0)',
        (
            '  %fusion.1 = f32[2]{0} fusion(%x), kind=kLoop,'
            ' calls=%fused_computation.1'
        ),
        (
            '  ROOT %fusion.2 = f32[2]{0} fusion(%fusion.1), kind=kLoop,'
            ' calls=%fused_computation.2'
        ),
        '}',
    ])
    num, spans = e2e_bench.fusion_scope_spans(hlo)
    self.assertEqual(num, 2)
    self.assertEqual(spans, collections.Counter({'a+b': 1}))
    # A layout copy carrying another op's metadata does not make a span; a
    # nested fusion's ops count for the top-level fusion.
    more = '\n'.join([
        '%fused_computation.4 (p0: f32[2]) -> f32[2] {',
        '  %p0 = f32[2]{0} parameter(0)',
        '  %c.4 = f32[2]{1} copy(%p0), metadata={op_name="jit(f)/OP_b/x"}',
        (
            '  ROOT %n.4 = f32[2]{0} negate(%c.4),'
            ' metadata={op_name="jit(f)/OP_a/n"}'
        ),
        '}',
        '%fused_computation.7 (p0: f32[2]) -> f32[2] {',
        '  %p0 = f32[2]{0} parameter(0)',
        (
            '  ROOT %e.7 = f32[2]{0} exponential(%p0),'
            ' metadata={op_name="jit(f)/OP_b/exp"}'
        ),
        '}',
        '%fused_computation.6 (p0: f32[2]) -> f32[2] {',
        '  %p0 = f32[2]{0} parameter(0)',
        (
            '  %f.6 = f32[2]{0} fusion(%p0), kind=kLoop,'
            ' calls=%fused_computation.7'
        ),
        (
            '  ROOT %n.6 = f32[2]{0} negate(%f.6),'
            ' metadata={op_name="jit(f)/OP_a/n"}'
        ),
        '}',
        'ENTRY %main.9 (x: f32[2]) -> f32[2] {',
        '  %x = f32[2]{0} parameter(0)',
        (
            '  %fusion.4 = f32[2]{0} fusion(%x), kind=kLoop,'
            ' calls=%fused_computation.4'
        ),
        (
            '  ROOT %fusion.6 = f32[2]{0} fusion(%fusion.4), kind=kLoop,'
            ' calls=%fused_computation.6'
        ),
        '}',
    ])
    num, spans = e2e_bench.fusion_scope_spans(more)
    self.assertEqual(num, 3)
    self.assertEqual(spans, collections.Counter({'a+b': 1}))
    num, spans = e2e_bench.fusion_scope_spans(more, aliases={'b': 'a'})
    self.assertEqual(spans, collections.Counter())
    names = e2e_bench.hlo_op_names(hlo)
    self.assertEqual(names['m.1'], 'jit(f)/OP_b/mul')
    self.assertEqual(names['x'], '')  # no scoped neighbor within the hops
    renamed = hlo.replace('jit_f', 'jit_g').replace('OP_a', 'OP_z')
    self.assertEqual(
        e2e_bench.hlo_signature(hlo), e2e_bench.hlo_signature(renamed)
    )
    self.assertNotEqual(
        e2e_bench.hlo_signature(hlo),
        e2e_bench.hlo_signature(hlo.replace('negate', 'abs')),
    )

  def test_self_times_and_attribution(self):
    ev = e2e_bench.DeviceEvent
    events = [
        ev(0.0, 100.0, 'while.1'),  # encloses body ops: self 100-60
        ev(10.0, 20.0, 'fusion.1'),
        ev(40.0, 40.0, 'custom-call.2'),
        ev(200.0, 50.0, 'fusion.3', tf_op='jit(f)/transpose(jvp(OP_b))/x'),
    ]
    st = {e.name: t for e, t in e2e_bench.self_times(events)}
    self.assertEqual(
        st,
        {
            'while.1': 40.0,
            'fusion.1': 20.0,
            'custom-call.2': 40.0,
            'fusion.3': 50.0,
        },
    )
    prof = e2e_bench.attribute_events(
        events,
        op_names={
            'while.1': 'jit(f)/OP_a/while',
            'fusion.1': 'jit(f)/OP_a/add',
            'custom-call.2': 'jit(f)/OP_c/pallas',
        },
        calls=2,
        module_us=1.0,
    )
    # ns -> us per call.
    self.assertAlmostEqual(prof.fwd_us['a'], (40.0 + 20.0) / 1e3 / 2)
    self.assertAlmostEqual(prof.fwd_us['c'], 40.0 / 1e3 / 2)
    self.assertAlmostEqual(prof.bwd_us['b'], 50.0 / 1e3 / 2)

  def test_self_times_partial_overlap(self):
    ev = e2e_bench.DeviceEvent
    # Overlapping peer ops: neither is strictly contained in the other.
    peers = [ev(0.0, 100.0, 'a'), ev(90.0, 200.0, 'b')]
    self.assertEqual(
        {e.name: t for e, t in e2e_bench.self_times(peers)},
        {'a': 100.0, 'b': 200.0},
    )
    # Overlapping children inside a while: while excludes their union [10, 90].
    nested = [
        ev(0.0, 100.0, 'while.1'),
        ev(10.0, 50.0, 'f1'),
        ev(50.0, 40.0, 'f2'),
    ]
    self.assertEqual(
        {e.name: t for e, t in e2e_bench.self_times(nested)},
        {'while.1': 20.0, 'f1': 50.0, 'f2': 40.0},
    )
    # Async op overlapping the end of a while is not a child of while or f1.
    tail = [
        ev(0.0, 100.0, 'while.1'),
        ev(10.0, 70.0, 'f1'),
        ev(70.0, 50.0, 'async.1'),
    ]
    self.assertEqual(
        {e.name: t for e, t in e2e_bench.self_times(tail)},
        {'while.1': 30.0, 'f1': 70.0, 'async.1': 50.0},
    )

  def test_format_e2e_table_mixed_profile_and_v5p_roofline(self):
    prog = e2e_bench.Program(e2e_bench.PREFILL, 4, 1024)
    p_zt = e2e_bench.ScopeProfile(
        calls=5, module_us=4000.0, fwd_us={}, bwd_us={}
    )
    p_xla = e2e_bench.ScopeProfile(
        calls=5, module_us=2000.0, fwd_us={}, bwd_us={}
    )
    res = e2e_bench.ProgramResult(
        program=prog,
        num_layers=36,
        device_kind='TPU v5',
        variants={
            e2e_bench.ZERO_TIM: e2e_bench.VariantResult(
                e2e_bench.ZERO_TIM, median_ms=10.0, profile=p_zt
            ),
            e2e_bench.XLA: e2e_bench.VariantResult(
                e2e_bench.XLA, median_ms=10.0, profile=p_xla
            ),
            e2e_bench.XLA_BARRIER: e2e_bench.VariantResult(
                e2e_bench.XLA_BARRIER, median_ms=99.0, profile=None
            ),
        },
        dense_flops=1e15,
        weight_bytes_per_chip=1e9,
        kv_bytes_per_chip=0.0,
        tp_size=4,
    )
    table = e2e_bench.format_e2e_table([res])
    row_line = [ln for ln in table.splitlines() if '`prefill_T1024_B4`' in ln][
        0
    ]
    cells = [c.strip() for c in row_line.strip('|').split('|')]
    # Columns: program, M, zt ms, xla ms, xla_barrier ms, xla_scoped ms,
    # fusion gain, Pallas vs XLA, Zero-TIM cost, zt roofline, xla roofline, ...
    self.assertEqual(cells[2], '4.000')
    self.assertEqual(cells[3], '2.000')
    self.assertEqual(cells[4], '-')  # No fallback to median_ms=99.0.
    self.assertEqual(cells[6], '-')  # fusion gain (xla_barrier / xla)
    self.assertEqual(cells[7], '-')  # Pallas vs XLA (zero_tim / xla_barrier)
    self.assertEqual(cells[8], '2.00x')  # Zero-TIM cost (zero_tim / xla)
    self.assertIn('%', cells[9])  # 'TPU v5' matched peak_flops.
    self.assertIn('%', cells[10])


class ScopedStockTest(absltest.TestCase):
  """`ScopedStockQwen3` is the stock math; the barrier blocks fusion."""

  def test_scoped_forward_matches_stock(self):
    config = _tiny_config()
    mesh = test_utils.cpu_mesh((1, _TP), ('fsdp', 'tp'))
    with mesh:
      stock = qwen3_stock.Qwen3(config, rngs=nnx.Rngs(params=0))
      qwen3_canon.init_non_zero_mlp_weights(stock, seed=3)
      scoped = e2e_bench.ScopedStockQwen3(stock, barrier=False)
      barrier = e2e_bench.ScopedStockQwen3(stock, barrier=True)
      tokens = jax.random.randint(
          jax.random.PRNGKey(0), (2, 64), 0, config.vocab_size, jnp.int32
      )
      ref = qwen3_canon.score_sequence_prefill(stock, tokens)
      got = qwen3_canon.score_sequence_prefill(scoped, tokens)
      got_b = qwen3_canon.score_sequence_prefill(barrier, tokens)
      ref_fb, ref_norm = qwen3_canon.score_sequence_fwd_bwd(stock, tokens)
      got_fb, got_norm = qwen3_canon.score_sequence_fwd_bwd(barrier, tokens)
      bar_variant = e2e_bench.make_variant(
          e2e_bench.XLA_BARRIER,
          barrier,
          config=config,
          use_canon_logsoftmax=False,
      )
      bar_hlo = (
          e2e_bench.make_program_fn(
              e2e_bench.Program(e2e_bench.PREFILL, 2, 64), bar_variant
          )
          .lower(bar_variant.leaves, tokens)
          .as_text('hlo', debug_info=True)
      )
    lm_barriers = [
        ln
        for ln in bar_hlo.splitlines()
        if 'opt-barrier' in ln and qwen3_canon.OP_LM_HEAD in ln
    ]
    self.assertNotEmpty(lm_barriers)
    for ln in lm_barriers:
      self.assertIn('bf16[', ln)
      self.assertNotIn('f32[', ln)
    test_utils.assert_bitwise_equal(got, ref)
    # Barriers only constrain fusion; on CPU the math rounds identically up to
    # reduction order inside the (unfused) ops.
    np.testing.assert_allclose(
        np.asarray(got_b), np.asarray(ref), atol=2e-2, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(got_fb), np.asarray(ref_fb), atol=2e-2, rtol=0
    )
    np.testing.assert_allclose(float(got_norm), float(ref_norm), rtol=2e-2)


class RunProgramsTest(absltest.TestCase):
  """All three programs x four variants run end to end (tiny, CPU)."""

  def test_run_programs(self):
    programs = (
        e2e_bench.Program(e2e_bench.PREFILL, 2, 64),
        e2e_bench.Program(e2e_bench.DECODE, 2, 128),
        e2e_bench.Program(e2e_bench.FWDBWD, 2, 64),
    )
    results = e2e_bench.run_programs(
        programs,
        config=_tiny_config(),
        tp_size=_TP,
        warmup=1,
        iters=2,
        target_sample_ms=0.0,
        profile_dir=None,
    )
    self.assertLen(results, 3)
    for r in results:
      label = r.program.label
      v = r.variants
      self.assertEqual(set(v), set(e2e_bench.VARIANTS), msg=label)
      for name, x in v.items():
        self.assertEqual(x.error, '', msg=f'{label} {name}')
        self.assertGreater(x.median_ms, 0.0, msg=f'{label} {name}')
        self.assertTrue(np.isfinite(x.max_abs_vs_xla), msg=f'{label} {name}')
      # The scoped replay is the stock program.
      self.assertTrue(
          v[e2e_bench.XLA_SCOPED].hlo_eq_xla,
          msg=f'{label}: {v[e2e_bench.XLA_SCOPED].hlo_diff}',
      )
      self.assertEqual(v[e2e_bench.XLA_SCOPED].max_abs_vs_xla, 0.0, msg=label)
      # The barrier variant lowers with barriers, the stock one without.
      # (Whether XLA fuses across them is a TPU property, reported by the TPU
      # test: XLA:CPU expands `opt-barrier`s before fusion.)
      self.assertGreater(v[e2e_bench.XLA_BARRIER].num_barriers, 0, msg=label)
      self.assertEqual(v[e2e_bench.XLA].num_barriers, 0, msg=label)
      for name in (e2e_bench.XLA_BARRIER, e2e_bench.ZERO_TIM):
        self.assertLess(v[name].max_abs_vs_xla, 0.25, msg=f'{label} {name}')
      if r.program.kind == e2e_bench.DECODE:
        self.assertEqual(
            v[e2e_bench.XLA_SCOPED].token_match_pct_vs_xla, 100.0, msg=label
        )
    text = '\n'.join([
        e2e_bench.format_e2e_table(results),
        e2e_bench.format_check_table(results),
        *(e2e_bench.format_group_table(r) for r in results),
        *(e2e_bench.format_scope_table(r) for r in results),
    ])
    self.assertIn('prefill_T64_B2', text)
    self.assertNotEmpty(e2e_bench.results_to_json(results))


if __name__ == '__main__':
  absltest.main()
