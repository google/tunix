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

"""Tests for the sharded, fused chunked log-prob head."""

import contextlib
import math
import os
import re
from unittest import mock

if '--xla_force_host_platform_device_count=' not in os.environ.get(
    'XLA_FLAGS', ''
):
  os.environ['XLA_FLAGS'] = (
      os.environ.get('XLA_FLAGS', '')
      + ' --xla_force_host_platform_device_count=8'
  ).strip()

# pylint: disable=g-import-not-at-top
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P  # pylint: disable=g-multiple-import,g-importing-member
import numpy as np
from tunix.rl.common import sharded_logps_head
from tunix.rl.common import train_common as common

# pylint: enable=g-import-not-at-top

_B, _T, _H, _V = 4, 64, 32, 128
_AXES = ('data', 'fsdp', 'context', 'expert')
_RULES = (
    ('activation_batch', ('data', 'fsdp', 'expert')),
    ('activation_length', 'context'),
)


class _HeadOnly(nnx.Module):
  """Trainable stand-in hidden states into a MaxText-like head.

  `h` is a Param, so dL/dh is checked. The head is an RMSNorm, then a float32
  table cast to `dtype` for the dot, optionally returning `logits_dtype`
  (e.g. `bfloat16` like MaxText).
  """

  def __init__(self, dtype, batch=_B, seq=_T, logits_dtype=jnp.float32):
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    self.dtype = dtype
    self.logits_dtype = logits_dtype
    self.h = nnx.Param(
        jax.random.normal(keys[0], (batch, seq, _H)).astype(dtype)
    )
    self.scale = nnx.Param(
        0.2 * jax.random.normal(keys[1], (_H,)).astype(dtype)
    )
    self.table = nnx.Param(3.0 * jax.random.normal(keys[2], (_H, _V)) / _H**0.5)

  def __call__(
      self,
      input_tokens,
      positions,
      cache,
      attention_mask,
      segment_ids=None,
      skip_lm_head=False,
  ):
    del input_tokens, positions, cache, attention_mask, segment_ids
    h = self.h[...]
    return (h if skip_lm_head else self.compute_final_logits(h)), None

  def compute_final_logits(self, h):
    x = h.astype(jnp.float32)
    y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
    y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(self.dtype)
    out = jnp.dot(y, self.table[...].astype(self.dtype))
    return out.astype(self.logits_dtype)


@jax.custom_vjp
def _tied(*args):
  return args


def _tied_fwd(*args):
  return args, None


def _tied_bwd(_, cts):
  return jax.lax.optimization_barrier(cts)


_tied.defvjp(_tied_fwd, _tied_bwd)


def _mesh():
  count = jax.device_count()
  if count == 8:
    shape = (1, 2, 2, 2)
  elif count == 4:
    shape = (1, 2, 2, 1)
  else:
    raise RuntimeError(f'expected 4 or 8 devices, got {count}')
  devices = np.array(jax.devices()[:count]).reshape(shape)
  return Mesh(devices, _AXES)


class ShardedLogpsHeadTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    count = jax.device_count()
    if count not in (4, 8):
      raise RuntimeError(f'expected 4 or 8 devices, got {count}')

  def setUp(self):
    super().setUp()
    self.mesh = _mesh()

  def _inputs(self, batch, seq):
    rng = np.random.default_rng(0)
    tokens = jnp.asarray(rng.integers(1, _V, (batch, seq)), jnp.int32)
    segment_ids = jnp.ones((batch, seq), jnp.int32)
    positions = jnp.asarray(np.tile(np.arange(seq), (batch, 1)), jnp.int32)
    weights = jnp.asarray(rng.normal(size=(2, batch, seq)), jnp.float32)
    # Shard like _RULES when it divides.
    batch_axes = ('data', 'fsdp', 'expert')
    batch_div = math.prod(self.mesh.shape[a] for a in batch_axes)
    seq_div = self.mesh.shape['context']
    if batch % batch_div == 0 and seq % seq_div == 0:
      sharding = NamedSharding(self.mesh, P(batch_axes, 'context'))
      tokens, segment_ids, positions = (
          jax.device_put(x, sharding) for x in (tokens, segment_ids, positions)
      )
    return tokens, segment_ids, positions, weights

  @contextlib.contextmanager
  def _head_switch(
      self, sharded=True, rules=_RULES, expect=None, legacy_mesh=False
  ):
    """Sets mesh, rules, TPU precision, and observes sharded-head engagement.

    Args:
      sharded: When True, runs the real `maybe_compute_sharded_chunked_logps`
        and verifies engagement; when False, stubs it to return `None` so
        `compute_per_token_logps` takes the `compute_chunked_logps` baseline.
      rules: Flax logical-axis rules.
      expect: Expected list of booleans (`out is not None`) per call when
        `sharded=True`. Defaults to `[True]`.
      legacy_mesh: Enter the mesh with `with mesh:` instead of `jax.set_mesh`.

    Yields:
      Nothing.
    """
    calls = []
    real = sharded_logps_head.maybe_compute_sharded_chunked_logps

    def spy(*args, **kwargs):
      out = real(*args, **kwargs) if sharded else None
      calls.append(out is not None)
      return out

    jax.clear_caches()
    with contextlib.ExitStack() as stack:
      if jax.default_backend() == 'tpu':
        stack.enter_context(jax.default_matmul_precision('highest'))
      stack.enter_context(
          mock.patch.object(
              sharded_logps_head,
              'maybe_compute_sharded_chunked_logps',
              side_effect=spy,
              autospec=True,
          )
      )
      stack.enter_context(self.mesh if legacy_mesh else jax.set_mesh(self.mesh))
      stack.enter_context(nn.logical_axis_rules(rules))
      yield
    if expect is not None:
      self.assertEqual(calls, expect)
    elif sharded:
      self.assertEqual(calls, [True])

  def _run(
      self,
      sharded=True,
      dtype=jnp.float32,
      logits_dtype=jnp.float32,
      chunk_size=8,
      rules=_RULES,
      temperature=0.7,
      batch=_B,
      seq=_T,
      return_entropy=True,
      expect=None,
      legacy_mesh=False,
      differentiate=('logps',),
      nonfinite=(),
      lower=False,
      model=None,
  ):
    """Returns `(logps, entropy, grads)` of a loss weighting both outputs."""
    if model is None:
      model = _HeadOnly(dtype, batch, seq, logits_dtype=logits_dtype)
    if nonfinite:
      h = np.array(model.h[...], np.float32)
      for row, pos in nonfinite:
        h[row, pos] = np.nan
      model.h.value = jnp.asarray(h, dtype)
    graphdef, state = nnx.split(model)
    tokens, segment_ids, positions, weights = self._inputs(batch, seq)
    if nonfinite:
      # Position t scores token t + 1, which sits at output index t + 1.
      w = np.array(weights)
      for row, pos in nonfinite:
        if pos + 1 < seq:
          w[:, row, pos + 1] = 0.0
      weights = jnp.asarray(w)

    def loss(st):
      out = common.compute_per_token_logps(
          graphdef,
          st,
          jnp.zeros((tokens.shape[0], 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          stop_gradient=False,
          return_entropy=return_entropy,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=temperature,
          chunk_size=chunk_size,
      )
      logps, entropy = out if return_entropy else (out, jnp.zeros_like(out))
      lp, en = (
          x if name in differentiate else jax.lax.stop_gradient(x)
          for name, x in (('logps', logps), ('entropy', entropy))
      )
      value = jnp.sum(lp * weights[0]) + jnp.sum(en * weights[1])
      return value, (logps, entropy)

    with self._head_switch(sharded, rules, expect, legacy_mesh):
      if lower == 'jaxpr':
        return jax.make_jaxpr(jax.value_and_grad(loss, has_aux=True))(state)
      step = jax.jit(jax.value_and_grad(loss, has_aux=True))
      if lower:
        return step.lower(state).as_text()
      (_, (logps, entropy)), grads = step(state)
    return logps, entropy, grads

  def _assert_parity(self, got, want, entropy=True):
    """f32 parity of log-probs, entropy and the h, scale and table grads."""
    np.testing.assert_allclose(got[0], want[0], rtol=1e-5, atol=2e-5)
    if entropy:
      np.testing.assert_allclose(got[1], want[1], rtol=1e-5, atol=2e-5)
    for name in ('h', 'scale', 'table'):
      np.testing.assert_allclose(
          got[2][name][...],
          want[2][name][...],
          rtol=1e-4,
          atol=1e-5,
          err_msg=name,
      )

  def _log_bf16_grad_stats(self, label, got, want):
    stats = {}
    for name in ('h', 'scale', 'table'):
      g = np.asarray(got[2][name][...], np.float32)
      w = np.asarray(want[2][name][...], np.float32)
      rel_norm = float(np.linalg.norm(g - w) / np.linalg.norm(w))
      entry = {
          'rel_norm': rel_norm,
          'max_abs': float(np.max(np.abs(g - w))),
          'max_w': float(np.max(np.abs(w))),
      }
      if name == 'h':
        nz = np.abs(w) > 0
        entry['max_rel'] = float(np.max(np.abs(g[nz] - w[nz]) / np.abs(w[nz])))
      stats[name] = entry
    logging.info(
        '[%s bf16_grad_stats backend=%s] %s',
        label,
        jax.default_backend(),
        stats,
    )

  def _assert_bf16_parity(self, got, want):
    np.testing.assert_allclose(got[0], want[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got[1], want[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(got[2]['h'][...], np.float32),
        np.asarray(want[2]['h'][...], np.float32),
        rtol=1e-2,
        atol=1e-6,
    )
    for name in ('scale', 'table'):
      g = np.asarray(got[2][name][...], np.float32)
      w = np.asarray(want[2][name][...], np.float32)
      self.assertLess(np.linalg.norm(g - w) / np.linalg.norm(w), 2.0**-6, name)

  @parameterized.named_parameters(
      ('chunk8_logps_only', 8, ('logps',), 0.7),
      ('uneven_chunk12_logps_only', 12, ('logps',), 1.0),
      ('one_step64_logps_only', 64, ('logps',), 0.7),
      ('chunk8_logps_and_entropy', 8, ('logps', 'entropy'), 0.7),
      ('uneven_chunk12_logps_and_entropy', 12, ('logps', 'entropy'), 1.0),
  )
  def test_matches_scan_head(self, chunk_size, differentiate, temperature):
    kwargs = dict(
        chunk_size=chunk_size,
        differentiate=differentiate,
        temperature=temperature,
    )
    want = self._run(sharded=False, **kwargs)
    got = self._run(sharded=True, **kwargs)
    self._assert_parity(got, want)
    # The tolerance is tight enough to catch a one-position misalignment.
    self.assertFalse(
        np.allclose(np.roll(got[0], 1, axis=1), want[0], rtol=1e-5, atol=2e-5)
    )

  @parameterized.named_parameters(
      ('logps_only_as_in_grpo', ('logps',)),
      ('entropy_only', ('entropy',)),
  )
  def test_one_differentiated_output_matches_scan_head(self, differentiate):
    # The other output's cotangent reaches the backward as a symbolic zero.
    want = self._run(sharded=False, differentiate=differentiate)
    got = self._run(sharded=True, differentiate=differentiate)
    self._assert_parity(got, want)

  @parameterized.named_parameters(
      ('fused_bwd', ('logps',)),
      ('autodiff_bwd', ('logps', 'entropy')),
  )
  def test_nonfinite_hidden_states_at_masked_positions(self, differentiate):
    # The head zeroes non-finite hidden states, as compute_chunked_logps does,
    # so NaN at positions the loss masks out leaves every gradient finite.
    bad = ((0, 5), (1, 31), (1, 32), (2, 40), (3, 63), (3, 0))
    want = self._run(sharded=False, nonfinite=bad, differentiate=differentiate)
    got = self._run(sharded=True, nonfinite=bad, differentiate=differentiate)
    for name in ('h', 'scale', 'table'):
      self.assertTrue(np.all(np.isfinite(got[2][name][...])), name)
    self.assertTrue(np.all(np.isfinite(got[0])))
    self._assert_parity(got, want)

  @parameterized.named_parameters(
      ('two_axes', ('data', 'fsdp'), ('expert', 'context')),
      ('three_axes', 'data', ('expert', 'fsdp', 'context')),
  )
  def test_sequence_axes_out_of_mesh_order(self, batch_rule, seq_rule):
    # jax.lax.ppermute numbers the sequence shards in mesh order. A rule that
    # lists the sequence axes in another order must not move the one-token
    # shifts across the wrong shards.
    rules = (('activation_batch', batch_rule), ('activation_length', seq_rule))
    want = self._run(sharded=False, rules=rules)
    got = self._run(sharded=True, rules=rules)
    self._assert_parity(got, want)

  def test_logps_only_matches_scan_head(self):
    # return_entropy=False: one output, and _head_logps_stats skips entropy.
    want = self._run(sharded=False, return_entropy=False)
    got = self._run(sharded=True, return_entropy=False)
    self._assert_parity(got, want, entropy=False)

  @parameterized.parameters(True, False)
  def test_forward_only_matches_scan_head(self, return_entropy):
    # No gradient: the custom_vjp's primal body runs instead of fwd/bwd.
    model = _HeadOnly(jnp.float32)
    graphdef, state = nnx.split(model)
    tokens, segment_ids, positions, _ = self._inputs(_B, _T)

    def logps(sharded):
      with self._head_switch(sharded=sharded):
        return jax.jit(
            lambda st: common.compute_per_token_logps(
                graphdef,
                st,
                jnp.zeros((_B, 0), jnp.int32),
                tokens,
                pad_id=0,
                eos_id=-1,
                stop_gradient=True,
                return_entropy=return_entropy,
                segment_ids=segment_ids,
                segment_positions=positions,
                temperature=0.7,
                chunk_size=8,
            )
        )(state)

    want, got = logps(False), logps(True)
    self.assertEqual(jax.tree.structure(got), jax.tree.structure(want))
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
      np.testing.assert_allclose(g, w, rtol=1e-5, atol=2e-5)

  @parameterized.named_parameters(
      ('f32_logits_logps_only', jnp.float32, ('logps',)),
      ('f32_logits_logps_and_entropy', jnp.float32, ('logps', 'entropy')),
      ('bf16_logits_logps_only', jnp.bfloat16, ('logps',)),
      ('bf16_logits_logps_and_entropy', jnp.bfloat16, ('logps', 'entropy')),
  )
  def test_bf16_matches_scan_head(self, logits_dtype, differentiate):
    # Covers both f32-cast logits and MaxText-style bf16 logits (exercising
    # `d_logits = d_logits.astype(raw.dtype)` in `_fused_chunk_bwd`).
    want = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        logits_dtype=logits_dtype,
        differentiate=differentiate,
    )
    got = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        logits_dtype=logits_dtype,
        differentiate=differentiate,
    )
    self._log_bf16_grad_stats(
        f'sharded_vs_scan_bf16_logits_{logits_dtype.dtype.name}_{differentiate}',
        got,
        want,
    )
    self._assert_bf16_parity(got, want)

  def test_bf16_grads_match_f32_reference(self):
    # Verifies omitting `optimization_barrier` on `d_logits` avoids XLA:TPU
    # `Bfloat16Propagation` demotion of the logits cotangent.
    bf16_model = _HeadOnly(jnp.bfloat16)
    f32_model = _HeadOnly(jnp.float32)
    f32_model.h.value = jnp.asarray(bf16_model.h[...], jnp.float32)
    f32_model.scale.value = jnp.asarray(bf16_model.scale[...], jnp.float32)
    f32_model.table.value = jnp.asarray(bf16_model.table[...], jnp.float32)
    g_ref = self._run(
        sharded=False,
        dtype=jnp.float32,
        differentiate=('logps',),
        model=f32_model,
    )
    scan_bf16 = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        differentiate=('logps',),
        model=bf16_model,
    )
    sharded_bf16 = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        differentiate=('logps',),
        model=bf16_model,
    )
    self._log_bf16_grad_stats('scan_bf16_vs_f32_ref', scan_bf16, g_ref)
    self._log_bf16_grad_stats('sharded_bf16_vs_f32_ref', sharded_bf16, g_ref)
    for name in ('h', 'scale', 'table'):
      g_sharded = np.asarray(sharded_bf16[2][name][...], np.float32)
      g_scan = np.asarray(scan_bf16[2][name][...], np.float32)
      w = np.asarray(g_ref[2][name][...], np.float32)
      ref_norm = np.linalg.norm(w)
      sharded_err = float(np.linalg.norm(g_sharded - w) / ref_norm)
      scan_err = float(np.linalg.norm(g_scan - w) / ref_norm)
      self.assertLess(sharded_err, 2.0**-6, name)
      if jax.default_backend() == 'tpu':
        self.assertLessEqual(sharded_err, 1.1 * scan_err + 1e-6, name)

  def test_mesh_order_layout_without_rules(self):
    want = self._run(sharded=False, rules=())
    got = self._run(sharded=True, rules=())
    self._assert_parity(got, want)

  def test_engages_automatically_on_mesh(self):
    self._run(sharded=True, expect=[True])

  def test_activation_logs_at_info_not_warning(self):
    with self.assertLogs(level='INFO') as logs:
      self._run(sharded=True, differentiate=('logps',), expect=[True])
    head_records = [r for r in logs.records if '[logps-head]' in r.getMessage()]
    self.assertNotEmpty(head_records)
    for record in head_records:
      self.assertEqual(record.levelname, 'INFO', record.getMessage())
    joined = '\n'.join(r.getMessage() for r in head_records)
    self.assertIn('sharded fused head:', joined)
    self.assertIn('per-chunk float32 grad reduce-scatter', joined)

  def test_sequence_only_layout_when_batch_does_not_divide(self):
    # 3 rows cannot be split over nontrivial batch axes, so all devices take a
    # slice of every row's sequence instead.
    want = self._run(sharded=False, batch=3)
    got = self._run(sharded=True, batch=3)
    self._assert_parity(got, want)

  def test_legacy_mesh_context_engages(self):
    # Legacy `with mesh:` (used by RLCluster and TrainerWorker) engages the
    # sharded head via the physical_mesh fallback and matches baseline parity.
    want = self._run(sharded=False, legacy_mesh=True)
    got = self._run(sharded=True, legacy_mesh=True, expect=[True])
    self._assert_parity(got, want)

  def test_falls_back_when_no_layout(self):
    # 3 rows of 63 tokens divide over no mesh axis: compute_chunked_logps runs.
    want = self._run(sharded=False, batch=3, seq=63, chunk_size=7)
    with self.assertLogs(level='INFO') as logs:
      got = self._run(
          sharded=True, batch=3, seq=63, chunk_size=7, expect=[False]
      )
    self.assertIn('no token layout', '\n'.join(logs.output))
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
      np.testing.assert_array_equal(g, w)

  @contextlib.contextmanager
  def _debug_verbosity(self):
    # Under pytest, absl's handler is not installed on root, so
    # logging.set_verbosity(prev_verbosity) pins absl_logger's level directly
    # (instead of leaving it NOTSET) and hides INFO logs from later
    # self.assertLogs(level='INFO') tests.
    prev_verbosity = logging.get_verbosity()
    absl_logger = logging.get_absl_logger()
    prev_level = absl_logger.level
    logging.set_verbosity(logging.DEBUG)
    try:
      yield
    finally:
      logging.set_verbosity(prev_verbosity)
      absl_logger.setLevel(prev_level)

  def test_falls_back_without_mesh(self):
    model = _HeadOnly(jnp.float32)
    tokens = self._inputs(_B, _T)[0]
    with self._debug_verbosity(), self.assertLogs(level='DEBUG') as logs:
      self.assertIsNone(
          sharded_logps_head.maybe_compute_sharded_chunked_logps(
              model, model.h[...], tokens, 1.0, 8, True
          )
      )
    self.assertIn('no mesh in context', '\n'.join(logs.output))

  def test_falls_back_on_single_device_mesh(self):
    model = _HeadOnly(jnp.float32)
    tokens = self._inputs(_B, _T)[0]
    single_mesh = Mesh(np.array(jax.devices()[:1]), ('fsdp',))
    with (
        self._debug_verbosity(),
        jax.set_mesh(single_mesh),
        self.assertLogs(level='DEBUG') as logs,
    ):
      self.assertIsNone(
          sharded_logps_head.maybe_compute_sharded_chunked_logps(
              model, model.h[...], tokens, 1.0, 8, True
          )
      )
    self.assertIn('single-device mesh', '\n'.join(logs.output))

  def test_falls_back_on_explicit_axis_mesh(self):
    # Meshes with Explicit axes fall back cleanly to compute_chunked_logps
    # instead of raising inside shard_map.
    explicit_mesh = Mesh(
        self.mesh.devices,
        _AXES,
        axis_types=(AxisType.Explicit,) * len(_AXES),
    )
    replicated = NamedSharding(explicit_mesh, P())
    model = _HeadOnly(jnp.float32)
    graphdef, state = nnx.split(model)
    state = jax.tree.map(lambda x: jax.device_put(x, replicated), state)
    rng = np.random.default_rng(0)
    tokens = jax.device_put(
        jnp.asarray(rng.integers(1, _V, (_B, _T)), jnp.int32), replicated
    )
    segment_ids = jax.device_put(jnp.ones((_B, _T), jnp.int32), replicated)
    positions = jax.device_put(
        jnp.asarray(np.tile(np.arange(_T), (_B, 1)), jnp.int32), replicated
    )
    prompt = jax.device_put(jnp.zeros((_B, 0), jnp.int32), replicated)
    jax.clear_caches()
    with jax.set_mesh(explicit_mesh):
      with self.assertLogs(level='INFO') as logs:
        out = common.compute_per_token_logps(
            graphdef,
            state,
            prompt,
            tokens,
            pad_id=0,
            eos_id=-1,
            segment_ids=segment_ids,
            segment_positions=positions,
            chunk_size=8,
        )
    self.assertIn('non-Auto axes', '\n'.join(logs.output))
    self.assertEqual(out.shape, (_B, _T))

  def test_falls_back_when_head_reads_no_state(self):
    class _StatelessHead(nnx.Module):

      def __init__(self):
        self.h = nnx.Param(jnp.ones((_B, _T, _H), jnp.float32))

      def compute_final_logits(self, h):
        return jnp.zeros((*h.shape[:-1], _V), jnp.float32)

    model = _StatelessHead()
    tokens = self._inputs(_B, _T)[0]
    with jax.set_mesh(self.mesh), nn.logical_axis_rules(_RULES):
      with self.assertLogs(level='INFO') as logs:
        self.assertIsNone(
            sharded_logps_head.maybe_compute_sharded_chunked_logps(
                model, model.h[...], tokens, 1.0, 8, True
            )
        )
    self.assertIn('reads no model state', '\n'.join(logs.output))

  def test_falls_back_when_head_param_not_divisible_by_devices(self):
    class _ScalarBiasHead(_HeadOnly):

      def __init__(self):
        super().__init__(jnp.float32)
        self.bias = nnx.Param(jnp.array(0.5, jnp.float32))

      def compute_final_logits(self, h):
        return super().compute_final_logits(h) + self.bias[...]

    model = _ScalarBiasHead()
    tokens = self._inputs(_B, _T)[0]
    with jax.set_mesh(self.mesh), nn.logical_axis_rules(_RULES):
      with self.assertLogs(level='INFO') as logs:
        self.assertIsNone(
            sharded_logps_head.maybe_compute_sharded_chunked_logps(
                model, model.h[...], tokens, 1.0, 8, True
            )
        )
    self.assertIn('not divisible by', '\n'.join(logs.output))

  @parameterized.parameters(0, -4, True)
  def test_maybe_compute_validates_chunk_size(self, bad_chunk_size):
    model = _HeadOnly(jnp.float32)
    tokens = self._inputs(_B, _T)[0]
    with self.assertRaisesRegex(ValueError, 'chunk_size'):
      sharded_logps_head.maybe_compute_sharded_chunked_logps(
          model, model.h[...], tokens, 1.0, bad_chunk_size, True
      )

  def test_all_symbolic_zero_backward(self):
    # Neither logps nor entropy differentiated -> all output cotangents are
    # SymbolicZero; backward returns zero grads matching the baseline.
    want = self._run(sharded=False, differentiate=())
    got = self._run(sharded=True, differentiate=(), expect=[True])
    np.testing.assert_allclose(got[0], want[0], rtol=1e-5, atol=2e-5)
    for name in ('h', 'scale', 'table'):
      np.testing.assert_array_equal(got[2][name][...], 0.0)

  @staticmethod
  def _count_reduce_scatters(jaxpr):
    count = 0

    def walk(j):
      nonlocal count
      for eqn in j.eqns:
        if eqn.primitive.name == 'reduce_scatter':
          count += 1
        for v in eqn.params.values():
          for sub in v if isinstance(v, (list, tuple)) else [v]:
            sub = getattr(sub, 'jaxpr', sub)
            if hasattr(sub, 'eqns'):
              walk(sub)

    walk(jaxpr)
    return count

  def _assert_selective_grad_parity_and_collectives(
      self, trainable_names, expected_reduce_scatters
  ):
    model = _HeadOnly(jnp.float32)
    graphdef, full_state = nnx.split(model)
    tokens, segment_ids, positions, weights = self._inputs(_B, _T)
    trainable0 = {name: full_state[name][...] for name in trainable_names}

    def loss(trainable):
      state_dict = {
          name: (
              nnx.Param(trainable[name])
              if name in trainable
              else full_state[name]
          )
          for name in ('h', 'scale', 'table')
      }
      logps, _ = common.compute_per_token_logps(
          graphdef,
          nnx.State(state_dict),
          jnp.zeros((_B, 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          stop_gradient=False,
          return_entropy=True,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=0.7,
          chunk_size=8,
      )
      return jnp.sum(logps * weights[0])

    with self._head_switch(sharded=False):
      want_grads = jax.jit(jax.grad(loss))(trainable0)
    with self._head_switch(sharded=True, expect=[True]):
      got_grads = jax.jit(jax.grad(loss))(trainable0)
    for name in trainable_names:
      np.testing.assert_allclose(
          got_grads[name],
          want_grads[name],
          rtol=1e-4,
          atol=1e-5,
          err_msg=name,
      )

    with self._head_switch(sharded=True, expect=[True]):
      jaxpr = jax.make_jaxpr(jax.grad(loss))(trainable0).jaxpr
    self.assertEqual(
        self._count_reduce_scatters(jaxpr), expected_reduce_scatters
    )

  def test_frozen_head_skips_param_grads_and_collectives(self):
    # LoRA-style training: differentiate only w.r.t. hidden states `h` while
    # keeping head params (`scale`, `table`) frozen -> zero `reduce_scatter`.
    self._assert_selective_grad_parity_and_collectives(
        ('h',), expected_reduce_scatters=0
    )

  def test_frozen_hidden_state_trainable_head(self):
    # Head-only tuning: freeze `h`, train `scale` and `table` -> 2 scatters.
    self._assert_selective_grad_parity_and_collectives(
        ('scale', 'table'), expected_reduce_scatters=2
    )

  @parameterized.named_parameters(
      ('h_and_table', ('h', 'table')),
      ('table_only', ('table',)),
  )
  def test_partially_frozen_head_grads_and_collectives(self, trainable_names):
    # Partial head freeze: freeze `scale` (leaf 0), train `table` (leaf 1).
    self._assert_selective_grad_parity_and_collectives(
        trainable_names, expected_reduce_scatters=1
    )

  def test_unpacked_rows_do_not_consult_head(self):
    # Without segment_ids the sharded head is not consulted.
    model = _HeadOnly(jnp.float32)
    graphdef, state = nnx.split(model)
    tokens = self._inputs(_B, _T)[0]
    with self._head_switch(sharded=True, expect=[]):
      out = jax.jit(
          lambda st: common.compute_per_token_logps(
              graphdef,
              st,
              tokens[:, :8],
              tokens[:, 8:],
              pad_id=0,
              eos_id=-1,
              chunk_size=8,
          )
      )(state)
    self.assertEqual(out.shape, (_B, _T - 8))

  def test_token_layout(self):
    nontrivial = tuple(a for a in _AXES if self.mesh.shape[a] > 1)
    no_rules_want = (
        (('fsdp', 'context'), ('expert',), 'mesh-order')
        if jax.device_count() == 8
        else (('fsdp', 'context'), (), 'mesh-order')
    )
    cases = (
        (
            _RULES,
            4,
            64,
            (('data', 'fsdp', 'expert'), ('context',), 'logical-axis-rules'),
        ),
        ((), 4, 64, no_rules_want),
        (_RULES, 3, 64, ((), nontrivial, 'mesh-order')),
        (_RULES, 3, 63, None),
    )
    for rules, batch, seq, want in cases:
      with self.subTest(rules=rules, batch=batch, seq=seq):
        with nn.logical_axis_rules(rules):
          got = sharded_logps_head._token_partition(self.mesh, batch, seq)  # pylint: disable=protected-access
        self.assertEqual(got, want)

  def test_head_parameters_inner_jaxpr_passthrough_not_omitted(self):
    # A head leaf returned unchanged through nested jax.checkpoint / jax.jit
    # must still be traced into outer equations (neither omitted as a
    # ShapeDtypeStruct nor wrongly narrowed).
    class _PassthroughHead(_HeadOnly):

      def compute_final_logits(self, h):
        passthrough = jax.checkpoint(jax.jit(lambda w: w))
        table = passthrough(self.table[...])
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(self.dtype)
        return jnp.dot(y, table.astype(self.dtype)).astype(jnp.float32)

    want = self._run(sharded=False, model=_PassthroughHead(jnp.float32))
    got = self._run(
        sharded=True, model=_PassthroughHead(jnp.float32), expect=[True]
    )
    self._assert_parity(got, want)

  def test_head_parameters_inner_bf16_and_outer_f32_keeps_f32_gather(self):
    # A float32 head leaf cast to bf16 inside an inner jax.jit AND returned to
    # be used in float32 outside must keep gather_dtype=float32.
    class _MixedUsePassthroughHead(_HeadOnly):

      def compute_final_logits(self, h):
        @jax.jit
        def inner_bf16_and_return(y, w):
          return jnp.dot(y, w.astype(jnp.bfloat16)).astype(jnp.float32), w

        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(
            jnp.bfloat16
        )
        logits, w_out = inner_bf16_and_return(y, self.table[...])
        # Outer float32 use of the returned table leaf.
        return logits + jnp.mean(w_out, axis=0)

    model = _MixedUsePassthroughHead(jnp.bfloat16)
    graphdef, state = nnx.split(model)
    leaves, treedef = jax.tree.flatten(state)
    abstract = [
        jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves
    ]
    head, incompatible = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
        graphdef,
        treedef,
        abstract,
        jax.ShapeDtypeStruct((1, 8, _H), jnp.bfloat16),
    )
    self.assertIsNone(incompatible)
    table_idx = next(i for i, x in enumerate(leaves) if x.shape == (_H, _V))
    self.assertIn(table_idx, head)
    self.assertEqual(head[table_idx], jnp.dtype(jnp.float32))

    want = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        model=_MixedUsePassthroughHead(jnp.bfloat16),
    )
    got = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        model=_MixedUsePassthroughHead(jnp.bfloat16),
        expect=[True],
    )
    self._assert_bf16_parity(got, want)

  @parameterized.named_parameters(
      ('custom_vjp', 'custom_vjp'),
      ('jit', 'jit'),
      ('checkpoint', 'checkpoint'),
  )
  def test_unused_leaf_in_inner_call_does_not_crash(self, wrapper_kind):
    # Passing an unused state leaf into an inner custom_vjp (e.g. MaxText
    # tie_cotangents), jit, or checkpoint must keep it in head rather than
    # leaving a raw ShapeDtypeStruct placeholder.
    class _UnusedInnerLeafHead(_HeadOnly):

      def __init__(self, dtype):
        super().__init__(dtype)
        self.unused = nnx.Param(jnp.ones((_H,), dtype))

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(self.dtype)
        if wrapper_kind == 'custom_vjp':
          y_h, tbl_h, _ = _tied(y, self.table[...], self.unused[...])
          return jnp.dot(y_h, tbl_h.astype(self.dtype)).astype(jnp.float32)
        if wrapper_kind == 'jit':
          fn = jax.jit(lambda y_, w_, _u: jnp.dot(y_, w_.astype(self.dtype)))
          return fn(y, self.table[...], self.unused[...]).astype(jnp.float32)
        fn = jax.checkpoint(
            lambda y_, w_, _u: jnp.dot(y_, w_.astype(self.dtype))
        )
        return fn(y, self.table[...], self.unused[...]).astype(jnp.float32)

    want = self._run(sharded=False, model=_UnusedInnerLeafHead(jnp.float32))
    got = self._run(
        sharded=True, model=_UnusedInnerLeafHead(jnp.float32), expect=[True]
    )
    self._assert_parity(got, want)

  @parameterized.named_parameters(
      ('constraint_in_fwd', 'fwd'),
      ('constraint_in_bwd', 'bwd'),
  )
  def test_falls_back_on_custom_vjp_sharding_constraint(self, where):
    # Replicates MaxText `linears._reshard_cotangent` (identity primal,
    # `with_sharding_constraint` only in `bwd`) and `fwd`-only constraints.
    mesh = self.mesh
    table_sharding = NamedSharding(mesh, P(('data', 'fsdp', 'expert'), None))

    @jax.custom_vjp
    def reshard_fn(w):
      return w

    def reshard_fwd(w):
      out = (
          jax.lax.with_sharding_constraint(w, table_sharding)
          if where == 'fwd'
          else w
      )
      return out, None

    def reshard_bwd(_, ct):
      out = (
          jax.lax.with_sharding_constraint(ct, table_sharding)
          if where == 'bwd'
          else ct
      )
      return (out,)

    reshard_fn.defvjp(reshard_fwd, reshard_bwd)

    class _CustomVjpConstrainedHead(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(self.dtype)
        w = reshard_fn(self.table[...].astype(self.dtype))
        return jnp.dot(y, w).astype(self.logits_dtype)

    want = self._run(
        sharded=False, model=_CustomVjpConstrainedHead(jnp.float32)
    )
    with self.assertLogs(level='INFO') as logs:
      got = self._run(
          sharded=True,
          expect=[False],
          model=_CustomVjpConstrainedHead(jnp.float32),
      )
    self.assertIn('sharding_constraint', '\n'.join(logs.output))
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
      np.testing.assert_array_equal(g, w)

  def test_custom_vjp_bwd_f32_read_prevents_bf16_narrowing(self):
    # Primal casts `w` to bf16, but `bwd` reads `w` in float32 -> must not
    # narrow `w`'s gather dtype to bf16.
    @jax.custom_vjp
    def proj(y, w):
      return jnp.dot(y, w.astype(jnp.bfloat16)).astype(jnp.float32)

    def proj_fwd(y, w):
      return jnp.dot(y, w.astype(jnp.bfloat16)).astype(jnp.float32), (y, w)

    def proj_bwd(res, ct):
      y, w = res
      dy = jnp.dot(ct.astype(jnp.float32), w.T).astype(y.dtype)
      dw = jnp.einsum('bth,btv->hv', y.astype(jnp.float32), ct)
      return dy, dw

    proj.defvjp(proj_fwd, proj_bwd)

    class _CustomVjpF32BwdHead(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(
            jnp.bfloat16
        )
        return proj(y, self.table[...])

    model = _CustomVjpF32BwdHead(jnp.bfloat16)
    graphdef, state = nnx.split(model)
    leaves, treedef = jax.tree.flatten(state)
    abstract = [
        jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves
    ]
    head, incompatible = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
        graphdef,
        treedef,
        abstract,
        jax.ShapeDtypeStruct((_B, 8, _H), jnp.bfloat16),
    )
    self.assertIsNone(incompatible)
    table_idx = next(i for i, x in enumerate(leaves) if x.shape == (_H, _V))
    self.assertEqual(head[table_idx], jnp.dtype(jnp.float32))

    want = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        model=_CustomVjpF32BwdHead(jnp.bfloat16),
    )
    got = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        model=_CustomVjpF32BwdHead(jnp.bfloat16),
        expect=[True],
    )
    self._assert_bf16_parity(got, want)

  def test_custom_jvp_rule_f32_read_prevents_bf16_narrowing(self):
    # Primal casts `w` to bf16, but the `custom_jvp` rule reads `w` in float32
    # -> must not narrow `w`'s gather dtype to bf16.
    @jax.custom_jvp
    def proj(y, w):
      return jnp.dot(y, w.astype(jnp.bfloat16)).astype(jnp.float32)

    @proj.defjvp
    def proj_jvp(primals, tangents):
      y, w = primals
      y_dot, w_dot = tangents
      primal_out = jnp.dot(y, w.astype(jnp.bfloat16)).astype(jnp.float32)
      tangent_out = jnp.dot(y_dot.astype(jnp.float32), w) + jnp.dot(
          y.astype(jnp.float32), w_dot
      )
      return primal_out, tangent_out

    class _CustomJvpF32Head(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(
            jnp.bfloat16
        )
        return proj(y, self.table[...])

    model = _CustomJvpF32Head(jnp.bfloat16)
    graphdef, state = nnx.split(model)
    leaves, treedef = jax.tree.flatten(state)
    abstract = [
        jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves
    ]
    head, incompatible = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
        graphdef,
        treedef,
        abstract,
        jax.ShapeDtypeStruct((_B, 8, _H), jnp.bfloat16),
    )
    self.assertIsNone(incompatible)
    table_idx = next(i for i, x in enumerate(leaves) if x.shape == (_H, _V))
    self.assertEqual(head[table_idx], jnp.dtype(jnp.float32))

    want = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        model=_CustomJvpF32Head(jnp.bfloat16),
    )
    got = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        model=_CustomJvpF32Head(jnp.bfloat16),
        expect=[True],
    )
    self._assert_bf16_parity(got, want)

  def test_custom_jvp_tangent_dtype_mismatch_reverts_narrowing(self):
    # Primal casts `w` to bf16, and the `custom_jvp` rule's tangent dtype
    # follows `w_dot` (f32 when `w` is f32, bf16 when narrowed -> TypeError).
    # Narrowed pullback validation must catch this and revert `w` to float32.
    @jax.custom_jvp
    def proj(y, w):
      return jnp.dot(y, w.astype(jnp.bfloat16)).astype(jnp.float32)

    @proj.defjvp
    def proj_jvp(primals, tangents):
      y, w = primals
      y_dot, w_dot = tangents
      w16 = w.astype(jnp.bfloat16)
      primal_out = jnp.dot(y, w16).astype(jnp.float32)
      tangent_out = jnp.dot(y_dot, w16) + jnp.dot(y, w_dot)
      return primal_out, tangent_out

    class _CustomJvpTangentMismatchHead(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(
            jnp.bfloat16
        )
        return proj(y, self.table[...])

    model = _CustomJvpTangentMismatchHead(jnp.bfloat16)
    graphdef, state = nnx.split(model)
    leaves, treedef = jax.tree.flatten(state)
    abstract = [
        jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves
    ]
    head, incompatible = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
        graphdef,
        treedef,
        abstract,
        jax.ShapeDtypeStruct((_B, 8, _H), jnp.bfloat16),
    )
    self.assertIsNone(incompatible)
    table_idx = next(i for i, x in enumerate(leaves) if x.shape == (_H, _V))

    want = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        model=_CustomJvpTangentMismatchHead(jnp.bfloat16),
    )
    got = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        model=_CustomJvpTangentMismatchHead(jnp.bfloat16),
        expect=[True],
    )
    self._assert_bf16_parity(got, want)
    self.assertEqual(head[table_idx], jnp.dtype(jnp.float32))

  @parameterized.named_parameters(
      ('custom_vjp_only', False),
      ('with_stock_bf16_read', True),
  )
  def test_custom_vjp_f32_cotangent_with_narrowed_primal(self, stock_read):
    # Primal/`fwd` casts `w` to bf16 and saves `w_bf16`, while `bwd` returns a
    # hardcoded f32 `dw`. Alone, JAX's `_temporary_dtype_exception` allows it
    # (so the gather dtype depends on the JAX version); combined with a stock
    # bf16 read of the same leaf, `add_any` rejects mixing bf16 + f32 cotangents
    # unless narrowed pullback validation reverts `w` to float32.
    @jax.custom_vjp
    def proj(y, w):
      return jnp.dot(y, w.astype(jnp.bfloat16)).astype(jnp.float32)

    def proj_fwd(y, w):
      w16 = w.astype(jnp.bfloat16)
      return jnp.dot(y, w16).astype(jnp.float32), (y, w16)

    def proj_bwd(res, ct):
      y, w16 = res
      dy = jnp.dot(ct, w16.astype(jnp.float32).T).astype(y.dtype)
      dw = jnp.einsum('bth,btv->hv', y.astype(jnp.float32), ct)
      return dy, dw

    proj.defvjp(proj_fwd, proj_bwd)

    class _CustomVjpHardcodedF32DwHead(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(
            jnp.bfloat16
        )
        out = proj(y, self.table[...])
        if stock_read:
          out = out + jnp.dot(y, self.table[...].astype(jnp.bfloat16)).astype(
              jnp.float32
          )
        return out

    model = _CustomVjpHardcodedF32DwHead(jnp.bfloat16)
    graphdef, state = nnx.split(model)
    leaves, treedef = jax.tree.flatten(state)
    abstract = [
        jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves
    ]
    head, incompatible = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
        graphdef,
        treedef,
        abstract,
        jax.ShapeDtypeStruct((_B, 8, _H), jnp.bfloat16),
    )
    self.assertIsNone(incompatible)
    table_idx = next(i for i, x in enumerate(leaves) if x.shape == (_H, _V))
    self.assertIn(table_idx, head)

    want = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        model=_CustomVjpHardcodedF32DwHead(jnp.bfloat16),
    )
    got = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        model=_CustomVjpHardcodedF32DwHead(jnp.bfloat16),
        expect=[True],
    )
    if stock_read:
      self.assertEqual(head[table_idx], jnp.dtype(jnp.float32))
      # With both `proj` and a stock bf16 dot, OSS TPU XLA fusion adds 1-2
      # bf16 ULPs to `dL/dh` (max_abs 2^-7 near zero).
      np.testing.assert_allclose(got[0], want[0], rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(got[1], want[1], rtol=1e-5, atol=1e-6)
      for name in ('h', 'scale', 'table'):
        g = np.asarray(got[2][name][...], np.float32)
        w = np.asarray(want[2][name][...], np.float32)
        self.assertLess(np.linalg.norm(g - w) / np.linalg.norm(w), 2.0**-6, name)
    else:
      self._assert_bf16_parity(got, want)

  def test_bf16_narrowing_preserved_for_stock_and_tied_cotangents(self):
    # Both stock bf16 heads and MaxText `tie_lm_head_cotangents=True` heads
    # (identity custom_vjp before the bf16 cast) must preserve bf16 narrowing.
    class _TiedCotangentsHead(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(self.dtype)
        y_h, tbl_h = _tied(y, self.table[...])
        return jnp.dot(y_h, tbl_h.astype(self.dtype)).astype(self.logits_dtype)

    for label, cls in (
        ('stock', _HeadOnly),
        ('tied_cotangents', _TiedCotangentsHead),
    ):
      with self.subTest(label):
        model = cls(jnp.bfloat16)
        graphdef, state = nnx.split(model)
        leaves, treedef = jax.tree.flatten(state)
        abstract = [
            jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x))
            for x in leaves
        ]
        head, incompatible = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
            graphdef,
            treedef,
            abstract,
            jax.ShapeDtypeStruct((_B, 8, _H), jnp.bfloat16),
        )
        self.assertIsNone(incompatible)
        table_idx = next(i for i, x in enumerate(leaves) if x.shape == (_H, _V))
        self.assertEqual(head[table_idx], jnp.dtype(jnp.bfloat16))

        want = self._run(
            sharded=False, dtype=jnp.bfloat16, model=cls(jnp.bfloat16)
        )
        got = self._run(
            sharded=True,
            dtype=jnp.bfloat16,
            model=cls(jnp.bfloat16),
            expect=[True],
        )
        self._assert_bf16_parity(got, want)

  def test_falls_back_when_custom_vjp_pullback_cannot_be_traced(self):
    # A custom_vjp whose bwd fails to trace must fall back cleanly on
    # forward-only calls instead of raising during analysis.
    @jax.custom_vjp
    def broken_bwd_id(w):
      return w

    def broken_fwd(w):
      return w, None

    def broken_bwd(_, ct):
      del ct
      raise RuntimeError('bwd cannot be traced')

    broken_bwd_id.defvjp(broken_fwd, broken_bwd)

    class _BrokenBwdHead(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(self.dtype)
        return jnp.dot(y, broken_bwd_id(self.table[...]).astype(self.dtype))

    model = _BrokenBwdHead(jnp.float32)
    graphdef, state = nnx.split(model)
    tokens, segment_ids, positions, _ = self._inputs(_B, _T)

    def fwd_only(st):
      return common.compute_per_token_logps(
          graphdef,
          st,
          jnp.zeros((_B, 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=0.7,
          chunk_size=8,
      )

    with self._head_switch(sharded=False):
      want = jax.jit(fwd_only)(state)
    with self.assertLogs(level='INFO') as logs:
      with self._head_switch(sharded=True, expect=[False]):
        got = jax.jit(fwd_only)(state)
    self.assertIn('cannot be traced', '\n'.join(logs.output))
    np.testing.assert_array_equal(got, want)

  def test_dead_read_and_shape_only_read_state_leaf(self):
    # Plain `Variable[...]` dead reads or `.shape` reads produce no jaxpr
    # equation; `_UnusedLeafPlaceholder` handles `[...]` metadata access while
    # failing loudly on non-Ellipsis indexing.
    class _DeadReadHead(_HeadOnly):

      def __init__(self, dtype):
        super().__init__(dtype)
        # Non-divisible shape verifies unused leaf is not gathered.
        self.unused = nnx.Param(jnp.ones((3,), dtype))

      def compute_final_logits(self, h):
        _ = self.unused[...]
        scale_factor = float(self.unused[...].shape[0]) / 3.0
        return super().compute_final_logits(h) * scale_factor

    want = self._run(sharded=False, model=_DeadReadHead(jnp.float32))
    got = self._run(
        sharded=True, model=_DeadReadHead(jnp.float32), expect=[True]
    )
    self._assert_parity(got, want)
    placeholder = sharded_logps_head._UnusedLeafPlaceholder((3,), jnp.float32)  # pylint: disable=protected-access
    self.assertIs(placeholder[...], placeholder)
    with self.assertRaises(TypeError):
      _ = placeholder[0]

  @parameterized.named_parameters(
      ('concrete_named_sharding_set_mesh', False, False, 'nontrivial'),
      ('concrete_named_sharding_legacy_mesh', False, True, 'nontrivial'),
      ('gated_pspec_set_mesh', True, False, 'nontrivial'),
      ('gated_pspec_legacy_mesh', True, True, 'nontrivial'),
      ('size_one_axis_set_mesh', False, False, 'size_one'),
      ('unconstrained_spec_set_mesh', False, False, 'unconstrained'),
      ('mismatched_mesh_set_mesh', False, False, 'mismatched_mesh'),
  )
  def test_falls_back_on_sharding_constraint_in_head(
      self, gated_on_abstract_mesh, legacy_mesh, spec_kind
  ):
    # Heads that emit `with_sharding_constraint` (over nontrivial axes, size-1
    # manual axes, `P.UNCONSTRAINED`, or a mismatched mesh) must fall back
    # cleanly instead of crashing inside `shard_map`.
    mesh = self.mesh
    other_mesh = Mesh(
        np.array(jax.devices()[: jax.device_count()]).reshape(2, -1),
        ('m0', 'm1'),
    )

    class _ConstrainedHead(_HeadOnly):

      def compute_final_logits(self, h):
        if spec_kind == 'nontrivial':
          spec = P(('data', 'fsdp', 'expert'), 'context', None)
          sharding = (
              spec if gated_on_abstract_mesh else NamedSharding(mesh, spec)
          )
        elif spec_kind == 'size_one':
          sharding = NamedSharding(mesh, P('data', None, None))
        elif spec_kind == 'unconstrained':
          sharding = NamedSharding(mesh, P(P.UNCONSTRAINED, None, None))
        elif spec_kind == 'mismatched_mesh':
          sharding = NamedSharding(other_mesh, P('m0', 'm1', None))
        else:
          raise ValueError(f'Unknown spec_kind: {spec_kind}')
        if gated_on_abstract_mesh:
          if not jax.sharding.get_abstract_mesh().empty:
            h = jax.lax.with_sharding_constraint(h, sharding)
        else:
          h = jax.lax.with_sharding_constraint(h, sharding)
        return super().compute_final_logits(h)

    want = self._run(
        sharded=False,
        legacy_mesh=legacy_mesh,
        model=_ConstrainedHead(jnp.float32),
    )
    with self.assertLogs(level='INFO') as logs:
      got = self._run(
          sharded=True,
          legacy_mesh=legacy_mesh,
          expect=[False],
          model=_ConstrainedHead(jnp.float32),
      )
    self.assertIn('sharding_constraint', '\n'.join(logs.output))
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
      np.testing.assert_array_equal(g, w)

  @parameterized.named_parameters(
      ('in_shardings', 'in'),
      ('out_shardings', 'out'),
  )
  def test_falls_back_on_nested_jit_explicit_shardings(self, which):
    # Nested `jax.jit` with explicit `in_shardings`/`out_shardings` must fall
    # back cleanly even when `local_batch=1` (e.g. B=4 on 8-device mesh).
    mesh = self.mesh
    sharding = NamedSharding(
        mesh, P(('data', 'fsdp', 'expert'), 'context', None)
    )
    if which == 'in':
      nested = jax.jit(lambda x: x, in_shardings=sharding)
    else:
      nested = jax.jit(lambda x: x, out_shardings=sharding)

    class _NestedJitShardedHead(_HeadOnly):

      def compute_final_logits(self, h):
        return super().compute_final_logits(nested(h))

    want = self._run(
        sharded=False, batch=_B, model=_NestedJitShardedHead(jnp.float32)
    )
    with self.assertLogs(level='INFO') as logs:
      got = self._run(
          sharded=True,
          batch=_B,
          expect=[False],
          model=_NestedJitShardedHead(jnp.float32),
      )
    self.assertIn('jit', '\n'.join(logs.output))
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
      np.testing.assert_array_equal(g, w)

  def test_falls_back_on_python_scalar_nnx_param(self):
    # A Python-scalar `nnx.Param(1.0)` (no `.shape` attribute) must fall back
    # cleanly instead of raising `AttributeError` under eager, `disable_jit()`,
    # or closed-over jitted execution.
    class _PythonScalarGainHead(_HeadOnly):

      def __init__(self):
        super().__init__(jnp.float32)
        self.gain = nnx.Param(1.0)

      def compute_final_logits(self, h):
        return super().compute_final_logits(h) * self.gain.value

    model = _PythonScalarGainHead()
    graphdef, state = nnx.split(model)
    tokens, segment_ids, positions, _ = self._inputs(_B, _T)

    # (a) Eager direct call on the mesh.
    with jax.set_mesh(self.mesh), nn.logical_axis_rules(_RULES):
      with self.assertLogs(level='INFO') as logs:
        self.assertIsNone(
            sharded_logps_head.maybe_compute_sharded_chunked_logps(
                model, model.h[...], tokens, 1.0, 8, True
            )
        )
    self.assertIn('not divisible by', '\n'.join(logs.output))

    def call_logps(st):
      return common.compute_per_token_logps(
          graphdef,
          st,
          jnp.zeros((_B, 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=0.7,
          chunk_size=8,
      )

    # (b) `jax.disable_jit()` through `compute_per_token_logps`.
    with self._head_switch(sharded=False):
      with jax.disable_jit():
        want_eager = call_logps(state)
    with self.assertLogs(level='INFO') as logs_eager:
      with self._head_switch(sharded=True, expect=[False]):
        with jax.disable_jit():
          got_eager = call_logps(state)
    self.assertIn('not divisible by', '\n'.join(logs_eager.output))
    np.testing.assert_array_equal(got_eager, want_eager)

    # (c) Jitted with `state` closed over (scalar leaf stays a Python float).
    with self._head_switch(sharded=False):
      want_jit = jax.jit(lambda: call_logps(state))()
    with self.assertLogs(level='INFO') as logs_jit:
      with self._head_switch(sharded=True, expect=[False]):
        got_jit = jax.jit(lambda: call_logps(state))()
    self.assertIn('not divisible by', '\n'.join(logs_jit.output))
    np.testing.assert_array_equal(got_jit, want_jit)

  def test_falls_back_on_eager_and_disable_jit(self):
    # Direct eager calls and `with jax.disable_jit():` forward calls must fall
    # back cleanly instead of raising NotImplementedError on custom_vjp
    # symbolic_zeros inside shard_map.
    model = _HeadOnly(jnp.float32)
    graphdef, state = nnx.split(model)
    tokens, segment_ids, positions, _ = self._inputs(_B, _T)

    with (
        self._debug_verbosity(),
        jax.set_mesh(self.mesh),
        nn.logical_axis_rules(_RULES),
        self.assertLogs(level='DEBUG') as logs,
    ):
      self.assertIsNone(
          sharded_logps_head.maybe_compute_sharded_chunked_logps(
              model, model.h[...], tokens, 1.0, 8, True
          )
      )
    self.assertIn('eager', '\n'.join(logs.output))
    self.assertNotIn('sharded fused head', '\n'.join(logs.output))

    with (
        self._debug_verbosity(),
        self.assertLogs(level='DEBUG') as disable_jit_logs,
        self._head_switch(sharded=True, expect=[False]),
        jax.disable_jit(),
    ):
      got = common.compute_per_token_logps(
          graphdef,
          state,
          jnp.zeros((_B, 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=0.7,
          chunk_size=8,
      )
    self.assertIn('eager', '\n'.join(disable_jit_logs.output))
    self.assertNotIn('sharded fused head', '\n'.join(disable_jit_logs.output))
    with self._head_switch(sharded=False):
      want = common.compute_per_token_logps(
          graphdef,
          state,
          jnp.zeros((_B, 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=0.7,
          chunk_size=8,
      )
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=2e-5)

  @parameterized.parameters(np.int32(8), np.int64(8))
  def test_numpy_integral_chunk_size(self, np_chunk_size):
    # NumPy integer chunk sizes work both on-mesh and off-mesh.
    want = self._run(sharded=False, chunk_size=8)
    got = self._run(sharded=True, chunk_size=np_chunk_size, expect=[True])
    self._assert_parity(got, want)

    model = _HeadOnly(jnp.float32)
    tokens = self._inputs(_B, _T)[0]
    self.assertIsNone(
        sharded_logps_head.maybe_compute_sharded_chunked_logps(
            model, model.h[...], tokens, 1.0, np_chunk_size, True
        )
    )

  def test_head_parameters_scan_carry_swap_and_const_narrowing(self):
    # `scan` carry operands must not be narrowed by 1-shot recursion (which
    # breaks carry-swap), while loop-invariant `scan` consts still narrow
    # soundly to bfloat16 when only used in bfloat16.
    class _ScanCarrySwapHead(_HeadOnly):

      def __init__(self):
        super().__init__(jnp.bfloat16)
        self.table2 = nnx.Param(
            3.0 * jax.random.normal(jax.random.PRNGKey(9), (_H, _V)) / _H**0.5
        )

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y_norm = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y_f32 = y_norm * (self.scale[...].astype(jnp.float32) + 1.0)
        y_bf16 = y_f32.astype(jnp.bfloat16)

        def body(carry, _):
          a, b = carry
          out_a = jnp.dot(y_bf16, a.astype(jnp.bfloat16)).astype(jnp.float32)
          out_b = jnp.dot(y_f32, b)
          return (b, a), out_a + out_b

        _, ys = jax.lax.scan(
            body, (self.table[...], self.table2[...]), None, length=2
        )
        return jnp.sum(ys, axis=0) * 0.25

    class _ScanConstBf16Head(_HeadOnly):

      def compute_final_logits(self, h):
        x = h.astype(jnp.float32)
        y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
        y = (y * (self.scale[...].astype(jnp.float32) + 1.0)).astype(
            jnp.bfloat16
        )

        def body(acc, _):
          step = jnp.dot(
              y,
              self.table[...].astype(jnp.bfloat16),
              preferred_element_type=jnp.float32,
          )
          return acc + step, None

        total, _ = jax.lax.scan(
            body, jnp.zeros((*h.shape[:-1], _V), jnp.float32), None, length=2
        )
        return total * 0.5

    # Carry-swap: both float32 tables stay float32 and run with parity.
    swap_model = _ScanCarrySwapHead()
    graphdef, state = nnx.split(swap_model)
    leaves, treedef = jax.tree.flatten(state)
    abstract = [
        jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves
    ]
    head, incompatible = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
        graphdef,
        treedef,
        abstract,
        jax.ShapeDtypeStruct((1, 8, _H), jnp.bfloat16),
    )
    self.assertIsNone(incompatible)
    table_indices = [i for i, x in enumerate(leaves) if x.shape == (_H, _V)]
    self.assertLen(table_indices, 2)
    for idx in table_indices:
      self.assertEqual(head[idx], jnp.dtype(jnp.float32))

    want_swap = self._run(
        sharded=False, dtype=jnp.bfloat16, model=_ScanCarrySwapHead()
    )
    got_swap = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        model=_ScanCarrySwapHead(),
        expect=[True],
    )
    self._assert_bf16_parity(got_swap, want_swap)
    g2 = np.asarray(got_swap[2]['table2'][...], np.float32)
    w2 = np.asarray(want_swap[2]['table2'][...], np.float32)
    self.assertLess(np.linalg.norm(g2 - w2) / np.linalg.norm(w2), 2.0**-6)

    # Scan const: bf16-only const narrows soundly to bfloat16.
    const_model = _ScanConstBf16Head(jnp.bfloat16)
    gd_c, st_c = nnx.split(const_model)
    leaves_c, td_c = jax.tree.flatten(st_c)
    abs_c = [
        jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves_c
    ]
    head_c, inc_c = sharded_logps_head._analyze_head(  # pylint: disable=protected-access
        gd_c, td_c, abs_c, jax.ShapeDtypeStruct((1, 8, _H), jnp.bfloat16)
    )
    self.assertIsNone(inc_c)
    t_idx = next(i for i, x in enumerate(leaves_c) if x.shape == (_H, _V))
    self.assertEqual(head_c[t_idx], jnp.dtype(jnp.bfloat16))

    want_c = self._run(
        sharded=False,
        dtype=jnp.bfloat16,
        model=_ScanConstBf16Head(jnp.bfloat16),
    )
    got_c = self._run(
        sharded=True,
        dtype=jnp.bfloat16,
        model=_ScanConstBf16Head(jnp.bfloat16),
        expect=[True],
    )
    self._assert_bf16_parity(got_c, want_c)

  def test_fused_backward_has_no_gather_scatter_or_logits_barrier(self):
    # Both fused and entropy-differentiated paths score targets with one-hot
    # select-sum (zero gather/scatter). When only log-probs are differentiated,
    # the fused backward forms d_logits elementwise without recomputing vocab
    # reductions and places `optimization_barrier` only on the two 1D/2D
    # parameter shards (never on 3D [batch, chunk, vocab] logits).
    fused_text = self._run(sharded=True, differentiate=('logps',), lower=True)
    entropy_text = self._run(
        sharded=True, differentiate=('logps', 'entropy'), lower=True
    )
    for text in (fused_text, entropy_text):
      for op in ('gather', 'scatter'):
        self.assertEmpty(re.findall(rf'\bstablehlo\.{op}\b', text))
    barriers = re.findall(r'stablehlo\.optimization_barrier[^\n]*', fused_text)
    self.assertLen(barriers, 2, barriers)
    logits_3d_pattern = rf'tensor<[^>]*x[^>]*x{_V}x'
    self.assertTrue(
        all(re.search(logits_3d_pattern, b) is None for b in barriers),
        barriers,
    )
    # Fused backward skips vocab max/sum-exp reductions in the backward loop.
    fused_reduces = len(re.findall(r'\bstablehlo\.reduce\b', fused_text))
    entropy_reduces = len(re.findall(r'\bstablehlo\.reduce\b', entropy_text))
    self.assertLess(fused_reduces, entropy_reduces)

  def test_grad_scatter_in_loop_and_float32_wire(self):
    # Each active head parameter's gradient is cast to float32 and
    # reduce-scattered inside the non-unrolled backward scan loop.
    found = []

    def walk(jaxpr, path):
      for eqn in jaxpr.eqns:
        if eqn.primitive.name == 'reduce_scatter':
          in_dtype = eqn.invars[0].aval.dtype
          found.append((tuple(path), in_dtype))
        for v in eqn.params.values():
          for sub in v if isinstance(v, (list, tuple)) else [v]:
            sub = getattr(sub, 'jaxpr', sub)
            if hasattr(sub, 'eqns'):
              unroll = eqn.params.get('unroll', 1)
              walk(sub, path + [(eqn.primitive.name, unroll)])

    walk(
        self._run(
            sharded=True,
            dtype=jnp.bfloat16,
            differentiate=('logps',),
            lower='jaxpr',
        ).jaxpr,
        [],
    )
    self.assertLen(found, 2)
    for path, in_dtype in found:
      self.assertEqual(in_dtype, jnp.float32)
      scans = [u for name, u in path if name == 'scan']
      self.assertNotEmpty(scans, path)
      self.assertIn(scans[-1], (1, False), path)

  def test_int_and_bool_state_leaves_under_vjp_and_grad(self):
    # Divisible integer/boolean state leaves read by compute_final_logits must
    # not enter active_idx or receive non-float0 zeros under jax.vjp or
    # jax.grad(..., allow_int=True).
    class _IntBoolHead(_HeadOnly):

      def __init__(self, dtype):
        super().__init__(dtype)
        self.int_offset = nnx.Param(jnp.arange(_V, dtype=jnp.int32) % 3)
        self.keep_mask = nnx.Param(jnp.ones((_V,), dtype=jnp.bool_))

      def compute_final_logits(self, h):
        logits = super().compute_final_logits(h)
        offset = self.int_offset[...].astype(logits.dtype) * 0.1
        return jnp.where(self.keep_mask[...], logits + offset, -logits)

    tokens, segment_ids, positions, weights = self._inputs(_B, _T)
    model = _IntBoolHead(jnp.float32)
    graphdef, state = nnx.split(model)

    def forward_fn(st):
      logps = common.compute_per_token_logps(
          graphdef,
          st,
          jnp.zeros((tokens.shape[0], 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          stop_gradient=False,
          return_entropy=False,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=1.0,
          chunk_size=16,
      )
      return jnp.sum(logps * weights[1])

    def run_vjp_and_grad(sharded):
      with self._head_switch(
          sharded=sharded, expect=[True, True] if sharded else None
      ):
        g_grad = jax.jit(jax.grad(forward_fn, allow_int=True))(state)
        jax.clear_caches()
        val_vjp, vjp_fn = jax.jit(lambda st: jax.vjp(forward_fn, st))(state)
        (g_vjp,) = jax.jit(vjp_fn)(jnp.ones_like(val_vjp))
        return val_vjp, g_vjp, g_grad

    want_val, want_vjp, want_grad = run_vjp_and_grad(False)
    got_val, got_vjp, got_grad = run_vjp_and_grad(True)
    np.testing.assert_allclose(got_val, want_val, rtol=1e-5, atol=1e-5)
    for got_tree, want_tree in ((got_vjp, want_vjp), (got_grad, want_grad)):
      for leaf_name in ('h', 'scale', 'table'):
        np.testing.assert_allclose(
            got_tree[leaf_name][...],
            want_tree[leaf_name][...],
            rtol=1e-5,
            atol=1e-5,
        )
      for leaf_name in ('int_offset', 'keep_mask'):
        self.assertEqual(
            got_tree[leaf_name][...].dtype, jax.dtypes.float0
        )
        self.assertEqual(
            got_tree[leaf_name][...].shape, want_tree[leaf_name][...].shape
        )

    # Also verify the SymbolicZero cotangent path (_zero_bwd_grads).
    def zero_ct_fn(st):
      logps = common.compute_per_token_logps(
          graphdef,
          st,
          jnp.zeros((tokens.shape[0], 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          stop_gradient=False,
          return_entropy=False,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=1.0,
          chunk_size=16,
      )
      return jnp.sum(jax.lax.stop_gradient(logps)) + jnp.sum(st['scale'][...])

    with self._head_switch(sharded=True, expect=[True]):
      g_zero = jax.jit(jax.grad(zero_ct_fn, allow_int=True))(state)
    for leaf_name in ('int_offset', 'keep_mask'):
      self.assertEqual(g_zero[leaf_name][...].dtype, jax.dtypes.float0)
    fake_plan = mock.Mock(
        spec=sharded_logps_head._ShardedHeadPlan,  # pylint: disable=protected-access
        grad_shard_shapes=((1,), (1,), (1,)),
        param_dtypes=(
            np.dtype(jnp.float32),
            np.dtype(jnp.int32),
            np.dtype(jnp.bool_),
        ),
    )
    dh_z, tok_z, d_f32, d_int, d_bool = sharded_logps_head._zero_bwd_grads(  # pylint: disable=protected-access
        fake_plan,
        jnp.zeros((1, 1, 1), jnp.float32),
        True,
        (True, True, True),
    )
    self.assertEqual(dh_z.shape, (1, 1, 1))
    self.assertIsNone(tok_z)
    np.testing.assert_array_equal(d_f32, np.zeros((1,), np.float32))
    self.assertIsNone(d_int)
    self.assertIsNone(d_bool)

  @parameterized.named_parameters(
      ('logps_only', ('logps',)),
      ('entropy_only', ('entropy',)),
  )
  def test_start_padding_masks_zero_to_segment_transitions(self, differentiate):
    # Row 0 transitions 0 -> 1 right on the `context=2` shard boundary (t=32).
    # Rows 1-2 have interior leading-padding shifts; row 3 has an inter-segment
    # gap at t=48. All transition positions must output 0.0 log-prob/entropy and
    # pass zero backward cotangent into `h[:, shift - 1]`.
    batch, seq = _B, _T
    boundary = seq // self.mesh.shape['context']
    self.assertEqual(boundary, 32)
    transitions = ((0, boundary), (1, 12), (2, 40), (3, 48))

    seg_np = np.ones((batch, seq), np.int32)
    seg_np[0, :boundary] = 0
    seg_np[1, :12] = 0
    seg_np[2, :40] = 0
    seg_np[3, 44:48] = 0
    seg_np[3, 48:] = 2

    model = _HeadOnly(jnp.float32, batch, seq)
    graphdef, state = nnx.split(model)
    tokens, _, positions, weights = self._inputs(batch, seq)
    batch_axes = ('data', 'fsdp', 'expert')
    segment_ids = jax.device_put(
        jnp.asarray(seg_np), NamedSharding(self.mesh, P(batch_axes, 'context'))
    )

    def loss(st):
      logps, entropy = common.compute_per_token_logps(
          graphdef,
          st,
          jnp.zeros((batch, 0), jnp.int32),
          tokens,
          pad_id=0,
          eos_id=-1,
          stop_gradient=False,
          return_entropy=True,
          segment_ids=segment_ids,
          segment_positions=positions,
          temperature=0.7,
          chunk_size=8,
      )
      lp, en = (
          x if name in differentiate else jax.lax.stop_gradient(x)
          for name, x in (('logps', logps), ('entropy', entropy))
      )
      # Put non-zero weights directly on transition indices to catch any leak.
      value = jnp.sum(lp * weights[0]) + jnp.sum(en * weights[1])
      return value, (logps, entropy)

    with self._head_switch(sharded=True, rules=_RULES, expect=[True]):
      (_, (logps, entropy)), grads = jax.jit(
          jax.value_and_grad(loss, has_aux=True)
      )(state)

    logps_np = np.asarray(logps)
    entropy_np = np.asarray(entropy)
    dh_np = np.asarray(grads['h'].value)
    for row, shift in transitions:
      self.assertEqual(logps_np[row, shift], 0.0)
      self.assertEqual(entropy_np[row, shift], 0.0)
      np.testing.assert_array_equal(dh_np[row, shift - 1], 0.0)
      self.assertNotEqual(logps_np[row, shift + 1], 0.0)
      self.assertNotEqual(entropy_np[row, shift + 1], 0.0)
      self.assertTrue(np.any(dh_np[row, shift] != 0.0))

  @parameterized.parameters(
      dict(return_entropy=False, chunk_size=5, diff_entropy=False),
      dict(return_entropy=True, chunk_size=5, diff_entropy=False),
      dict(return_entropy=True, chunk_size=8, diff_entropy=True),
  )
  def test_packed_topk_matches_chunked_head_with_context_parallel(
      self, return_entropy, chunk_size, diff_entropy
  ):
    rng = np.random.default_rng(123)
    tokens = jnp.asarray(rng.integers(0, _V, size=(_B, _T)), dtype=jnp.int32)
    # Include the sampled token and a duplicate candidate to exercise
    # scatter-add accumulation across axis -1.
    other = jnp.asarray(rng.integers(0, _V, size=(_B, _T, 2)), dtype=jnp.int32)
    topk_ids = jnp.concatenate(
        [tokens[..., None], other, other[..., :1]], axis=-1
    )
    seg_ids = jnp.ones((_B, _T), dtype=jnp.int32)
    seg_pos = jnp.broadcast_to(jnp.arange(_T, dtype=jnp.int32), (_B, _T))
    w_tok = jnp.asarray(rng.normal(size=(_B, _T)), dtype=jnp.float32)
    w_topk = jnp.asarray(rng.normal(size=(_B, _T, 4)), dtype=jnp.float32)
    w_ent = jnp.asarray(rng.normal(size=(_B, _T)), dtype=jnp.float32)

    model = _HeadOnly(jnp.float32)
    graphdef, state = nnx.split(model)
    batch_axes = ('data', 'fsdp', 'expert')
    token_sharding = NamedSharding(self.mesh, P(batch_axes, 'context'))
    topk_sharding = NamedSharding(self.mesh, P(batch_axes, 'context', None))
    tokens_s = jax.device_put(tokens, token_sharding)
    topk_s = jax.device_put(topk_ids, topk_sharding)
    seg_ids_s = jax.device_put(seg_ids, token_sharding)
    seg_pos_s = jax.device_put(seg_pos, token_sharding)

    def eval_fn(s):
      out, topk_lp = common.compute_per_token_logps(
          graphdef,
          s,
          jnp.zeros((_B, 0), dtype=jnp.int32),
          tokens_s,
          pad_id=0,
          eos_id=-1,
          stop_gradient=False,
          return_entropy=return_entropy,
          segment_ids=seg_ids_s,
          segment_positions=seg_pos_s,
          temperature=0.7,
          chunk_size=chunk_size,
          topk_token_ids=topk_s,
      )
      lp, ent = out if return_entropy else (out, None)
      return lp, ent, topk_lp

    def scalar_loss(s):
      lp, ent, topk_lp = eval_fn(s)
      loss = jnp.sum(lp * w_tok) + jnp.sum(topk_lp * w_topk)
      if diff_entropy:
        loss = loss + jnp.sum(ent * w_ent)
      return loss

    with self._head_switch(sharded=True, rules=_RULES, expect=[True]):
      with self.assertLogs(level='INFO') as logs:
        got_lp, got_ent, got_topk = eval_fn(state)
      self.assertTrue(any('sharded fused head' in msg for msg in logs.output))
      got_grads = jax.grad(scalar_loss)(state)
    with self._head_switch(sharded=False, rules=_RULES):
      want_lp, want_ent, want_topk = eval_fn(state)
      want_grads = jax.grad(scalar_loss)(state)

    self.assertEqual(got_topk.shape, (_B, _T, 4))
    np.testing.assert_array_equal(np.asarray(got_topk)[:, 0, :], 0.0)
    np.testing.assert_allclose(got_lp, want_lp, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_topk, want_topk, rtol=1e-5, atol=1e-5)
    if return_entropy:
      np.testing.assert_allclose(got_ent, want_ent, rtol=1e-5, atol=1e-5)
    for gg, wg in zip(jax.tree.leaves(got_grads), jax.tree.leaves(want_grads)):
      np.testing.assert_allclose(gg, wg, rtol=1e-4, atol=1e-4)


class FusedScoringTest(parameterized.TestCase):
  """The fused head's chunk scoring against what it replaces.

  `_head_logps_stats` and `_head_logps_cotangent` against
  `selective_log_softmax`, `compute_entropy_from_logits` and `jax.vjp` of
  `selective_log_softmax`, on logits with non-finite entries, |logit| >= 1e9
  boundaries, narrow token dtypes, non-finite cotangents, and out-of-range
  target ids. One device is enough.
  """

  _V = 50

  def _inputs(self):
    """[2, 9, 50] logits, [2, 9] target ids and [2, 9] log-prob cotangents."""
    rng = np.random.default_rng(1)
    logits = 4.0 * rng.normal(size=(2, 9, self._V)).astype(np.float32)
    logits[0, 0, 7] = np.inf
    logits[0, 1, 8] = -np.inf
    logits[0, 2, 9] = np.nan
    logits[0, 3, 10] = 1e9
    logits[0, 4, 11] = -1e9
    logits[0, 5, 12] = 2e9
    logits[0, 6, 13] = -2e9
    logits[1, 4, :] = -np.inf  # no finite logit in the row
    ids = rng.integers(0, self._V, (2, 9)).astype(np.int32)
    # Targets on the non-finite and boundary entries; ids counting from the end;
    # and ids outside [-V, V), which take_along_axis reads as NaN.
    ids[0] = [7, 8, 9, 10, 11, 12, 13, self._V, -self._V - 1]
    ids[1, 0] = -1
    ids[1, 1] = -self._V
    ids[1, 2] = 2**30
    g = rng.normal(size=(2, 9)).astype(np.float32)
    return jnp.asarray(logits), jnp.asarray(ids), jnp.asarray(g)

  def test_target_hit(self):
    ids = jnp.array([0, 4, 5, -1, -5, -6, 2**30], jnp.int32)
    hit, valid = sharded_logps_head._target_hit(ids, (7, 5))  # pylint: disable=protected-access
    want = np.zeros((7, 5), bool)
    for row, v in ((0, 0), (1, 4), (3, 4), (4, 0)):
      want[row, v] = True
    np.testing.assert_array_equal(hit, want)
    np.testing.assert_array_equal(
        valid, [True, True, False, True, True, False, False]
    )

  @parameterized.named_parameters(
      ('int8_vocab300', jnp.int8, 300, [0, 5, 127, -1, -128]),
      ('uint8_vocab300', jnp.uint8, 300, [0, 5, 127, 255]),
      ('int16_vocab33000', jnp.int16, 33000, [0, 5, 32767, -1, -32768]),
      ('uint16_vocab66000', jnp.uint16, 66000, [0, 5, 32767, 65535]),
  )
  def test_target_hit_narrow_dtypes_no_wrap(self, dtype, vocab, id_list):
    # Narrow token dtypes must widen before broadcasted_iota / negative wrap so
    # vocab > dtype_max never marks multiple entries True.
    ids = jnp.array([id_list], dtype=dtype)
    hit, valid = sharded_logps_head._target_hit(ids, (1, len(id_list), vocab))  # pylint: disable=protected-access
    np.testing.assert_array_equal(np.asarray(hit).sum(axis=-1), 1)
    np.testing.assert_array_equal(valid, np.ones((1, len(id_list)), bool))

    rng = np.random.default_rng(7)
    logits = jnp.asarray(
        rng.normal(size=(1, len(id_list), vocab)).astype(np.float32)
    )
    g = jnp.asarray(rng.normal(size=(1, len(id_list))).astype(np.float32))
    logps, _, m, s = sharded_logps_head._head_logps_stats(logits, ids, False)  # pylint: disable=protected-access
    want_logps = common.selective_log_softmax(logits, ids)
    np.testing.assert_allclose(logps, want_logps, rtol=1e-5, atol=1e-5)

    got_d = sharded_logps_head._head_logps_cotangent(logits, ids, g, m, s)  # pylint: disable=protected-access
    _, vjp = jax.vjp(lambda x: common.selective_log_softmax(x, ids), logits)
    (want_d,) = vjp(g)
    np.testing.assert_allclose(got_d, want_d, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(True, False)
  def test_stats_match_selective_log_softmax(self, with_entropy):
    logits, ids, _ = self._inputs()
    stats = jax.jit(sharded_logps_head._head_logps_stats, static_argnums=2)  # pylint: disable=protected-access
    logps, entropy, m, s = stats(logits, ids, with_entropy)
    want = common.selective_log_softmax(logits, ids)
    # NaN exactly where take_along_axis reads outside the vocabulary.
    np.testing.assert_array_equal(np.isnan(logps), np.isnan(want))
    self.assertEqual(int(np.isnan(want).sum()), 3)
    np.testing.assert_allclose(logps, want, rtol=1e-6, atol=1e-6)
    x = np.asarray(sharded_logps_head.sanitize_logits_f32(logits), np.float32)
    np.testing.assert_array_equal(m, x.max(-1))
    shifted = (x - x.max(-1, keepdims=True)).astype(np.float64)
    np.testing.assert_allclose(s, np.exp(shifted).sum(-1), rtol=1e-5)
    if with_entropy:
      np.testing.assert_allclose(
          entropy,
          common.compute_entropy_from_logits(logits),
          rtol=1e-5,
          atol=1e-6,
      )
    else:
      self.assertIsNone(entropy)

  def test_cotangent_matches_autodiff(self):
    logits, ids, g = self._inputs()
    _, _, m, s = sharded_logps_head._head_logps_stats(logits, ids, False)  # pylint: disable=protected-access
    got = jax.jit(sharded_logps_head._head_logps_cotangent)(  # pylint: disable=protected-access
        logits, ids, g, m, s
    )
    _, vjp = jax.vjp(lambda x: common.selective_log_softmax(x, ids), logits)
    (want,) = vjp(g)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    # Verify exact bit-for-bit match at NaN, +/-inf, +/-1e9 ties, +/-2e9.
    got_np, want_np = np.asarray(got), np.asarray(want)
    edge_positions = (
        (0, 0, 7),
        (0, 1, 8),
        (0, 2, 9),
        (0, 3, 10),
        (0, 4, 11),
        (0, 5, 12),
        (0, 6, 13),
    )
    for b, t, v in edge_positions:
      np.testing.assert_array_equal(got_np[b, t, v], want_np[b, t, v])
    np.testing.assert_array_equal(got_np[1, 4], want_np[1, 4])
    # Non-finite and strictly out-of-bounds logits receive zero cotangent.
    logits_np = np.asarray(logits)
    zero_mask = (~np.isfinite(logits_np)) | (np.abs(logits_np) > 1e9)
    self.assertTrue(np.all(got_np[zero_mask] == 0.0))
    # Over a row of strictly-in-bounds logits the cotangent sums to
    # g - g * sum(p) = 0, or to -g when the id is outside the vocabulary,
    # whose g the gather's transpose drops.
    outside = np.zeros(g.shape, bool)
    outside[0, [7, 8]] = True  # ids V and -V - 1
    outside[1, 2] = True  # id 2**30
    in_bounds = np.all(
        np.isfinite(logits_np) & (np.abs(logits_np) < 1e9), axis=-1
    )
    np.testing.assert_allclose(
        got_np.sum(-1)[in_bounds & outside],
        -np.asarray(g)[in_bounds & outside],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        got_np.sum(-1)[in_bounds & ~outside], 0.0, rtol=0, atol=1e-5
    )

  def test_cotangent_nonfinite_grad_zeroed_at_masked_and_clipped_logits(self):
    # When incoming cotangent `g` is non-finite (NaN / ±inf), entries where
    # logits are NaN or |logits| > 1e9 produce clean 0.0 (matching
    # jax.vjp(selective_log_softmax) at NaN logits and avoiding jnp.clip VJP's
    # 0 * nonfinite -> NaN leak at |logits| > 1e9).
    logits, ids, _ = self._inputs()
    g = jnp.array(
        [
            [
                np.nan,
                np.inf,
                -np.inf,
                np.nan,
                np.inf,
                -np.inf,
                np.nan,
                1.0,
                1.0,
            ],
            [np.nan, np.inf, -np.inf, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    _, _, m, s = sharded_logps_head._head_logps_stats(logits, ids, False)  # pylint: disable=protected-access
    got = np.asarray(
        jax.jit(sharded_logps_head._head_logps_cotangent)(logits, ids, g, m, s)  # pylint: disable=protected-access
    )
    _, vjp = jax.vjp(lambda x: common.selective_log_softmax(x, ids), logits)
    want = np.asarray(vjp(g)[0])

    logits_np = np.asarray(logits)
    zero_mask = (~np.isfinite(logits_np)) | (np.abs(logits_np) > 1e9)
    self.assertTrue(np.any(zero_mask))
    np.testing.assert_array_equal(got[zero_mask], 0.0)
    nan_mask = np.isnan(logits_np)
    self.assertTrue(np.any(nan_mask))
    np.testing.assert_array_equal(want[nan_mask], 0.0)
    np.testing.assert_array_equal(got[nan_mask], want[nan_mask])

  def test_topk_cotangent_duplicates_bounds_and_nonfinite_zeroing(self):
    logits, ids_2d, g_2d = self._inputs()
    ids_3d = jnp.stack([ids_2d, ids_2d, -ids_2d - 1], axis=-1)
    g_3d = jnp.stack([g_2d, -0.25 * g_2d, 0.5 * g_2d], axis=-1)
    got_lp, _, m, s = sharded_logps_head._head_logps_stats(logits, ids_3d, False)  # pylint: disable=protected-access
    want_lp, vjp = jax.vjp(
        lambda x: common.selective_log_softmax(x, ids_3d), logits
    )
    np.testing.assert_allclose(
        got_lp, want_lp, rtol=1e-5, atol=1e-5, equal_nan=True
    )
    got_dx = np.asarray(
        jax.jit(sharded_logps_head._head_logps_cotangent)(  # pylint: disable=protected-access
            logits, ids_3d, g_3d, m, s
        )
    )
    want_dx = np.asarray(vjp(g_3d)[0])
    np.testing.assert_allclose(got_dx, want_dx, rtol=1e-5, atol=1e-5)

    bad_g = g_3d.at[0, 0, :].set(jnp.array([np.nan, np.inf, -np.inf]))
    got_bad = np.asarray(
        jax.jit(sharded_logps_head._head_logps_cotangent)(  # pylint: disable=protected-access
            logits, ids_3d, bad_g, m, s
        )
    )
    logits_np = np.asarray(logits)
    zero_mask = (~np.isfinite(logits_np)) | (np.abs(logits_np) > 1e9)
    np.testing.assert_array_equal(got_bad[zero_mask], 0.0)


if __name__ == '__main__':
  absltest.main()
