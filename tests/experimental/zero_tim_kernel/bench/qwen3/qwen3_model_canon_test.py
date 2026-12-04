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

"""Tests for `qwen3_model_canon` and `qwen3_canon_benchmark`."""

import contextlib
import dataclasses
import functools
import hashlib
import math
import os
import re
import typing
from unittest import mock

from absl.testing import absltest
from tunix.sft import utils as sft_utils
from absl.testing import parameterized
from flax import nnx
import jax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.experimental.zero_tim_kernel import canonical_logsoftmax
from tunix.experimental.zero_tim_kernel import fixed_order_reduce
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import test_utils
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_canon_benchmark
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon as qwen3_canon
from tunix.models.qwen3 import model as qwen3_stock


def setUpModule():
  test_utils.configure_cpu(num_devices=4)
  # B2 diagnostics (TPU target only): XLA writes the optimized HLO and buffer
  # assignment of the `jit_hbmdump_*` perf programs compiled by
  # `qwen3_canon_benchmark._dump_compiled_program` into the test outputs.
  dump_root = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
  if qwen3_canon_benchmark.hbm_dump_enabled() and dump_root:
    dump_dir = os.path.join(dump_root, 'xla_dump')
    os.environ['XLA_FLAGS'] = (
        f'{os.environ.get("XLA_FLAGS", "")} --xla_dump_to={dump_dir}'
        f' --xla_dump_hlo_module_re={qwen3_canon_benchmark.HBM_DUMP_MODULE_PREFIX}'
    ).strip()


def _make_test_config(
    *,
    use_tied_embedding: bool = True,
    tp_size: int = 1,
    vocab_size: int | None = None,
) -> qwen3_stock.ModelConfig:
  shd_cfg = (
      qwen3_canon.get_tp_sharding_config('tp')
      if tp_size > 1
      else qwen3_stock.ShardingConfig.get_default_sharding(is_sampling=True)
  )
  if vocab_size is None:
    # Under TP every rank's `V/TP` shard is one whole 1024-column tile so the
    # vocab-parallel log-softmax path is the one under test (see
    # `vocab_parallel_logsoftmax_admitted`).
    vocab_size = 1024 if tp_size == 1 else 1024 * tp_size
  return qwen3_stock.ModelConfig(
      num_layers=2,
      vocab_size=vocab_size,
      embed_dim=256,
      hidden_dim=512,
      num_heads=max(4, 2 * tp_size),
      head_dim=128,
      num_kv_heads=max(2, tp_size),
      norm_eps=1e-6,
      rope_theta=1_000_000,
      use_tied_embedding=use_tied_embedding,
      shd_config=shd_cfg,
      dtype=jnp.dtype(jnp.bfloat16),
      param_dtype=jnp.dtype(jnp.bfloat16),
  )


def _tp_mesh(tp_size: int) -> jax.sharding.Mesh:
  """`('fsdp', 'tp')` mesh over the first `tp_size` devices.

  Skips the test only when `test_utils.configure_cpu` recorded why it could
  not provide the devices (a shared OSS test process); otherwise too few
  devices is an error, not a silent skip.

  Args:
    tp_size: Tensor-parallel degree; the mesh shape is `(1, tp_size)`.

  Returns:
    The `('fsdp', 'tp')` mesh.
  """
  return test_utils.cpu_mesh((1, tp_size), ('fsdp', 'tp'))


def _interpret() -> bool:
  return test_utils.is_interpret_default()


# Cross-process fingerprint inputs (`_fingerprint_tokens`,
# `_init_fingerprint_weights`). The sha256 fingerprints printed by the TPU
# acceptance tests are only comparable across XLA / JAX versions if their
# inputs are: `jax.random.normal` / `uniform` run XLA-compiled arithmetic
# (`erf_inv` polynomial, affine maps, f32 -> bf16 rounding) whose last bit
# can move with the compiler. Across the HEAD move 1018513280 -> 1022340822
# every fingerprint changed while all Zero-TIM invariants held, and the same-
# seed op benchmark showed the device-generated inputs (not the kernels)
# moving. These
# inputs come from NumPy's frozen legacy `RandomState` stream as small
# integers times a power of two, which every backend represents exactly in
# bf16, so they are identical bits on any host, device and toolchain.
_FINGERPRINT_LEVELS = 64


def _fingerprint_tokens(shape: tuple[int, ...], vocab_size: int) -> jax.Array:
  """Token ids from NumPy's frozen legacy stream (backend-independent)."""
  rng = np.random.RandomState(2026)
  return jnp.asarray(rng.randint(0, vocab_size, size=shape), dtype=jnp.int32)


def _dyadic_uniform(
    rng: np.random.RandomState, shape: tuple[int, ...], std: float
) -> np.ndarray:
  """`k * 2**e` with `k` uniform in `[-L, L]`: exact in bf16, stddev ~`std`.

  `e` is the largest exponent whose stddev does not exceed `std` (up to the
  `sqrt(1 + 1/L)` of a discrete uniform), so the scale is within 2x of `std`.

  Args:
    rng: The host stream.
    shape: Output shape.
    std: Target standard deviation.

  Returns:
    float32 values, each exactly representable in bf16.
  """
  levels = _FINGERPRINT_LEVELS
  exponent = math.floor(math.log2(std * math.sqrt(3.0) / levels))
  k = rng.randint(-levels, levels + 1, size=shape).astype(np.float32)
  return k * np.float32(2.0**exponent)


def _init_fingerprint_weights(model: qwen3_canon.Qwen3Canon, seed: int) -> None:
  """`init_non_zero_mlp_weights` placement with host-exact weight values.

  Runs `init_non_zero_mlp_weights` (TP placement, unit norm gammas) and then
  overwrites every floating-point matrix / tensor parameter with
  `_dyadic_uniform` values of the same fan-in scale, generated in parameter
  path order and placed with the parameter's sharding.

  Args:
    model: The model to initialize in place (under its TP mesh).
    seed: Seed of the host `RandomState` stream.
  """
  qwen3_canon.init_non_zero_mlp_weights(model, seed=seed)
  rng = np.random.RandomState(seed)

  def regenerate(path, x):
    if x.ndim < 2 or not jnp.issubdtype(x.dtype, jnp.floating):
      return x
    name = jax.tree_util.keystr(path)
    shape = tuple(map(int, x.shape))
    if 'embedder' in name:  # [V, D]
      std = 0.8 * shape[1] ** -0.5
    elif 'lm_head' in name:  # [D, V]
      std = shape[0] ** -0.5
    elif 'o_proj' in name:  # [N, H, D]
      std = 0.8 * (shape[0] * shape[1]) ** -0.5
    else:  # q/k/v [D, N, H] and the MLP kernels [in, out]
      std = 0.8 * shape[0] ** -0.5
    host = _dyadic_uniform(rng, shape, std).astype(x.dtype)
    return jax.device_put(host, x.sharding)

  state = nnx.state(model, nnx.Param)
  nnx.update(model, jax.tree_util.tree_map_with_path(regenerate, state))


def _hlo_op_count(stablehlo_text: str, op: str) -> int:
  """Number of `stablehlo.<op>` instructions in lowered StableHLO text."""
  return len(re.findall(rf'stablehlo\.{op}\b', stablehlo_text))


def _input_digests(model: qwen3_canon.Qwen3Canon, tokens) -> tuple[str, str]:
  """sha256[:16] of the parameter state (path order) and of the tokens."""
  h = hashlib.sha256()
  leaves = jax.tree_util.tree_leaves_with_path(nnx.state(model, nnx.Param))
  for path, x in leaves:
    h.update(jax.tree_util.keystr(path).encode())
    h.update(np.ascontiguousarray(jax.device_get(x)).tobytes())
  tokens_sha = hashlib.sha256(
      np.ascontiguousarray(np.asarray(tokens)).tobytes()
  ).hexdigest()[:16]
  return h.hexdigest()[:16], tokens_sha


# Matches any HLO `all-gather` / `all-gather-start` whose `replica_groups`
# spans axis 0 (`'fsdp'`) of a `(2, 2)` `('fsdp', 'tp')` mesh: XLA prints named
# `'fsdp'` (including TPU fused 2D `{'fsdp','tp'}`), SPMD iota `'axis_0'`, or
# explicit `{{0,2},...}` / `{{0,1,2,3}}` lists; TP-only (`'tp'`, `'axis_1'`, or
# `{{0,1},{2,3}}`) does not match.
_FSDP_ALL_GATHER_RE = (
    r'all-gather(?:-start)?\([^\n]*replica_groups='
    r"(?:mesh\[[^\]]*\] \{[^}]*'(?:fsdp|axis_0)'|\{\{[^}]*\b0\b[^}]*\b2\b)"
)


def _perf_workload(label: str) -> qwen3_canon_benchmark.PerfWorkload:
  """The `DEFAULT_PERF_WORKLOADS` entry with this label."""
  workloads = qwen3_canon_benchmark.DEFAULT_PERF_WORKLOADS
  (workload,) = [w for w in workloads if w.label == label]
  return workload


def _vs_stock_cell(
    r: qwen3_canon_benchmark.PerfScalingRow,
    stock: qwen3_canon_benchmark.PerfScalingRow,
    attr: str,
    fmt: str,
) -> str:
  value = getattr(r, attr)
  return f'`{value:{fmt}}` ({value - getattr(stock, attr):+{fmt}})'


def _perf_delta_table(
    rows: list[qwen3_canon_benchmark.PerfScalingRow],
) -> str:
  """Latency / arena of every perf row with its delta against the stock row.

  Args:
    rows: `run_performance_scaling_benchmark` rows; every workload must have its
      `stock_qwen3 (model.py)` row.

  Returns:
    A Markdown table, one line per row, cells `value (delta vs stock)`.
  """
  by_workload: dict[str, dict[str, qwen3_canon_benchmark.PerfScalingRow]] = {}
  for r in rows:
    by_workload.setdefault(r.workload, {})[r.config_name] = r
  lines = [
      (
          '| Workload | Configuration | Sample ms (vs stock) |'
          ' Prefill ms (vs stock) | Fwd+Bwd ms (vs stock) |'
          ' Prefill Arena MB (vs stock) | Fwd+Bwd Arena MB (vs stock) |'
      ),
      '| :--- | :--- | :---: | :---: | :---: | :---: | :---: |',
  ]
  for workload, configs in by_workload.items():
    stock = configs['stock_qwen3 (model.py)']
    for name, r in configs.items():
      cells = [
          _vs_stock_cell(r, stock, 'sample_latency_ms', '.2f'),
          _vs_stock_cell(r, stock, 'prefill_latency_ms', '.2f'),
          _vs_stock_cell(r, stock, 'fwdbwd_latency_ms', '.2f'),
          _vs_stock_cell(r, stock, 'prefill_arena_hbm_mb', '.0f'),
          _vs_stock_cell(r, stock, 'fwdbwd_arena_hbm_mb', '.0f'),
      ]
      lines.append(f'| `{workload}` | `{name}` | ' + ' | '.join(cells) + ' |')
  return '\n'.join(lines)


def _library_reference(
    logits_f32: np.ndarray, tokens: np.ndarray, *, interpret: bool
) -> tuple[np.ndarray, np.ndarray]:
  """Unsharded library `token_logprobs` / `log_softmax` for any row count."""
  logits_jnp = jnp.asarray(logits_f32, jnp.float32)
  tokens_jnp = jnp.asarray(tokens, jnp.int32)
  lps = np.asarray(
      canonical_logsoftmax.token_logprobs(
          logits_jnp, tokens_jnp, interpret=interpret
      )
  )
  ls = np.asarray(
      canonical_logsoftmax.log_softmax(logits_jnp, interpret=interpret)
  )
  return lps, ls


def _prefill_logits(model, tokens: jax.Array) -> jax.Array:
  """Cacheless causal prefill logits `[B, L, V]`."""
  b, l_total = tokens.shape
  positions = jnp.broadcast_to(
      jnp.arange(l_total, dtype=jnp.int32)[None, :], (b, l_total)
  )
  idx = jnp.arange(l_total, dtype=jnp.int32)
  causal_mask = jnp.broadcast_to(
      (idx[:, None] >= idx[None, :])[None, :, :], (b, l_total, l_total)
  )
  logits, _ = model(tokens, positions, None, causal_mask)
  return logits


@functools.partial(jax.jit, static_argnames=('use_canon_logsoftmax',))
def _sliced_scoring(model, tokens: jax.Array, *, use_canon_logsoftmax: bool):
  """The pre-A1 scoring: slice `logits[:, :-1, :]` first, then score."""
  logits = _prefill_logits(model, tokens)
  return qwen3_canon.compute_token_logprobs(
      logits[:, :-1, :],
      tokens[:, 1:],
      use_canon_logsoftmax=use_canon_logsoftmax,
      exact_residual_dtype=model.config.dtype,
  )


_scoring_logits = jax.jit(_prefill_logits)


@dataclasses.dataclass(frozen=True)
class _ProgramSet:
  """Sampler / scoring / learner logprobs of one model configuration."""

  tokens: np.ndarray  # [B, L] sampled sequences
  decode: np.ndarray  # [B, new] KV-cached decode logprobs
  prompt: np.ndarray  # [B, prompt - 1] sampler prefill logprobs
  prefill: np.ndarray  # [B, L - 1] cacheless scoring logprobs
  b1: np.ndarray  # [1, L - 1] scoring of row 0 alone
  train: np.ndarray  # [B, L - 1] logprobs inside fwd+bwd
  grad_norm: float


@dataclasses.dataclass(frozen=True)
class _RowDiff:
  """Rows of one program that differ from the scoring prefill's rows."""

  program: str
  rows_differing: int
  rows_compared: int
  max_abs_diff: float
  steps_differing: tuple[int, ...]  # positions / steps with any differing row

  def cells(self) -> str:
    shown = self.steps_differing[:16]
    steps = ','.join(map(str, shown)) or '-'
    if len(self.steps_differing) > len(shown):
      steps += f',... (+{len(self.steps_differing) - len(shown)})'
    return (
        f'`{self.program}` | `{self.rows_differing}/{self.rows_compared}` |'
        f' `{self.max_abs_diff:.3e}` | `{steps}`'
    )


def _attention_decode_vs_prefill(
    *,
    batch_size: int,
    seq_len: int,
    prompt_len: int,
    cache_size: int,
    num_heads: int = 16,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    tp_size: int = 4,
    seed: int = 0,
    interpret: bool = False,
) -> list[_RowDiff]:
  """`canonical_online_attention` in the sampler's program shapes vs the scoring prefill.

  Model-free: random bf16 queries / keys / values of one `[B, seq_len]`
  sequence (Qwen3-0.6B head geometry, TP-sharded over the heads like the
  model) are attended three ways -- the scoring prefill (`T = S = seq_len`,
  causal), the sampler prefill (`T = prompt_len` rows against the
  `cache_size`-slot KV cache, slots past the prompt zero) and the decode step
  (`T = 1` against the cache, slots past the step's position zero) -- and the
  rows the programs share are compared bitwise. This isolates the attention
  core, the one Zero-TIM kernel whose program shape differs between the
  sampler (`T=1`, cache-sized `S`) and the scoring prefill (`T=S=L`); it is
  where the XLA online-softmax forward was caught drifting (`Tp=64` vs
  `Tp=256` programs) before the Pallas forward replaced it.

  Args:
    batch_size: Batch size of every program.
    seq_len: Sequence length of the scoring prefill (`prompt_len` plus decode
      steps).
    prompt_len: Rows of the sampler prefill; decode steps run at positions
      `prompt_len .. seq_len - 1`.
    cache_size: KV-cache slots of the sampler programs (`>= seq_len`).
    num_heads: Query heads (`QH`).
    num_kv_heads: KV heads (`KH`).
    head_dim: Head dimension.
    tp_size: Tensor-parallel degree of the mesh.
    seed: PRNG seed of the random operands.
    interpret: Run the Pallas attention kernel in interpret mode (CPU).

  Returns:
    `[_RowDiff(sampler prefill), _RowDiff(decode)]`; a row is one query token's
    `[QH, D]` output, `steps_differing` are prompt positions / decode steps.
  """
  scale = head_dim**-0.5
  kq, kk, kv = jax.random.split(jax.random.PRNGKey(seed), 3)
  q = jax.random.normal(
      kq, (batch_size, seq_len, num_heads, head_dim), jnp.float32
  ).astype(jnp.bfloat16)
  k = jax.random.normal(
      kk, (batch_size, seq_len, num_kv_heads, head_dim), jnp.float32
  ).astype(jnp.bfloat16)
  v = jax.random.normal(
      kv, (batch_size, seq_len, num_kv_heads, head_dim), jnp.float32
  ).astype(jnp.bfloat16)
  idx = jnp.arange(seq_len, dtype=jnp.int32)
  slots = jnp.arange(cache_size, dtype=jnp.int32)
  attend = functools.partial(
      qwen3_canon.canonical_online_attention,
      scale=scale,
      interpret=interpret,
  )

  def to_cache(x, last_filled):
    """`x` in a `cache_size`-slot cache, slots past `last_filled` zero."""
    x = jnp.pad(x, ((0, 0), (0, cache_size - seq_len), (0, 0), (0, 0)))
    keep = (slots <= last_filled)[None, :, None, None]
    return jnp.where(keep, x, jnp.zeros_like(x))

  @jax.jit
  def scoring_prefill(q, k, v):
    mask = jnp.broadcast_to(
        (idx[:, None] >= idx[None, :])[None], (batch_size, seq_len, seq_len)
    )
    return attend(q, k, v, attn_mask=mask)

  @jax.jit
  def sampler_prefill(q, k, v):
    prompt_pos = idx[:prompt_len]
    mask = jnp.broadcast_to(
        jnp.logical_and(
            slots[None, :] <= prompt_pos[:, None], slots[None, :] < prompt_len
        )[None],
        (batch_size, prompt_len, cache_size),
    )
    return attend(
        q[:, :prompt_len],
        to_cache(k, prompt_len - 1),
        to_cache(v, prompt_len - 1),
        attn_mask=mask,
    )

  @jax.jit
  def decode_step(q, k, v, pos):
    q_step = jax.lax.dynamic_slice_in_dim(q, pos, 1, axis=1)
    mask = jnp.broadcast_to(
        (slots <= pos)[None, None, :], (batch_size, 1, cache_size)
    )
    return attend(q_step, to_cache(k, pos), to_cache(v, pos), attn_mask=mask)

  def row_diff(program, got, ref, steps):
    got = np.asarray(got).astype(np.float32)
    ref = np.asarray(ref).astype(np.float32)
    differs = np.any(got != ref, axis=(-1, -2))  # [B, rows]
    return _RowDiff(
        program,
        int(differs.sum()),
        int(differs.size),
        float(np.max(np.abs(got - ref))) if differs.any() else 0.0,
        tuple(int(s) for s, d in zip(steps, differs.any(axis=0)) if d),
    )

  with _tp_mesh(tp_size):
    ref = np.asarray(scoring_prefill(q, k, v))  # [B, seq_len, QH, D]
    sampler = sampler_prefill(q, k, v)  # [B, prompt_len, QH, D]
    decode = jnp.concatenate(
        [
            decode_step(q, k, v, jnp.int32(pos))
            for pos in range(prompt_len, seq_len)
        ],
        axis=1,
    )  # [B, seq_len - prompt_len, QH, D]
  return [
      row_diff(
          f'sampler prefill (T={prompt_len}, S={cache_size})',
          sampler,
          ref[:, :prompt_len],
          range(prompt_len),
      ),
      row_diff(
          f'decode (T=1, S={cache_size})',
          decode,
          ref[:, prompt_len:],
          range(seq_len - prompt_len),
      ),
  ]


@dataclasses.dataclass(frozen=True)
class _StepDiff:
  """Sampler decode step vs the scoring prefill's row for the same token."""

  step: int
  position: int
  logit_rows_differing: int
  max_abs_logit_diff: float
  logprobs_differing: int
  max_abs_logprob_diff: float


def _decode_step_diffs(
    model,
    prompt_tokens: jax.Array,
    *,
    max_new_tokens: int,
    cache_size: int,
) -> tuple[list[_StepDiff], _RowDiff]:
  """Per-decode-step logits / logprobs of the sampler vs the scoring prefill.

  Runs `forward_sample_with_logits` (the sampler with its per-step logits
  exposed) and scores `full_tokens` with the cacheless prefill (logits via
  `_scoring_logits`, logprobs via `score_sequence_prefill`); both with
  `use_canon_logsoftmax=True`.

  Args:
    model: The model (`Qwen3Canon` in the configuration under test).
    prompt_tokens: `[B, L]` prompt.
    max_new_tokens: Decode steps.
    cache_size: KV-cache slots.

  Returns:
    `(per-step diffs, prompt-row diff)`: one `_StepDiff` per decode step (step
    0 is the first generated token, scored on the sampler prefill's last prompt
    row) and the `_RowDiff` of the sampler prefill's prompt logprobs against the
    scoring prefill's first `L - 1` rows.
  """
  _, prompt_len = prompt_tokens.shape
  full_tokens, dec_lps, prompt_lps, step_logits = (
      qwen3_canon.forward_sample_with_logits(
          model,
          prompt_tokens,
          max_new_tokens=max_new_tokens,
          cache_size=cache_size,
          use_canon_logsoftmax=True,
      )
  )
  pref_lps = np.asarray(
      qwen3_canon.score_sequence_prefill(
          model, full_tokens, use_canon_logsoftmax=True
      )
  )
  pref_logits = np.asarray(_scoring_logits(model, full_tokens)).astype(
      np.float32
  )
  step_logits = np.asarray(step_logits).astype(np.float32)
  dec_lps = np.asarray(dec_lps)
  prompt_lps = np.asarray(prompt_lps)
  steps = []
  for t in range(max_new_tokens):
    pos = prompt_len - 1 + t  # scoring row of generated token `t`
    d_logit = np.abs(step_logits[:, t] - pref_logits[:, pos])
    d_lp = np.abs(dec_lps[:, t] - pref_lps[:, pos])
    steps.append(
        _StepDiff(
            t,
            pos,
            int(np.any(d_logit > 0, axis=-1).sum()),
            float(d_logit.max()),
            int((d_lp > 0).sum()),
            float(d_lp.max()),
        )
    )
  d_prompt = np.abs(prompt_lps - pref_lps[:, : prompt_len - 1])
  prompt_rows = _RowDiff(
      f'sampler prefill prompt logprobs (rows 0..{prompt_len - 2})',
      int((d_prompt > 0).sum()),
      int(d_prompt.size),
      float(d_prompt.max()),
      tuple(int(s) for s in np.flatnonzero(np.any(d_prompt > 0, axis=0))),
  )
  return steps, prompt_rows


def _format_step_diffs(steps: list[_StepDiff], batch_size: int) -> str:
  lines = [
      (
          '| Step | Scoring row | Logit rows differing (of'
          f' {batch_size}) | Max abs logit diff | Logprobs differing (of'
          f' {batch_size}) | Max abs logprob diff |'
      ),
      '| :---: | :---: | :---: | :---: | :---: | :---: |',
  ]
  for s in steps:
    lines.append(
        f'| {s.step} | {s.position} | `{s.logit_rows_differing}` |'
        f' `{s.max_abs_logit_diff:.3e}` | `{s.logprobs_differing}` |'
        f' `{s.max_abs_logprob_diff:.3e}` |'
    )
  return '\n'.join(lines)


class Qwen3ModelCanonTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('tied_embedding', True),
      ('untied_embedding', False),
  )
  def test_all_disabled_matches_stock_qwen3_bitwise(
      self, use_tied_embedding: bool
  ):
    cfg = _make_test_config(use_tied_embedding=use_tied_embedding)
    stock = qwen3_stock.Qwen3(cfg, rngs=nnx.Rngs(params=0))
    qwen3_canon.init_non_zero_mlp_weights(stock, seed=7)

    canon = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        canon_config=qwen3_canon.CanonKernelConfig.all_disabled(),
    )
    qwen3_canon.copy_weights(stock, canon)

    tokens = jax.random.randint(
        jax.random.PRNGKey(1), (3, 7), 0, cfg.vocab_size, dtype=jnp.int32
    )
    stock_lps = qwen3_canon.score_sequence_prefill(
        stock, tokens, use_canon_logsoftmax=False
    )
    canon_lps = qwen3_canon.score_sequence_prefill(
        canon, tokens, use_canon_logsoftmax=False
    )
    np.testing.assert_array_equal(np.asarray(stock_lps), np.asarray(canon_lps))

  def test_zero_tim_decode_vs_prefill_and_batch_and_fwdbwd_bitwise(self):
    cfg = _make_test_config(use_tied_embedding=True)
    canon = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
    )
    qwen3_canon.init_non_zero_mlp_weights(canon, seed=42)

    prompt_tokens = jax.random.randint(
        jax.random.PRNGKey(99), (4, 5), 0, cfg.vocab_size, dtype=jnp.int32
    )
    max_new_tokens = 4
    cache_size = 32  # intentionally > 5 + 4 to test inactive KV blocks

    # Path A: KV-cached forward sampling
    full_tokens, decode_lps, prefill_prompt_lps = (
        qwen3_canon.forward_sample_with_logprobs(
            canon,
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            cache_size=cache_size,
            use_canon_logsoftmax=True,
        )
    )

    # Path B: Cacheless prefill over full_tokens [4, 9]
    prefill_all_lps = qwen3_canon.score_sequence_prefill(
        canon, full_tokens, use_canon_logsoftmax=True
    )
    # Prompt logprobs [0..3] and decode logprobs [4..7] must match bitwise!
    np.testing.assert_array_equal(
        np.asarray(prefill_prompt_lps),
        np.asarray(prefill_all_lps[:, :4]),
    )
    np.testing.assert_array_equal(
        np.asarray(decode_lps),
        np.asarray(prefill_all_lps[:, 4:]),
    )

    # Batch-size invariance: B=1 vs B=4 slice 0
    b1_lps = qwen3_canon.score_sequence_prefill(
        canon, full_tokens[:1], use_canon_logsoftmax=True
    )
    np.testing.assert_array_equal(
        np.asarray(b1_lps[0]),
        np.asarray(prefill_all_lps[0]),
    )

    # Path C: Forward+Backward inside value_and_grad must match Path B bitwise!
    fwdbwd_lps, grad_norm = qwen3_canon.score_sequence_fwd_bwd(
        canon, full_tokens, use_canon_logsoftmax=True
    )
    np.testing.assert_array_equal(
        np.asarray(fwdbwd_lps),
        np.asarray(prefill_all_lps),
    )
    self.assertTrue(np.isfinite(float(grad_norm)))
    self.assertGreater(float(grad_norm), 0.0)

  def test_forward_sample_with_logits_is_the_sampler(self):
    """`forward_sample_with_logits` = `forward_sample_with_logprobs` + logits.

    Same tokens and logprobs, the `step_logits` argmax is the generated token,
    rescoring the stacked logits in one call reproduces the per-step logprobs
    (row-independent canonical log-softmax), and the `_decode_step_diffs`
    probe built on it reports no differing step or prompt row on CPU, where
    `test_zero_tim_decode_vs_prefill_and_batch_and_fwdbwd_bitwise` already
    proves the contract.
    """
    cfg = _make_test_config(use_tied_embedding=True)
    canon = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
    )
    qwen3_canon.init_non_zero_mlp_weights(canon, seed=42)
    prompt_tokens = jax.random.randint(
        jax.random.PRNGKey(99), (3, 5), 0, cfg.vocab_size, dtype=jnp.int32
    )
    for max_new_tokens in (
        4,
        1,
    ):  # the scan body and the `max_new_tokens == 1` return
      kwargs = dict(
          max_new_tokens=max_new_tokens,
          cache_size=32,
          use_canon_logsoftmax=True,
      )
      tokens, lps, prompt_lps = qwen3_canon.forward_sample_with_logprobs(
          canon, prompt_tokens, **kwargs
      )
      tokens2, lps2, prompt_lps2, step_logits = (
          qwen3_canon.forward_sample_with_logits(canon, prompt_tokens, **kwargs)
      )
      np.testing.assert_array_equal(np.asarray(tokens2), np.asarray(tokens))
      np.testing.assert_array_equal(np.asarray(lps2), np.asarray(lps))
      np.testing.assert_array_equal(
          np.asarray(prompt_lps2), np.asarray(prompt_lps)
      )
      self.assertEqual(step_logits.shape, (3, max_new_tokens, cfg.vocab_size))
      self.assertEqual(step_logits.dtype, cfg.dtype)
      gen_tokens = tokens2[:, 5:]
      np.testing.assert_array_equal(
          np.asarray(jnp.argmax(step_logits, axis=-1)), np.asarray(gen_tokens)
      )
      rescored = qwen3_canon.compute_token_logprobs(
          step_logits,
          gen_tokens,
          use_canon_logsoftmax=True,
          exact_residual_dtype=cfg.dtype,
      )
      np.testing.assert_array_equal(np.asarray(rescored), np.asarray(lps2))

    steps, prompt_rows = _decode_step_diffs(
        canon, prompt_tokens, max_new_tokens=4, cache_size=32
    )
    self.assertLen(steps, 4)
    self.assertEqual([s.position for s in steps], [4, 5, 6, 7])
    for s in steps:
      self.assertEqual(s.logit_rows_differing, 0, msg=str(s))
      self.assertEqual(s.logprobs_differing, 0, msg=str(s))
      self.assertEqual(s.max_abs_logit_diff, 0.0, msg=str(s))
      self.assertEqual(s.max_abs_logprob_diff, 0.0, msg=str(s))
    self.assertEqual(prompt_rows.rows_compared, 3 * 4)
    self.assertEqual(prompt_rows.rows_differing, 0, msg=str(prompt_rows))
    self.assertEqual(prompt_rows.steps_differing, ())
    self.assertIn('| `0` |', _format_step_diffs(steps, 3))

  def test_attention_decode_vs_prefill_probe_tp4(self):
    """The model-free attention probe reports no differing row on CPU (TP=4).

    Same claim for the attention core alone that the model-level CPU test
    makes for the whole forward: the sampler-prefill and decode program
    shapes reproduce the scoring prefill's rows bitwise. With the Pallas
    forward this holds by construction (one fixed tile program for every
    `T`); the TPU harness measures it on the real kernel under both
    `--xla_allow_excess_precision` settings. Two geometries: one key block
    (`S=16`), and `S=520` in a 1024-slot cache, where the second 512-key
    block is live for the last eight positions only (so the scoring prefill
    rescales across blocks for those rows, the decode steps visit two
    blocks and the sampler prefill skips the fully masked second block).
    """
    for seq_len, prompt_len, cache_size in ((16, 12, 16), (520, 512, 1024)):
      diffs = _attention_decode_vs_prefill(
          batch_size=2,
          seq_len=seq_len,
          prompt_len=prompt_len,
          cache_size=cache_size,
          tp_size=4,
          interpret=_interpret(),
      )
      self.assertLen(diffs, 2)
      sampler, decode = diffs
      self.assertStartsWith(
          sampler.program, f'sampler prefill (T={prompt_len}, S={cache_size})'
      )
      self.assertEqual(sampler.rows_compared, 2 * prompt_len)
      self.assertEqual(decode.program, f'decode (T=1, S={cache_size})')
      self.assertEqual(decode.rows_compared, 2 * (seq_len - prompt_len))
      for d in diffs:
        self.assertEqual(d.rows_differing, 0, msg=str(d))
        self.assertEqual(d.max_abs_diff, 0.0, msg=str(d))
        self.assertEqual(d.steps_differing, (), msg=str(d))
        self.assertIn('`0/', d.cells())

  def test_vocab_parallel_logsoftmax_admitted(self):
    admitted = qwen3_canon.vocab_parallel_logsoftmax_admitted
    self.assertTrue(admitted(8192, 4))  # TPU bench: v_local = 2048
    self.assertTrue(admitted(4096, 4))  # CPU tests: v_local = 1024
    self.assertTrue(admitted(5000, 4))  # v_local = 1250 >= 1024 (halo aligned)
    self.assertTrue(admitted(2048, 2))
    self.assertFalse(admitted(2048, 4))  # v_local = 512: half a tile
    self.assertFalse(admitted(1536, 2))  # v_local = 768 < 1024
    self.assertFalse(admitted(4096, 1))  # no TP axis
    self.assertFalse(admitted(4096, 3))  # V not divisible by TP
    for tp_size in (2, 4, 8):
      # Qwen3's production vocabulary (151936) is admitted via halo alignment.
      self.assertTrue(admitted(canonical_logsoftmax.PRODUCTION_V, tp_size))

  @parameterized.named_parameters(('m8', 8), ('m256', 256), ('m516', 516))
  def test_vocab_parallel_logsoftmax_matches_library_bitwise(self, m: int):
    """A0 contract: the TP-sharded normalizer is bitwise the library's.

    Tests both tile-aligned (`V=4096`) and non-tile-aligned (`V=5000`,
    `v_local=1250`, exercising 1024-column neighbor halo alignment + partial
    tail masking) vocabularies across `bf16` and `f32` operands,
    `token_logprobs` and `log_softmax`, and arbitrary row counts.
    """
    tp_size = 4
    token_logprobs = jax.jit(
        functools.partial(
            qwen3_canon.compute_token_logprobs, use_canon_logsoftmax=True
        )
    )
    log_softmax = jax.jit(
        functools.partial(
            qwen3_canon.compute_log_softmax, use_canon_logsoftmax=True
        )
    )
    for vocab in (4096, 5000):
      with self.subTest(vocab=vocab):
        self.assertTrue(
            qwen3_canon.vocab_parallel_logsoftmax_admitted(vocab, tp_size)
        )
        rng = np.random.default_rng(m + vocab)
        logits_bf16 = jnp.asarray(
            rng.standard_normal((m, vocab)) * 4.0, jnp.bfloat16
        )
        logits_f32 = logits_bf16.astype(jnp.float32)
        tokens = jnp.asarray(rng.integers(0, vocab, size=(m,)), jnp.int32)
        ref_lps, ref_ls = _library_reference(
            np.asarray(logits_f32), np.asarray(tokens), interpret=_interpret()
        )
        with _tp_mesh(tp_size):
          vp_lps_bf16 = token_logprobs(logits_bf16, tokens)
          vp_lps_f32 = token_logprobs(logits_f32, tokens)
          vp_ls_bf16 = log_softmax(logits_bf16)
        test_utils.assert_bitwise_equal(vp_lps_bf16, ref_lps)
        test_utils.assert_bitwise_equal(vp_lps_f32, ref_lps)
        test_utils.assert_bitwise_equal(vp_ls_bf16, ref_ls)

  def test_non_tile_aligned_shard_falls_back_to_library_bitwise(self):
    """A2 guard: `V/TP` that is not a whole tile uses the gathered library path."""
    tp_size, vocab, m = 4, 2048, 16  # v_local = 512
    self.assertFalse(
        qwen3_canon.vocab_parallel_logsoftmax_admitted(vocab, tp_size)
    )
    rng = np.random.default_rng(0)
    logits_bf16 = jnp.asarray(
        rng.standard_normal((m, vocab)) * 4.0, jnp.bfloat16
    )
    tokens = jnp.asarray(rng.integers(0, vocab, size=(m,)), jnp.int32)
    ref_lps, ref_ls = _library_reference(
        np.asarray(logits_bf16, np.float32),
        np.asarray(tokens),
        interpret=_interpret(),
    )
    mesh = _tp_mesh(tp_size)
    with mesh:
      lps = jax.jit(
          functools.partial(
              qwen3_canon.compute_token_logprobs, use_canon_logsoftmax=True
          )
      )(logits_bf16, tokens)
      ls = jax.jit(
          functools.partial(
              qwen3_canon.compute_log_softmax, use_canon_logsoftmax=True
          )
      )(logits_bf16)
      # The vocab-parallel program itself fails closed on such a shard.
      with self.assertRaisesRegex(ValueError, 'needs v_local'):
        qwen3_canon._vocab_parallel_token_logprobs(  # pylint: disable=protected-access
            logits_bf16,
            tokens,
            mesh=mesh,
            tp_axis='tp',
            tp_size=tp_size,
            interpret=_interpret(),
            exact_residual_dtype=None,
        )
    test_utils.assert_bitwise_equal(lps, ref_lps)
    test_utils.assert_bitwise_equal(ls, ref_ls)

  @parameterized.named_parameters(('m1024', 1024), ('m600', 600), ('m601', 601))
  def test_row_sharded_fallback_scores_local_rows_bitwise(self, m: int):
    """Rows sharded over `fsdp`: the gathered fallback scores local rows only.

    Under an `('fsdp', 'tp')` mesh with `fsdp > 1` and `v_local < 1024`
    (gathered fallback), `compute_token_logprobs` / `compute_log_softmax` score
    each `fsdp` shard's local `[m // fsdp, V]` rows directly without chunking
    or all-gathering across `fsdp`. The legacy path (`_data_axes -> ((), 1)`)
    all-gathers the full `[m, V]` tensor across `fsdp`; for shard-aligned `m`
    its HLO must contain that full-row all-gather while the row-sharded value
    and gradient programs must not.
    """
    fsdp, tp_size, vocab = 2, 2, 1536  # v_local = 768 < 1024: gathered fallback
    dp_mesh = test_utils.cpu_mesh((fsdp, tp_size), ('fsdp', 'tp'))
    self.assertFalse(
        qwen3_canon.vocab_parallel_logsoftmax_admitted(vocab, tp_size)
    )
    rng = np.random.default_rng(m)
    logits = jnp.asarray(
        rng.standard_normal((m, vocab)) * 4.0, jnp.bfloat16
    ).astype(jnp.float32)
    tokens = jnp.asarray(rng.integers(0, vocab, size=(m,)), jnp.int32)
    row_weights = jnp.asarray(rng.standard_normal((m,)), jnp.float32)
    col_weights = jnp.asarray(rng.standard_normal((m, vocab)), jnp.float32)
    ref_lps, ref_ls = _library_reference(
        np.asarray(logits), np.asarray(tokens), interpret=_interpret()
    )
    token_logprobs = jax.jit(
        functools.partial(
            qwen3_canon.compute_token_logprobs, use_canon_logsoftmax=True
        )
    )
    log_softmax = jax.jit(
        functools.partial(
            qwen3_canon.compute_log_softmax, use_canon_logsoftmax=True
        )
    )

    def token_loss(x, residual_dtype):
      lps = qwen3_canon.compute_token_logprobs(
          x,
          tokens,
          use_canon_logsoftmax=True,
          exact_residual_dtype=residual_dtype,
      )
      return jnp.sum(lps * row_weights)

    def log_softmax_loss(x):
      ls = qwen3_canon.compute_log_softmax(x, use_canon_logsoftmax=True)
      return jnp.sum(ls * col_weights)

    losses = {
        'token_logprobs_f32_residual': lambda x: token_loss(x, None),
        'token_logprobs_bf16_residual': lambda x: token_loss(x, jnp.bfloat16),
        'log_softmax': log_softmax_loss,
    }
    row_sharded = jax.sharding.NamedSharding(
        dp_mesh, jax.sharding.PartitionSpec('fsdp', 'tp')
    )
    with dp_mesh:
      if m % fsdp == 0:
        x = jax.device_put(logits, row_sharded)
      else:
        x = logits
      lps = token_logprobs(x, tokens)
      ls = log_softmax(x)
      hlos = {
          'token_logprobs': str(
              token_logprobs.lower(x, tokens).compile().as_text()
          ),
          'log_softmax': str(log_softmax.lower(x).compile().as_text()),
      }
      grads = {}
      for name, loss in losses.items():
        grad_fn = (
            jax.jit(jax.grad(loss), out_shardings=row_sharded)
            if m % fsdp == 0
            else jax.jit(jax.grad(loss))
        )
        grads[name] = grad_fn(x)
        hlos[f'grad_{name}'] = str(grad_fn.lower(x).compile().as_text())
      with mock.patch.object(qwen3_canon, '_data_axes', return_value=((), 1)):
        legacy_hlo = str(
            jax.jit(
                functools.partial(
                    qwen3_canon.compute_token_logprobs,
                    use_canon_logsoftmax=True,
                )
            )
            .lower(x, tokens)
            .compile()
            .as_text()
        )
    with _tp_mesh(tp_size):
      grads_ref = {
          name: jax.jit(jax.grad(loss))(logits) for name, loss in losses.items()
      }
    test_utils.assert_bitwise_equal(lps, ref_lps)
    test_utils.assert_bitwise_equal(ls, ref_ls)
    for name in losses:
      with self.subTest(grad=name):
        if name != 'log_softmax':
          test_utils.assert_bitwise_equal(grads[name], grads_ref[name])
        else:
          np.testing.assert_allclose(
              np.asarray(grads[name]),
              np.asarray(grads_ref[name]),
              rtol=5e-5,
              atol=1e-5,
          )
    if m % fsdp == 0:
      self.assertRegex(legacy_hlo, _FSDP_ALL_GATHER_RE)
      for name, hlo in hlos.items():
        with self.subTest(program=name):
          self.assertNotRegex(hlo, _FSDP_ALL_GATHER_RE)

  def test_row_complete_scoring_is_bitwise_tp4(self):
    """A1: scoring all `B*T` rows at once equals slicing `logits[:, :-1]` first.

    Also pins the sampler's merged first-token scoring (Path A) and the
    learner's row-complete scoring (Path C) to Path B under the vocab-parallel
    log-softmax at TP=4.
    """
    tp_size = 4
    cfg = _make_test_config(use_tied_embedding=True, tp_size=tp_size)
    with _tp_mesh(tp_size):
      canon = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
      )
      qwen3_canon.init_non_zero_mlp_weights(canon, seed=3)
      tokens = jax.random.randint(
          jax.random.PRNGKey(5), (2, 9), 0, cfg.vocab_size, dtype=jnp.int32
      )
      row_complete = qwen3_canon.score_sequence_prefill(
          canon, tokens, use_canon_logsoftmax=True
      )
      sliced = _sliced_scoring(canon, tokens, use_canon_logsoftmax=True)
      fwdbwd_lps, grad_norm = qwen3_canon.score_sequence_fwd_bwd(
          canon, tokens, use_canon_logsoftmax=True
      )
      full_tokens, decode_lps, prompt_lps = (
          qwen3_canon.forward_sample_with_logprobs(
              canon,
              tokens[:, :5],
              max_new_tokens=1,
              cache_size=16,
              use_canon_logsoftmax=True,
          )
      )
      prefill_full = qwen3_canon.score_sequence_prefill(
          canon, full_tokens, use_canon_logsoftmax=True
      )
    test_utils.assert_bitwise_equal(row_complete, sliced)
    test_utils.assert_bitwise_equal(fwdbwd_lps, row_complete)
    self.assertTrue(np.isfinite(float(grad_norm)))
    self.assertGreater(float(grad_norm), 0.0)
    test_utils.assert_bitwise_equal(prompt_lps, prefill_full[:, :4])
    test_utils.assert_bitwise_equal(decode_lps, prefill_full[:, 4:])

  @parameterized.named_parameters(('gather', None), ('scatter', 0))
  def test_virtual_tp_shards_sum_is_tp_invariant(self, scatter_min_m):
    """`VIRTUAL_TP_SHARDS=4`: TP=1/2/4 contract-parallel sums are bitwise equal.

    Every TP degree projects the same four K slices (identical operand shapes,
    so even interpret-mode dots agree) and adds the four bf16 partials in
    slice order; GATHER and SCATTER collectives give the same chain.
    Gradients are the dense ones up to bf16 rounding.
    """
    rng = np.random.default_rng(17)
    m, k, n = 16, 1024, 256
    a2 = jnp.asarray(rng.standard_normal((m, k)), jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((k, n)) * 0.05, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((m, n)), jnp.float32)

    def local_mm(a, w):
      return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(
          jnp.bfloat16
      )

    def run(tp_size):
      mesh = _tp_mesh(tp_size) if tp_size > 1 else None

      def site(a, w):
        return qwen3_canon._contract_parallel_sum(  # pylint: disable=protected-access
            a, w, local_mm, tp_size=tp_size, rows=m
        )

      def f(a, w):
        if mesh is None:
          return site(a, w)
        return jax.shard_map(
            site,
            mesh=mesh,
            in_specs=(P(None, 'tp'), P('tp', None)),
            out_specs=P(None, None),
            check_vma=False,
        )(a, w)

      with mesh if mesh is not None else contextlib.nullcontext():
        out = jax.jit(f)(a2, w2)
        grads = jax.jit(
            jax.grad(
                lambda a, w: jnp.sum(f(a, w).astype(jnp.float32) * cot),
                argnums=(0, 1),
            )
        )(a2, w2)
      return out, grads

    try:
      with mock.patch.object(
          qwen3_canon, 'VIRTUAL_TP_SHARDS', 4
      ), mock.patch.object(
          qwen3_canon, 'FORWARD_TP_SUM_SCATTER_MIN_M', scatter_min_m
      ):
        jax.clear_caches()
        results = {tp: run(tp) for tp in (1, 2, 4)}
    finally:
      jax.clear_caches()
    ref_out, ref_grads = results[1]
    dense_da = np.asarray(cot) @ np.asarray(w2, np.float32).T
    for tp, (out, grads) in results.items():
      with self.subTest(tp=tp):
        test_utils.assert_bitwise_equal(out, ref_out)
        np.testing.assert_allclose(
            test_utils.as_f32(grads[0]), dense_da, rtol=2e-2, atol=5e-2
        )
        for g, r in zip(grads, ref_grads):
          np.testing.assert_allclose(
              test_utils.as_f32(g), test_utils.as_f32(r), rtol=2e-2, atol=5e-2
          )
    self.assertEqual(qwen3_canon.virtual_shards_per_rank(1, k), 2)
    self.assertEqual(
        qwen3_canon.virtual_shards_per_rank(1, k, split_units=4), 2
    )
    self.assertEqual(qwen3_canon.virtual_shards_per_rank(1, 128), 1)
    self.assertEqual(
        qwen3_canon.virtual_shards_per_rank(1, 384, split_units=3), 1
    )
    self.assertEqual(qwen3_canon.virtual_shards_per_rank(4, k), 1)
    with self.assertRaisesRegex(ValueError, 'multiple of the TP degree'):
      with mock.patch.object(qwen3_canon, 'VIRTUAL_TP_SHARDS', 6):
        qwen3_canon.virtual_shards_per_rank(4, k)

  @parameterized.named_parameters(('tp1', 1), ('tp4', 4))
  def test_p2_fused_kernels_are_on_the_default_path(self, tp_size):
    """`canon_all_enabled` lowers to the P2 fused kernels (no silent fallback).

    The prefill, decode and learner programs must contain the fused q/k-norm +
    RoPE kernel and the Gate+Up+SwiGLU epilogue kernel, and none of the
    kernels they replace (`canon_swiglu`, the XLA RoPE glue's separate norm
    launches); the single-device log-softmax runs the fused one-launch
    normalizer.
    """
    cfg = _make_test_config(use_tied_embedding=True, tp_size=tp_size)
    mesh = _tp_mesh(tp_size) if tp_size > 1 else contextlib.nullcontext()
    with mesh:
      canon = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
      )
      qwen3_canon.init_non_zero_mlp_weights(canon, seed=1)
      tokens = jax.random.randint(
          jax.random.PRNGKey(3), (2, 9), 0, cfg.vocab_size, dtype=jnp.int32
      )

      def kernel_names(trace) -> str:
        names = []
        real = pl.pallas_call

        def spy(*args, **kwargs):
          names.append(str(kwargs.get('name', '')))
          return real(*args, **kwargs)

        try:
          with mock.patch.object(pl, 'pallas_call', side_effect=spy):
            jax.clear_caches()
            trace()
        finally:
          jax.clear_caches()
        return ' '.join(names)

      prefill = kernel_names(
          lambda: qwen3_canon.score_sequence_prefill.lower(
              canon, tokens, use_canon_logsoftmax=True
          )
      )
      decode = kernel_names(
          lambda: qwen3_canon.forward_sample_with_logprobs.lower(
              canon,
              tokens[:, :5],
              max_new_tokens=2,
              cache_size=16,
              use_canon_logsoftmax=True,
          )
      )
      fwdbwd = kernel_names(
          lambda: qwen3_canon.score_sequence_fwd_bwd.lower(
              canon, tokens, use_canon_logsoftmax=True
          )
      )
    for name, text in (
        ('prefill', prefill),
        ('decode', decode),
        ('fwdbwd', fwdbwd),
    ):
      with self.subTest(program=name):
        self.assertIn('canon_qk_norm_rope', text)
        self.assertIn('canon_gate_up_swiglu', text)
        self.assertIn('canon_matmul_nt_bm', text)
        self.assertNotIn('canon_swiglu_bm', text)
        self.assertNotIn('_f128', text)
        if tp_size == 1:
          self.assertIn('canon_logsoftmax_fused', text)
          self.assertNotIn('canon_logsoftmax_combine', text)
    self.assertIn('canon_qk_norm_rope_bwd', fwdbwd)

  def test_forward_tp_sum_scatter_threshold_is_bitwise_tp4(self):
    """`FORWARD_TP_SUM_SCATTER_MIN_M` changes the collectives, never the bits.

    `_forward_tp_sum_mode` picks `COLLECTIVE_MATMUL` from 2048 rows, SCATTER
    from `min_m` rows (default 128) and `FORWARD_TP_SUM_MODE` below.
    Under the default every `o_proj` / `down_proj` site of a `[2, 8]`
    scoring (`M=16`) is GATHER; with the threshold at 0 every site is SCATTER
    (`M=16` is divisible by TP=4, so `fixed_order_reduce` takes its
    `all_to_all` form and not the gather fallback): the lowered program must
    gain `all_to_all` collectives while prefill / fwd+bwd logprobs stay
    bitwise identical (identical operands, identical association order).
    """
    self.assertEqual(qwen3_canon.FORWARD_TP_SUM_SCATTER_MIN_M, 128)
    self.assertEqual(qwen3_canon.FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M, 2048)
    gather, scatter = fixed_order_reduce.GATHER, fixed_order_reduce.SCATTER
    cm = qwen3_canon.COLLECTIVE_MATMUL
    mode = qwen3_canon._forward_tp_sum_mode  # pylint: disable=protected-access
    self.assertEqual(qwen3_canon.FORWARD_TP_SUM_MODE, gather)
    self.assertEqual(
        [mode(m) for m in (16, 127, 128, 1024, 2047, 2048, 8192)],
        [gather, gather, scatter, scatter, scatter, cm, cm],
    )
    with mock.patch.object(
        qwen3_canon, 'FORWARD_TP_SUM_SCATTER_MIN_M', None
    ), mock.patch.object(
        qwen3_canon, 'FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M', None
    ):
      self.assertEqual(mode(1 << 20), gather)

    tp_size = 4
    cfg = _make_test_config(use_tied_embedding=False, tp_size=tp_size)
    with _tp_mesh(tp_size):
      canon = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
      )
      qwen3_canon.init_non_zero_mlp_weights(canon, seed=11)
      tokens = jax.random.randint(
          jax.random.PRNGKey(2), (2, 8), 0, cfg.vocab_size, dtype=jnp.int32
      )

      def run():
        lowered = qwen3_canon.score_sequence_prefill.lower(
            canon, tokens, use_canon_logsoftmax=True
        )
        prefill = qwen3_canon.score_sequence_prefill(
            canon, tokens, use_canon_logsoftmax=True
        )
        lps, norm = qwen3_canon.score_sequence_fwd_bwd(
            canon, tokens, use_canon_logsoftmax=True
        )
        return (
            lowered.as_text().count('all_to_all'),
            np.asarray(prefill),
            np.asarray(lps),
            float(norm),
        )

      gather_a2a, on_prefill, on_lps, on_norm = run()
      try:
        with mock.patch.object(qwen3_canon, 'FORWARD_TP_SUM_SCATTER_MIN_M', 0):
          jax.clear_caches()
          scatter_a2a, off_prefill, off_lps, off_norm = run()
      finally:
        jax.clear_caches()
    # The SCATTER form adds `all_to_all` collectives (one per contract-parallel
    # site before any lowering-level dedup of identical layers); the default
    # program is all-gather based.
    self.assertGreater(scatter_a2a, gather_a2a)
    test_utils.assert_bitwise_equal(off_prefill, on_prefill)
    test_utils.assert_bitwise_equal(off_lps, on_lps)
    # The custom VJP broadcasts the same cotangent in both forms; the forward
    # collectives only change how XLA fuses around the adds (same gate as the
    # other forward-neutral switches).
    np.testing.assert_allclose(off_norm, on_norm, rtol=1e-3)

  @parameterized.named_parameters(('tp4_mesh', 4), ('no_mesh', 1))
  def test_apply_rope_canonical_qk_matches_separate_calls(self, tp_size: int):
    """One fused q+k RoPE program is bitwise identical to two separate calls.

    The reference is `apply_rope_canonical` once per tensor with the 64-row
    padding. Checked with `ROPE_PAD_ROWS=64` and `ROPE_PAD_ROWS=None`, both
    inside a TP=4 mesh (one `shard_map` over `[B, L, QH/TP + KH/TP, H]`) and
    without a mesh. `L=5` is not a multiple of the padding so the pad/slice
    path is exercised.
    """
    self.assertEqual(qwen3_canon.ROPE_PAD_ROWS, 64)
    rng = np.random.default_rng(0)
    b, l, qh, kh, h = 2, 5, 8, 4, 128
    query = jnp.asarray(rng.standard_normal((b, l, qh, h)), jnp.bfloat16)
    key = jnp.asarray(rng.standard_normal((b, l, kh, h)), jnp.bfloat16)
    positions = jnp.asarray(
        np.arange(l, dtype=np.int32)[None, :] + np.array([[0], [1000]]),
        jnp.int32,
    )
    rope = functools.partial(qwen3_canon.apply_rope_canonical, head_dim=h)
    rope_qk = functools.partial(qwen3_canon.apply_rope_canonical_qk, head_dim=h)
    mesh = _tp_mesh(tp_size) if tp_size > 1 else None
    context = mesh if mesh is not None else contextlib.nullcontext()

    def run(pad_rows: int | None):
      try:
        with mock.patch.object(qwen3_canon, 'ROPE_PAD_ROWS', pad_rows):
          jax.clear_caches()
          with context:
            q_out, k_out = jax.jit(rope_qk)(query, key, positions)
        return np.asarray(q_out), np.asarray(k_out)
      finally:
        jax.clear_caches()

    with context:
      q_ref = np.asarray(jax.jit(rope)(query, positions))
      k_ref = np.asarray(jax.jit(rope)(key, positions))
    # The rotation is not a no-op and the reference is finite.
    self.assertTrue(np.all(np.isfinite(q_ref.astype(np.float32))))
    self.assertFalse(np.array_equal(q_ref, np.asarray(query)))
    for pad_rows in (64, None):
      with self.subTest(pad_rows=pad_rows):
        q_out, k_out = run(pad_rows)
        self.assertEqual(q_out.shape, (b, l, qh, h))
        self.assertEqual(k_out.shape, (b, l, kh, h))
        test_utils.assert_bitwise_equal(q_out, q_ref)
        test_utils.assert_bitwise_equal(k_out, k_ref)

  def test_forward_tp_sum_scatter_tpu_ab(self):
    """Same-process TPU A/B + bitwise guard of the TP-sum schedule (`B=32`).

    Times `canon_all_enabled` on the `L=8, B=32, T=256` workload under (a)
    forced GATHER (`FORWARD_TP_SUM_SCATTER_MIN_M` /
    `FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M` = `None`) and (b) the default
    (`COLLECTIVE_MATMUL` at the `B=32` prefill / Fwd+Bwd sites,
    `M = 7168 / 8192`; the decode steps, `M=32`, stay GATHER). Both programs
    must produce bitwise identical prefill and Fwd+Bwd logprobs on TPU.
    """
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('TPU-only timing A/B; the bitwise check runs on CPU.')
    if not os.environ.get('ZERO_TIM_TPU_BENCH'):
      self.skipTest(
          'Set ZERO_TIM_TPU_BENCH=1 to run full-scale TPU benchmarks.'
      )
    self.assertEqual(qwen3_canon.FORWARD_TP_SUM_SCATTER_MIN_M, 128)
    self.assertEqual(qwen3_canon.FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M, 2048)
    workload = _perf_workload('L=8, B=32, T=256 (224+32)')
    zero_tim = 'canon_all_enabled (Zero-TIM)'
    forced_gather = {
        'FORWARD_TP_SUM_SCATTER_MIN_M': None,
        'FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M': None,
    }
    variants = (
        ('forced GATHER', forced_gather),
        (
            'default (GATHER M<128, SCATTER M>=128, COLLECTIVE_MATMUL M>=2048)',
            {},
        ),
    )
    tp_size = 4
    config = qwen3_canon_benchmark.build_model_config(
        'qwen3_0p6b_2l', tp_size=tp_size
    )
    config.num_layers = workload.num_layers
    full_tokens = jax.random.randint(
        jax.random.PRNGKey(2026),
        (workload.batch_size, workload.prompt_len + workload.max_new_tokens),
        0,
        config.vocab_size,
        dtype=jnp.int32,
    )
    perf_by_variant = {}
    outputs = {}
    try:
      for label, patches in variants:
        with contextlib.ExitStack() as stack:
          for name, value in patches.items():
            stack.enter_context(mock.patch.object(qwen3_canon, name, value))
          # The B2 dump of this workload belongs to the main scaling table.
          stack.enter_context(
              mock.patch.dict(
                  os.environ, {qwen3_canon_benchmark.HBM_DUMP_ENV: ''}
              )
          )
          jax.clear_caches()
          perf_by_variant[label] = (
              qwen3_canon_benchmark.run_performance_scaling_benchmark(
                  tp_size=tp_size,
                  num_iters=5,
                  workloads=(workload,),
                  leave_one_out_workloads=(),
                  configs=(zero_tim,),
              )
          )
          with _tp_mesh(tp_size):
            canon = qwen3_canon.Qwen3Canon(
                config,
                rngs=nnx.Rngs(params=0),
                canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
            )
            qwen3_canon.init_non_zero_mlp_weights(canon, seed=123)
            prefill = qwen3_canon.score_sequence_prefill(
                canon, full_tokens, use_canon_logsoftmax=True
            )
            lps, norm = qwen3_canon.score_sequence_fwd_bwd(
                canon, full_tokens, use_canon_logsoftmax=True
            )
            outputs[label] = (np.asarray(prefill), np.asarray(lps), float(norm))
            del canon
    finally:
      jax.clear_caches()

    print('\n=== REAL TPU (TP=4) TP-SUM SCATTER A/B (B=32) ===\n', flush=True)
    for label, rows in perf_by_variant.items():
      print(f'#### {label}\n', flush=True)
      print(
          qwen3_canon_benchmark.format_performance_scaling_report(rows),
          flush=True,
      )
      print('', flush=True)
    items = list(outputs.items())
    self.assertLen(items, 2)
    gather_label, gather_out = items[0]
    scatter_label, scatter_out = items[1]
    bitwise = all(
        np.array_equal(a, b) for a, b in zip(gather_out[:2], scatter_out[:2])
    )
    print(
        f'SCATTER bitwise verdict: {"EQUAL" if bitwise else "DIFFERS"}'
        f' (prefill + Fwd+Bwd logprobs, grad norm {gather_out[2]:.6e} vs'
        f' {scatter_out[2]:.6e}); the default (b) must stay EQUAL to the'
        ' forced-GATHER program (a)',
        flush=True,
    )
    print('\n=== END TP-SUM SCATTER A/B ===\n', flush=True)

    self.assertEqual(gather_label, variants[0][0])
    self.assertEqual(scatter_label, variants[1][0])
    test_utils.assert_bitwise_equal(scatter_out[0], gather_out[0])
    test_utils.assert_bitwise_equal(scatter_out[1], gather_out[1])
    # Gradient bits are not part of the contract (the forward collectives may
    # change how XLA fuses the backward); same gate as the other switches.
    np.testing.assert_allclose(scatter_out[2], gather_out[2], rtol=1e-3)
    for label, rows in perf_by_variant.items():
      self.assertLen(rows, 1, msg=label)
      (r,) = rows
      self.assertEqual(r.config_name, zero_tim, msg=label)
      self.assertEqual(r.workload, workload.label, msg=label)
      self.assertGreater(r.sample_latency_ms, 0.0, msg=f'{label}: {r}')
      self.assertGreater(r.prefill_latency_ms, 0.0, msg=f'{label}: {r}')
      self.assertGreater(r.fwdbwd_latency_ms, 0.0, msg=f'{label}: {r}')

  def test_leave_one_out_b32_tpu(self):
    """Leave-One-Out attribution of the `B=32` stock / canon gap.

    The main scaling table shows the Zero-TIM cost growing with the batch
    (`canon / stock` Sample latency `1.50x -> 1.81x -> 2.09x` at
    `B=4 / 16 / 32`): a steady-state throughput gap that the `B=4`
    Leave-One-Out rows -- which attribute a launch-bound gap to ~3-4 us per
    kernel call site -- do not transfer to. This times `canon_all_enabled`
    and every `without_<switch>` configuration on the `L=8, B=32, T=256`
    workload in one process, so each per-switch delta is read against a
    same-process baseline (the run-to-run noise is bounded by the stock rows
    of the main table, timed in the other shard). The rows are timing / HBM
    only -- the Zero-TIM contract of each switch is checked by
    `run_benchmark_suite`. It is its own test method so that, with
    `shard_count = 2`, each shard of the TPU target stays inside the test
    runner's 60-minute timeout (the sorted round-robin puts this method on
    the shard without the suite test).
    """
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('TPU-only timing attribution.')
    if not os.environ.get('ZERO_TIM_TPU_BENCH'):
      self.skipTest(
          'Set ZERO_TIM_TPU_BENCH=1 to run full-scale TPU benchmarks.'
      )
    workload = _perf_workload('L=8, B=32, T=256 (224+32)')
    zero_tim = 'canon_all_enabled (Zero-TIM)'
    loo_configs = tuple(
        f'without_{switch}' for switch in qwen3_canon.ABLATION_SWITCH_NAMES
    )
    try:
      with mock.patch.dict(
          # The B2 dump of this workload belongs to the main scaling table.
          os.environ,
          {qwen3_canon_benchmark.HBM_DUMP_ENV: ''},
      ):
        rows = qwen3_canon_benchmark.run_performance_scaling_benchmark(
            tp_size=4,
            num_iters=5,
            workloads=(workload,),
            leave_one_out_workloads=(workload.label,),
            configs=(zero_tim,) + loo_configs,
        )
    finally:
      jax.clear_caches()

    print('\n=== REAL TPU (TP=4) LEAVE-ONE-OUT (B=32) REPORT ===\n', flush=True)
    print(
        qwen3_canon_benchmark.format_performance_scaling_report(rows),
        flush=True,
    )
    print('\n=== END LEAVE-ONE-OUT (B=32) REPORT ===\n', flush=True)

    self.assertLen(rows, 1 + len(loo_configs))
    self.assertEqual(rows[0].config_name, zero_tim)
    self.assertEqual(rows[0].category, 'baseline')
    self.assertSetEqual({r.config_name for r in rows[1:]}, set(loo_configs))
    self.assertSetEqual({r.category for r in rows[1:]}, {'leave_one_out'})
    for r in rows:
      self.assertEqual(r.workload, workload.label, msg=str(r))
      self.assertGreater(r.sample_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.prefill_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.fwdbwd_latency_ms, 0.0, msg=str(r))
      for prog in ('sample', 'prefill', 'fwdbwd'):
        arena = getattr(r, f'{prog}_arena_hbm_mb')
        code = getattr(r, f'{prog}_code_hbm_mb')
        temp = getattr(r, f'{prog}_temp_hbm_mb')
        self.assertGreater(arena, 0.0, msg=f'{prog}: {r}')
        self.assertGreater(code, 0.0, msg=f'{prog}: {r}')
        self.assertLessEqual(arena, temp + 1e-6, msg=f'{prog}: {r}')

  def _assert_benchmark_suite_rows(self, rows):
    """Stock parity and Zero-TIM invariance assertions shared by the suites."""
    by_name = {r.name: r for r in rows}

    # Verify all-disabled has 0 diff vs stock
    self.assertEqual(by_name['canon_all_disabled'].vs_stock_max_abs_diff, 0.0)

    # Verify full Zero-TIM achieves 0.0 Decode-vs-Prefill, B=1-vs-B=N and
    # Fwd-vs-FwdBwd diff.
    full_row = by_name['canon_all_enabled (Zero-TIM)']
    self.assertEqual(full_row.decode_vs_prefill_max_diff, 0.0)
    self.assertEqual(full_row.decode_vs_prefill_exact_pct, 100.0)
    self.assertEqual(full_row.batch1_vs_batchn_max_diff, 0.0)
    self.assertEqual(full_row.batch1_vs_batchn_exact_pct, 100.0)
    self.assertEqual(full_row.fwd_vs_fwdbwd_max_diff, 0.0)
    self.assertEqual(full_row.fwd_vs_fwdbwd_exact_pct, 100.0)

  def test_benchmark_and_ablation_suite_runs_tpu(self):
    """Full-size suite, drift-regime and scaling reports on 4 TPU devices."""
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('Requires 4 TPU devices; the mini suite covers CPU.')
    if not os.environ.get('ZERO_TIM_TPU_BENCH'):
      self.skipTest(
          'Set ZERO_TIM_TPU_BENCH=1 to run full-scale TPU benchmarks.'
      )
    rows = qwen3_canon_benchmark.run_benchmark_suite(
        preset='qwen3_0p6b_2l',
        batch_size=4,
        prompt_len=48,
        max_new_tokens=16,
        cache_size=128,
        num_iters=5,
        run_ablations=True,
        include_fwdbwd=True,
        tp_size=4,
    )
    report = qwen3_canon_benchmark.format_markdown_report(rows)
    print('\n=== REAL TPU (TP=4) BENCHMARK & ABLATION REPORT ===\n', flush=True)
    print(report, flush=True)
    print('\n=== END REAL TPU REPORT ===\n', flush=True)
    # stock + all_disabled + all_enabled, then one Add-One-In and one
    # Leave-One-Out row per switch.
    self.assertLen(rows, 3 + 2 * len(qwen3_canon.ABLATION_SWITCH_NAMES))
    # Contract first: a perf-table failure below must not mask it.
    self._assert_benchmark_suite_rows(rows)

    diag_rows = qwen3_canon_benchmark.run_drift_regime_diagnostics(
        preset='qwen3_0p6b_2l',
        batch_size=4,
        prompt_len=48,
        max_new_tokens=16,
        cache_size=128,
        tp_size=4,
    )
    diag_report = qwen3_canon_benchmark.format_drift_regime_report(diag_rows)
    print(
        '\n=== REAL TPU (TP=4) DRIFT REGIME DIAGNOSTIC REPORT ===\n',
        flush=True,
    )
    print(diag_report, flush=True)
    print('\n=== END DRIFT REGIME DIAGNOSTIC REPORT ===\n', flush=True)
    for d in diag_rows:
      if (
          'canon_all_enabled' in d.config_name
          or 'Zero-TIM F4 tree' in d.config_name
      ):
        self.assertEqual(d.max_abs_diff, 0.0, msg=f'Failed 0 diff for {d}')
        self.assertEqual(d.exact_match_pct, 100.0, msg=f'Failed 100% for {d}')

    perf_rows = qwen3_canon_benchmark.run_performance_scaling_benchmark(
        tp_size=4,
        num_iters=5,
    )
    perf_report = qwen3_canon_benchmark.format_performance_scaling_report(
        perf_rows
    )
    print(
        '\n=== REAL TPU (TP=4) HBM & LATENCY SCALING REPORT ===\n', flush=True
    )
    print(perf_report, flush=True)
    print('\n=== END HBM & LATENCY SCALING REPORT ===\n', flush=True)
    # 3 baselines per workload + one timing-only Leave-One-Out row per
    # switch on the designated large workload.
    num_workloads = len(qwen3_canon_benchmark.DEFAULT_PERF_WORKLOADS)
    num_loo = len(
        qwen3_canon_benchmark.DEFAULT_LEAVE_ONE_OUT_PERF_WORKLOADS
    ) * len(qwen3_canon.ABLATION_SWITCH_NAMES)
    self.assertLen(perf_rows, 3 * num_workloads + num_loo)
    loo_rows = [r for r in perf_rows if r.category == 'leave_one_out']
    self.assertLen(loo_rows, num_loo)
    self.assertSetEqual(
        {r.workload for r in loo_rows},
        set(qwen3_canon_benchmark.DEFAULT_LEAVE_ONE_OUT_PERF_WORKLOADS),
    )
    for r in perf_rows:
      # Buffer-assignment based HBM metrics are populated on TPU. The HLO
      # temp arena is bounded by the legacy PJRT `temp_size_in_bytes`,
      # which double counts the arena's fragmentation. On chips with larger
      # VMEM (e.g. v6e 32 MiB), small forward-only stock programs can keep all
      # temporaries in VMEM (`temp == 0.0`), in which case `arena == 0.0`.
      self.assertGreater(r.fwdbwd_arena_hbm_mb, 0.0, msg=f'fwdbwd: {r}')
      for prog in ('sample', 'prefill', 'fwdbwd'):
        arena = getattr(r, f'{prog}_arena_hbm_mb')
        code = getattr(r, f'{prog}_code_hbm_mb')
        temp = getattr(r, f'{prog}_temp_hbm_mb')
        if temp > 0.0:
          self.assertGreater(arena, 0.0, msg=f'{prog}: {r}')
        else:
          self.assertEqual(arena, 0.0, msg=f'{prog}: {r}')
        self.assertGreater(code, 0.0, msg=f'{prog}: {r}')
        self.assertLessEqual(arena, temp + 1e-6, msg=f'{prog}: {r}')

  def test_p2_prefill_decode_train_bitwise_and_virtual_tp_tpu(self):
    """P2 acceptance on real TPU: prefill == decode == train, TP=1/2/4 equal.

    `canon_all_enabled` with every P2 fusion on (fused log-softmax normalizer,
    Gate+Up+SwiGLU epilogue, fused q/k-norm + RoPE) at the production
    vocabulary (`qwen3_0p6b_2l_fullvocab`, `V=151936`) and the Qwen3-0.6B
    geometry, `T=256 (224+32)`, `B=4`:

    1. Under TP=4 (default `VIRTUAL_TP_SHARDS=None`): the sampler's KV-cached
       decode logprobs, its prompt logprobs, the cacheless prefill and the
       learner's fwd+bwd logprobs are bitwise identical (and `B=1` equals row
       0 of `B=4`).
    2. With `VIRTUAL_TP_SHARDS=4`: the same three programs at TP=1, TP=2 and
       TP=4 produce bitwise identical logprobs (L4), and 1. holds at each TP.

    Prints sha256 fingerprints of every table, next to the sha256 of its
    host-generated inputs (`_init_fingerprint_weights`, `_fingerprint_tokens`;
    stable across XLA / JAX versions). TPU-only (`>= 4` devices).
    """
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('TPU-only P2 acceptance.')
    preset = 'qwen3_0p6b_2l_fullvocab'
    prompt_len, max_new_tokens, cache_size = 224, 32, 256
    total = prompt_len + max_new_tokens
    config = qwen3_canon_benchmark.build_model_config(preset, tp_size=4)
    tokens = _fingerprint_tokens((4, prompt_len), config.vocab_size)
    state = None
    input_shas = None

    def programs(tp_size: int):
      nonlocal state, input_shas
      with _tp_mesh(tp_size):
        canon = qwen3_canon.Qwen3Canon(
            config,
            rngs=nnx.Rngs(params=0),
            canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
        )
        if state is None:
          _init_fingerprint_weights(canon, seed=123)
          state = jax.device_get(nnx.state(canon))
          input_shas = _input_digests(canon, tokens)
        else:
          nnx.update(canon, state)
        full, decode, prompt = qwen3_canon.forward_sample_with_logprobs(
            canon,
            tokens,
            max_new_tokens=max_new_tokens,
            cache_size=cache_size,
            use_canon_logsoftmax=True,
        )
        prefill = qwen3_canon.score_sequence_prefill(
            canon, full, use_canon_logsoftmax=True
        )
        b1 = qwen3_canon.score_sequence_prefill(
            canon, full[:1], use_canon_logsoftmax=True
        )
        train, norm = qwen3_canon.score_sequence_fwd_bwd(
            canon, full, use_canon_logsoftmax=True
        )
        del canon
      return _ProgramSet(
          tokens=np.asarray(full),
          decode=np.asarray(decode),
          prompt=np.asarray(prompt),
          prefill=np.asarray(prefill),
          b1=np.asarray(b1),
          train=np.asarray(train),
          grad_norm=float(norm),
      )

    def digest(a: np.ndarray) -> str:
      return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]

    def check_within(label: str, r: _ProgramSet) -> None:
      p = r.prefill
      test_utils.assert_bitwise_equal(r.prompt, p[:, : prompt_len - 1])
      test_utils.assert_bitwise_equal(r.decode, p[:, prompt_len - 1 :])
      test_utils.assert_bitwise_equal(r.train, p)
      test_utils.assert_bitwise_equal(r.b1[0], p[0])
      self.assertTrue(np.isfinite(r.grad_norm), msg=label)
      print(
          f'| {label} | `{digest(r.tokens)}` | `{digest(r.decode)}` |'
          f' `{digest(p)}` | `{digest(r.train)}` | `{r.grad_norm:.6e}` |',
          flush=True,
      )

    print(
        f'\n=== REAL TPU P2 ACCEPTANCE (V={config.vocab_size}, T={total},'
        ' B=4) ===\n\n| Program set | sampled tokens sha | decode sha |'
        ' prefill sha | train sha | grad norm |\n| :--- | :---: | :---: |'
        ' :---: | :---: | :---: |',
        flush=True,
    )
    try:
      base_by_tp = {}
      for tp_size in (4, 2, 1):
        jax.clear_caches()
        base_by_tp[tp_size] = programs(tp_size)
        check_within(
            f'TP={tp_size}, VIRTUAL_TP_SHARDS=None', base_by_tp[tp_size]
        )
      base = base_by_tp[4]
      virtual = {}
      with mock.patch.object(qwen3_canon, 'VIRTUAL_TP_SHARDS', 4):
        for tp_size in (4, 2, 1):
          jax.clear_caches()
          virtual[tp_size] = programs(tp_size)
          check_within(f'TP={tp_size}, VIRTUAL_TP_SHARDS=4', virtual[tp_size])
    finally:
      jax.clear_caches()
    self.assertIsNotNone(input_shas)
    print(
        '\nInputs (host-generated, `_init_fingerprint_weights`): params sha'
        f' `{input_shas[0]}`, prompt tokens sha `{input_shas[1]}`',
        flush=True,
    )
    print('\n=== END P2 ACCEPTANCE ===\n', flush=True)
    # One shard per rank at TP=4 is the default program; at TP=1 the default
    # is 2 virtual shards, matching TP=2 with 1 shard per rank.
    test_utils.assert_bitwise_equal(virtual[4].prefill, base.prefill)
    for key in ('tokens', 'decode', 'prefill', 'train'):
      with self.subTest(tp='1_vs_2_default', program=key):
        test_utils.assert_bitwise_equal(
            getattr(base_by_tp[1], key), getattr(base_by_tp[2], key)
        )
    for tp_size in (2, 1):
      for key in ('tokens', 'decode', 'prefill', 'train'):
        with self.subTest(tp=tp_size, program=key):
          test_utils.assert_bitwise_equal(
              getattr(virtual[tp_size], key), getattr(virtual[4], key)
          )

  def test_production_vocab_zero_tim_tpu(self):
    """Zero-TIM contract at the production vocabulary and learner row buckets.

    Every other TPU table runs `qwen3_0p6b_2l` (`V=8192`, at most `B*T=1024`
    scoring rows). Qwen3's production vocabulary (`V=151936`, preset
    `qwen3_0p6b_2l_fullvocab`) exercises four code paths those tables never
    reach on TPU: the partial last column group of the library log-softmax
    (`151936 = 18 * 8192 + 4480`), the 1024-column neighbor halo alignment
    (`lax.ppermute`) and SMEM tail masking of `vocab_parallel_normalizer`
    (`V/TP = 37984` at `TP=4`), the fixed LM head's ragged-tail column blocks,
    and decode (`M=B`) versus prefill (`M=B*T`) rows on opposite sides of the
    LM-head wide-tile row threshold and of the contract-parallel TP-sum
    schedule thresholds (`_forward_tp_sum_mode`).

    Runs drift regimes 1a-3a of the four standard configurations at `B=8` and
    `B=16` with `T=256 (224+32)` -- the learner row buckets `M=2048` and
    `M=4096` -- and the ablation suite at `B=16, T=256` restricted to the
    three switches whose contribution the vocabulary can change
    (`use_fixed_lm_head`, `use_canon_logsoftmax`, `use_fixed_order_reduce`:
    3 baselines + 3 Leave-One-Out + 3 Add-One-In rows). Every table is
    printed as soon as it exists, followed by sha256 fingerprints of the
    `canon_all_enabled` `B=16, T=256` prefill / fwd+bwd logprobs on
    host-generated inputs (`_init_fingerprint_weights`) for cross-process and
    cross-toolchain comparison (e.g. against a strict-flag re-run). Asserted:
    every `canon_all_enabled` regime is `0.000e+00` / 100% at both row
    buckets and the suite's stock-parity / Zero-TIM invariants hold
    (`_assert_benchmark_suite_rows`); the Leave-One-Out / Add-One-In drifts
    are the measurement (each switch's contribution at the production
    vocabulary) and are not asserted.

    TPU-only; runs only when `ZERO_TIM_PRODUCTION_VOCAB=1` is set (about 100
    compiles, ~25 min on 4x v5p; run it filtered to this method).
    """
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('TPU-only production-vocabulary measurement.')
    if not os.environ.get('ZERO_TIM_PRODUCTION_VOCAB'):
      self.skipTest('Set ZERO_TIM_PRODUCTION_VOCAB=1 (see docstring).')
    preset = 'qwen3_0p6b_2l_fullvocab'
    tp_size = 4
    prompt_len, max_new_tokens, cache_size = 224, 32, 256
    total_len = prompt_len + max_new_tokens
    switches = (
        'use_fixed_lm_head',
        'use_canon_logsoftmax',
        'use_fixed_order_reduce',
    )
    zero_tim = 'canon_all_enabled (Zero-TIM)'
    regime_configs = {
        'stock_qwen3 (model.py)',
        'canon_all_disabled',
        'only_use_fixed_order_reduce',
        zero_tim,
    }
    config = qwen3_canon_benchmark.build_model_config(preset, tp_size=tp_size)
    self.assertEqual(config.vocab_size, qwen3_canon_benchmark.PRODUCTION_VOCAB)
    self.assertTrue(
        qwen3_canon.vocab_parallel_logsoftmax_admitted(
            config.vocab_size, tp_size
        )
    )
    print(
        f'\n=== REAL TPU (TP=4) PRODUCTION VOCABULARY (V={config.vocab_size})'
        ' DRIFT REGIMES ===\n',
        flush=True,
    )
    diag_by_batch = {}
    try:
      for batch_size in (8, 16):
        diag_rows = qwen3_canon_benchmark.run_drift_regime_diagnostics(
            preset=preset,
            batch_size=batch_size,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            cache_size=cache_size,
            tp_size=tp_size,
            include_deep_stack=False,
        )
        diag_by_batch[batch_size] = diag_rows
        print(
            f'\nB={batch_size}, T={total_len}'
            f' (M={batch_size * total_len} scoring rows):\n',
            flush=True,
        )
        print(
            qwen3_canon_benchmark.format_drift_regime_report(diag_rows),
            flush=True,
        )
      rows = qwen3_canon_benchmark.run_benchmark_suite(
          preset=preset,
          batch_size=16,
          prompt_len=prompt_len,
          max_new_tokens=max_new_tokens,
          cache_size=cache_size,
          num_iters=5,
          run_ablations=True,
          include_fwdbwd=True,
          switches=switches,
          tp_size=tp_size,
      )
      print(
          f'\n=== REAL TPU (TP=4) PRODUCTION VOCABULARY (V={config.vocab_size})'
          f' ABLATION REPORT (B=16, T={total_len}) ===\n',
          flush=True,
      )
      print(qwen3_canon_benchmark.format_markdown_report(rows), flush=True)
      # Cross-process fingerprints of host-generated (XLA-version-independent)
      # tokens and weights.
      tokens = _fingerprint_tokens((16, total_len), config.vocab_size)
      with _tp_mesh(tp_size):
        canon = qwen3_canon.Qwen3Canon(
            config,
            rngs=nnx.Rngs(params=0),
            canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
        )
        _init_fingerprint_weights(canon, seed=123)
        params_sha, tokens_sha = _input_digests(canon, tokens)
        prefill = np.asarray(
            qwen3_canon.score_sequence_prefill(
                canon, tokens, use_canon_logsoftmax=True
            )
        )
        lps, norm = qwen3_canon.score_sequence_fwd_bwd(
            canon, tokens, use_canon_logsoftmax=True
        )
        lps = np.asarray(lps)
        norm = float(norm)
        del canon
    finally:
      jax.clear_caches()

    digests = [
        hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
        for a in (prefill, lps)
    ]
    print(
        f'\n| canon_all_enabled, B=16, T={total_len} | sha256[:16] |\n'
        '| :--- | :---: |\n'
        f'| input params (host-generated) | `{params_sha}` |\n'
        f'| input tokens (host-generated) | `{tokens_sha}` |\n'
        f'| prefill logprobs | `{digests[0]}` |\n'
        f'| fwd+bwd logprobs | `{digests[1]}` |\n'
        f'| fwd+bwd grad norm | `{norm:.6e}` |',
        flush=True,
    )
    print('\n=== END PRODUCTION VOCABULARY REPORT ===\n', flush=True)

    for batch_size, diag_rows in diag_by_batch.items():
      msg = f'B={batch_size}'
      self.assertLen(diag_rows, 5 * len(regime_configs), msg=msg)
      self.assertSetEqual(
          {d.config_name for d in diag_rows}, regime_configs, msg=msg
      )
      zero_tim_rows = [d for d in diag_rows if d.config_name == zero_tim]
      self.assertEqual(
          [d.regime[:3] for d in zero_tim_rows],
          ['1a.', '1b.', '1c.', '2. ', '3a.'],
          msg=msg,
      )
      self.assertIn(
          f'Prefill(B={batch_size},T={total_len})', zero_tim_rows[1].regime
      )
      for d in zero_tim_rows:
        self.assertEqual(d.max_abs_diff, 0.0, msg=f'{msg}: {d}')
        self.assertEqual(d.exact_match_pct, 100.0, msg=f'{msg}: {d}')
    self.assertLen(rows, 3 + 2 * len(switches))
    self._assert_benchmark_suite_rows(rows)
    self.assertTrue(np.all(np.isfinite(prefill)))
    self.assertTrue(np.all(np.isfinite(lps)))
    self.assertTrue(np.isfinite(norm))

  def test_production_vocab_hbm_latency_tpu(self):
    """HBM / latency of the LM head -> log-softmax at the production vocabulary.

    Times the three baselines and the `without_use_fixed_lm_head` /
    `without_use_canon_logsoftmax` Leave-One-Out configurations on the
    `PRODUCTION_VOCAB_PERF_WORKLOADS` (`L=2`, `B=8` and `B=16` at `T=256`:
    `M=2048` / `4096` scoring rows) for (a) `qwen3_0p6b_2l_fullvocab`
    (`V=151936`: vocab-parallel log-softmax with 1024-column neighbor halo
    alignment, LM head padded to 38144 columns), (b)
    `qwen3_0p6b_2l_fullvocab_aligned` (`V=155648 = 38 * 4096`: vocab-parallel
    log-softmax with aligned shard boundaries, unpadded LM head) and (c) the
    `qwen3_0p6b_2l` (`V=8192`) control on the `B=16` workload, in one process.
    (a) against (b) isolates the cost of the 1024-column halo alignment +
    LM-head column padding at production scale; (a) against (c) isolates the
    remaining vocabulary-width cost without `[M, V]` all-gathers. The rows are
    timing / HBM only; the Zero-TIM contract at this vocabulary is
    `test_production_vocab_zero_tim_tpu`.

    TPU-only; runs only when `ZERO_TIM_PRODUCTION_VOCAB=1` is set (75
    compiles, ~20 min on 4x v5p; run it filtered to this method).
    """
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('TPU-only production-vocabulary measurement.')
    if not os.environ.get('ZERO_TIM_PRODUCTION_VOCAB'):
      self.skipTest('Set ZERO_TIM_PRODUCTION_VOCAB=1 (see docstring).')
    tp_size = 4
    workloads = qwen3_canon_benchmark.PRODUCTION_VOCAB_PERF_WORKLOADS
    loo_switches = ('use_fixed_lm_head', 'use_canon_logsoftmax')
    config_names = (
        'stock_qwen3 (model.py)',
        'canon_all_disabled',
        'canon_all_enabled (Zero-TIM)',
    ) + tuple(f'without_{switch}' for switch in loo_switches)
    tables = (
        ('qwen3_0p6b_2l_fullvocab', workloads),
        ('qwen3_0p6b_2l_fullvocab_aligned', workloads),
        ('qwen3_0p6b_2l', workloads[-1:]),
    )
    print(
        '\n=== REAL TPU (TP=4) PRODUCTION VOCABULARY HBM & LATENCY REPORT'
        ' ===\n',
        flush=True,
    )
    rows_by_preset = {}
    try:
      with mock.patch.dict(
          # The B2 dump belongs to the main scaling table.
          os.environ,
          {qwen3_canon_benchmark.HBM_DUMP_ENV: ''},
      ):
        for preset, preset_workloads in tables:
          rows = qwen3_canon_benchmark.run_performance_scaling_benchmark(
              tp_size=tp_size,
              num_iters=5,
              preset=preset,
              workloads=preset_workloads,
              leave_one_out_workloads=tuple(w.label for w in preset_workloads),
              leave_one_out_switches=loo_switches,
          )
          rows_by_preset[preset] = rows
          vocab = qwen3_canon_benchmark.build_model_config(
              preset, tp_size=tp_size
          ).vocab_size
          admitted = qwen3_canon.vocab_parallel_logsoftmax_admitted(
              vocab, tp_size
          )
          print(
              f'\n`{preset}` (V={vocab}, vocab-parallel log-softmax'
              f' admitted: {admitted}):\n',
              flush=True,
          )
          print(
              qwen3_canon_benchmark.format_performance_scaling_report(rows),
              flush=True,
          )
          print('\nDeltas against the stock row:\n', flush=True)
          print(_perf_delta_table(rows), flush=True)
          jax.clear_caches()
    finally:
      jax.clear_caches()
    print(
        '\n=== END PRODUCTION VOCABULARY HBM & LATENCY REPORT ===\n', flush=True
    )

    for preset, preset_workloads in tables:
      rows = rows_by_preset[preset]
      expected_rows = []
      for w in preset_workloads:
        expected_rows.extend((w.label, name) for name in config_names)
      self.assertEqual(
          [(r.workload, r.config_name) for r in rows], expected_rows, msg=preset
      )
      for r in rows:
        expected_category = (
            'leave_one_out'
            if r.config_name.startswith('without_')
            else 'baseline'
        )
        self.assertEqual(r.category, expected_category, msg=str(r))
        self.assertGreater(r.sample_latency_ms, 0.0, msg=str(r))
        self.assertGreater(r.prefill_latency_ms, 0.0, msg=str(r))
        self.assertGreater(r.fwdbwd_latency_ms, 0.0, msg=str(r))
        for prog in ('sample', 'prefill', 'fwdbwd'):
          arena = getattr(r, f'{prog}_arena_hbm_mb')
          code = getattr(r, f'{prog}_code_hbm_mb')
          temp = getattr(r, f'{prog}_temp_hbm_mb')
          self.assertGreater(arena, 0.0, msg=f'{prog}: {r}')
          self.assertGreater(code, 0.0, msg=f'{prog}: {r}')
          self.assertLessEqual(arena, temp + 1e-6, msg=f'{prog}: {r}')

  def test_decode_vs_prefill_attribution_tpu(self):
    """Attribution harness for a decode-vs-prefill drift at a new geometry.

    `test_production_vocab_zero_tim_tpu` found the `canon_all_enabled`
    KV-cached decode drifting from the cacheless prefill at `V=151936`,
    `T=256 (224+32)`, cache 256 under the TPU default flag (regime `1a`:
    `1.2e-04` / 96.9% bitwise at `B=1`; `1c`: `1.6e-02` / 63% at `B=8`,
    `3.1e-02` / 66% at `B=16`) while the prefill stayed batch-invariant and
    bitwise equal to fwd+bwd; the Zero-TIM suite had only ever checked the
    contract at `V=8192`, `T=64 (48+16)`, cache 128, `B<=4`. Three
    measurements, printed as tables and not asserted (the tables are the
    measurement; run it under both `--xla_allow_excess_precision` settings):

    1. `_attention_decode_vs_prefill`: the attention core alone, model-free,
       in the sampler-prefill and decode program shapes against the scoring
       prefill, at both geometries and `B in {1, 4, 8, 16}`.
    2. Drift regimes of `canon_all_enabled` at `B=16` for the three cells the
       production-vocabulary run did not cover: `V=8192` at the suite geometry
       (batch alone), `V=8192` at the item-2 geometry (geometry without the
       vocabulary) and `V=151936` at the suite geometry (vocabulary without
       the geometry).
    3. `_decode_step_diffs`: per decode step, the sampler's logits and
       logprobs against the scoring prefill's rows (`V=151936` at `B=1` and
       `B=16`, `V=8192` at `B=16`; item-2 geometry), preceded by the sampler
       prefill's prompt logprobs against the scoring prefill's prompt rows.

    TPU-only; runs only when `ZERO_TIM_DECODE_PREFILL_AB=1` is set (~40
    compiles, ~10 min on 4x v5p; run it filtered to this method).
    """
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('TPU-only attribution harness.')
    if not os.environ.get('ZERO_TIM_DECODE_PREFILL_AB'):
      self.skipTest('Set ZERO_TIM_DECODE_PREFILL_AB=1 (see docstring).')
    tp_size = 4
    zero_tim = 'canon_all_enabled (Zero-TIM)'
    # (label, prompt_len, max_new_tokens, cache_size)
    suite_geo = ('T=64 (48+16), cache 128 [suite]', 48, 16, 128)
    item2_geo = ('T=256 (224+32), cache 256 [item 2]', 224, 32, 256)
    regime_cells = (
        ('qwen3_0p6b_2l', suite_geo),
        ('qwen3_0p6b_2l', item2_geo),
        ('qwen3_0p6b_2l_fullvocab', suite_geo),
    )
    step_probes = (
        ('qwen3_0p6b_2l_fullvocab', 1),
        ('qwen3_0p6b_2l_fullvocab', 16),
        ('qwen3_0p6b_2l', 16),
    )
    attention_rows = []
    regime_tables = []
    step_tables = []
    try:
      for label, prompt_len, max_new_tokens, cache_size in (
          suite_geo,
          item2_geo,
      ):
        for batch_size in (1, 4, 8, 16):
          for d in _attention_decode_vs_prefill(
              batch_size=batch_size,
              seq_len=prompt_len + max_new_tokens,
              prompt_len=prompt_len,
              cache_size=cache_size,
              tp_size=tp_size,
          ):
            attention_rows.append((label, batch_size, d))
      jax.clear_caches()
      for preset, (
          label,
          prompt_len,
          max_new_tokens,
          cache_size,
      ) in regime_cells:
        rows = qwen3_canon_benchmark.run_drift_regime_diagnostics(
            preset=preset,
            batch_size=16,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            cache_size=cache_size,
            tp_size=tp_size,
            configs=(zero_tim,),
            include_deep_stack=False,
        )
        regime_tables.append((preset, label, rows))
        jax.clear_caches()
      _, prompt_len, max_new_tokens, cache_size = item2_geo
      for preset, batch_size in step_probes:
        config = qwen3_canon_benchmark.build_model_config(
            preset, tp_size=tp_size
        )
        prompt = jax.random.randint(
            jax.random.PRNGKey(2026),
            (batch_size, prompt_len),
            0,
            config.vocab_size,
            dtype=jnp.int32,
        )
        with _tp_mesh(tp_size):
          canon = qwen3_canon.Qwen3Canon(
              config,
              rngs=nnx.Rngs(params=0),
              canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          )
          qwen3_canon.init_non_zero_mlp_weights(canon, seed=123)
          steps, prompt_rows = _decode_step_diffs(
              canon,
              prompt,
              max_new_tokens=max_new_tokens,
              cache_size=cache_size,
          )
          del canon
        step_tables.append((preset, batch_size, steps, prompt_rows))
        jax.clear_caches()
    finally:
      jax.clear_caches()

    row_header = (
        '| Geometry | B | Program | Rows differing / compared | Max abs diff |'
        ' Steps differing |\n| :--- | :---: | :--- | :---: | :---: | :--- |'
    )
    print(
        '\n=== REAL TPU (TP=4) DECODE-VS-PREFILL ATTRIBUTION ===\n', flush=True
    )
    print(
        '#### 1. Attention core alone (random operands, Qwen3-0.6B heads,'
        ' TP=4)\n',
        flush=True,
    )
    print(row_header, flush=True)
    for label, batch_size, d in attention_rows:
      print(f'| `{label}` | `{batch_size}` | {d.cells()} |', flush=True)
    for preset, label, rows in regime_tables:
      print(
          f'\n#### 2. Drift regimes of `{preset}`, B=16, {label}\n', flush=True
      )
      print(qwen3_canon_benchmark.format_drift_regime_report(rows), flush=True)
    for preset, batch_size, steps, prompt_rows in step_tables:
      print(
          f'\n#### 3. Decode steps of `{preset}`, B={batch_size},'
          f' {item2_geo[0]}\n',
          flush=True,
      )
      print(row_header, flush=True)
      print(
          f'| `{item2_geo[0]}` | `{batch_size}` | {prompt_rows.cells()} |\n',
          flush=True,
      )
      print(_format_step_diffs(steps, batch_size), flush=True)
    print('\n=== END DECODE-VS-PREFILL ATTRIBUTION ===\n', flush=True)

    self.assertLen(attention_rows, 2 * 4 * 2)
    for _, _, d in attention_rows:
      self.assertGreater(d.rows_compared, 0, msg=str(d))
      self.assertLessEqual(d.rows_differing, d.rows_compared, msg=str(d))
    self.assertLen(regime_tables, len(regime_cells))
    for _, _, rows in regime_tables:
      self.assertLen(rows, 5)  # regimes 1a, 1b, 1c, 2, 3a
      self.assertSetEqual({d.config_name for d in rows}, {zero_tim})
    self.assertLen(step_tables, len(step_probes))
    for _, batch_size, steps, prompt_rows in step_tables:
      self.assertLen(steps, item2_geo[2])
      for s in steps:
        self.assertLessEqual(s.logit_rows_differing, batch_size, msg=str(s))
        self.assertLessEqual(s.logprobs_differing, batch_size, msg=str(s))
      self.assertEqual(
          prompt_rows.rows_compared, batch_size * (item2_geo[1] - 1)
      )

  def test_zero_tim_long_sequence_multi_block_tpu(self):
    """Zero-TIM contract and cost once attention spans several KV blocks.

    Every other table keeps the keys inside one fixed 512-key block
    (`T <= 256`, cache <= 256): the block map of the Pallas attention forward
    never skips a fully masked key block, and no row is ever rescaled across
    blocks. The kernel tests cover the multi-block path on random operands
    (`s=600`, `t=384`); this is the model-level check at the Qwen3-0.6B head
    geometry in the sampler's program shapes, with the cache sized to the
    sequence (`T=1024`: 2 blocks, `T=2048`: 4 blocks) and once oversized
    (`T=1024` in a 2048-slot cache: the last two key blocks are fully masked
    in every program and must be exact no-ops). Three measurements, printed
    as tables:

    1. `_attention_decode_vs_prefill`: the attention core alone at the three
       geometries and `B in {1, 4}`; asserted: no differing row.
    2. Drift regimes 1a-3a of `qwen3_0p6b_2l` (`V=8192`) at `B=4`: the four
       standard configurations at `T=1024 (992+32)`, cache 1024 (the stock
       rows are the long-sequence baseline drift), `canon_all_enabled` alone
       at `T=2048 (2016+32)`, cache 2048 and at `T=1024` in the 2048-slot
       cache; asserted: every `canon_all_enabled` regime is `0.000e+00` /
       100%.
    3. Latency / HBM of `LONG_SEQUENCE_PERF_WORKLOADS` (`L=8, B=4`,
       `T = 256 .. 2048`, 1-4 key blocks) for the three baselines and the
       `without_use_canon_attention` Leave-One-Out row on every workload;
       timing only, not asserted beyond shape and positivity.

    TPU-only; runs only when `ZERO_TIM_LONG_SEQ=1` is set (~70 compiles, ~13
    min on 4x v5p; run it filtered to this method).
    """
    if jax.default_backend() != 'tpu' or len(jax.devices()) < 4:
      self.skipTest('TPU-only long-sequence measurement.')
    if not os.environ.get('ZERO_TIM_LONG_SEQ'):
      self.skipTest('Set ZERO_TIM_LONG_SEQ=1 (see docstring).')
    tp_size = 4
    preset = 'qwen3_0p6b_2l'
    batch_size = 4
    zero_tim = 'canon_all_enabled (Zero-TIM)'
    all_configs = (
        'stock_qwen3 (model.py)',
        'canon_all_disabled',
        'only_use_fixed_order_reduce',
        zero_tim,
    )
    # (label, prompt_len, max_new_tokens, cache_size)
    two_blocks = ('T=1024 (992+32), cache 1024 [2 KV blocks]', 992, 32, 1024)
    oversized = (
        'T=1024 (992+32), cache 2048 [2 of 4 KV blocks live]',
        992,
        32,
        2048,
    )
    four_blocks = ('T=2048 (2016+32), cache 2048 [4 KV blocks]', 2016, 32, 2048)
    geometries = (two_blocks, oversized, four_blocks)
    regime_cells = (
        (two_blocks, None),  # all four configurations
        (four_blocks, (zero_tim,)),
        (oversized, (zero_tim,)),
    )
    workloads = qwen3_canon_benchmark.LONG_SEQUENCE_PERF_WORKLOADS
    loo_switches = ('use_canon_attention',)
    perf_config_names = (
        'stock_qwen3 (model.py)',
        'canon_all_disabled',
        zero_tim,
    ) + tuple(f'without_{switch}' for switch in loo_switches)
    attention_rows = []
    regime_tables = []
    perf_rows = []
    try:
      for label, prompt_len, max_new_tokens, cache_size in geometries:
        for b in (1, batch_size):
          for d in _attention_decode_vs_prefill(
              batch_size=b,
              seq_len=prompt_len + max_new_tokens,
              prompt_len=prompt_len,
              cache_size=cache_size,
              tp_size=tp_size,
          ):
            attention_rows.append((label, b, d))
        jax.clear_caches()
      for (
          label,
          prompt_len,
          max_new_tokens,
          cache_size,
      ), configs in regime_cells:
        rows = qwen3_canon_benchmark.run_drift_regime_diagnostics(
            preset=preset,
            batch_size=batch_size,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            cache_size=cache_size,
            tp_size=tp_size,
            configs=configs,
            include_deep_stack=False,
        )
        regime_tables.append((label, configs, rows))
        jax.clear_caches()
      with mock.patch.dict(
          # The B2 dump belongs to the main scaling table.
          os.environ,
          {qwen3_canon_benchmark.HBM_DUMP_ENV: ''},
      ):
        perf_rows = qwen3_canon_benchmark.run_performance_scaling_benchmark(
            tp_size=tp_size,
            num_iters=5,
            preset=preset,
            workloads=workloads,
            leave_one_out_workloads=tuple(w.label for w in workloads),
            leave_one_out_switches=loo_switches,
        )
    finally:
      jax.clear_caches()

    row_header = (
        '| Geometry | B | Program | Rows differing / compared | Max abs diff |'
        ' Steps differing |\n| :--- | :---: | :--- | :---: | :---: | :--- |'
    )
    print(
        '\n=== REAL TPU (TP=4) LONG-SEQUENCE / MULTI-KV-BLOCK REPORT ===\n',
        flush=True,
    )
    print(
        '#### 1. Attention core alone (random operands, Qwen3-0.6B heads,'
        ' TP=4)\n',
        flush=True,
    )
    print(row_header, flush=True)
    for label, b, d in attention_rows:
      print(f'| `{label}` | `{b}` | {d.cells()} |', flush=True)
    for label, configs, rows in regime_tables:
      which = 'all configurations' if configs is None else zero_tim
      print(
          f'\n#### 2. Drift regimes of `{preset}`, B={batch_size}, {label},'
          f' {which}\n',
          flush=True,
      )
      print(qwen3_canon_benchmark.format_drift_regime_report(rows), flush=True)
    print(
        f'\n#### 3. Latency / HBM of `{preset}` across sequence lengths'
        ' (attention Leave-One-Out on every workload)\n',
        flush=True,
    )
    print(
        qwen3_canon_benchmark.format_performance_scaling_report(perf_rows),
        flush=True,
    )
    print('\nDeltas against the stock row:\n', flush=True)
    print(_perf_delta_table(perf_rows), flush=True)
    print('\n=== END LONG-SEQUENCE / MULTI-KV-BLOCK REPORT ===\n', flush=True)

    self.assertLen(attention_rows, len(geometries) * 2 * 2)
    for label, b, d in attention_rows:
      msg = f'{label}, B={b}: {d}'
      self.assertGreater(d.rows_compared, 0, msg=msg)
      self.assertEqual(d.rows_differing, 0, msg=msg)
      self.assertEqual(d.max_abs_diff, 0.0, msg=msg)
      self.assertEqual(d.steps_differing, (), msg=msg)
    self.assertLen(regime_tables, len(regime_cells))
    for label, configs, rows in regime_tables:
      expected = set(all_configs if configs is None else configs)
      self.assertLen(rows, 5 * len(expected), msg=label)
      self.assertSetEqual({d.config_name for d in rows}, expected, msg=label)
      zero_tim_rows = [d for d in rows if d.config_name == zero_tim]
      self.assertEqual(
          [d.regime[:3] for d in zero_tim_rows],
          ['1a.', '1b.', '1c.', '2. ', '3a.'],
          msg=label,
      )
      for d in zero_tim_rows:
        self.assertEqual(d.max_abs_diff, 0.0, msg=f'{label}: {d}')
        self.assertEqual(d.exact_match_pct, 100.0, msg=f'{label}: {d}')
    expected_rows = []
    for w in workloads:
      expected_rows.extend((w.label, name) for name in perf_config_names)
    self.assertEqual(
        [(r.workload, r.config_name) for r in perf_rows], expected_rows
    )
    for r in perf_rows:
      expected_category = (
          'leave_one_out'
          if r.config_name.startswith('without_')
          else 'baseline'
      )
      self.assertEqual(r.category, expected_category, msg=str(r))
      self.assertGreater(r.sample_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.prefill_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.fwdbwd_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.fwdbwd_arena_hbm_mb, 0.0, msg=f'fwdbwd: {r}')
      for prog in ('sample', 'prefill', 'fwdbwd'):
        arena = getattr(r, f'{prog}_arena_hbm_mb')
        temp = getattr(r, f'{prog}_temp_hbm_mb')
        if temp > 0.0:
          self.assertGreater(arena, 0.0, msg=f'{prog}: {r}')
        else:
          self.assertEqual(arena, 0.0, msg=f'{prog}: {r}')
        self.assertLessEqual(arena, temp + 1e-6, msg=f'{prog}: {r}')

  @parameterized.named_parameters(
      ('rmsnorm', 'use_canon_rmsnorm'),
      ('attention', 'use_canon_attention'),
      ('fixed_order_reduce', 'use_fixed_order_reduce'),
  )
  def test_benchmark_and_ablation_suite_runs_mini(self, switch):
    """Mini-model suite rows of one Leave-One-Out / Add-One-In switch.

    With the interpret-mode Pallas kernels the suite rows are the slowest work
    in this file, and absltest assigns cases to CPU test shards round-robin
    by name, so only small cases keep every shard well inside the `large`
    timeout: one switch per case, and the three baseline rows evaluated once
    in `test_zero_tim_suite_baselines_mini` instead of once per case
    (`include_baselines=False`). A mixed program has no bitwise contract
    (it drifts from both baselines), so the drift columns are only checked
    to be well-formed.
    """
    if jax.default_backend() == 'tpu' and len(jax.devices()) >= 4:
      self.skipTest('Covered at full size by the TPU suite test.')
    tp_size = 4 if len(jax.devices()) >= 4 else 1
    rows = qwen3_canon_benchmark.run_benchmark_suite(
        preset='mini_qwen3',
        batch_size=2,
        prompt_len=4,
        max_new_tokens=3,
        cache_size=16,
        num_iters=1,
        run_ablations=True,
        include_baselines=False,
        include_fwdbwd=True,
        switches=(switch,),
        tp_size=tp_size,
    )
    self.assertEqual(
        [(r.name, r.category) for r in rows],
        [
            (f'without_{switch}', 'leave_one_out'),
            (f'only_{switch}', 'add_one_in'),
        ],
    )
    for r in rows:
      for name in (
          'vs_stock_max_abs_diff',
          'vs_canon_max_abs_diff',
          'decode_vs_prefill_max_diff',
          'batch1_vs_batchn_max_diff',
          'fwd_vs_fwdbwd_max_diff',
      ):
        self.assertTrue(np.isfinite(getattr(r, name)), msg=f'{name}: {r}')
      for name in (
          'vs_canon_exact_match_pct',
          'sampled_token_match_pct',
          'decode_vs_prefill_exact_pct',
          'batch1_vs_batchn_exact_pct',
          'fwd_vs_fwdbwd_exact_pct',
      ):
        self.assertBetween(getattr(r, name), 0.0, 100.0, msg=f'{name}: {r}')
      self.assertGreater(r.sample_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.prefill_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.fwdbwd_latency_ms, 0.0, msg=str(r))

  def test_zero_tim_suite_baselines_mini(self):
    """The suite's three baseline rows prove the Zero-TIM invariants on CPU.

    `canon_all_disabled` reproduces stock Qwen3 bitwise, and
    `canon_all_enabled` is bitwise identical across KV-cached decode,
    cacheless prefill and fwd+bwd scoring and across `B=1` / `B=2`
    (`_assert_benchmark_suite_rows`, shared with the TPU suite). The name
    sorts last so that adding this case moved no other case between the
    shards of either test target.
    """
    if jax.default_backend() == 'tpu' and len(jax.devices()) >= 4:
      self.skipTest('Covered at full size by the TPU suite test.')
    tp_size = 4 if len(jax.devices()) >= 4 else 1
    rows = qwen3_canon_benchmark.run_benchmark_suite(
        preset='mini_qwen3',
        batch_size=2,
        prompt_len=4,
        max_new_tokens=3,
        cache_size=16,
        num_iters=1,
        run_ablations=False,
        include_fwdbwd=True,
        tp_size=tp_size,
    )
    self.assertEqual(
        [(r.name, r.category) for r in rows],
        [
            ('stock_qwen3 (model.py)', 'baseline'),
            ('canon_all_disabled', 'baseline'),
            ('canon_all_enabled (Zero-TIM)', 'baseline'),
        ],
    )
    self._assert_benchmark_suite_rows(rows)

  @parameterized.named_parameters(
      *((name, name) for name in qwen3_canon.ABLATION_SWITCH_NAMES)
  )
  def test_ablation_switch_programs_run_mini(self, switch: str):
    """Every Add-One-In / Leave-One-Out program runs on the mini model.

    The mini suite above times three switches; this keeps the mixed stock /
    canonical programs of every switch -- KV-cached decode, cacheless prefill
    scoring and fwd+bwd scoring -- compiling and finite on CPU (TP=4,
    interpret-mode kernels), where the full ablation table is TPU-only. A
    mixed program has no bitwise contract (it is expected to drift from both
    baselines), so only shapes, finiteness and the log-probability range are
    checked; the three baselines are not re-run per case.
    """
    if jax.default_backend() == 'tpu' and len(jax.devices()) >= 4:
      self.skipTest('Covered at full size by the TPU suite test.')
    tp_size = 4 if len(jax.devices()) >= 4 else 1
    config = qwen3_canon_benchmark.build_model_config(
        'mini_qwen3', tp_size=tp_size
    )
    prompt = jax.random.randint(
        jax.random.PRNGKey(7), (2, 4), 0, config.vocab_size, dtype=jnp.int32
    )
    max_new_tokens = 2
    # Like `run_benchmark_suite`: a TP mesh only for TP > 1.
    mesh = _tp_mesh(tp_size) if tp_size > 1 else contextlib.nullcontext()
    with mesh:
      model = qwen3_canon.Qwen3Canon(
          config,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=123)
      for label, cfg in (
          (f'only_{switch}', qwen3_canon.CanonKernelConfig.only(switch)),
          (f'without_{switch}', qwen3_canon.CanonKernelConfig.without(switch)),
      ):
        model.set_canon_config(cfg)
        use_cls = cfg.use_canon_logsoftmax
        full, decode_lps, _ = qwen3_canon.forward_sample_with_logprobs(
            model,
            prompt,
            max_new_tokens=max_new_tokens,
            cache_size=16,
            use_canon_logsoftmax=use_cls,
        )
        prefill_lps = qwen3_canon.score_sequence_prefill(
            model, full, use_canon_logsoftmax=use_cls
        )
        fwdbwd_lps, grad_norm = qwen3_canon.score_sequence_fwd_bwd(
            model, full, use_canon_logsoftmax=use_cls
        )
        full = np.asarray(full)
        self.assertEqual(full.shape, (2, 4 + max_new_tokens), msg=label)
        self.assertTrue(
            np.all((full >= 0) & (full < config.vocab_size)), msg=label
        )
        for name, lps, shape in (
            ('decode', decode_lps, (2, max_new_tokens)),
            ('prefill', prefill_lps, (2, 4 + max_new_tokens - 1)),
            ('fwd+bwd', fwdbwd_lps, (2, 4 + max_new_tokens - 1)),
        ):
          lps = np.asarray(lps, dtype=np.float32)
          self.assertEqual(lps.shape, shape, msg=f'{label}: {name}')
          self.assertTrue(np.all(np.isfinite(lps)), msg=f'{label}: {name}')
          # Log-probabilities: `x - logsumexp(x) <= 0` up to one rounding.
          self.assertLessEqual(float(lps.max()), 1e-3, msg=f'{label}: {name}')
        grad_norm = float(grad_norm)
        self.assertTrue(np.isfinite(grad_norm), msg=label)
        self.assertGreater(grad_norm, 0.0, msg=label)

  def test_performance_scaling_benchmark_rows_and_report(self):
    """Mini-model run of the scaling benchmark incl. Leave-One-Out rows."""
    if jax.default_backend() == 'tpu':
      self.skipTest('Covered at full size by the TPU suite test.')
    tp_size = 4 if len(jax.devices()) >= 4 else 1
    workload = qwen3_canon_benchmark.PerfWorkload(
        label='mini L=2, B=2, T=7 (4+3)',
        num_layers=2,
        batch_size=2,
        prompt_len=4,
        max_new_tokens=3,
        cache_size=16,
    )
    other = qwen3_canon_benchmark.PerfWorkload(
        label='mini L=1, B=2, T=7 (4+3)',
        num_layers=1,
        batch_size=2,
        prompt_len=4,
        max_new_tokens=3,
        cache_size=16,
    )
    rows = qwen3_canon_benchmark.run_performance_scaling_benchmark(
        tp_size=tp_size,
        num_iters=1,
        preset='mini_qwen3',
        workloads=(workload, other),
        leave_one_out_workloads=(workload.label,),
        # The log-softmax switch is the one whose Leave-One-Out row must run
        # the forward functions with `use_canon_logsoftmax=False`.
        leave_one_out_switches=('use_canon_logsoftmax',),
    )
    # 3 baselines per workload + 1 Leave-One-Out row on `workload` only.
    self.assertLen(rows, 3 * 2 + 1)
    self.assertEqual(
        [(r.workload, r.config_name, r.category) for r in rows],
        [
            (workload.label, 'stock_qwen3 (model.py)', 'baseline'),
            (workload.label, 'canon_all_disabled', 'baseline'),
            (workload.label, 'canon_all_enabled (Zero-TIM)', 'baseline'),
            (workload.label, 'without_use_canon_logsoftmax', 'leave_one_out'),
            (other.label, 'stock_qwen3 (model.py)', 'baseline'),
            (other.label, 'canon_all_disabled', 'baseline'),
            (other.label, 'canon_all_enabled (Zero-TIM)', 'baseline'),
        ],
    )
    for r in rows:
      self.assertGreater(r.sample_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.prefill_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.fwdbwd_latency_ms, 0.0, msg=str(r))
      self.assertGreater(r.prefill_tok_per_s, 0.0, msg=str(r))
      self.assertGreater(r.fwdbwd_tok_per_s, 0.0, msg=str(r))
      # The buffer-assignment metrics are only meaningful on TPU; on CPU they
      # must still be finite and non-negative.
      for name in (
          'sample_arena_hbm_mb',
          'sample_code_hbm_mb',
          'prefill_arena_hbm_mb',
          'prefill_code_hbm_mb',
          'fwdbwd_arena_hbm_mb',
          'fwdbwd_code_hbm_mb',
      ):
        value = getattr(r, name)
        self.assertTrue(np.isfinite(value), msg=f'{name}: {value}')
        self.assertGreaterEqual(value, 0.0, msg=f'{name}: {value}')

    report = qwen3_canon_benchmark.format_performance_scaling_report(rows)
    header = report.splitlines()[0]
    self.assertIn('| Category |', header)
    self.assertIn('Sample HBM (Arena/Code MB)', header)
    self.assertIn('Fwd+Bwd HBM (Arena/Code MB)', header)
    self.assertNotIn('Peak/', header)
    self.assertIn('`without_use_canon_logsoftmax` | `leave_one_out` |', report)
    # Header, separator, one line per row.
    self.assertLen(report.splitlines(), 2 + len(rows))

    # `configs` restricts the timed rows (used by the same-process TPU A/Bs to
    # time only the Zero-TIM configuration); unknown names fail up front.
    zero_tim = 'canon_all_enabled (Zero-TIM)'
    only_zero_tim = qwen3_canon_benchmark.run_performance_scaling_benchmark(
        tp_size=tp_size,
        num_iters=1,
        preset='mini_qwen3',
        workloads=(other,),
        leave_one_out_workloads=(),
        configs=(zero_tim,),
    )
    self.assertEqual(
        [(r.workload, r.config_name, r.category) for r in only_zero_tim],
        [(other.label, zero_tim, 'baseline')],
    )
    with self.assertRaisesRegex(ValueError, 'Unknown perf configs'):
      qwen3_canon_benchmark.run_performance_scaling_benchmark(
          tp_size=tp_size,
          num_iters=1,
          preset='mini_qwen3',
          workloads=(other,),
          leave_one_out_workloads=(),
          configs=('canon_all_enabled',),
      )

  def test_drift_regime_diagnostics_config_filter(self):
    """`configs` / `include_deep_stack` select exactly the requested rows."""
    if jax.default_backend() == 'tpu':
      self.skipTest('Covered at full size by the TPU suite and RoPE A/B tests.')
    tp_size = 4 if len(jax.devices()) >= 4 else 1
    zero_tim = 'canon_all_enabled (Zero-TIM)'
    rows = qwen3_canon_benchmark.run_drift_regime_diagnostics(
        preset='mini_qwen3',
        batch_size=2,
        prompt_len=4,
        max_new_tokens=3,
        cache_size=16,
        tp_size=tp_size,
        configs=(zero_tim,),
        include_deep_stack=False,
    )
    self.assertLen(rows, 5)
    self.assertSetEqual({r.config_name for r in rows}, {zero_tim})
    self.assertEqual(
        [r.regime[:3] for r in rows], ['1a.', '1b.', '1c.', '2. ', '3a.']
    )
    # The labels carry the shapes that were run (B=2, T=4+3, L=2).
    self.assertEqual(
        [r.regime for r in rows],
        [
            '1a. Decode(B=1,T=1) vs Prefill(B=1,T=7) [Same B=1]',
            '1b. Decode(B=1,T=1) vs Prefill(B=2,T=7) [Rollout vs Learner]',
            '1c. Decode(B=2,T=1) vs Prefill(B=2,T=7) [Same B=2]',
            '2. Prefill(B=1,T=7) vs Prefill(B=2,T=7) [Batch Invariance]',
            '3a. Fwd vs Fwd+Bwd (L=2, 3D [B=2,T=7,D])',
        ],
    )
    for r in rows:
      self.assertEqual(r.max_abs_diff, 0.0, msg=str(r))
      self.assertEqual(r.exact_match_pct, 100.0, msg=str(r))
    with self.assertRaisesRegex(ValueError, 'Unknown drift regime configs'):
      qwen3_canon_benchmark.run_drift_regime_diagnostics(
          preset='mini_qwen3',
          batch_size=2,
          prompt_len=4,
          max_new_tokens=3,
          cache_size=16,
          tp_size=tp_size,
          configs=('canon_all_enabled',),
      )

  @parameterized.named_parameters(
      ('fullvocab', 'qwen3_0p6b_2l_fullvocab', False),
      ('aligned', 'qwen3_0p6b_2l_fullvocab_aligned', True),
  )
  def test_production_vocab_presets(self, preset: str, aligned: bool):
    """The production-vocabulary presets have the geometry the TPU tables use.

    `qwen3_0p6b_2l_fullvocab` keeps Qwen3's `V=151936` at every TP: at
    TP=2/4/8 the vocab-parallel log-softmax is admitted via the 1024-column
    neighbor halo alignment (`V / TP >= 1024`) while the fixed LM head pads its
    `V/TP` columns (`37984 -> 38144` at TP=4). `qwen3_0p6b_2l_fullvocab_aligned`
    is the 8192-column padding of it (`155648 = 38 * 4096`): tile-aligned for
    both the vocab-parallel Stage 1 (`(V / TP) % 1024 == 0`) and the LM head.
    Both are the 0.6B architecture at two layers in bf16 and are registered
    with the `--model_preset` flag.
    """
    expected_vocab = (
        qwen3_canon_benchmark.PRODUCTION_VOCAB_ALIGNED
        if aligned
        else qwen3_canon_benchmark.PRODUCTION_VOCAB
    )
    self.assertIn(preset, qwen3_canon_benchmark.MODEL_PRESETS)
    self.assertEqual(
        qwen3_canon_benchmark.PRODUCTION_VOCAB,
        qwen3_stock.ModelConfig.qwen3_0p6b().vocab_size,
    )
    self.assertEqual(
        qwen3_canon_benchmark.PRODUCTION_VOCAB,
        canonical_logsoftmax.PRODUCTION_V,
    )
    self.assertEqual(qwen3_canon_benchmark.PRODUCTION_VOCAB_ALIGNED, 155648)
    for tp_size in (1, 2, 4, 8):
      msg = f'{preset}, tp={tp_size}'
      config = qwen3_canon_benchmark.build_model_config(preset, tp_size=tp_size)
      self.assertEqual(config.vocab_size, expected_vocab, msg=msg)
      self.assertEqual(config.num_layers, 2, msg=msg)
      self.assertEqual(
          (
              config.embed_dim,
              config.hidden_dim,
              config.num_heads,
              config.num_kv_heads,
              config.head_dim,
          ),
          (1024, 3072, 16, 8, 128),
          msg=msg,
      )
      self.assertTrue(config.use_tied_embedding, msg=msg)
      self.assertEqual(config.dtype, jnp.dtype(jnp.bfloat16), msg=msg)
      self.assertEqual(config.param_dtype, jnp.dtype(jnp.bfloat16), msg=msg)
      if tp_size > 1:
        self.assertTrue(
            qwen3_canon.vocab_parallel_logsoftmax_admitted(
                config.vocab_size, tp_size
            ),
            msg=msg,
        )
    # The fixed LM head geometry at the measured TP=4.
    contract = qwen3_canon.resolve_or_build_contract(
        qwen3_canon_benchmark.build_model_config(preset, tp_size=4), 4
    )
    local_vocab = expected_vocab // 4
    self.assertEqual(contract.block_n, 256)
    if aligned:
      self.assertEqual(local_vocab, 38 * 1024)
      self.assertEqual(
          padded_matmul.padded_matmul_extents(
              1024, local_vocab, contract=contract
          ),
          (1024, 38 * 1024),
      )
    else:
      self.assertEqual(local_vocab, 37984)
      self.assertEqual(
          padded_matmul.padded_matmul_extents(
              1024, local_vocab, contract=contract
          ),
          (1024, 38144),
      )

  def test_extract_memory_profile_fields(self):
    """`_extract_memory_profile` populates every `MemoryProfile` field."""

    @jax.jit
    def f(x):
      return jnp.sum(jnp.sin(x) @ jnp.cos(x).T, axis=0)

    x = jnp.ones((64, 128), jnp.float32)
    profile = qwen3_canon_benchmark._extract_memory_profile(f, x)  # pylint: disable=protected-access
    for field in dataclasses.fields(profile):
      value = getattr(profile, field.name)
      self.assertIsInstance(value, float, msg=field.name)
      self.assertTrue(np.isfinite(value), msg=f'{field.name}: {value}')
      self.assertGreaterEqual(value, 0.0, msg=f'{field.name}: {value}')

    # (Positivity of arena / code on real programs is asserted by the TPU
    # suite test; a toy program may keep its temporaries in VMEM.)
    # A failing compile degrades to an all-zero profile instead of raising.
    @jax.jit
    def failing(x):
      del x
      raise ValueError('compile failure under test')

    zero = qwen3_canon_benchmark._extract_memory_profile(failing, x)  # pylint: disable=protected-access
    self.assertEqual(zero.temp_hbm_mb, 0.0)
    self.assertEqual(zero.arena_hbm_mb, 0.0)
    self.assertEqual(zero.code_hbm_mb, 0.0)
    self.assertEqual(zero.ba_peak_mb, 0.0)

  @parameterized.named_parameters(
      ('all_enabled', None, None, (2, 9)),
      ('all_enabled_m258', None, None, (2, 129)),
      (
          'without_use_canon_norm_matmul',
          'without',
          'use_canon_norm_matmul',
          (2, 9),
      ),
      ('only_use_fixed_order_reduce', 'only', 'use_fixed_order_reduce', (2, 9)),
      ('only_use_canon_qkv_proj', 'only', 'use_canon_qkv_proj', (2, 9)),
      ('only_use_canon_rmsnorm', 'only', 'use_canon_rmsnorm', (2, 9)),
      ('only_use_fixed_lm_head', 'only', 'use_fixed_lm_head', (2, 9)),
  )
  def test_param_grads_match_stock_tp4(
      self,
      factory: str | None,
      switch_name: str | None,
      token_shape: tuple[int, int],
  ):
    """Parameter gradients at TP=4 must match stock `Qwen3` leaf by leaf.

    Every `jax.shard_map` of the canonical model runs with `check_vma=False`
    and is differentiated from the outside, so each site has to agree with
    JAX's transpose convention (divide replicated output cotangents by the
    unmentioned axis sizes, `psum` replicated input cotangents). The forward
    Zero-TIM checks cannot see a wrong gradient scale; this test can: before
    the `_fixed_order_tp_sum_with_vjp` / `_column_parallel_local` fix the
    grad-norm ratios were `0.25x` (contract-parallel sites), `4.0x` (every
    RMSNorm gamma, the LM head's upstream) and up to `11x` (embedding) in
    exactly these configurations. The `m258` case (`B*T = 258 > 256` rows)
    additionally covers the row-chunked LM-head VJP and the un-chunked
    vocab-parallel log-softmax backward at more than one production bucket.
    """
    tp_size = 4
    cfg = _make_test_config(use_tied_embedding=False, tp_size=tp_size)
    if factory is None:
      canon_cfg = qwen3_canon.CanonKernelConfig.all_enabled()
    else:
      canon_cfg = getattr(qwen3_canon.CanonKernelConfig, factory)(switch_name)
    with _tp_mesh(tp_size):
      stock = qwen3_stock.Qwen3(cfg, rngs=nnx.Rngs(params=0))
      qwen3_canon.init_non_zero_mlp_weights(stock, seed=7)
      canon = qwen3_canon.Qwen3Canon(
          cfg, rngs=nnx.Rngs(params=0), canon_config=canon_cfg
      )
      qwen3_canon.copy_weights(stock, canon)
      tokens = jax.random.randint(
          jax.random.PRNGKey(1), token_shape, 0, cfg.vocab_size, dtype=jnp.int32
      )
      g_stock = _param_grads(stock, tokens, use_canon_logsoftmax=False)
      g_canon = _param_grads(
          canon, tokens, use_canon_logsoftmax=canon_cfg.use_canon_logsoftmax
      )

    ref = jax.tree_util.tree_leaves_with_path(g_stock)
    test = jax.tree_util.tree_leaves_with_path(g_canon)
    self.assertLen(test, len(ref))
    worst_ratio_dev = 0.0
    min_cosine = 1.0
    for (p_ref, r), (p_test, t) in zip(ref, test):
      path = jax.tree_util.keystr(p_ref)
      self.assertEqual(path, jax.tree_util.keystr(p_test))
      r = np.asarray(r, np.float32)
      t = np.asarray(t, np.float32)
      norm_ref = float(np.linalg.norm(r))
      norm_test = float(np.linalg.norm(t))
      self.assertGreater(norm_ref, 0.0, msg=path)
      ratio = norm_test / norm_ref
      cosine = float((r * t).sum() / (norm_ref * norm_test + 1e-30))
      worst_ratio_dev = max(worst_ratio_dev, abs(ratio - 1.0))
      min_cosine = min(min_cosine, cosine)
      # Canonical kernels differ from XLA's bf16 ops only at rounding level
      # (measured `|ratio - 1| <= 1e-3`, `cos >= 0.9999`); the bugs this test
      # guards against are integer factors of TP.
      self.assertAlmostEqual(
          ratio,
          1.0,
          delta=0.02,
          msg=f'{path}: grad-norm ratio canon/stock = {ratio:.4f}',
      )
      self.assertGreaterEqual(
          cosine, 0.999, msg=f'{path}: grad cosine = {cosine:.5f}'
      )
    print(
        f'[grad-check {self._testMethodName}] {len(ref)} leaves, worst'
        f' |ratio-1| = {worst_ratio_dev:.2e}, min cosine = {min_cosine:.6f}',
        flush=True,
    )

  def test_zz_embedder_encode_replicates_hidden_and_pins_f32_rounding(self):
    """`CanonEmbedder.encode` keeps `D` unsharded over TP and hard-rounds f32."""
    learner_shd = qwen3_stock.ShardingConfig.get_default_sharding(
        is_sampling=False
    )
    self.assertEqual(tuple(learner_shd.act_btd), ('fsdp', None, 'tp'))
    emb_f32 = qwen3_canon.CanonEmbedder(
        vocab_size=64,
        embed_dim=128,
        rngs=nnx.Rngs(params=0),
        shd_config=learner_shd,
        dtype=jnp.dtype(jnp.bfloat16),
        param_dtype=jnp.dtype(jnp.float32),
    )
    tokens = jnp.asarray([[1, 2, 3], [4, 5, 6]], dtype=jnp.int32)
    seen_specs = []

    def spy_shard(arr, spec):
      seen_specs.append(tuple(spec))
      return arr

    with mock.patch.object(qwen3_canon, 'shard', side_effect=spy_shard):
      out_canon = emb_f32.encode(tokens, use_canon=True)
      out_stock = emb_f32.encode(tokens, use_canon=False)

    self.assertEqual(seen_specs[0], ('fsdp', None, None))
    self.assertEqual(seen_specs[1], ('fsdp', None, 'tp'))
    self.assertEqual(out_canon.dtype, jnp.bfloat16)
    test_utils.assert_bitwise_equal(out_canon, out_stock)

    jaxpr_f32 = jax.make_jaxpr(lambda t: emb_f32.encode(t, use_canon=True))(
        tokens
    )
    self.assertTrue(
        any(eqn.primitive.name == 'reduce_precision' for eqn in jaxpr_f32.eqns)
    )
    emb_bf16 = qwen3_canon.CanonEmbedder(
        vocab_size=64,
        embed_dim=128,
        rngs=nnx.Rngs(params=0),
        shd_config=learner_shd,
        dtype=jnp.dtype(jnp.bfloat16),
        param_dtype=jnp.dtype(jnp.bfloat16),
    )
    jaxpr_bf16 = jax.make_jaxpr(lambda t: emb_bf16.encode(t, use_canon=True))(
        tokens
    )
    self.assertFalse(
        any(eqn.primitive.name == 'reduce_precision' for eqn in jaxpr_bf16.eqns)
    )

  def test_zzz_row_sharded_vocab_parallel_logsoftmax_no_fsdp_gather(self):
    """Vocab-parallel log-softmax under `('fsdp', 'tp')` avoids `[m, *]` gathers."""
    fsdp, tp_size, m, vocab = 2, 2, 64, 3000  # v_local = 1500 (halo aligned)
    dp_mesh = test_utils.cpu_mesh((fsdp, tp_size), ('fsdp', 'tp'))
    self.assertTrue(
        qwen3_canon.vocab_parallel_logsoftmax_admitted(vocab, tp_size)
    )
    rng = np.random.default_rng(123)
    logits = jnp.asarray(rng.standard_normal((m, vocab)) * 3.0, jnp.bfloat16)
    tokens = jnp.asarray(rng.integers(0, vocab, size=(m,)), jnp.int32)
    weights = jnp.asarray(rng.standard_normal((m,)), jnp.float32)
    ref_lps, ref_ls = _library_reference(
        np.asarray(logits, np.float32),
        np.asarray(tokens),
        interpret=_interpret(),
    )
    row_sharded = jax.sharding.NamedSharding(
        dp_mesh, jax.sharding.PartitionSpec('fsdp', 'tp')
    )
    tok_fn = jax.jit(
        functools.partial(
            qwen3_canon.compute_token_logprobs, use_canon_logsoftmax=True
        )
    )
    ls_fn = jax.jit(
        functools.partial(
            qwen3_canon.compute_log_softmax, use_canon_logsoftmax=True
        )
    )
    loss_fn = lambda x: jnp.sum(
        qwen3_canon.compute_token_logprobs(
            x,
            tokens,
            use_canon_logsoftmax=True,
            exact_residual_dtype=jnp.bfloat16,
        )
        * weights
    )
    with dp_mesh:
      x = jax.device_put(logits, row_sharded)
      lps = tok_fn(x, tokens)
      ls = ls_fn(x)
      grad_fn = jax.jit(jax.grad(loss_fn), out_shardings=row_sharded)
      dx = grad_fn(x)
      hlo_fwd = str(tok_fn.lower(x, tokens).compile().as_text())
      hlo_bwd = str(grad_fn.lower(x).compile().as_text())
      with mock.patch.object(qwen3_canon, '_data_axes', return_value=((), 1)):
        legacy_hlo = str(
            jax.jit(
                functools.partial(
                    qwen3_canon.compute_token_logprobs,
                    use_canon_logsoftmax=True,
                )
            )
            .lower(x, tokens)
            .compile()
            .as_text()
        )
    with _tp_mesh(tp_size):
      dx_ref = jax.jit(jax.grad(loss_fn))(logits)
    test_utils.assert_bitwise_equal(lps, ref_lps)
    test_utils.assert_bitwise_equal(ls, ref_ls)
    test_utils.assert_bitwise_equal(dx, dx_ref)
    self.assertRegex(legacy_hlo, _FSDP_ALL_GATHER_RE)
    self.assertNotRegex(hlo_fwd, _FSDP_ALL_GATHER_RE)
    self.assertNotRegex(hlo_bwd, _FSDP_ALL_GATHER_RE)

  def test_zzz_canon_rmsnorm_nd_data_axes_avoids_fsdp_gather(self):
    """`_canon_rmsnorm_nd` shards batch rows over `fsdp` for 3D and 4D inputs."""
    fsdp, tp_size = 2, 2
    dp_mesh = test_utils.cpu_mesh((fsdp, tp_size), ('fsdp', 'tp'))
    rng = np.random.default_rng(456)

    # 3D (`final_norm` / unfused layer norm): P('fsdp', None, None).
    b, t, d = 4, 8, 256
    x3 = jnp.asarray(rng.standard_normal((b, t, d)), jnp.bfloat16)
    w3 = jnp.asarray(1.0 + 0.1 * rng.standard_normal((d,)), jnp.bfloat16)
    cot3 = jnp.asarray(rng.standard_normal((b, t, d)), jnp.bfloat16)
    shd3 = jax.sharding.NamedSharding(
        dp_mesh, jax.sharding.PartitionSpec('fsdp', None, None)
    )
    raw3 = lambda x, w: qwen3_canon._canon_rmsnorm_nd(  # pylint: disable=protected-access
        x,
        w,
        norm_eps=1e-6,
        interpret=_interpret(),
        out_dtype=jnp.bfloat16,
    )
    fn3 = jax.jit(raw3)
    loss3 = lambda x, w: jnp.sum(
        fn3(x, w).astype(jnp.float32) * cot3.astype(jnp.float32)
    )
    grad3 = jax.jit(
        jax.grad(loss3, argnums=(0, 1)),
        out_shardings=(
            shd3,
            jax.sharding.NamedSharding(dp_mesh, jax.sharding.PartitionSpec()),
        ),
    )
    with dp_mesh:
      x3_shd = jax.device_put(x3, shd3)
      y3 = fn3(x3_shd, w3)
      dx3, dw3 = grad3(x3_shd, w3)
      hlo3 = str(grad3.lower(x3_shd, w3).compile().as_text())
      with mock.patch.object(qwen3_canon, '_data_axes', return_value=((), 1)):
        legacy_hlo3 = str(
            jax.jit(lambda x, w: raw3(x, w)).lower(x3_shd, w3).compile().as_text()  # pylint: disable=unnecessary-lambda
        )
    with _tp_mesh(tp_size):
      y3_ref = fn3(x3, w3)
      dx3_ref, dw3_ref = jax.jit(jax.grad(loss3, argnums=(0, 1)))(x3, w3)
    test_utils.assert_bitwise_equal(y3, y3_ref)
    test_utils.assert_bitwise_equal(dx3, dx3_ref)
    # Per-shard `dw_loc` is rounded to `bf16` before `psum` over `fsdp` (1 ULP
    # of a ~20 partial sum is 0.125).
    np.testing.assert_allclose(
        np.asarray(dw3, np.float32),
        np.asarray(dw3_ref, np.float32),
        rtol=2e-2,
        atol=0.15,
    )
    self.assertRegex(legacy_hlo3, _FSDP_ALL_GATHER_RE)
    self.assertNotRegex(hlo3, _FSDP_ALL_GATHER_RE)

    # 4D (`q_norm` / `k_norm`): P('fsdp', None, 'tp', None).
    nh, hd = 4, 128
    x4 = jnp.asarray(rng.standard_normal((b, t, nh, hd)), jnp.bfloat16)
    w4 = jnp.asarray(1.0 + 0.1 * rng.standard_normal((hd,)), jnp.bfloat16)
    cot4 = jnp.asarray(rng.standard_normal((b, t, nh, hd)), jnp.bfloat16)
    shd4 = jax.sharding.NamedSharding(
        dp_mesh, jax.sharding.PartitionSpec('fsdp', None, 'tp', None)
    )
    raw4 = lambda x, w: qwen3_canon._canon_rmsnorm_nd(  # pylint: disable=protected-access
        x,
        w,
        norm_eps=1e-6,
        interpret=_interpret(),
        out_dtype=jnp.bfloat16,
    )
    fn4 = jax.jit(raw4)
    loss4 = lambda x, w: jnp.sum(
        fn4(x, w).astype(jnp.float32) * cot4.astype(jnp.float32)
    )
    grad4 = jax.jit(
        jax.grad(loss4, argnums=(0, 1)),
        out_shardings=(
            shd4,
            jax.sharding.NamedSharding(dp_mesh, jax.sharding.PartitionSpec()),
        ),
    )
    with dp_mesh:
      x4_shd = jax.device_put(x4, shd4)
      y4 = fn4(x4_shd, w4)
      dx4, dw4 = grad4(x4_shd, w4)
      hlo4 = str(grad4.lower(x4_shd, w4).compile().as_text())
      with mock.patch.object(qwen3_canon, '_data_axes', return_value=((), 1)):
        legacy_hlo4 = str(
            jax.jit(lambda x, w: raw4(x, w)).lower(x4_shd, w4).compile().as_text()  # pylint: disable=unnecessary-lambda
        )
    with _tp_mesh(tp_size):
      y4_ref = fn4(x4, w4)
      dx4_ref, dw4_ref = jax.jit(jax.grad(loss4, argnums=(0, 1)))(x4, w4)
    test_utils.assert_bitwise_equal(y4, y4_ref)
    test_utils.assert_bitwise_equal(dx4, dx4_ref)
    np.testing.assert_allclose(
        np.asarray(dw4, np.float32),
        np.asarray(dw4_ref, np.float32),
        rtol=2e-2,
        atol=0.15,
    )
    self.assertRegex(legacy_hlo4, _FSDP_ALL_GATHER_RE)
    self.assertNotRegex(hlo4, _FSDP_ALL_GATHER_RE)

  def test_zzz_canon_qk_norm_rope_data_axes_avoids_fsdp_gather(self):
    """`canon_qk_norm_rope` shards batch over `fsdp` and heads over `tp`."""
    fsdp, tp_size = 2, 2
    dp_mesh = test_utils.cpu_mesh((fsdp, tp_size), ('fsdp', 'tp'))
    rng = np.random.default_rng(789)
    # `b_loc * t = 4` (fsdp=2) and `b * t = 8` (fsdp=1) both bucket to
    # `block_rows = 8` so CPU interpret mode runs the same tile shape.
    b, t, qh, kh, hd = 2, 4, 4, 2, 128
    q = jnp.asarray(rng.standard_normal((b, t, qh, hd)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((b, t, kh, hd)), jnp.bfloat16)
    gq = jnp.asarray(1.0 + 0.1 * rng.standard_normal((hd,)), jnp.bfloat16)
    gk = jnp.asarray(1.0 + 0.1 * rng.standard_normal((hd,)), jnp.bfloat16)
    pos = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
    cq = jnp.asarray(rng.standard_normal((b, t, qh, hd)), jnp.bfloat16)
    ck = jnp.asarray(rng.standard_normal((b, t, kh, hd)), jnp.bfloat16)
    q_shd = jax.sharding.NamedSharding(dp_mesh, P('fsdp', None, 'tp', None))
    k_shd = jax.sharding.NamedSharding(dp_mesh, P('fsdp', None, 'tp', None))
    pos_shd = jax.sharding.NamedSharding(dp_mesh, P('fsdp', None))
    rep_shd = jax.sharding.NamedSharding(dp_mesh, P())

    def raw(q_, k_, gq_, gk_, pos_):
      return qwen3_canon.canon_qk_norm_rope(
          q_,
          k_,
          gq_,
          gk_,
          pos_,
          norm_eps=1e-6,
          rope_theta=1_000_000.0,
          interpret=_interpret(),
      )

    fn = jax.jit(raw)

    def loss(q_, k_, gq_, gk_, pos_):
      qo, ko = raw(q_, k_, gq_, gk_, pos_)
      return jnp.sum(qo.astype(jnp.float32) * cq.astype(jnp.float32)) + jnp.sum(
          ko.astype(jnp.float32) * ck.astype(jnp.float32)
      )

    grad_fn = jax.jit(
        jax.grad(loss, argnums=(0, 1, 2, 3)),
        out_shardings=(q_shd, k_shd, rep_shd, rep_shd),
    )
    with dp_mesh:
      q_s = jax.device_put(q, q_shd)
      k_s = jax.device_put(k, k_shd)
      pos_s = jax.device_put(pos, pos_shd)
      qo, ko = fn(q_s, k_s, gq, gk, pos_s)
      dq, dk, dgq, dgk = grad_fn(q_s, k_s, gq, gk, pos_s)
      hlo = str(grad_fn.lower(q_s, k_s, gq, gk, pos_s).compile().as_text())
      with mock.patch.object(qwen3_canon, '_data_axes', return_value=((), 1)):
        legacy_hlo = str(
            jax.jit(lambda *a: raw(*a))  # pylint: disable=unnecessary-lambda
            .lower(q_s, k_s, gq, gk, pos_s)
            .compile()
            .as_text()
        )
    with _tp_mesh(tp_size):
      qo_ref, ko_ref = fn(q, k, gq, gk, pos)
      dq_ref, dk_ref, dgq_ref, dgk_ref = jax.jit(
          jax.grad(loss, argnums=(0, 1, 2, 3))
      )(q, k, gq, gk, pos)
    test_utils.assert_bitwise_equal(qo, qo_ref)
    test_utils.assert_bitwise_equal(ko, ko_ref)
    test_utils.assert_bitwise_equal(dq, dq_ref)
    test_utils.assert_bitwise_equal(dk, dk_ref)
    for g, g_ref in ((dgq, dgq_ref), (dgk, dgk_ref)):
      np.testing.assert_allclose(
          np.asarray(g, np.float32),
          np.asarray(g_ref, np.float32),
          rtol=2e-2,
          atol=0.15,
      )
    self.assertRegex(legacy_hlo, _FSDP_ALL_GATHER_RE)
    self.assertNotRegex(hlo, _FSDP_ALL_GATHER_RE)

  def test_zzz_virtual_tp_shards_contract_and_guards(self):
    """Effective-TP contract resolution, RING at TP=1, and misconfig guard."""

    def resolved_contract(cfg, tp_size):
      with mock.patch.object(
          qwen3_canon, '_active_tp_size_and_mesh', return_value=(tp_size, None)
      ):
        abstract = nnx.eval_shape(
            lambda: qwen3_canon.Qwen3Canon(cfg, rngs=nnx.Rngs(params=0))
        )
      return abstract.contract

    q4b = qwen3_stock.ModelConfig.qwen3_4b()
    q8b = qwen3_stock.ModelConfig.qwen3_8b()
    # Default VIRTUAL_TP_SHARDS=None keeps per-physical-TP resolution.
    self.assertEqual(resolved_contract(q4b, 1).block_k, 256)
    self.assertEqual(resolved_contract(q4b, 2).block_k, 256)
    self.assertEqual(resolved_contract(q4b, 4).block_k, 128)
    self.assertEqual(resolved_contract(q8b, 4).block_k, 256)
    self.assertEqual(resolved_contract(q8b, 8).block_k, 128)

    # With VIRTUAL_TP_SHARDS set, every dividing TP resolves the same block_k.
    with mock.patch.object(qwen3_canon, 'VIRTUAL_TP_SHARDS', 4):
      c4 = [resolved_contract(q4b, tp) for tp in (1, 2, 4)]
      self.assertEqual([c.block_k for c in c4], [128, 128, 128])
      self.assertEqual([c.name for c in c4], ['qwen4b_tp4'] * 3)
    with mock.patch.object(qwen3_canon, 'VIRTUAL_TP_SHARDS', 8):
      c8 = [resolved_contract(q8b, tp) for tp in (4, 8)]
      self.assertEqual([c.block_k for c in c8], [128, 128])
      self.assertEqual([c.name for c in c8], ['qwen8b_tp8'] * 2)

    # FORWARD_TP_SUM_MODE=RING on TP=1 chains local virtual shards cleanly.
    rng = np.random.default_rng(31)
    a2 = jnp.asarray(rng.standard_normal((8, 512)), jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((512, 128)) * 0.05, jnp.bfloat16)
    mm = lambda a, w: jnp.dot(a, w, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    ref_tp1 = qwen3_canon._contract_parallel_sum(  # pylint: disable=protected-access
        a2, w2, mm, tp_size=1, rows=8
    )
    with mock.patch.object(
        qwen3_canon, 'FORWARD_TP_SUM_MODE', fixed_order_reduce.RING
    ):
      ring_tp1 = qwen3_canon._contract_parallel_sum(  # pylint: disable=protected-access
          a2, w2, mm, tp_size=1, rows=8
      )
    test_utils.assert_bitwise_equal(ring_tp1, ref_tp1)

    # Explicit VIRTUAL_TP_SHARDS with use_fixed_order_reduce=False fails fast.
    for tp_size in (1, 4):
      cfg = _make_test_config(use_tied_embedding=False, tp_size=tp_size)
      mesh = _tp_mesh(tp_size) if tp_size > 1 else contextlib.nullcontext()
      with mesh:
        canon = qwen3_canon.Qwen3Canon(
            cfg,
            rngs=nnx.Rngs(params=0),
            canon_config=qwen3_canon.CanonKernelConfig.without(
                'use_fixed_order_reduce'
            ),
        )
        attn = canon.layers[0].attn
        mlp = canon.layers[0].mlp
        self.assertIsInstance(mlp, qwen3_canon.CanonMLP)
        assert isinstance(mlp, qwen3_canon.CanonMLP)
        o_in = jnp.zeros((1, 2, cfg.num_heads, cfg.head_dim), jnp.bfloat16)
        m_in = jnp.zeros((1, 2, cfg.embed_dim), jnp.bfloat16)
        with mock.patch.object(qwen3_canon, 'VIRTUAL_TP_SHARDS', 4):
          with self.assertRaisesRegex(
              ValueError, 'requires use_fixed_order_reduce'
          ):
            attn.o_proj(
                o_in,
                use_canon=True,
                use_fixed_order_reduce=False,
                contract=canon.contract,
                interpret=_interpret(),
            )
          with self.assertRaisesRegex(
              ValueError, 'requires use_fixed_order_reduce'
          ):
            mlp.block(m_in)

  # `zzzz`: sorts last, so absltest's round-robin shard assignment of the
  # existing cases (see the BUILD shard comments) does not move.
  def test_zzzz_fingerprint_inputs_are_host_exact_and_deterministic(self):
    """The fingerprint tests' inputs do not depend on XLA-compiled arithmetic."""
    cfg = _make_test_config(use_tied_embedding=False, tp_size=4)
    tokens = _fingerprint_tokens((2, 9), cfg.vocab_size)
    np.testing.assert_array_equal(
        np.asarray(tokens),
        np.random.RandomState(2026).randint(0, cfg.vocab_size, size=(2, 9)),
    )

    def build():
      with _tp_mesh(4):
        canon = qwen3_canon.Qwen3Canon(
            cfg,
            rngs=nnx.Rngs(params=0),
            canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
        )
        _init_fingerprint_weights(canon, seed=123)
      return canon

    first, second = build(), build()
    self.assertEqual(
        _input_digests(first, tokens), _input_digests(second, tokens)
    )
    # Every matrix is host-exact (`k * 2**e`, |k| <= L, each value exact in
    # bf16), keeps the sharding of `init_non_zero_mlp_weights`, and has a
    # fan-in scale within 2x of it; 1-D gammas are left as initialized.
    with _tp_mesh(4):
      reference = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
      )
      qwen3_canon.init_non_zero_mlp_weights(reference, seed=123)
    got = jax.tree_util.tree_leaves_with_path(nnx.state(first, nnx.Param))
    want = jax.tree_util.tree_leaves(nnx.state(reference, nnx.Param))
    self.assertLen(got, len(want))
    matrices = 0
    for (path, x), ref in zip(got, want):
      name = jax.tree_util.keystr(path)
      with self.subTest(name):
        self.assertEqual(x.dtype, ref.dtype)
        self.assertEqual(x.shape, ref.shape)
        self.assertEqual(x.sharding, ref.sharding)
        values = np.asarray(jax.device_get(x), np.float32)
        if x.ndim < 2:
          test_utils.assert_bitwise_equal(
              jax.device_get(x), jax.device_get(ref)
          )
          continue
        matrices += 1
        step = float(np.min(np.abs(values[values != 0])))
        k = values / step
        np.testing.assert_array_equal(k, np.round(k))
        self.assertLessEqual(float(np.max(np.abs(k))), _FINGERPRINT_LEVELS)
        self.assertEqual(math.log2(step), round(math.log2(step)))
        ref_std = float(np.std(np.asarray(jax.device_get(ref), np.float32)))
        self.assertGreater(ref_std, 0.0)
        self.assertBetween(float(np.std(values)) / ref_std, 0.45, 1.1)
    self.assertGreater(matrices, 0)

  # `zzzzz`: sorts after every existing case (shard assignment unchanged).
  def test_zzzzz_collective_matmul_tp_sum_is_bitwise_tp4(self):
    """`GATHER`, `SCATTER`, and `COLLECTIVE_MATMUL` produce identical bits.

    The canonical local matmul is row-invariant and the rank-ordered chain is
    elementwise, so every collective form gives the GATHER program's output bit
    for bit, and gradients are bitwise too. The operands are `exact_bf16`
    (`k / 8`): every f32 matmul accumulation is exact, which keeps
    interpret-mode dots of different row counts identical (on TPU the kernel's
    `shape_invariant_numerics` guarantees it for any data; XLA:CPU may round a
    16-row dot differently from a 64-row one), while the bf16 partials and
    their cross-rank chain still round, so a block or rank routed out of order
    changes the bits.
    """
    tp_size, m, k, n = 4, 64, 1024, 256
    cfg = _make_test_config(tp_size=tp_size)
    contract = qwen3_canon.resolve_or_build_contract(cfg, tp_size)
    rng = np.random.default_rng(29)
    a2 = test_utils.exact_bf16(rng, (m, k))
    w2 = test_utils.exact_bf16(rng, (k, n))
    cot = jnp.asarray(rng.standard_normal((m, n)), jnp.float32)
    mesh = _tp_mesh(tp_size)

    def local_mm(a, w):
      return qwen3_canon._canon_matmul_2d(  # pylint: disable=protected-access
          a,
          w,
          contract=contract,
          interpret=_interpret(),
          out_dtype=jnp.bfloat16,
      )

    def run(mode):
      def site(a, w):
        return qwen3_canon._contract_parallel_sum(  # pylint: disable=protected-access
            a,
            w,
            local_mm,
            tp_size=tp_size,
            rows=m,
            mode=mode,
        )

      def f(a, w):
        return jax.shard_map(
            site,
            mesh=mesh,
            in_specs=(P(None, 'tp'), P('tp', None)),
            out_specs=P(None, None),
            check_vma=False,
        )(a, w)

      with mesh:
        hlo = jax.jit(f).lower(a2, w2).as_text()
        out = jax.jit(f)(a2, w2)
        grads = jax.jit(
            jax.grad(
                lambda a, w: jnp.sum(f(a, w).astype(jnp.float32) * cot),
                argnums=(0, 1),
            )
        )(a2, w2)
      return out, grads, hlo

    gather, scatter = fixed_order_reduce.GATHER, fixed_order_reduce.SCATTER
    cm = qwen3_canon.COLLECTIVE_MATMUL
    ref_out, ref_grads, ref_hlo = run(gather)
    self.assertEqual(_hlo_op_count(ref_hlo, 'all_gather'), 1)
    for mode in (gather, scatter, cm):
      with self.subTest(mode=mode):
        out, grads, hlo = run(mode)
        test_utils.assert_bitwise_equal(out, ref_out)
        for g, r in zip(grads, ref_grads):
          test_utils.assert_bitwise_equal(g, r)
        if mode == scatter:
          self.assertEqual(_hlo_op_count(hlo, 'all_to_all'), 1)
        elif mode == cm:
          chunks = qwen3_canon._COLLECTIVE_MATMUL_CHUNKS  # pylint: disable=protected-access
          self.assertEqual(_hlo_op_count(hlo, 'all_to_all'), chunks)
          self.assertEqual(_hlo_op_count(hlo, 'all_gather'), chunks)
        else:
          self.assertEqual(_hlo_op_count(hlo, 'all_gather'), 1)

    # Non-divisible M (8 % (4 * 4) != 0) falls back to SCATTER, bitwise equal.
    a_small = a2[:8]
    with mesh:
      f_small_gather = jax.jit(
          jax.shard_map(
              lambda al, wl: qwen3_canon._contract_parallel_sum(  # pylint: disable=protected-access
                  al, wl, local_mm, tp_size=tp_size, rows=8, mode=gather
              ),
              mesh=mesh,
              in_specs=(P(None, 'tp'), P('tp', None)),
              out_specs=P(None, None),
              check_vma=False,
          )
      )
      f_small_cm = jax.jit(
          jax.shard_map(
              lambda al, wl: qwen3_canon._contract_parallel_sum(  # pylint: disable=protected-access
                  al, wl, local_mm, tp_size=tp_size, rows=8, mode=cm
              ),
              mesh=mesh,
              in_specs=(P(None, 'tp'), P('tp', None)),
              out_specs=P(None, None),
              check_vma=False,
          )
      )
      test_utils.assert_bitwise_equal(
          f_small_cm(a_small, w2), f_small_gather(a_small, w2)
      )

  def test_zzzzz_collective_matmul_model_is_bitwise_tp4(self):
    """`COLLECTIVE_MATMUL` keeps prefill / fwd+bwd logprobs bitwise (model)."""
    tp_size = 4
    cfg = _make_test_config(use_tied_embedding=False, tp_size=tp_size)
    with _tp_mesh(tp_size):
      canon = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
      )
      qwen3_canon.init_non_zero_mlp_weights(canon, seed=13)
      tokens = _fingerprint_tokens((2, 16), cfg.vocab_size)

      def run():
        lowered = qwen3_canon.score_sequence_prefill.lower(
            canon, tokens, use_canon_logsoftmax=True
        ).as_text()
        prefill = qwen3_canon.score_sequence_prefill(
            canon, tokens, use_canon_logsoftmax=True
        )
        lps, norm = qwen3_canon.score_sequence_fwd_bwd(
            canon, tokens, use_canon_logsoftmax=True
        )
        return (
            _hlo_op_count(lowered, 'all_to_all'),
            np.asarray(prefill),
            np.asarray(lps),
            float(norm),
        )

      results = {}
      try:
        for cm_min_m in (2048, 8):
          with mock.patch.object(
              qwen3_canon, 'FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M', cm_min_m
          ):
            jax.clear_caches()
            results[cm_min_m] = run()
      finally:
        jax.clear_caches()
    ref = results[2048]
    got = results[8]
    self.assertGreater(got[0], ref[0])
    test_utils.assert_bitwise_equal(got[1], ref[1])
    test_utils.assert_bitwise_equal(got[2], ref[2])
    self.assertEqual(got[3], ref[3])

  def test_zzzzzz_wide_matmul_tiles_is_bitwise_tp4(self):
    """`padded_matmul.matmul_tiles` never changes forward or grad bits."""
    tp_size, m, k, n = 4, 512, 4096, 1024
    cfg = _make_test_config(tp_size=tp_size)
    contract = qwen3_canon.resolve_or_build_contract(cfg, tp_size)
    rng = np.random.default_rng(31)
    a2 = test_utils.exact_bf16(rng, (m, k))
    w2 = test_utils.exact_bf16(rng, (k, n))
    cot = jnp.asarray(rng.standard_normal((m, n)), jnp.float32)
    mesh = _tp_mesh(tp_size)

    def run(mode: str):
      def local_mm(a, w):
        return qwen3_canon._canon_matmul_2d(  # pylint: disable=protected-access
            a,
            w,
            contract=contract,
            interpret=_interpret(),
            out_dtype=jnp.bfloat16,
        )

      def site(a, w):
        return qwen3_canon._contract_parallel_sum(  # pylint: disable=protected-access
            a,
            w,
            local_mm,
            tp_size=tp_size,
            rows=m,
            mode=mode,
        )

      def f(a, w):
        return jax.shard_map(
            site,
            mesh=mesh,
            in_specs=(P(None, 'tp'), P('tp', None)),
            out_specs=P(None, None),
            check_vma=False,
        )(a, w)

      with mesh:
        out = jax.jit(f)(a2, w2)
        grads = jax.jit(
            jax.grad(
                lambda a, w: jnp.sum(f(a, w).astype(jnp.float32) * cot),
                argnums=(0, 1),
            )
        )(a2, w2)
      return out, grads

    with mock.patch.object(
        qwen3_canon.padded_matmul,
        'matmul_tiles',
        return_value=(
            contract.block_m,
            contract.block_n,
            contract.block_k,
            1,
            None,
        ),
    ):
      ref_out, ref_grads = run(fixed_order_reduce.SCATTER)
    for mode in (fixed_order_reduce.SCATTER, qwen3_canon.COLLECTIVE_MATMUL):
      with self.subTest(mode=mode):
        out, grads = run(mode)
        test_utils.assert_bitwise_equal(out, ref_out)
        for g, r in zip(grads, ref_grads):
          test_utils.assert_bitwise_equal(g, r)

  # `zzzz`: sorts last so absltest shard assignment is unchanged.
  def test_zzzz_lm_head_weight_is_column_major(self):
    fn = qwen3_canon._lm_head_weight_is_column_major  # pylint: disable=protected-access
    self.assertTrue(fn('tied_embed', 128))
    self.assertTrue(fn('tied_embed', 151936))
    self.assertTrue(fn('tied_embed', 37984))
    self.assertFalse(fn('untied_lm_head', 128))
    self.assertFalse(fn('untied_lm_head', 151936))  # TP=1: 1187 * 128
    self.assertTrue(fn('untied_lm_head', 75968))  # TP=2
    self.assertTrue(fn('untied_lm_head', 37984))  # TP=4
    self.assertTrue(fn('untied_lm_head', 18992))  # TP=8
    for vocab_local in (128, 37984):
      with self.assertRaisesRegex(ValueError, 'Unrecognized LM head endpoint'):
        fn(typing.cast(typing.Any, 'tied_embedding'), vocab_local)

def _param_grads(model, tokens: jax.Array, *, use_canon_logsoftmax: bool):
  """Returns `d(-mean token logprob) / d params` for a cacheless prefill."""
  graphdef, params, other_state = nnx.split(model, nnx.Param, ...)

  def loss_fn(param_state):
    m = nnx.merge(graphdef, param_state, other_state)
    logits = _prefill_logits(m, tokens)
    lps, _ = qwen3_canon.next_token_logprobs(
        logits,
        tokens,
        use_canon_logsoftmax=use_canon_logsoftmax,
        exact_residual_dtype=model.config.dtype,
    )
    return -jnp.mean(lps)

  return jax.jit(jax.grad(loss_fn))(params)



def _left_padded_batch(
    lens: list[int], seq_len: int, vocab: int, *, seed: int = 3
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Left-padded `[B, seq_len]` tokens, positions, causal mask, and valid mask."""
  b = len(lens)
  tokens = jax.random.randint(
      jax.random.PRNGKey(seed), (b, seq_len), 1, vocab, dtype=jnp.int32
  )
  valid = jnp.arange(seq_len)[None, :] >= (seq_len - jnp.asarray(lens))[:, None]
  tokens = jnp.where(valid, tokens, 0)
  positions = sft_utils.build_positions_from_mask(valid)
  attn_mask = sft_utils.make_causal_attn_mask(valid)
  return tokens, positions, attn_mask, valid


def _ragged_inputs(
    tokens: jax.Array, lens: list[int]
) -> tuple[jax.Array, jax.Array, list[list[int]]]:
  """Packs the valid tokens of a left-padded batch into one `[1, rows]` buffer."""
  b, t = tokens.shape
  rows = [list(np.asarray(tokens[i, t - n :])) for i, n in enumerate(lens)]
  n_rows = qwen3_canon.model_contracts.round_up(
      b * t, qwen3_canon.rpa_canonical.CANONICAL_MIN_TOKEN_BUCKET
  )
  flat_tokens = np.zeros((1, n_rows), np.int32)
  flat_positions = np.zeros((1, n_rows), np.int32)
  start = 0
  for row in rows:
    flat_tokens[0, start : start + len(row)] = row
    flat_positions[0, start : start + len(row)] = np.arange(len(row))
    start += len(row)
  return jnp.asarray(flat_tokens), jnp.asarray(flat_positions), rows


def _engine_metadata(
    lens: list[int],
    *,
    kv_lens: list[int] | None = None,
    pages_per_seq: int,
    num_layers: int,
) -> qwen3_canon.paged_attention.PagedAttnMetadata:
  """The engine's metadata for `len(lens)` sequences owning `arange` pages."""
  b = len(lens)
  table = jnp.arange(b * pages_per_seq, dtype=jnp.int32).reshape(
      b, pages_per_seq
  )
  return qwen3_canon.paged_attention.PagedAttnMetadata(
      page_indices={f'layer_{i}': table for i in range(num_layers)},
      kv_lens=jnp.asarray(kv_lens if kv_lens is not None else lens, jnp.int32),
      query_lens=jnp.asarray(lens, jnp.int32),
      distribution=jnp.asarray([[0, 0, b]], jnp.int32),
  )


def _zero_paged_cache(
    cfg: qwen3_stock.ModelConfig, num_pages: int
) -> dict[str, jax.Array]:
  shape = qwen3_canon.rpa_backend.paged_cache_shape(
      num_pages,
      qwen3_canon.rpa_backend.PAGE_SIZE,
      cfg.num_kv_heads,
      cfg.head_dim,
      cfg.dtype,
  )
  return {
      f'layer_{i}': jnp.zeros(shape, cfg.dtype) for i in range(cfg.num_layers)
  }


def _shard_maps(closed_jaxpr) -> list[tuple[frozenset[str], list[tuple]]]:
  """Every `shard_map` of `closed_jaxpr`, nested ones included."""
  found = []

  def sub_jaxprs(value):
    for item in value if isinstance(value, (tuple, list)) else (value,):
      inner = getattr(item, 'jaxpr', item)  # ClosedJaxpr -> Jaxpr
      if hasattr(inner, 'eqns'):
        yield inner

  def walk(jaxpr):
    for eqn in jaxpr.eqns:
      if eqn.primitive.name == 'shard_map':
        body = getattr(eqn.params['jaxpr'], 'jaxpr', eqn.params['jaxpr'])
        found.append((
            frozenset(eqn.params['newly_manual_axes']),
            [tuple(v.aval.shape) for v in body.outvars],
        ))
      for value in eqn.params.values():
        for sub in sub_jaxprs(value):
          walk(sub)

  walk(closed_jaxpr.jaxpr)
  return found


class Qwen3CanonRaggedTest(parameterized.TestCase):
  """`_paged_call`, the learner bridge and `token_logprobs`.

  On CPU the paged attention is the pure-JAX reference backend
  (`tunix.models.paged_attention_jax`), so cross-form comparisons whose shapes
  differ (decode vs prefill) are `allclose`; same-program comparisons are
  bitwise. The kernel-level invariances are the TPU tests' job.
  """

  def _f32_config(self) -> qwen3_stock.ModelConfig:
    cfg = _make_test_config(use_tied_embedding=True)
    cfg.dtype = jnp.dtype(jnp.float32)
    cfg.param_dtype = jnp.dtype(jnp.float32)
    return cfg

  def test_learner_bridge_matches_stock_on_left_padded_batch(self):
    """The bridge scores a padded batch like stock dense attention (f32)."""
    cfg = self._f32_config()
    stock = qwen3_stock.Qwen3(cfg, rngs=nnx.Rngs(params=0))
    qwen3_canon.init_non_zero_mlp_weights(stock, seed=7)
    bridge = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        canon_config=qwen3_canon.CanonKernelConfig.all_disabled(),
        ragged_learner_bridge=True,
    )
    qwen3_canon.copy_weights(stock, bridge)
    lens = [10, 6, 3]
    tokens, positions, attn_mask, valid = _left_padded_batch(
        lens, 10, cfg.vocab_size
    )
    seg_ids = valid.astype(jnp.int32)

    stock_logits, _ = stock(tokens, positions, None, attn_mask)
    bridge_logits, cache = bridge(
        tokens, positions, None, attn_mask, segment_ids=seg_ids
    )
    self.assertIsNone(cache)
    self.assertEqual(bridge_logits.shape, stock_logits.shape)
    got = np.asarray(bridge_logits, np.float32)
    ref = np.asarray(stock_logits, np.float32)
    mask = np.asarray(valid)
    np.testing.assert_allclose(got[mask], ref[mask], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(got[~mask], 0.0)

    # Without `segment_ids` the valid tokens come from the mask's diagonal.
    diag_logits, _ = bridge(tokens, positions, None, attn_mask)
    np.testing.assert_array_equal(np.asarray(diag_logits), got)

    # `skip_lm_head` returns the final-norm output in the dense layout.
    hidden, _ = bridge(
        tokens,
        positions,
        None,
        attn_mask,
        segment_ids=seg_ids,
        skip_lm_head=True,
    )
    self.assertEqual(hidden.shape, (3, 10, cfg.embed_dim))
    np.testing.assert_array_equal(np.asarray(hidden)[~mask], 0.0)

  def test_learner_bridge_backward_is_finite_and_nonzero(self):
    """The bridge differentiates (parameter gradients flow through RPA)."""
    cfg = _make_test_config(use_tied_embedding=True)  # bf16: chunked VJP path
    bridge = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
        ragged_learner_bridge=True,
    )
    qwen3_canon.init_non_zero_mlp_weights(bridge, seed=11)
    lens = [8, 5]
    tokens, positions, attn_mask, valid = _left_padded_batch(
        lens, 8, cfg.vocab_size
    )
    graphdef, params, other = nnx.split(bridge, nnx.Param, ...)

    def loss_fn(param_state):
      m = nnx.merge(graphdef, param_state, other)
      logits, _ = m(
          tokens, positions, None, attn_mask, segment_ids=valid.astype(jnp.int32)
      )
      lps = m.token_logprobs(
          logits[:, :-1],
          tokens[:, 1:],
          jnp.full(tokens[:, 1:].shape, 0.7, jnp.float32),
      )
      return -jnp.sum(jnp.where(valid[:, 1:], lps, 0.0))

    grads = jax.jit(jax.grad(loss_fn))(params)
    norms = [float(jnp.linalg.norm(g)) for g in jax.tree.leaves(grads)]
    self.assertTrue(all(np.isfinite(norms)), norms)
    self.assertGreater(max(norms), 0.0)

  @parameterized.named_parameters(('tp1', 1), ('tp4', 4))
  def test_learner_bridge_is_the_paged_call(self, tp_size: int):
    """Bridge logits == `_paged_call` logits of the packed batch, bitwise."""
    cfg = _make_test_config(use_tied_embedding=True, tp_size=tp_size)
    mesh = _tp_mesh(tp_size) if tp_size > 1 else None
    ctx = mesh if mesh is not None else contextlib.nullcontext()
    with ctx:
      model = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=5)
    lens = [7, 4, 7]
    t = 7
    tokens, positions, attn_mask, valid = _left_padded_batch(
        lens, t, cfg.vocab_size
    )
    with ctx:
      bridge_logits, _ = model(
          tokens, positions, None, attn_mask, segment_ids=valid.astype(jnp.int32)
      )

    flat_tokens, flat_positions, rows = _ragged_inputs(tokens, lens)
    pages_per_seq = qwen3_canon.rpa_backend.cdiv(
        t, qwen3_canon.rpa_backend.PAGE_SIZE
    )
    metadata = _engine_metadata(
        lens, pages_per_seq=pages_per_seq, num_layers=cfg.num_layers
    )
    cache = _zero_paged_cache(cfg, len(lens) * pages_per_seq)
    engine_logits, new_cache = jax.jit(
        lambda tok, pos, c, md: model(
            tok, pos, cache=c, attention_mask=None, metadata=md, mesh=mesh
        )
    )(flat_tokens, flat_positions, cache, metadata)
    self.assertEqual(set(new_cache), set(cache))
    self.assertEqual(
        engine_logits.shape, (flat_tokens.shape[1], cfg.vocab_size)
    )

    bridge_np = np.asarray(bridge_logits)
    engine_np = np.asarray(engine_logits)
    start = 0
    for b, row in enumerate(rows):
      n = len(row)
      np.testing.assert_array_equal(
          engine_np[start : start + n], bridge_np[b, t - n :]
      )
      start += n

  def test_paged_call_dp_groups_match_learner_bridge_bitwise(self):
    """`fsdp=2 x tp=2` 2-group `_paged_call` == learner bridge, bitwise."""
    fsdp, tp_size = 2, 2
    cfg = _make_test_config(use_tied_embedding=True, tp_size=tp_size)
    mesh = test_utils.cpu_mesh((fsdp, tp_size), ('fsdp', 'tp'))
    with mesh:
      model = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=5)
    lens = [7, 4, 6, 2]
    t = 7
    tokens, positions, attn_mask, valid = _left_padded_batch(
        lens, t, cfg.vocab_size
    )
    with mesh:
      bridge_logits, _ = jax.jit(
          lambda tok, pos, mask, seg: model(
              tok, pos, None, mask, segment_ids=seg
          )
      )(tokens, positions, attn_mask, valid.astype(jnp.int32))

    g0_tok, g0_pos, g0_rows = _ragged_inputs(tokens[:2], lens[:2])
    g1_tok, g1_pos, g1_rows = _ragged_inputs(tokens[2:], lens[2:])
    dp_tokens = jnp.concatenate([g0_tok, g1_tok], axis=0)
    dp_positions = jnp.concatenate([g0_pos, g1_pos], axis=0)
    pages_per_seq = qwen3_canon.rpa_backend.cdiv(
        t, qwen3_canon.rpa_backend.PAGE_SIZE
    )
    table_g = jnp.arange(2 * pages_per_seq, dtype=jnp.int32).reshape(
        2, pages_per_seq
    )
    dp_table = jnp.concatenate([table_g, table_g], axis=0)
    metadata = qwen3_canon.paged_attention.PagedAttnMetadata(
        page_indices={f'layer_{i}': dp_table for i in range(cfg.num_layers)},
        kv_lens=jnp.asarray(lens, jnp.int32),
        query_lens=jnp.asarray(lens, jnp.int32),
        distribution=jnp.asarray([[0, 0, 2], [0, 0, 2]], jnp.int32),
    )
    # 2 DP groups * (2 seqs * pages_per_seq) pages total.
    cache = _zero_paged_cache(cfg, 4 * pages_per_seq)
    last_idxs = jnp.asarray(
        [
            [lens[0] - 1, lens[0] + lens[1] - 1],
            [lens[2] - 1, lens[2] + lens[3] - 1],
        ],
        jnp.int32,
    )
    engine_logits, _ = jax.jit(
        lambda tok, pos, c, md, idxs: model(
            tok,
            pos,
            cache=c,
            attention_mask=None,
            metadata=md,
            mesh=mesh,
            logits_idxs=idxs,
        )
    )(dp_tokens, dp_positions, cache, metadata, last_idxs)
    self.assertEqual(engine_logits.shape, (4, cfg.vocab_size))
    bridge_np = np.asarray(bridge_logits)
    engine_np = np.asarray(engine_logits)
    for b, row in enumerate(g0_rows + g1_rows):
      del row
      np.testing.assert_array_equal(engine_np[b], bridge_np[b, t - 1])

  def test_learner_bridge_data_parallel_is_bitwise_the_replicated_program(
      self,
  ):
    """`fsdp=2 x tp=2`: every data shard scores its own rows, bitwise."""
    fsdp, tp_size = 2, 2
    cfg = _make_test_config(use_tied_embedding=True, tp_size=tp_size)
    mesh = test_utils.cpu_mesh((fsdp, tp_size), ('fsdp', 'tp'))
    with mesh:
      model = qwen3_canon.Qwen3Canon(
          cfg,
          rngs=nnx.Rngs(params=0),
          canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
          ragged_learner_bridge=True,
      )
      qwen3_canon.init_non_zero_mlp_weights(model, seed=5)
    graphdef, params, other = nnx.split(model, nnx.Param, ...)
    lens = [7, 4, 6, 2]
    t = 7
    tokens, positions, attn_mask, valid = _left_padded_batch(
        lens, t, cfg.vocab_size
    )

    def make_loss(tokens, positions, attn_mask, valid):
      def loss_fn(param_state):
        m = nnx.merge(graphdef, param_state, other)
        logits, _ = m(
            tokens,
            positions,
            None,
            attn_mask,
            segment_ids=valid.astype(jnp.int32),
        )
        lps = m.token_logprobs(
            logits[:, :-1],
            tokens[:, 1:],
            jnp.full(tokens[:, 1:].shape, 0.7, jnp.float32),
        )
        return -jnp.sum(jnp.where(valid[:, 1:], lps, 0.0)), logits

      return loss_fn

    def run(data_parallel: bool, batch=(tokens, positions, attn_mask, valid)):
      loss_fn = make_loss(*batch)
      with mesh, mock.patch.object(
          qwen3_canon, 'LEARNER_DATA_PARALLEL', data_parallel
      ):
        jaxpr = jax.make_jaxpr(loss_fn)(params)
        if batch[0].shape[0] != len(lens):
          return jaxpr, None, None
        (_, logits), grads = jax.jit(
            jax.value_and_grad(loss_fn, has_aux=True)
        )(params)
      return jaxpr, logits, grads

    dp_jaxpr, dp_logits, dp_grads = run(True)
    rep_jaxpr, rep_logits, rep_grads = run(False)
    odd_jaxpr, _, _ = run(
        True, (tokens[:3], positions[:3], attn_mask[:3], valid[:3])
    )

    dp_maps = _shard_maps(dp_jaxpr)
    data_maps = [shapes for axes, shapes in dp_maps if axes == {'fsdp'}]
    self.assertLen(data_maps, 1, msg=dp_maps)
    self.assertIn((len(lens) // fsdp, t, cfg.vocab_size), data_maps[0])
    self.assertIn(frozenset({'tp'}), {axes for axes, _ in dp_maps})
    for jaxpr in (rep_jaxpr, odd_jaxpr):
      self.assertNotIn(
          frozenset({'fsdp'}), {axes for axes, _ in _shard_maps(jaxpr)}
      )

    test_utils.assert_bitwise_equal(dp_logits, rep_logits)
    ref = jax.tree_util.tree_leaves_with_path(rep_grads)
    test = jax.tree_util.tree_leaves_with_path(dp_grads)
    self.assertLen(test, len(ref))
    for (path, r), (_, g) in zip(ref, test):
      r = np.asarray(r, np.float32)
      g = np.asarray(g, np.float32)
      norm_ref = float(np.linalg.norm(r))
      norm_dp = float(np.linalg.norm(g))
      key = jax.tree_util.keystr(path)
      self.assertGreater(norm_ref, 0.0, msg=key)
      self.assertAlmostEqual(norm_dp / norm_ref, 1.0, delta=0.02, msg=key)
      cosine = float((r * g).sum() / (norm_ref * norm_dp + 1e-30))
      self.assertGreaterEqual(cosine, 0.999, msg=key)

  def test_tp_shard_maps_inside_the_data_parallel_map_take_its_mesh(self):
    """Inside a map manual over `fsdp` the TP helpers see the context mesh."""
    mesh = test_utils.cpu_mesh((2, 2), ('fsdp', 'tp'))
    seen = {}

    def body(x):
      seen['context'] = qwen3_canon._manual_context_mesh()  # pylint: disable=protected-access
      seen['tp'] = qwen3_canon._active_tp_size_and_mesh('tp')  # pylint: disable=protected-access
      seen['data'] = qwen3_canon._data_axes(seen['tp'][1])  # pylint: disable=protected-access
      with mock.patch.object(
          qwen3_canon.qwen3_stock, 'shard', side_effect=AssertionError
      ):
        return qwen3_canon.shard(x, ('fsdp',))

    with mesh:
      self.assertIsNone(qwen3_canon._manual_context_mesh())  # pylint: disable=protected-access
      self.assertEqual(qwen3_canon._active_tp_size_and_mesh('tp'), (2, mesh))  # pylint: disable=protected-access
      self.assertEqual(qwen3_canon._data_axes(mesh), (('fsdp',), 2))  # pylint: disable=protected-access
      jax.make_jaxpr(
          jax.shard_map(
              body,
              mesh=mesh,
              in_specs=jax.sharding.PartitionSpec('fsdp'),
              out_specs=jax.sharding.PartitionSpec('fsdp'),
              axis_names=frozenset({'fsdp'}),
              check_vma=False,
          )
      )(jnp.zeros((4, 2), jnp.float32))
    context = seen['context']
    self.assertIsInstance(context, jax.sharding.AbstractMesh)
    self.assertEqual(tuple(context.manual_axes), ('fsdp',))
    self.assertEqual(seen['tp'], (2, context))
    self.assertEqual(seen['data'], ((), 1))

  def test_paged_call_decode_matches_bridge_prefill(self):
    """Prefill + cached decode steps (the sampler) vs the bridge (the learner)."""
    cfg = self._f32_config()
    model = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        canon_config=qwen3_canon.CanonKernelConfig.all_disabled(),
        ragged_learner_bridge=True,
    )
    qwen3_canon.init_non_zero_mlp_weights(model, seed=9)
    lens = [6, 9]
    t = 9
    tokens, positions, attn_mask, valid = _left_padded_batch(
        lens, t, cfg.vocab_size
    )
    bridge_logits, _ = model(
        tokens, positions, None, attn_mask, segment_ids=valid.astype(jnp.int32)
    )
    bridge_np = np.asarray(bridge_logits)
    _, _, rows = _ragged_inputs(tokens, lens)

    n_decode = 3
    prompt_lens = [n - n_decode for n in lens]
    pages_per_seq = qwen3_canon.rpa_backend.cdiv(
        t, qwen3_canon.rpa_backend.PAGE_SIZE
    )
    cache = _zero_paged_cache(cfg, len(lens) * pages_per_seq)
    bucket = qwen3_canon.rpa_canonical.CANONICAL_MIN_TOKEN_BUCKET

    def run(cache, lens_step, kv_lens, flat_tokens, flat_positions):
      md = _engine_metadata(
          lens_step,
          kv_lens=kv_lens,
          pages_per_seq=pages_per_seq,
          num_layers=cfg.num_layers,
      )
      last = jnp.maximum(0, jnp.cumsum(md.query_lens) - 1)[None]
      return model(
          flat_tokens,
          flat_positions,
          cache=cache,
          attention_mask=None,
          metadata=md,
          mesh=None,
          logits_idxs=last,
      )

    flat_tokens = np.zeros((1, bucket), np.int32)
    flat_positions = np.zeros((1, bucket), np.int32)
    start = 0
    for row, p in zip(rows, prompt_lens):
      flat_tokens[0, start : start + p] = row[:p]
      flat_positions[0, start : start + p] = np.arange(p)
      start += p
    logits, cache = run(
        cache,
        prompt_lens,
        prompt_lens,
        jnp.asarray(flat_tokens),
        jnp.asarray(flat_positions),
    )
    sampler_logits = [np.asarray(logits)]
    for step in range(1, n_decode):
      flat_tokens = np.zeros((1, bucket), np.int32)
      flat_positions = np.zeros((1, bucket), np.int32)
      for b, (row, p) in enumerate(zip(rows, prompt_lens)):
        flat_tokens[0, b] = row[p + step - 1]
        flat_positions[0, b] = p + step - 1
      kv_lens = [p + step for p in prompt_lens]
      logits, cache = run(
          cache,
          [1] * len(lens),
          kv_lens,
          jnp.asarray(flat_tokens),
          jnp.asarray(flat_positions),
      )
      sampler_logits.append(np.asarray(logits))

    for b, (row, p) in enumerate(zip(rows, prompt_lens)):
      for step, step_logits in enumerate(sampler_logits):
        dense_pos = t - len(row) + p + step - 1
        np.testing.assert_allclose(
            step_logits[b], bridge_np[b, dense_pos], rtol=1e-4, atol=1e-4
        )

  def test_token_logprobs_is_the_canonical_scoring_at_temperature(self):
    cfg = _make_test_config(use_tied_embedding=True)
    model = qwen3_canon.Qwen3Canon(
        cfg,
        rngs=nnx.Rngs(params=0),
        canon_config=qwen3_canon.CanonKernelConfig.all_enabled(),
    )
    logits = jax.random.normal(
        jax.random.PRNGKey(2), (5, cfg.vocab_size), jnp.float32
    ).astype(jnp.bfloat16)
    tokens = jax.random.randint(
        jax.random.PRNGKey(3), (5,), 0, cfg.vocab_size, dtype=jnp.int32
    )
    temperature = jnp.asarray([0.7, 1.0, 0.7, 1.3, 0.7], jnp.float32)

    got = jax.jit(model.token_logprobs)(logits, tokens, temperature)
    scaled = logits.astype(jnp.float32) / temperature[:, None]
    want = jax.jit(model.compute_token_logprobs)(scaled, tokens)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    ref = jnp.take_along_axis(
        jax.nn.log_softmax(scaled, axis=-1), tokens[:, None], axis=-1
    )[:, 0]
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-5
    )
    got_2d = jax.jit(model.token_logprobs)(
        logits.reshape(1, 5, -1),
        tokens.reshape(1, 5),
        temperature.reshape(1, 5),
    )
    np.testing.assert_array_equal(np.asarray(got_2d)[0], np.asarray(got))

  def test_paged_call_rejects_a_mesh_the_contract_was_not_built_for(self):
    cfg = _make_test_config(use_tied_embedding=True)
    model = qwen3_canon.Qwen3Canon(cfg, rngs=nnx.Rngs(params=0))  # TP=1
    self.assertEqual(model.contract.tp_size, 1)
    mesh = _tp_mesh(4)
    with self.assertRaisesRegex(ValueError, 'built for TP=1'):
      model._check_ragged_mesh(mesh)  # pylint: disable=protected-access

  def test_cache_geometries_match_stock_qwen3(self):
    cfg = _make_test_config(use_tied_embedding=True)
    canon = qwen3_canon.Qwen3Canon(cfg, rngs=nnx.Rngs(params=0))
    stock = qwen3_stock.Qwen3(cfg, rngs=nnx.Rngs(params=0))
    self.assertEqual(canon.cache_geometries(), stock.cache_geometries())


if __name__ == '__main__':
  absltest.main()


if __name__ == '__main__':
  absltest.main()
