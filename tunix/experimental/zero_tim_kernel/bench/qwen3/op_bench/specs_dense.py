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
"""Dense per-rank op cases: RMSNorm, norm+QKV, gate/up+SwiGLU, residual add.

Every case is one Qwen3-8B TP=4 rank on a single device (hidden 4096,
intermediate 12288 / 4 = 3072, QKV (32 + 2 * 8) * 128 / 4 = 1536 columns).
The `zero_tim` impl is the exact call the canonical model
(`qwen3_model_canon`) makes per rank, including its `canonical_vjp` coat so
fwd+bwd times the training backward; `xla` is the stock `tunix.models.qwen3`
math (XLA free to fuse); `tokamax_xla` is the Tokamax XLA implementation
(Tokamax has no TPU kernel for these ops); `zero_tim_unfused` is the P1
Zero-TIM chain without the prologue / epilogue fusion so the fusion gain
inside Zero-TIM is visible; `zero_tim_plainvjp` (RMSNorm only) is a what-if
row pricing a stock-XLA pullback for the Pallas norm.

The RMSNorm pullback of the canonical coats (`canonical_vjp.rmsnorm`,
`fused_norm_matmul`, `fused_gate_up_swiglu(gamma=...)`) differentiates
`pallas_rmsnorm.canonical_rmsnorm`; its Python-unrolled `BF`-block sum
transposes into per-block f32 slice fusions that cost ~9x the stock RMSNorm
VJP on TPU and dominate the fwd+bwd of every norm-carrying op here.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import tokamax
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import fixed_order_reduce
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel import pallas_swiglu
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib

DECODE_MS = op_bench_lib.M_DECODE
TRAIN_MS = op_bench_lib.M_PREFILL
RESIDUAL_MS = (32, 4096)
NORM_EPS = op_bench_lib.NORM_EPS


@dataclasses.dataclass(frozen=True)
class Dims:
  """Per-rank dense dims (`hidden` is replicated, the rest are TP-sharded)."""

  hidden: int
  ffn_local: int
  q_local: int
  kv_local: int


def qwen3_8b_tp4_dims() -> Dims:
  c = op_bench_lib.CONTRACT
  return Dims(
      hidden=c.hidden_size,
      ffn_local=c.intermediate_size // c.tp_size,
      q_local=c.num_attention_heads * c.head_dim // c.tp_size,
      kv_local=c.num_kv_heads * c.head_dim // c.tp_size,
  )


# Tiny dims for the CPU interpret-mode smoke test (tile-aligned with the
# Qwen3-8B contract: hidden % block_k == 0 and % BF == 0).
TINY_DIMS = Dims(hidden=512, ffn_local=256, q_local=256, kv_local=128)


def _contract() -> model_contracts.ModelContract:
  return op_bench_lib.CONTRACT


def _interpret() -> bool:
  return jax.default_backend() != 'tpu'


def _label(m: int) -> str:
  return f'decode_m{m}' if m < min(TRAIN_MS) else f'train_m{m}'


def _bf16_normal(key: jax.Array, shape, scale: float = 1.0) -> jax.Array:
  return op_bench_lib.random_bf16(key, shape, scale)


def _gamma(key: jax.Array, d: int) -> jax.Array:
  return (1.0 + 0.1 * jax.random.normal(key, (d,), jnp.float32)).astype(
      jnp.bfloat16
  )


def _weight(key: jax.Array, k: int, n: int) -> jax.Array:
  return _bf16_normal(key, (k, n), scale=k**-0.5)


# ---------------------------------------------------------------- RMSNorm


def zero_tim_rmsnorm(x: jax.Array, gamma: jax.Array) -> jax.Array:
  """`CanonRMSNorm(use_canon=True)` per rank: Pallas primal, replica VJP."""
  forward = functools.partial(
      pallas_rmsnorm.rmsnorm,
      epsilon=NORM_EPS,
      interpret=_interpret(),
      shape_invariant_numerics=True,
  )
  return canonical_vjp.rmsnorm(x, gamma, epsilon=NORM_EPS, forward=forward)


def xla_rmsnorm(x: jax.Array, gamma: jax.Array) -> jax.Array:
  """Stock `tunix.models.qwen3.model.RMSNorm` arithmetic (f32, cast bf16)."""
  x_f32 = x.astype(jnp.float32)
  rms = jnp.sqrt(jnp.mean(x_f32**2, axis=-1, keepdims=True) + NORM_EPS)
  return (gamma.astype(jnp.float32) * (x_f32 / rms)).astype(x.dtype)


def zero_tim_plainvjp_rmsnorm(x: jax.Array, gamma: jax.Array) -> jax.Array:
  """What-if (not the shipped coat): Pallas primal, stock-XLA RMSNorm VJP.

  `canonical_vjp.rmsnorm` differentiates `canonical_rmsnorm`, whose
  Python-unrolled `BF`-block sum transposes into one pad + add per block.
  Gradients carry no bitwise contract (cf. `CANON_MATMUL_VJP_PLAIN`), so this
  row prices replacing that pullback with the transpose of the stock norm.

  Args:
    x: `[M, F]` bf16 rows.
    gamma: `[F]` bf16 RMSNorm weight.

  Returns:
    The Pallas RMSNorm of `x` (bitwise `zero_tim_rmsnorm`'s forward).
  """

  @jax.custom_vjp
  def op(a, w):
    return pallas_rmsnorm.rmsnorm(
        a, w, epsilon=NORM_EPS, interpret=_interpret()
    )

  def fwd(a, w):
    return op(a, w), (a, w)

  def bwd(residual, cotangent):
    _, pullback = jax.vjp(xla_rmsnorm, *residual)
    return pullback(cotangent)

  op.defvjp(fwd, bwd)
  return op(x, gamma)


def tokamax_xla_rmsnorm(x: jax.Array, gamma: jax.Array) -> jax.Array:
  return tokamax.layer_norm(
      x,
      gamma,
      None,
      epsilon=NORM_EPS,
      subtract_mean=False,
      implementation='xla',
  )


# ------------------------------------------------------------ norm + QKV


def zero_tim_norm_qkv(x, gamma, wq, wk, wv):
  """`CanonAttention._qkv_proj(norm_weight=...)` per rank (one Pallas call)."""
  out = canonical_vjp.fused_norm_matmul(
      x,
      gamma,
      (wq, wk, wv),
      norm_eps=NORM_EPS,
      contract=_contract(),
      interpret=_interpret(),
      out_dtype=jnp.bfloat16,
  )
  nq, nk = int(wq.shape[1]), int(wk.shape[1])
  return tuple(jnp.split(out, [nq, nq + nk], axis=1))


def zero_tim_unfused_norm_qkv(x, gamma, wq, wk, wv):
  """P1 chain: Pallas RMSNorm, then the fused-QKV Pallas matmul."""
  h = zero_tim_rmsnorm(x, gamma)
  out = canonical_vjp.fused_matmul(
      h,
      (wq, wk, wv),
      contract=_contract(),
      interpret=_interpret(),
      out_dtype=jnp.bfloat16,
  )
  nq, nk = int(wq.shape[1]), int(wk.shape[1])
  return tuple(jnp.split(out, [nq, nq + nk], axis=1))


def xla_norm_qkv(x, gamma, wq, wk, wv):
  """Stock: RMSNorm then the three q/k/v projections (XLA fuses freely)."""
  h = xla_rmsnorm(x, gamma)
  return (h @ wq, h @ wk, h @ wv)


# ------------------------------------------------------ gate/up + SwiGLU


def _zero_tim_gate_up_swiglu(x, gamma, wg, wu):
  return canonical_vjp.fused_gate_up_swiglu(
      x,
      wg,
      wu,
      gamma=gamma,
      norm_eps=NORM_EPS,
      contract=_contract(),
      interpret=_interpret(),
      out_dtype=jnp.bfloat16,
  )


def _zero_tim_unfused_gate_up_swiglu(x, gamma, wg, wu):
  """P1 chain: fused `[W_gate | W_up]` (norm-)matmul, then Pallas SwiGLU."""
  if gamma is None:
    gu = canonical_vjp.fused_matmul(
        x,
        (wg, wu),
        contract=_contract(),
        interpret=_interpret(),
        out_dtype=jnp.bfloat16,
    )
  else:
    gu = canonical_vjp.fused_norm_matmul(
        x,
        gamma,
        (wg, wu),
        norm_eps=NORM_EPS,
        contract=_contract(),
        interpret=_interpret(),
        out_dtype=jnp.bfloat16,
    )
  gate, up = jnp.split(gu, [int(wg.shape[1])], axis=1)
  forward = functools.partial(
      pallas_swiglu.swiglu,
      interpret=_interpret(),
      shape_invariant_numerics=True,
  )
  return canonical_vjp.swiglu(gate, up, forward=forward)


def _xla_gate_up_swiglu(x, gamma, wg, wu):
  """Stock `MLP`: `silu(gate_proj(h)) * up_proj(h)` in bf16."""
  h = x if gamma is None else xla_rmsnorm(x, gamma)
  return jax.nn.silu(h @ wg) * (h @ wu)


def _tokamax_xla_gate_up_swiglu(x, gamma, wg, wu):
  h = x if gamma is None else xla_rmsnorm(x, gamma)
  return tokamax.gated_linear_unit(
      h, (wg, wu), activation=jax.nn.silu, implementation='xla'
  )


def _without_gamma(fn):
  return lambda x, wg, wu: fn(x, None, wg, wu)


# ------------------------------------------------------------ residual add


def zero_tim_residual_add(a: jax.Array, b: jax.Array) -> jax.Array:
  """`_residual_add(hard=True)`: bf16 add with pinned RNE rounding."""
  return fixed_order_reduce.hard_bf16_add(a, b)


def xla_residual_add(a: jax.Array, b: jax.Array) -> jax.Array:
  return a + b


# ------------------------------------------------- float64 references


def _ref_rmsnorm(x, gamma) -> np.ndarray:
  x = np.asarray(x, np.float64)
  inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + NORM_EPS)
  return x * inv * np.asarray(gamma, np.float64)[None, :]


def _ref_norm_qkv(x, gamma, wq, wk, wv):
  h = _ref_rmsnorm(x, gamma)
  return tuple(h @ np.asarray(w, np.float64) for w in (wq, wk, wv))


def _ref_swiglu(h, wg, wu) -> np.ndarray:
  g = h @ np.asarray(wg, np.float64)
  u = h @ np.asarray(wu, np.float64)
  return g / (1.0 + np.exp(-g)) * u


def _ref_gate_up_swiglu(x, wg, wu):
  return _ref_swiglu(np.asarray(x, np.float64), wg, wu)


def _ref_norm_gate_up_swiglu(x, gamma, wg, wu):
  return _ref_swiglu(_ref_rmsnorm(x, gamma), wg, wu)


def _ref_residual_add(a, b):
  return np.asarray(a, np.float64) + np.asarray(b, np.float64)


# Host float64 matmuls get slow past this many rows; skip the reference there.
REFERENCE_MAX_M = 4096


def _maybe_ref(m: int, ref):
  return ref if m <= REFERENCE_MAX_M else None


# ------------------------------------------------------------ invariance


def _row_invariance(make_args, m: int, row_argnums: tuple[int, ...]):
  """`batch_rows`: rows `[:s]` of the M-row run == the s-row run, bitwise."""
  sizes = tuple(s for s in (1, 8) if s < m)
  if not sizes:
    return None

  def check(fn, key):
    args = make_args(key)
    return {
        'batch_rows': op_bench_lib.rows_invariant(fn, args, row_argnums, sizes)
    }

  return check


# ------------------------------------------------------------------ cases


def _rmsnorm_case(m: int, d: Dims) -> op_bench_lib.OpCase:
  def make_args(key):
    kx, kg = jax.random.split(key)
    return (_bf16_normal(kx, (m, d.hidden)), _gamma(kg, d.hidden))

  return op_bench_lib.OpCase(
      op='rmsnorm',
      label=_label(m),
      make_args=make_args,
      impls=(
          op_bench_lib.Impl('zero_tim', zero_tim_rmsnorm),
          op_bench_lib.Impl('zero_tim_plainvjp', zero_tim_plainvjp_rmsnorm),
          op_bench_lib.Impl('xla', xla_rmsnorm),
          op_bench_lib.Impl('tokamax_xla', tokamax_xla_rmsnorm),
      ),
      grad_argnums=(0, 1),
      invariance=_row_invariance(make_args, m, (0,)),
      reference=_ref_rmsnorm,
      note=(
          'zero_tim bwd = jax.vjp of canonical_rmsnorm (canonical_vjp.rmsnorm,'
          ' as CanonRMSNorm uses it): the 32 unrolled BF=128 block sums'
          ' transpose into multi-output fusions over f32 [M,1,128]'
          ' (1,128)-tiled block slices + a bf16 [M,32,128] reassembly + an f32'
          ' relayout copy, which dominate f+b. zero_tim_plainvjp = what-if (not'
          ' shipped): the same Pallas forward (identical fwd program) + the'
          ' stock XLA RMSNorm VJP. Tokamax has no TPU norm kernel (xla impl'
          ' only).'
      ),
  )


def _norm_qkv_case(m: int, d: Dims) -> op_bench_lib.OpCase:
  def make_args(key):
    kx, kg, kq, kk, kv = jax.random.split(key, 5)
    return (
        _bf16_normal(kx, (m, d.hidden)),
        _gamma(kg, d.hidden),
        _weight(kq, d.hidden, d.q_local),
        _weight(kk, d.hidden, d.kv_local),
        _weight(kv, d.hidden, d.kv_local),
    )

  return op_bench_lib.OpCase(
      op='norm_qkv',
      label=_label(m),
      make_args=make_args,
      impls=(
          op_bench_lib.Impl('zero_tim', zero_tim_norm_qkv),
          op_bench_lib.Impl('zero_tim_unfused', zero_tim_unfused_norm_qkv),
          op_bench_lib.Impl('xla', xla_norm_qkv),
      ),
      grad_argnums=(0, 1, 2, 3, 4),
      invariance=_row_invariance(make_args, m, (0,)),
      reference=_maybe_ref(m, _ref_norm_qkv),
      note=(
          'zero_tim = fused_norm_matmul (norm prologue in the QKV kernel);'
          ' zero_tim_unfused = Pallas RMSNorm -> fused_matmul; xla = stock'
          ' RMSNorm + 3 dots. zero_tim bwd = canonical_rmsnorm pullback +'
          ' plain-dot pullback.'
      ),
  )


def _gate_up_swiglu_case(m: int, d: Dims, *, norm: bool) -> op_bench_lib.OpCase:
  """`gate_up_swiglu` (input already normed) or `norm_gate_up_swiglu`."""

  def make_args(key):
    kx, kg, kwg, kwu = jax.random.split(key, 4)
    # Unit-RMS rows: the MLP input (post-norm) or the residual stream (norm).
    x = _bf16_normal(kx, (m, d.hidden))
    wg = _weight(kwg, d.hidden, d.ffn_local)
    wu = _weight(kwu, d.hidden, d.ffn_local)
    if norm:
      return (x, _gamma(kg, d.hidden), wg, wu)
    return (x, wg, wu)

  fns = {
      'zero_tim': _zero_tim_gate_up_swiglu,
      'zero_tim_unfused': _zero_tim_unfused_gate_up_swiglu,
      'xla': _xla_gate_up_swiglu,
      'tokamax_xla': _tokamax_xla_gate_up_swiglu,
  }
  if not norm:
    fns = {k: _without_gamma(f) for k, f in fns.items()}
  return op_bench_lib.OpCase(
      op='norm_gate_up_swiglu' if norm else 'gate_up_swiglu',
      label=_label(m),
      make_args=make_args,
      impls=tuple(op_bench_lib.Impl(k, f) for k, f in fns.items()),
      grad_argnums=(0, 1, 2, 3) if norm else (0, 1, 2),
      invariance=_row_invariance(make_args, m, (0,)),
      reference=_maybe_ref(
          m, _ref_norm_gate_up_swiglu if norm else _ref_gate_up_swiglu
      ),
      note=(
          'zero_tim = fused_gate_up_swiglu (optimize_remat=True);'
          ' zero_tim_unfused = P1 fused_(norm_)matmul -> pallas_swiglu'
          ' (concatenates [Wg|Wu] per call); bwd of both = plain-dot pullbacks.'
          ' xla = stock MLP (bf16 silu); tokamax_xla = gated_linear_unit xla'
          ' impl (f32 silu; Tokamax has no TPU GLU kernel).'
      ),
  )


def _residual_add_case(m: int, d: Dims) -> op_bench_lib.OpCase:
  def make_args(key):
    ka, kb = jax.random.split(key)
    return (
        _bf16_normal(ka, (m, d.hidden)),
        _bf16_normal(kb, (m, d.hidden)),
    )

  return op_bench_lib.OpCase(
      op='residual_add',
      label=_label(m),
      make_args=make_args,
      impls=(
          op_bench_lib.Impl('zero_tim', zero_tim_residual_add),
          op_bench_lib.Impl('xla', xla_residual_add),
      ),
      grad_argnums=(0, 1),
      reference=_ref_residual_add,
      note='zero_tim = fixed_order_reduce.hard_bf16_add (reduce_precision).',
  )


def cases(
    *,
    ms: Sequence[int] = DECODE_MS + TRAIN_MS,
    residual_ms: Sequence[int] = RESIDUAL_MS,
    dims: Dims | None = None,
) -> list[op_bench_lib.OpCase]:
  """All dense cases at every `M` in `ms` (residual add at `residual_ms`)."""
  d = qwen3_8b_tp4_dims() if dims is None else dims
  out = []
  for m in ms:
    out.append(_rmsnorm_case(m, d))
    out.append(_norm_qkv_case(m, d))
    out.append(_gate_up_swiglu_case(m, d, norm=False))
    out.append(_gate_up_swiglu_case(m, d, norm=True))
  for m in residual_ms:
    out.append(_residual_add_case(m, d))
  return out
