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
"""Fused `q_norm / k_norm + RoPE` Pallas kernel (one launch per layer).

The XLA form of the attention prologue (`pallas_rmsnorm` on q and on k, then
an element-wise RoPE program) needs three guards to be one program across
decode (`T=1`) and prefill (`T=L`): sequence padding to 64 rows, four
`optimization_barrier`s around the products, and `reduce_precision` rounding
points that survive `--xla_allow_excess_precision`. Inside one Pallas kernel
the rounding points are explicit VMEM stores and every token is a row of the
same fixed `(block_rows, 128)` tile program, so the rotation body needs none of
the three guards; `rope_tables` still pads `positions` to 64 rows
(`TABLE_PAD_ROWS`) because TPU v5p `sin` / `cos` lowering otherwise drifts
between decode and prefill (measured necessary).

Layout: q / k enter as `[R, heads * head_dim]` (rows = tokens, the free
reshape of `[B, T, heads, head_dim]`) and the RoPE tables as `[R, head_dim]`
in the activation dtype (`cos_full = [cos, cos]`, `sin_signed = [-sin, sin]`,
see `rope_tables`; upcast to f32 in VMEM). Per head the kernel runs
`pallas_rmsnorm.canonical_rmsnorm`
(bf16 output, the same rounding point as the standalone q/k norm), upcasts,
and rotates with a half swap (`pltpu.roll` by `head_dim / 2`):

    out = bf16(x * cos_full + roll(x, head_dim / 2) * sin_signed)

which is `x1 cos - x2 sin`, `x2 cos + x1 sin` per half.
"""

from __future__ import annotations

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm

HEAD_DIM = 128
TABLE_PAD_ROWS = 64
MAX_BLOCK_ROWS = 256


def rope_tables(
    positions: jax.Array,
    *,
    head_dim: int = HEAD_DIM,
    rope_theta: float = 1_000_000.0,
    table_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array]:
  """`(cos_full, sin_signed)` `[R, head_dim]` tables for flattened positions.

  `sin` / `cos` are stored in `table_dtype` (the activation dtype, like the
  XLA RoPE's round trip; the kernel upcasts them to f32), and `positions` is
  padded to a multiple of `TABLE_PAD_ROWS = 64` rows before evaluating `sin` /
  `cos`. Measured necessary on TPU v5p: without this 64-row padding, XLA's VPU
  lowering of `sin` / `cos` differs between `T=1` decode and `T=256` prefill
  (`124 / 128` decode logprobs drift in full-vocab TPU acceptance;
  `max |diff| = 3.11e-2`, `3.1%` bitwise-exact in production-vocab regime 1a).
  Every layer calls this with the same positions, so XLA computes the tables
  once.

  Args:
    positions: Token positions of any shape (flattened row-major to `R`).
    head_dim: Head dimension (even).
    rope_theta: RoPE base frequency.
    table_dtype: Rounding dtype of `sin` / `cos` (bf16 or f32).

  Returns:
    `(cos_full, sin_signed)`, each `[R, head_dim]` in `table_dtype`.
  """
  if head_dim % 2:
    raise ValueError(f"head_dim must be even, got {head_dim}")
  pos = positions.reshape(-1).astype(jnp.float32)
  r = int(pos.shape[0])
  rp = model_contracts.round_up(max(r, 1), TABLE_PAD_ROWS)
  if rp != r:
    pos = jnp.pad(pos, (0, rp - r))
  half = head_dim // 2
  fraction = 2 * jnp.arange(0, half, dtype=jnp.float32) / head_dim
  timescale = jnp.float32(rope_theta) ** fraction
  angle = pos[:, None] / timescale[None, :]

  dtype = jnp.dtype(table_dtype)
  if dtype not in (jnp.bfloat16, jnp.float32):
    raise ValueError(f"table_dtype must be bf16 or f32, got {dtype}")
  # The kernel upcasts the tables to f32; a bf16 table holds the same values
  # as the bf16-rounded f32 one at half the HBM and DMA bytes.
  sin = jnp.sin(angle).astype(dtype)
  cos = jnp.cos(angle).astype(dtype)
  cos_full = jnp.concatenate([cos, cos], axis=-1)[:r]
  sin_signed = jnp.concatenate([-sin, sin], axis=-1)[:r]
  return cos_full, sin_signed


def reference_norm_rope(
    x: jax.Array,
    gamma: jax.Array,
    cos_full: jax.Array,
    sin_signed: jax.Array,
    *,
    epsilon: float,
) -> jax.Array:
  """Pure-JAX replica of the kernel arithmetic for one `[R, heads * 128]`."""
  r, width = map(int, x.shape)
  heads = width // HEAD_DIM
  x3 = x.reshape(r * heads, HEAD_DIM)
  normed = pallas_rmsnorm.canonical_rmsnorm(
      x3, gamma, epsilon=epsilon, out_dtype=jnp.bfloat16
  ).astype(jnp.float32)
  normed = normed.reshape(r, heads, HEAD_DIM)
  rotated = jnp.roll(normed, HEAD_DIM // 2, axis=-1)
  cos = cos_full.astype(jnp.float32)[:, None, :]
  sin = sin_signed.astype(jnp.float32)[:, None, :]
  out = normed * cos + rotated * sin
  return out.astype(jnp.bfloat16).reshape(r, width)


def reference_qk_norm_rope(
    q: jax.Array,
    k: jax.Array,
    q_gamma: jax.Array,
    k_gamma: jax.Array,
    cos_full: jax.Array,
    sin_signed: jax.Array,
    *,
    epsilon: float,
) -> tuple[jax.Array, jax.Array]:
  """Pure-JAX replica of the kernel arithmetic (the VJP oracle)."""
  return (
      reference_norm_rope(q, q_gamma, cos_full, sin_signed, epsilon=epsilon),
      reference_norm_rope(k, k_gamma, cos_full, sin_signed, epsilon=epsilon),
  )


def _validate(
    q: jax.Array,
    k: jax.Array,
    q_gamma: jax.Array,
    k_gamma: jax.Array,
    cos_full: jax.Array,
    sin_signed: jax.Array,
) -> tuple[int, int, int]:
  """Checks the operand contract; returns `(rows, q_heads, k_heads)`."""
  for name, x in (("q", q), ("k", k)):
    if x.ndim != 2 or x.dtype != jnp.bfloat16 or int(x.shape[1]) % HEAD_DIM:
      raise ValueError(
          f"{name} must be bf16 [R, heads * {HEAD_DIM}], got"
          f" {x.shape}/{x.dtype}"
      )
  r = int(q.shape[0])
  if int(k.shape[0]) != r or r <= 0:
    raise ValueError(f"q / k rows differ or are empty: {q.shape}, {k.shape}")
  for name, g in (("q_gamma", q_gamma), ("k_gamma", k_gamma)):
    if g.shape != (HEAD_DIM,) or g.dtype != jnp.bfloat16:
      raise ValueError(f"{name} must be bf16 [{HEAD_DIM}], got {g.shape}")
  for name, t in (("cos_full", cos_full), ("sin_signed", sin_signed)):
    if t.shape != (r, HEAD_DIM) or t.dtype not in (jnp.bfloat16, jnp.float32):
      raise ValueError(
          f"{name} must be bf16 / f32 [{r}, {HEAD_DIM}], got"
          f" {t.shape}/{t.dtype}"
      )
  return r, int(q.shape[1]) // HEAD_DIM, int(k.shape[1]) // HEAD_DIM


def _roll_half(x: jax.Array, interpret: bool) -> jax.Array:
  """Swaps the two 64-lane halves of a `[rows, 128]` f32 tile."""
  if interpret:
    return jnp.roll(x, HEAD_DIM // 2, axis=1)
  return pltpu.roll(x, HEAD_DIM // 2, 1)


def qk_norm_rope(
    q: jax.Array,
    k: jax.Array,
    q_gamma: jax.Array,
    k_gamma: jax.Array,
    cos_full: jax.Array,
    sin_signed: jax.Array,
    *,
    epsilon: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """RMSNorm + RoPE of q and k in one Pallas launch (forward only).

  Args:
    q: `[R, QH * 128]` bf16 raw query projections.
    k: `[R, KH * 128]` bf16 raw key projections.
    q_gamma: `[128]` bf16 `q_norm` weight.
    k_gamma: `[128]` bf16 `k_norm` weight.
    cos_full: `[R, 128]` bf16 / f32 table (`rope_tables`).
    sin_signed: `[R, 128]` bf16 / f32 table (`rope_tables`).
    epsilon: RMSNorm epsilon.
    interpret: Pallas interpret mode.

  Returns:
    The normalized, rotated `(q, k)`, bf16, same shapes as the inputs.
  """
  r, qh, kh = _validate(q, k, q_gamma, k_gamma, cos_full, sin_signed)
  rp, block_rows = pallas_matmul.adaptive_row_bucket(r, MAX_BLOCK_ROWS)
  if rp != r:
    pad = ((0, rp - r), (0, 0))
    q, k = jnp.pad(q, pad), jnp.pad(k, pad)
    cos_full, sin_signed = jnp.pad(cos_full, pad), jnp.pad(sin_signed, pad)

  def _kernel(q_ref, k_ref, gq_ref, gk_ref, cos_ref, sin_ref, qo_ref, ko_ref):
    cos = cos_ref[...].astype(jnp.float32)
    sin = sin_ref[...].astype(jnp.float32)
    for x_ref, g_ref, o_ref, heads in (
        (q_ref, gq_ref, qo_ref, qh),
        (k_ref, gk_ref, ko_ref, kh),
    ):
      gamma = g_ref[...]
      for h in range(heads):
        cols = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
        normed = pallas_rmsnorm.canonical_rmsnorm(
            x_ref[:, cols], gamma, epsilon=epsilon, out_dtype=jnp.bfloat16
        ).astype(jnp.float32)
        rotated = _roll_half(normed, interpret)
        o_ref[:, cols] = (normed * cos + rotated * sin).astype(o_ref.dtype)

  row = lambda i: (i, 0)
  vec = lambda i: (0,)
  q_out, k_out = pl.pallas_call(
      _kernel,
      out_shape=(
          jax.ShapeDtypeStruct((rp, qh * HEAD_DIM), jnp.bfloat16),
          jax.ShapeDtypeStruct((rp, kh * HEAD_DIM), jnp.bfloat16),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_rows, qh * HEAD_DIM), row),
              pl.BlockSpec((block_rows, kh * HEAD_DIM), row),
              pl.BlockSpec((HEAD_DIM,), vec),
              pl.BlockSpec((HEAD_DIM,), vec),
              pl.BlockSpec((block_rows, HEAD_DIM), row),
              pl.BlockSpec((block_rows, HEAD_DIM), row),
          ],
          out_specs=[
              pl.BlockSpec((block_rows, qh * HEAD_DIM), row),
              pl.BlockSpec((block_rows, kh * HEAD_DIM), row),
          ],
          grid=(rp // block_rows,),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          allow_input_fusion=(False,) * 6,
          shape_invariant_numerics=True,
      ),
      interpret=interpret,
      name=f"canon_qk_norm_rope_br{block_rows}_qh{qh}_kh{kh}",
  )(q, k, q_gamma, k_gamma, cos_full, sin_signed)
  if rp != r:
    q_out, k_out = q_out[:r], k_out[:r]
  return q_out, k_out


def qk_norm_rope_bwd(
    q: jax.Array,
    k: jax.Array,
    q_gamma: jax.Array,
    k_gamma: jax.Array,
    cos_full: jax.Array,
    sin_signed: jax.Array,
    cot_q: jax.Array,
    cot_k: jax.Array,
    *,
    epsilon: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Backward of `qk_norm_rope` in one Pallas launch (`(dq, dk, dgq, dgk)`).

  Row-local like the forward, so nothing but the bf16 operands and the bf16
  cotangents is read and nothing but the bf16 input cotangents and one
  `[128]` f32 gamma partial per row block is written: no f32 `[R, heads *
  128]` intermediate reaches HBM (the pure-JAX replica's pullback keeps
  several). Per row and head, with `n = x * rsqrt(mean(x^2) + eps)` and the
  forward's `y = n * gamma`, `out = y * cos + swap(y) * sin`:

      dy = ct * cos + swap(ct * sin)        (swap is its own inverse)
      dgamma += sum_rows(dy * n)
      dn = dy * gamma
      dx = inv * (dn - n * mean(dn * n))

  The bf16 round trips of `y` and `out` are straight-through, as in JAX's
  VJP of `astype`. Gradients have no bitwise contract; `qk_norm_rope_test`
  checks this against the replica's pullback.

  Args:
    q: `[R, QH * 128]` bf16 raw query projections (the forward's input).
    k: `[R, KH * 128]` bf16 raw key projections.
    q_gamma: `[128]` bf16 `q_norm` weight.
    k_gamma: `[128]` bf16 `k_norm` weight.
    cos_full: `[R, 128]` table (`rope_tables`).
    sin_signed: `[R, 128]` table (`rope_tables`).
    cot_q: `[R, QH * 128]` bf16 cotangent of the rotated queries.
    cot_k: `[R, KH * 128]` bf16 cotangent of the rotated keys.
    epsilon: RMSNorm epsilon.
    interpret: Pallas interpret mode.

  Returns:
    `(dq, dk, dgq, dgk)` with the dtypes and shapes of `(q, k, q_gamma,
    k_gamma)`.
  """
  r, qh, kh = _validate(q, k, q_gamma, k_gamma, cos_full, sin_signed)
  for name, ct, ref in (("cot_q", cot_q, q), ("cot_k", cot_k, k)):
    if ct.shape != ref.shape or ct.dtype != jnp.bfloat16:
      raise ValueError(
          f"{name} must be bf16 {ref.shape}, got {ct.shape}/{ct.dtype}"
      )
  rp, block_rows = pallas_matmul.adaptive_row_bucket(r, MAX_BLOCK_ROWS)
  if rp != r:
    pad = ((0, rp - r), (0, 0))
    q, k, cot_q, cot_k = (jnp.pad(a, pad) for a in (q, k, cot_q, cot_k))
    cos_full, sin_signed = jnp.pad(cos_full, pad), jnp.pad(sin_signed, pad)
  nb = rp // block_rows
  inv_f = 1.0 / HEAD_DIM
  eps = float(epsilon)

  def _kernel(
      q_ref,
      k_ref,
      gq_ref,
      gk_ref,
      cos_ref,
      sin_ref,
      cq_ref,
      ck_ref,
      dq_ref,
      dk_ref,
      dgq_ref,
      dgk_ref,
  ):
    cos = cos_ref[...].astype(jnp.float32)
    sin = sin_ref[...].astype(jnp.float32)
    for x_ref, g_ref, ct_ref, dx_ref, dg_ref, heads in (
        (q_ref, gq_ref, cq_ref, dq_ref, dgq_ref, qh),
        (k_ref, gk_ref, ck_ref, dk_ref, dgk_ref, kh),
    ):
      gamma = g_ref[...].astype(jnp.float32)
      dg = jnp.zeros((1, HEAD_DIM), jnp.float32)
      for h in range(heads):
        cols = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
        x = x_ref[:, cols].astype(jnp.float32)
        ct = ct_ref[:, cols].astype(jnp.float32)
        inv = lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) * inv_f + eps)
        n = x * inv
        dy = ct * cos + _roll_half(ct * sin, interpret)
        dg = dg + jnp.sum(dy * n, axis=0, keepdims=True)
        dn = dy * gamma[None, :]
        proj = jnp.sum(dn * n, axis=-1, keepdims=True) * inv_f
        dx_ref[:, cols] = (inv * (dn - n * proj)).astype(dx_ref.dtype)
      dg_ref[...] = jnp.broadcast_to(dg, dg_ref.shape)

  row = lambda i: (i, 0)
  vec = lambda i: (0,)
  dq, dk, dgq_parts, dgk_parts = pl.pallas_call(
      _kernel,
      out_shape=(
          jax.ShapeDtypeStruct((rp, qh * HEAD_DIM), jnp.bfloat16),
          jax.ShapeDtypeStruct((rp, kh * HEAD_DIM), jnp.bfloat16),
          jax.ShapeDtypeStruct((nb * 8, HEAD_DIM), jnp.float32),
          jax.ShapeDtypeStruct((nb * 8, HEAD_DIM), jnp.float32),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_rows, qh * HEAD_DIM), row),
              pl.BlockSpec((block_rows, kh * HEAD_DIM), row),
              pl.BlockSpec((HEAD_DIM,), vec),
              pl.BlockSpec((HEAD_DIM,), vec),
              pl.BlockSpec((block_rows, HEAD_DIM), row),
              pl.BlockSpec((block_rows, HEAD_DIM), row),
              pl.BlockSpec((block_rows, qh * HEAD_DIM), row),
              pl.BlockSpec((block_rows, kh * HEAD_DIM), row),
          ],
          out_specs=[
              pl.BlockSpec((block_rows, qh * HEAD_DIM), row),
              pl.BlockSpec((block_rows, kh * HEAD_DIM), row),
              pl.BlockSpec((8, HEAD_DIM), row),
              pl.BlockSpec((8, HEAD_DIM), row),
          ],
          grid=(nb,),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel",),
          allow_input_fusion=(False,) * 8,
          shape_invariant_numerics=True,
      ),
      interpret=interpret,
      name=f"canon_qk_norm_rope_bwd_br{block_rows}_qh{qh}_kh{kh}",
  )(q, k, q_gamma, k_gamma, cos_full, sin_signed, cot_q, cot_k)
  if rp != r:
    dq, dk = dq[:r], dk[:r]
  dgq = jnp.sum(dgq_parts.reshape(nb, 8, HEAD_DIM)[:, 0, :], axis=0)
  dgk = jnp.sum(dgk_parts.reshape(nb, 8, HEAD_DIM)[:, 0, :], axis=0)
  return dq, dk, dgq.astype(q_gamma.dtype), dgk.astype(k_gamma.dtype)


def qk_norm_rope_vjp(
    q: jax.Array,
    k: jax.Array,
    q_gamma: jax.Array,
    k_gamma: jax.Array,
    positions: jax.Array,
    *,
    epsilon: float,
    rope_theta: float = 1_000_000.0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """`qk_norm_rope` forward with the `qk_norm_rope_bwd` Pallas backward.

  The `(cos, sin)` tables are derived from `positions` in both rules, so the
  residual is the bf16 inputs plus the int32 positions.

  Args:
    q: See `qk_norm_rope`.
    k: See `qk_norm_rope`.
    q_gamma: See `qk_norm_rope`.
    k_gamma: See `qk_norm_rope`.
    positions: Token positions, any shape flattening to `R` (see `rope_tables`).
    epsilon: See `qk_norm_rope`.
    rope_theta: RoPE base frequency.
    interpret: See `qk_norm_rope`.

  Returns:
    See `qk_norm_rope`.
  """
  pos = positions.reshape(-1).astype(jnp.int32)

  def tables(p):
    return rope_tables(p, head_dim=HEAD_DIM, rope_theta=rope_theta)

  def run(q_, k_, gq, gk, p):
    c, s = tables(p)
    return qk_norm_rope(
        q_, k_, gq, gk, c, s, epsilon=epsilon, interpret=interpret
    )

  @jax.custom_vjp
  def op(q_, k_, gq, gk, p):
    return run(q_, k_, gq, gk, p)

  def fwd(q_, k_, gq, gk, p):
    return run(q_, k_, gq, gk, p), (q_, k_, gq, gk, p)

  def bwd(res, cot):
    q_, k_, gq, gk, p = res
    c, s = tables(p)
    cot_q, cot_k = cot
    dq, dk, dgq, dgk = qk_norm_rope_bwd(
        q_,
        k_,
        gq,
        gk,
        c,
        s,
        cot_q.astype(jnp.bfloat16),
        cot_k.astype(jnp.bfloat16),
        epsilon=epsilon,
        interpret=interpret,
    )
    return dq, dk, dgq, dgk, None

  op.defvjp(fwd, bwd)
  return op(q, k, q_gamma, k_gamma, pos)
