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
"""Canonical custom-VJPs whose primals remain the promoted Pallas forwards.

Pallas TPU kernels have no JVP rule, and the training forward (C) must be the
very same program as the engine's scoring forward (B) for their log-probs to
be bitwise equal. Every coat below therefore uses the Pallas kernel verbatim
as the primal and differentiates a pure-JAX replica in the backward:

* `canonical_matmul`: a fixed-K-block (contract BK) replica of the forward's
  accumulation order; optionally replaced by one plain dot's transpose
  (`CANON_MATMUL_VJP_PLAIN`, default on) because the backward only has to be
  a correct gradient, not a bitwise one;
* `canonical_rmsnorm`: the declared bit-exact semantic of the Pallas norm. Its
  pullback is the transpose of `plain_rmsnorm` (one f32 row reduction):
  differentiating the `BF`-block unrolled replica transposes into one slice /
  reduce fusion per block (~9x the plain VJP on TPU), and the gradient has no
  bitwise contract;
* `canonical_swiglu`: `silu(gate) * up` in bf16;
* `fused_matmul` / `fused_norm_matmul`: horizontally fused projection coats
  that keep the un-concatenated parameter views `(w_parts)` as the VJP residual
  and re-materialize the concatenation inside the backward behind an
  `optimization_barrier` to avoid keeping a duplicate copy of the layer weights
  live across the forward-to-backward span.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import os
from typing import NotRequired, TypedDict

from absl import logging
import jax
from jax import lax
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import fused_tiles
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import pallas_gate_up_swiglu
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import pallas_norm_matmul
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel import pallas_swiglu


def canonical_matmul(x, y, *, contract: model_contracts.ModelContract):
  """Pure-JAX replica of the model-pinned padded-BK accumulation order."""
  if x.ndim != 2 or y.ndim != 2 or int(x.shape[1]) != int(y.shape[0]):
    raise ValueError(
        f"canonical_vjp matmul shapes invalid: {x.shape}, {y.shape} "
    )
  if x.dtype != jnp.bfloat16 or y.dtype != jnp.bfloat16:
    raise ValueError(
        f"canonical_vjp matmul requires bf16, got {x.dtype}, {y.dtype} "
    )
  bk, bn = contract.block_k, contract.block_n
  m, k, n = int(x.shape[0]), int(x.shape[1]), int(y.shape[1])
  kp, _ = padded_matmul.padded_matmul_extents(
      k, n, contract=contract, block_k=bk, block_n=bn
  )
  if kp != k:
    x = jnp.pad(x, ((0, 0), (0, kp - k)), constant_values=0)
    y = jnp.pad(y, ((0, kp - k), (0, 0)), constant_values=0)
  acc = jnp.zeros((m, n), jnp.float32)
  for q in range(kp // bk):
    lo, hi = q * bk, (q + 1) * bk
    acc = acc + jnp.dot(
        x[:, lo:hi], y[lo:hi, :], preferred_element_type=jnp.float32
    )
  return acc.astype(jnp.bfloat16)


canonical_swiglu = pallas_swiglu.canonical_swiglu


PLAIN_VJP_ENV = "CANON_MATMUL_VJP_PLAIN"
_PLAIN_RECEIPT = set()


def plain_matmul_vjp_enabled():
  """Whether projection pullbacks are the transposes of one plain bf16 dot.

  Default on. `CANON_MATMUL_VJP_PLAIN=0` keeps the K-block replica pullback as
  an explicit A/B path.

  Returns:
    True unless `CANON_MATMUL_VJP_PLAIN=0` is set.
  """
  value = os.environ.get(PLAIN_VJP_ENV, "1")
  if value not in ("0", "1"):
    raise ValueError(f"{PLAIN_VJP_ENV} must be unset, 0 or 1, got {value!r}")
  if value not in _PLAIN_RECEIPT:
    _PLAIN_RECEIPT.add(value)
    logging.info(
        "[PATHTRACE] %s=%s projection VJPs use %s",
        PLAIN_VJP_ENV,
        value,
        "plain bf16 dots (dX = cot.W^T, dW = X^T.cot; default)"
        if value == "1"
        else "the K-block replica pullback (explicit A/B path)",
    )
  return value == "1"


def plain_matmul(x, y):
  """One plain bf16 dot (f32 MXU accumulation, rounded once to bf16).

  Only its transpose is ever executed: the pullback is JAX's own transpose of
  this dot, two plain bf16 dots.

  Args:
    x: Left operand `[M, K]` (bf16).
    y: Right operand `[K, N]` (bf16).

  Returns:
    `x @ y` as bf16.
  """
  return jnp.dot(x, y, preferred_element_type=jnp.bfloat16)


def plain_matmul_pullback(a, b, cotangent):
  """dX, dW of X @ W through JAX's transpose of one plain dot.

  Going through `jax.vjp` instead of writing the two dots by hand keeps the
  manual-axis typing of the canonical path: under `check_vma=True` the
  replicated projection input is implicitly cast to varying over TP inside
  the dot, and JAX transposes that cast into the TP `psum`, so `dX` comes back
  invariant over model like the primal input.

  Args:
    a: The primal left operand.
    b: The primal right operand.
    cotangent: The output cotangent.

  Returns:
    The `(da, db)` cotangents.
  """
  _, pullback = jax.vjp(plain_matmul, a, b)
  return pullback(cotangent)


def plain_rmsnorm(
    x: jax.Array, weight: jax.Array, *, epsilon: float
) -> jax.Array:
  """RMSNorm with one f32 row reduction; differentiated, never executed fwd.

  Same math as `pallas_rmsnorm.canonical_rmsnorm` (f32 `x * rsqrt(mean(x^2) +
  eps) * w`, rounded once to bf16) without the fixed `BF`-block accumulation
  order, so its transpose is the stock RMSNorm VJP (two fusions).

  Args:
    x: `[M, F]` bf16 rows.
    weight: `[F]` bf16 RMSNorm weight.
    epsilon: RMSNorm epsilon.

  Returns:
    `[M, F]` bf16 normalized rows (bf16-close to the Pallas forward).
  """
  xf = x.astype(jnp.float32)
  inv = lax.rsqrt(
      jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(epsilon)
  )
  return (xf * inv * weight.astype(jnp.float32)[None, :]).astype(x.dtype)


def _rmsnorm_for_vjp(
    epsilon: float,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
  """The RMSNorm function whose transpose is the coats' norm pullback."""
  return lambda a, w: plain_rmsnorm(a, w, epsilon=epsilon)


class _TileKwargs(TypedDict):
  block_m: int
  block_n: int
  group_n: NotRequired[int]
  k_steps: NotRequired[int]
  vmem_limit_bytes: NotRequired[int | None]


def _tile_kwargs(
    tiles: fused_tiles.FusedTiles | None, block_m: int, block_n: int
) -> _TileKwargs:
  """Kernel tile kwargs: the planned tiles, or fallback `(block_m, block_n)`."""
  if tiles is None:
    return {"block_m": block_m, "block_n": block_n}
  return {
      "block_m": tiles.block_m,
      "block_n": tiles.block_n,
      "group_n": tiles.group_n,
      "k_steps": tiles.k_steps,
      "vmem_limit_bytes": tiles.vmem_limit_bytes,
  }


def _require_contract(contract, what: str) -> model_contracts.ModelContract:
  if contract is None:
    raise ValueError(
        f"{what}: {PLAIN_VJP_ENV}=0 selects the K-block replica pullback, "
        "which needs the model contract (pass contract=...)"
    )
  return contract


def matmul(
    x,
    y,
    *,
    forward,
    contract: model_contracts.ModelContract | None = None,
):
  """Use `forward` verbatim for primal and `canonical_matmul` only for VJP."""

  @jax.custom_vjp
  def op(a, b):
    return forward(a, b)

  def fwd(a, b):
    return forward(a, b), (a, b)

  def bwd(residual, cotangent):
    a, b = residual
    if plain_matmul_vjp_enabled():
      return plain_matmul_pullback(a, b, cotangent)
    replica_contract = _require_contract(contract, "canonical_vjp matmul")
    _, pullback = jax.vjp(
        lambda a_, b_: canonical_matmul(a_, b_, contract=replica_contract),
        a,
        b,
    )
    return pullback(cotangent)

  op.defvjp(fwd, bwd)
  return op(x, y)


def swiglu(
    gate,
    up,
    *,
    forward: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
):
  """Use Pallas SwiGLU for primal and `canonical_swiglu` for VJP."""
  if forward is None:
    forward = pallas_swiglu.swiglu

  @jax.custom_vjp
  def op(g, u):
    return forward(g, u)

  def fwd(g, u):
    return forward(g, u), (g, u)

  def bwd(residual, cotangent):
    g, u = residual
    _, pullback = jax.vjp(canonical_swiglu, g, u)
    return pullback(cotangent)

  op.defvjp(fwd, bwd)
  return op(gate, up)


def norm_matmul(
    x,
    gamma,
    y,
    *,
    epsilon: float,
    forward,
    contract: model_contracts.ModelContract | None = None,
):
  """`pallas_norm_matmul` coat: fused Pallas primal, composed plain-norm VJP."""
  norm_for_vjp = _rmsnorm_for_vjp(epsilon)

  def oracle(a, g, b):
    return canonical_matmul(
        norm_for_vjp(a, g),
        b,
        contract=_require_contract(contract, "pallas_norm_matmul"),
    )

  @jax.custom_vjp
  def op(a, g, b):
    return forward(a, g, b)

  def fwd(a, g, b):
    return forward(a, g, b), (a, g, b)

  def bwd(residual, cotangent):
    a, g, b = residual
    if plain_matmul_vjp_enabled():
      h, norm_pullback = jax.vjp(norm_for_vjp, a, g)
      dh, db = plain_matmul_pullback(h, b, cotangent)
      da, dg = norm_pullback(dh)
      return da, dg, db
    _, pullback = jax.vjp(oracle, a, g, b)
    return pullback(cotangent)

  op.defvjp(fwd, bwd)
  return op(x, gamma, y)


def rmsnorm(x, weight, *, epsilon: float, forward):
  """Use promoted Pallas RMSNorm for primal and `_rmsnorm_for_vjp` for VJP."""
  oracle = _rmsnorm_for_vjp(epsilon)

  @jax.custom_vjp
  def op(a, w):
    return forward(a, w)

  def fwd(a, w):
    return forward(a, w), (a, w)

  def bwd(residual, cotangent):
    a, w = residual
    _, pullback = jax.vjp(oracle, a, w)
    return pullback(cotangent)

  op.defvjp(fwd, bwd)
  return op(x, weight)


def _validate_fused_operands(
    x_2d: jax.Array,
    w_parts: tuple[jax.Array, ...],
    *,
    what: str,
) -> tuple[int, int, list[int], int]:
  """Validates `x_2d` `[M, K]` and `w_parts` `([K, N_i], ...)` up front."""
  if x_2d.ndim != 2:
    raise ValueError(f"{what} expects rank-2 input x_2d, got {x_2d.shape}")
  if not w_parts:
    raise ValueError(f"{what} requires at least one weight part in w_parts")
  m, k = map(int, x_2d.shape)
  if m <= 0 or k <= 0:
    raise ValueError(f"{what} requires positive (M, K), got {(m, k)}")
  split_points: list[int] = []
  offset = 0
  for idx, w in enumerate(w_parts):
    if w.ndim != 2 or int(w.shape[0]) != k or int(w.shape[1]) <= 0:
      raise ValueError(
          f"{what} w_parts[{idx}] must have shape [K={k}, N_i>0], got {w.shape}"
      )
    offset += int(w.shape[1])
    if idx < len(w_parts) - 1:
      split_points.append(offset)
  return m, k, split_points, offset


def fused_matmul(
    x_2d: jax.Array,
    w_parts: tuple[jax.Array, ...],
    *,
    contract: model_contracts.ModelContract,
    interpret: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Horizontally fused `x @ concat(w_parts, axis=1)` with a copy-free residual.

  Keeps the original parameter views `w_parts` as the `custom_vjp` residual and
  re-materializes the concatenation only inside the backward behind an
  `optimization_barrier` tied to the cotangent so XLA CSE cannot keep the
  concatenated weight buffer live across the forward-to-backward span.

  Args:
    x_2d: `[M, K]` input rows.
    w_parts: Weights `[K, N_i]` sharing the contracting dim, concatenated along
      the output axis.
    contract: Model contract (tile policy) of the Pallas matmul.
    interpret: Pallas interpret mode.
    out_dtype: Output dtype.

  Returns:
    `[M, sum(N_i)]` matmul output.
  """
  _, _, split_points, _ = _validate_fused_operands(
      x_2d, w_parts, what="fused_matmul"
  )
  x_bf16 = x_2d.astype(jnp.bfloat16)
  parts = tuple(w.astype(jnp.bfloat16) for w in w_parts)

  def forward(a: jax.Array, b: jax.Array) -> jax.Array:
    return padded_matmul.matmul(
        a,
        b,
        contract=contract,
        interpret=interpret,
        shape_invariant_numerics=True,
        block_m=contract.block_m,
        block_n=contract.block_n,
        block_k=contract.block_k,
    )

  @jax.custom_vjp
  def op(a: jax.Array, ws: tuple[jax.Array, ...]) -> jax.Array:
    return forward(a, jnp.concatenate(ws, axis=1))

  def op_fwd(a: jax.Array, ws: tuple[jax.Array, ...]):
    return forward(a, jnp.concatenate(ws, axis=1)), (a, ws)

  def op_bwd(residual, cotangent):
    a, ws = residual
    ws_late, cotangent = lax.optimization_barrier((ws, cotangent))
    w_fused = jnp.concatenate(ws_late, axis=1)
    if plain_matmul_vjp_enabled():
      da, dw = plain_matmul_pullback(a, w_fused, cotangent)
    else:
      _, pullback = jax.vjp(
          lambda a_, b_: canonical_matmul(a_, b_, contract=contract),
          a,
          w_fused,
      )
      da, dw = pullback(cotangent)
    dws = tuple(jnp.split(dw, split_points, axis=1))
    return da, dws

  op.defvjp(op_fwd, op_bwd)
  return op(x_bf16, parts).astype(out_dtype)


def norm_matmul_admits(
    d_in: int, contract: model_contracts.ModelContract
) -> bool:
  """Whether `pallas_norm_matmul` can take `[*, d_in]` rows unpadded."""
  return d_in % contract.block_k == 0 and d_in % pallas_rmsnorm.BF == 0


@dataclasses.dataclass(frozen=True)
class _FusedNormMatmulPlan:
  """Static tile plan and concatenated-kernel primal (no traced arrays)."""

  m: int
  m_padded: int
  n_total: int
  n_padded: int
  block_k: int
  widths: tuple[int, ...]
  split_points: list[int]
  tiles: fused_tiles.FusedTiles | None
  norm_for_vjp: Callable[[jax.Array, jax.Array], jax.Array]
  forward: Callable[[jax.Array, jax.Array, jax.Array], jax.Array]


def _plan_fused_norm_matmul(
    x_2d: jax.Array,
    gamma: jax.Array,
    w_parts: tuple[jax.Array, ...],
    *,
    norm_eps: float,
    contract: model_contracts.ModelContract,
    interpret: bool,
) -> tuple[_FusedNormMatmulPlan, jax.Array, jax.Array, tuple[jax.Array, ...]]:
  """Validates operands and builds the static plan + cast bf16 inputs."""
  m, k, split_points, n_total = _validate_fused_operands(
      x_2d, w_parts, what="fused_norm_matmul"
  )
  if gamma.ndim != 1 or int(gamma.shape[0]) != k:
    raise ValueError(
        f"fused_norm_matmul expects gamma of shape [{k}], got {gamma.shape}"
    )
  if not norm_matmul_admits(k, contract):
    raise ValueError(
        f"fused norm_matmul needs K={k} to divide block_k={contract.block_k}"
        f" and BF={pallas_rmsnorm.BF}"
    )
  x_bf16 = x_2d.astype(jnp.bfloat16)
  gamma_bf16 = gamma.astype(jnp.bfloat16)
  parts = tuple(w.astype(jnp.bfloat16) for w in w_parts)
  widths = tuple(int(w.shape[1]) for w in parts)
  norm_for_vjp = _rmsnorm_for_vjp(norm_eps)

  # Cap `block_m` at `contract.block_m` (`128`) while using adaptive power-of-2
  # row buckets (`{8, 16, 32, 64}`) for small decode batches (`m < 128`), and
  # promote `(n_padded, block_n)` via `wide_n_tiles` / `pallas_norm_matmul`.
  m_padded, block_m = pallas_matmul.adaptive_row_bucket(m, contract.block_m)
  block_n = contract.block_n
  block_k = contract.block_k
  n_padded = model_contracts.round_up(n_total, block_n)
  wide = padded_matmul.wide_n_tiles(
      m_padded, k, n_total, (block_m, block_n, block_k)
  )
  if wide is not None:
    n_padded, block_n = wide
  tiles = fused_tiles.plan(
      m_padded=m_padded,
      block_m=block_m,
      k=k,
      n=n_padded,
      block_k=block_k,
      n_weights=1,
      n_outputs=1,
      norm=True,
      interpret=interpret,
  )

  def forward(a: jax.Array, g: jax.Array, b: jax.Array) -> jax.Array:
    if m_padded != m:
      a = jnp.pad(a, ((0, m_padded - m), (0, 0)), constant_values=0)
    if n_padded != n_total:
      b = jnp.pad(b, ((0, 0), (0, n_padded - n_total)), constant_values=0)
    out = pallas_norm_matmul.norm_matmul(
        a,
        g,
        b,
        epsilon=norm_eps,
        interpret=interpret,
        shape_invariant_numerics=True,
        block_k=block_k,
        **_tile_kwargs(tiles, block_m, block_n),
    )
    return out[:m, :n_total]

  plan = _FusedNormMatmulPlan(
      m=m,
      m_padded=m_padded,
      n_total=n_total,
      n_padded=n_padded,
      block_k=block_k,
      widths=widths,
      split_points=split_points,
      tiles=tiles,
      norm_for_vjp=norm_for_vjp,
      forward=forward,
  )
  return plan, x_bf16, gamma_bf16, parts


def fused_norm_matmul(
    x_2d: jax.Array,
    gamma: jax.Array,
    w_parts: tuple[jax.Array, ...],
    *,
    norm_eps: float,
    contract: model_contracts.ModelContract,
    interpret: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Fused `rmsnorm(x, gamma) @ concat(w_parts)` with a copy-free residual.

  Stores only `(x, gamma, w_parts)` as the `custom_vjp` residual (neither the
  normalized activations nor the concatenated weight copy is kept alive across
  the forward-to-backward span) and re-derives `h` (`_rmsnorm_for_vjp`) and
  `w_fused` (behind an `optimization_barrier`) inside the backward.

  Args:
    x_2d: `[M, K]` un-normalized rows (residual stream).
    gamma: `[K]` RMSNorm weight.
    w_parts: Weights `[K, N_i]` concatenated along the output axis.
    norm_eps: RMSNorm epsilon.
    contract: Model contract (tile policy) of the Pallas matmul.
    interpret: Pallas interpret mode.
    out_dtype: Output dtype.

  Returns:
    `[M, sum(N_i)]` projection of the normalized rows.
  """
  plan, x_bf16, gamma_bf16, parts = _plan_fused_norm_matmul(
      x_2d,
      gamma,
      w_parts,
      norm_eps=norm_eps,
      contract=contract,
      interpret=interpret,
  )

  @jax.custom_vjp
  def op(a: jax.Array, g: jax.Array, ws: tuple[jax.Array, ...]) -> jax.Array:
    return plan.forward(a, g, jnp.concatenate(ws, axis=1))

  def op_fwd(a: jax.Array, g: jax.Array, ws: tuple[jax.Array, ...]):
    return plan.forward(a, g, jnp.concatenate(ws, axis=1)), (a, g, ws)

  def op_bwd(residual, cotangent):
    a, g, ws = residual
    ws_late, cotangent = lax.optimization_barrier((ws, cotangent))
    w_fused = jnp.concatenate(ws_late, axis=1)
    h, norm_pullback = jax.vjp(plan.norm_for_vjp, a, g)
    if plain_matmul_vjp_enabled():
      dh, dw = plain_matmul_pullback(h, w_fused, cotangent)
    else:
      _, pullback = jax.vjp(
          lambda h_, b_: canonical_matmul(h_, b_, contract=contract),
          h,
          w_fused,
      )
      dh, dw = pullback(cotangent)
    da, dg = norm_pullback(dh)
    dws = tuple(jnp.split(dw, plan.split_points, axis=1))
    return da, dg, dws

  op.defvjp(op_fwd, op_bwd)
  return op(x_bf16, gamma_bf16, parts).astype(out_dtype)


def fused_norm_matmul_split(
    x_2d: jax.Array,
    gamma: jax.Array,
    w_parts: tuple[jax.Array, ...],
    *,
    norm_eps: float,
    contract: model_contracts.ModelContract,
    interpret: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> tuple[jax.Array, ...]:
  """`fused_norm_matmul` returning its `[M, N_i]` column block per weight.

  Admitted plans (both training and multi-group decode) run
  `pallas_norm_matmul.norm_matmul_parts`: no `[W_0 | W_1 | ...]` concatenation
  before the kernel and no column slices after it, with the same forward bits
  as `fused_norm_matmul`'s columns.

  Under the default plain-matmul VJP (`CANON_MATMUL_VJP_PLAIN=1`), the backward
  differentiates one `plain_matmul` per part (matching the stock per-projection
  pullback without concatenating weights or cotangents): each part's `dh_i`
  rounds to bf16 before summing into `dh`, so `da` and `dg` match the stock
  per-part gradient rather than `fused_norm_matmul`'s single concatenated-dot
  rounding.

  Args:
    x_2d: `[M, K]` un-normalized rows (residual stream).
    gamma: `[K]` RMSNorm weight.
    w_parts: Weights `[K, N_i]`.
    norm_eps: RMSNorm epsilon.
    contract: Model contract (tile policy) of the Pallas matmul.
    interpret: Pallas interpret mode.
    out_dtype: Output dtype.

  Returns:
    `([M, N_i], ...)` projections of the normalized rows.
  """
  plan, x_bf16, gamma_bf16, parts = _plan_fused_norm_matmul(
      x_2d,
      gamma,
      w_parts,
      norm_eps=norm_eps,
      contract=contract,
      interpret=interpret,
  )
  tiles = plan.tiles
  if (
      tiles is not None
      and plan.n_padded == plan.n_total
      and plan.block_k % 128 == 0
  ):
    n_groups = plan.n_total // tiles.group_n
  else:
    n_groups = 0
  if n_groups >= 1 and all(w % (n_groups * 128) == 0 for w in plan.widths):
    parts_tiles = tiles
  else:
    parts_tiles = None

  def primal(
      a: jax.Array, g: jax.Array, ws: tuple[jax.Array, ...]
  ) -> tuple[jax.Array, ...]:
    if parts_tiles is None:
      return tuple(
          jnp.split(
              plan.forward(a, g, jnp.concatenate(ws, axis=1)),
              plan.split_points,
              axis=1,
          )
      )
    if plan.m_padded != plan.m:
      a = jnp.pad(a, ((0, plan.m_padded - plan.m), (0, 0)), constant_values=0)
    outs = pallas_norm_matmul.norm_matmul_parts(
        a,
        g,
        ws,
        epsilon=norm_eps,
        interpret=interpret,
        shape_invariant_numerics=True,
        block_m=parts_tiles.block_m,
        block_n=parts_tiles.block_n,
        block_k=plan.block_k,
        k_steps=parts_tiles.k_steps,
        n_groups=n_groups,
        vmem_limit_bytes=parts_tiles.vmem_limit_bytes,
    )
    return tuple(o[: plan.m] for o in outs)

  @jax.custom_vjp
  def op(
      a: jax.Array, g: jax.Array, ws: tuple[jax.Array, ...]
  ) -> tuple[jax.Array, ...]:
    return primal(a, g, ws)

  def op_fwd(a: jax.Array, g: jax.Array, ws: tuple[jax.Array, ...]):
    return primal(a, g, ws), (a, g, ws)

  def op_bwd(residual, cotangents):
    a, g, ws = residual
    if plain_matmul_vjp_enabled():

      def plain(a_, g_, ws_):
        h = plan.norm_for_vjp(a_, g_)
        return tuple(plain_matmul(h, w) for w in ws_)

      _, pullback = jax.vjp(plain, a, g, ws)
      da, dg, dws = pullback(tuple(cotangents))
      return da, dg, tuple(dws)
    ws_late, cotangents = lax.optimization_barrier((ws, cotangents))
    w_fused = jnp.concatenate(ws_late, axis=1)
    cot = jnp.concatenate(cotangents, axis=1)
    h, norm_pullback = jax.vjp(plan.norm_for_vjp, a, g)
    _, pullback = jax.vjp(
        lambda h_, b_: canonical_matmul(h_, b_, contract=contract),
        h,
        w_fused,
    )
    dh, dw = pullback(cot)
    da, dg = norm_pullback(dh)
    return da, dg, tuple(jnp.split(dw, plan.split_points, axis=1))

  op.defvjp(op_fwd, op_bwd)
  return tuple(o.astype(out_dtype) for o in op(x_bf16, gamma_bf16, parts))


def fused_gate_up_swiglu(
    x_2d: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    *,
    gamma: jax.Array | None,
    norm_eps: float,
    contract: model_contracts.ModelContract,
    interpret: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """`swiglu(norm?(x) @ W_gate, norm?(x) @ W_up)` with a SwiGLU epilogue.

  Forward: one `pallas_gate_up_swiglu` launch (bitwise the chain
  `fused_matmul` / `fused_norm_matmul` -> `swiglu`) that never writes the
  `[M, 2F]` gate / up projections to HBM in inference programs. The backward
  is the composition of the existing pullbacks: `canonical_swiglu` on
  `(gate, up)`, one plain (or K-block replica) matmul pullback per weight, and
  the RMSNorm pullback (`_rmsnorm_for_vjp`) when `gamma` is given.

  `op_fwd` runs `gate_up_swiglu_with_projections` and keeps `(gate, up)` as the
  VJP residual, registered with `optimize_remat=True`: under `jax.checkpoint`
  (default `nothing_saveable`), the outer forward runs the 1-output
  `gate_up_swiglu` (no dead `[M, 2F]` writes or cross-layer residuals) and the
  remat backward runs `gate_up_swiglu_with_projections` once (2 launches per
  layer total).

  Args:
    x_2d: `[M, K]` rows (un-normalized iff `gamma` is given).
    w_gate: `[K, F]` gate weight.
    w_up: `[K, F]` up weight.
    gamma: Optional `[K]` RMSNorm weight fused as a prologue (the caller checks
      `norm_matmul_admits`).
    norm_eps: RMSNorm epsilon.
    contract: Model contract (tile policy) of the Pallas matmul.
    interpret: Pallas interpret mode.
    out_dtype: Output dtype.

  Returns:
    `[M, F]` SwiGLU activations.
  """
  m, k, _, _ = _validate_fused_operands(
      x_2d, (w_gate, w_up), what="fused_gate_up_swiglu"
  )
  if w_gate.shape != w_up.shape:
    raise ValueError(
        f"fused_gate_up_swiglu weights differ: {w_gate.shape} vs {w_up.shape}"
    )
  f = int(w_gate.shape[1])
  if gamma is not None:
    if gamma.ndim != 1 or int(gamma.shape[0]) != k:
      raise ValueError(f"gamma must be [{k}], got {gamma.shape}")
    if not norm_matmul_admits(k, contract):
      raise ValueError(
          f"gate_up_swiglu norm prologue needs K={k} to divide"
          f" block_k={contract.block_k} and BF={pallas_rmsnorm.BF}"
      )
  x_bf16 = x_2d.astype(jnp.bfloat16)
  wg_bf16 = w_gate.astype(jnp.bfloat16)
  wu_bf16 = w_up.astype(jnp.bfloat16)
  g_bf16 = None if gamma is None else gamma.astype(jnp.bfloat16)
  norm_for_vjp = _rmsnorm_for_vjp(norm_eps)

  m_padded, block_m = pallas_matmul.adaptive_row_bucket(m, contract.block_m)
  block_n, block_k = contract.block_n, contract.block_k
  kp, f_padded = padded_matmul.padded_matmul_extents(
      k, f, contract=contract, block_k=block_k, block_n=block_n
  )
  wide = padded_matmul.wide_n_tiles(
      m_padded, kp, f, (block_m, block_n, block_k)
  )
  if wide is not None:
    f_padded, block_n = wide

  def _pad_operands(a, wg, wu):
    if m_padded != m or kp != k:
      a = jnp.pad(a, ((0, m_padded - m), (0, kp - k)), constant_values=0)
    if kp != k or f_padded != f:
      pad = ((0, kp - k), (0, f_padded - f))
      wg = jnp.pad(wg, pad, constant_values=0)
      wu = jnp.pad(wu, pad, constant_values=0)
    return a, wg, wu

  def _plan_tiles(g, *, emit: bool) -> _TileKwargs:
    tiles = fused_tiles.plan(
        m_padded=m_padded,
        block_m=block_m,
        k=kp,
        n=f_padded,
        block_k=block_k,
        n_weights=2,
        n_outputs=3 if emit else 1,
        norm=g is not None,
        interpret=interpret,
    )
    return _tile_kwargs(tiles, block_m, block_n)

  def run(a, g, wg, wu) -> jax.Array:
    a, wg, wu = _pad_operands(a, wg, wu)
    out = pallas_gate_up_swiglu.gate_up_swiglu(
        a,
        wg,
        wu,
        gamma=g,
        epsilon=norm_eps,
        interpret=interpret,
        shape_invariant_numerics=True,
        block_k=block_k,
        **_plan_tiles(g, emit=False),
    )
    return out[:m, :f]

  def run_with_projections(
      a, g, wg, wu
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    a, wg, wu = _pad_operands(a, wg, wu)
    act, gate, up = pallas_gate_up_swiglu.gate_up_swiglu_with_projections(
        a,
        wg,
        wu,
        gamma=g,
        epsilon=norm_eps,
        interpret=interpret,
        shape_invariant_numerics=True,
        block_k=block_k,
        **_plan_tiles(g, emit=True),
    )
    return act[:m, :f], gate[:m, :f], up[:m, :f]

  @jax.custom_vjp
  def op(a, g, wg, wu):
    return run(a, g, wg, wu)

  def op_fwd(a, g, wg, wu):
    act, gate, up = run_with_projections(a, g, wg, wu)
    return act, (a, g, wg, wu, gate, up)

  def op_bwd(residual, cotangent):
    a, g, wg, wu, gate, up = residual
    _, swiglu_pullback = jax.vjp(canonical_swiglu, gate, up)
    d_gate, d_up = swiglu_pullback(cotangent.astype(jnp.bfloat16))
    if g is None:
      h, norm_pullback = a, None
    else:
      h, norm_pullback = jax.vjp(norm_for_vjp, a, g)
    # One pullback per weight: no `[K, 2F]` weight or `[M, 2F]` cotangent
    # concatenation is ever materialized (the two `dh` partials are summed in
    # f32; gradients have no bitwise contract).
    if plain_matmul_vjp_enabled():
      dh_g, dwg = plain_matmul_pullback(h, wg, d_gate)
      dh_u, dwu = plain_matmul_pullback(h, wu, d_up)
    else:

      def replica(h_, b_):
        return canonical_matmul(h_, b_, contract=contract)

      _, pullback_g = jax.vjp(replica, h, wg)
      _, pullback_u = jax.vjp(replica, h, wu)
      dh_g, dwg = pullback_g(d_gate)
      dh_u, dwu = pullback_u(d_up)
    dh = (dh_g.astype(jnp.float32) + dh_u.astype(jnp.float32)).astype(h.dtype)
    if norm_pullback is None:
      return dh, None, dwg, dwu
    da, dg = norm_pullback(dh)
    return da, dg, dwg, dwu

  op.defvjp(op_fwd, op_bwd, optimize_remat=True)
  return op(x_bf16, g_bf16, wg_bf16, wu_bf16).astype(out_dtype)
