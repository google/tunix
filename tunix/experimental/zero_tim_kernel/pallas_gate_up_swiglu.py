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
"""Gate + Up projection with a SwiGLU epilogue in one Pallas custom call.

`act = swiglu(x @ W_gate, x @ W_up)` (optionally with the `pallas_norm_matmul`
RMSNorm prologue on `x`) without writing the `[M, 2F]` gate / up projections to
HBM and without a separate `pallas_swiglu` launch. Per output column the kernel
runs the verbatim `pallas_matmul` / `pallas_norm_matmul` accumulation (`bf16`
tiles, `f32` accumulator, ascending `block_k` order), rounds each accumulator to
`bf16` exactly like those kernels' output store, and then evaluates
`pallas_swiglu.canonical_swiglu` on the two `bf16` tiles in VMEM. Every element
is therefore bitwise the three-kernel chain `matmul -> matmul -> swiglu`.

`gate_up_swiglu_with_projections` additionally writes the `bf16` gate / up tiles
(the VJP residual of the training forward); the activation is computed by the
same kernel body, so the training forward and the inference forward agree bit
for bit.
"""

from __future__ import annotations

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tunix.experimental.zero_tim_kernel import pallas_matmul
from tunix.experimental.zero_tim_kernel import pallas_norm_matmul
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel import pallas_swiglu

BF = pallas_rmsnorm.BF


def _launch(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    *,
    gamma: jax.Array | None,
    epsilon: float,
    emit_gate_up: bool,
    interpret: bool,
    shape_invariant_numerics: bool,
    block_m: int,
    block_n: int,
    block_k: int,
    max_group_n: int,
    group_n: int | None,
    k_steps: int,
    vmem_limit_bytes: int | None,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
  """Shared Pallas launch for `gate_up_swiglu` and `gate_up_swiglu_with_projections`."""
  if x.ndim != 2 or w_gate.ndim != 2 or w_up.ndim != 2:
    raise ValueError(
        "gate_up_swiglu expects x[M,K], w_gate[K,F], w_up[K,F], got"
        f" {x.shape}, {w_gate.shape}, {w_up.shape}"
    )
  m, k = map(int, x.shape)
  if w_gate.shape != w_up.shape or int(w_gate.shape[0]) != k:
    raise ValueError(
        "gate_up_swiglu weight shapes must be [K, F] and equal, got"
        f" {w_gate.shape}, {w_up.shape} for K={k}"
    )
  f = int(w_gate.shape[1])
  if any(a.dtype != jnp.bfloat16 for a in (x, w_gate, w_up)):
    raise ValueError(
        "gate_up_swiglu requires bf16 operands, got"
        f" {x.dtype}/{w_gate.dtype}/{w_up.dtype}"
    )
  norm = gamma is not None
  if norm:
    if gamma.ndim != 1 or int(gamma.shape[0]) != k:
      raise ValueError(f"gamma must be [{k}], got {gamma.shape}")
    if gamma.dtype != jnp.bfloat16:
      raise ValueError(f"gamma must be bf16, got {gamma.dtype}")
    if not float(epsilon) > 0.0:
      raise ValueError(f"epsilon must be positive, got {epsilon}")
    if k % BF:
      raise ValueError(f"RMSNorm prologue needs K % {BF} == 0, got K={k}")
  if min(block_m, block_n, block_k) <= 0:
    raise ValueError("gate_up_swiglu block sizes must be positive")
  if (block_n, block_k) in pallas_matmul.CONTRACT_NK_TILES:
    for candidate in pallas_matmul.BLOCK_N_CANDIDATES:
      if f % candidate == 0 and (
          group_n is None or (group_n > 0 and group_n % candidate == 0)
      ):
        block_n = candidate
        break
  if k_steps <= 0:
    raise ValueError(f"k_steps must be positive, got {k_steps}")
  slab_k = block_k * k_steps
  if m % block_m or f % block_n or k % slab_k:
    raise ValueError(
        "gate_up_swiglu shape must divide BM/BN/BK*k_steps="
        f"{block_m}/{block_n}/{slab_k}, got (M, K, F)={(m, k, f)}"
    )
  if group_n is None:
    # Two accumulators per program: halve the column group so the VMEM budget
    # matches `pallas_norm_matmul`'s single `(block_m, MAX_GROUP_N)`
    # accumulator.
    group_n = pallas_norm_matmul.column_group_width(
        f, block_n, max(block_n, max_group_n // 2)
    )
  elif group_n <= 0 or group_n % block_n or f % group_n:
    raise ValueError(
        f"group_n={group_n} must be a multiple of block_n={block_n} dividing"
        f" F={f}"
    )

  def _kernel(*refs):
    if norm:
      x_ref, gamma_ref, wg_ref, wu_ref, *rest = refs
    else:
      x_ref, wg_ref, wu_ref, *rest = refs
      gamma_ref = None
    if emit_gate_up:
      act_ref, g_out_ref, u_out_ref, acc_g, acc_u, *scratch = rest
    else:
      act_ref, acc_g, acc_u, *scratch = rest
      g_out_ref = u_out_ref = None
    q = pl.program_id(2)

    @pl.when(q == 0)
    def _init():
      if gamma_ref is not None:
        (normed_ref,) = scratch
        normed_ref[...] = pallas_rmsnorm.canonical_rmsnorm(
            x_ref[...],
            gamma_ref[...],
            epsilon=epsilon,
            out_dtype=jnp.bfloat16,
        )
      acc_g[...] = jnp.zeros_like(acc_g)
      acc_u[...] = jnp.zeros_like(acc_u)

    for s in range(k_steps):
      if norm:
        (normed_ref,) = scratch
        xk = normed_ref[:, pl.ds((q * k_steps + s) * block_k, block_k)]
      else:
        xk = x_ref[:, s * block_k : (s + 1) * block_k]
      kk = slice(s * block_k, (s + 1) * block_k)
      for j in range(group_n // block_n):
        lo = j * block_n
        for acc, w_ref in ((acc_g, wg_ref), (acc_u, wu_ref)):
          acc[:, lo : lo + block_n] = acc[:, lo : lo + block_n] + jnp.dot(
              xk,
              w_ref[kk, lo : lo + block_n],
              precision=jax.lax.Precision.DEFAULT,
              preferred_element_type=jnp.float32,
          )

    @pl.when(q == pl.num_programs(2) - 1)
    def _store():
      gate = acc_g[...].astype(jnp.bfloat16)
      up = acc_u[...].astype(jnp.bfloat16)
      act_ref[...] = pallas_swiglu.canonical_swiglu(
          gate, up, out_dtype=act_ref.dtype
      )
      if g_out_ref is not None and u_out_ref is not None:
        g_out_ref[...] = gate
        u_out_ref[...] = up

  if norm:
    in_specs = [
        pl.BlockSpec((block_m, k), lambda i, _g, _q: (i, 0)),
        pl.BlockSpec((k,), lambda _i, _g, _q: (0,)),
    ]
    operands = (x, gamma)
    scratch_shapes = [pltpu.VMEM((block_m, k), jnp.bfloat16)]
  else:
    in_specs = [pl.BlockSpec((block_m, slab_k), lambda i, _g, q: (i, q))]
    operands = (x,)
    scratch_shapes = []
  w_spec = pl.BlockSpec((slab_k, group_n), lambda _i, g, q: (q, g))
  in_specs += [w_spec, w_spec]
  out_tile = pl.BlockSpec((block_m, group_n), lambda i, g, _q: (i, g))
  out_struct = jax.ShapeDtypeStruct((m, f), jnp.bfloat16)
  n_out = 3 if emit_gate_up else 1
  result = pl.pallas_call(
      _kernel,
      out_shape=(out_struct,) * n_out if emit_gate_up else out_struct,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=in_specs,
          out_specs=[out_tile] * n_out if emit_gate_up else out_tile,
          grid=(m // block_m, f // group_n, k // slab_k),
          scratch_shapes=[
              pltpu.VMEM((block_m, group_n), jnp.float32),
              pltpu.VMEM((block_m, group_n), jnp.float32),
              *scratch_shapes,
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          allow_input_fusion=(False,) * len(in_specs),
          shape_invariant_numerics=shape_invariant_numerics,
          vmem_limit_bytes=vmem_limit_bytes,
      ),
      interpret=interpret,
      name=(
          f"canon_gate_up_swiglu{'_norm' if norm else ''}_bm{block_m}"
          f"_bn{block_n}_gn{group_n}_bk{block_k}"
          f"{f'x{k_steps}' if k_steps > 1 else ''}_k{k}"
      ),
  )(*operands, w_gate, w_up)
  return result


def gate_up_swiglu(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    *,
    gamma: jax.Array | None = None,
    epsilon: float = 1e-6,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    block_m: int = pallas_matmul.BM,
    block_n: int = pallas_matmul.BN,
    block_k: int = pallas_matmul.BK,
    max_group_n: int = pallas_norm_matmul.MAX_GROUP_N,
    group_n: int | None = None,
    k_steps: int = 1,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """`swiglu(norm?(x) @ w_gate, norm?(x) @ w_up)` as one custom call.

  Args:
    x: `[M, K]` bf16 rows (un-normalized iff `gamma` is given).
    w_gate: `[K, F]` bf16 gate weight.
    w_up: `[K, F]` bf16 up weight.
    gamma: Optional `[K]` bf16 RMSNorm weight (fused prologue).
    epsilon: RMSNorm epsilon (used iff `gamma` is given).
    interpret: Pallas interpret mode.
    shape_invariant_numerics: Mosaic shape-invariant numerics flag.
    block_m: Row tile; must divide `M`.
    block_n: Column tile; must divide `F` (promoted like `pallas_matmul`).
    block_k: Contracted tile (the only numerics-relevant tile).
    max_group_n: Cap on the per-program column group (VMEM bound).
    group_n: Explicit per-program column group (a multiple of `block_n` dividing
      `F`); overrides `max_group_n`. Bitwise neutral.
    k_steps: `block_k` sub-steps per grid step: each program loads a `k_steps *
      block_k` slab of `x` / `W` and accumulates its `block_k` sub-blocks in
      ascending order, so the per-element `f32` chain is the `k_steps = 1` chain
      (bitwise neutral; fewer, larger DMAs).
    vmem_limit_bytes: Mosaic scoped-VMEM limit (`None`: compiler default).

  Returns:
    `act[M, F]` bf16.
  """
  out = _launch(
      x,
      w_gate,
      w_up,
      gamma=gamma,
      epsilon=epsilon,
      emit_gate_up=False,
      interpret=interpret,
      shape_invariant_numerics=shape_invariant_numerics,
      block_m=block_m,
      block_n=block_n,
      block_k=block_k,
      max_group_n=max_group_n,
      group_n=group_n,
      k_steps=k_steps,
      vmem_limit_bytes=vmem_limit_bytes,
  )
  assert isinstance(out, jax.Array)
  return out


def gate_up_swiglu_with_projections(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    *,
    gamma: jax.Array | None = None,
    epsilon: float = 1e-6,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    block_m: int = pallas_matmul.BM,
    block_n: int = pallas_matmul.BN,
    block_k: int = pallas_matmul.BK,
    max_group_n: int = pallas_norm_matmul.MAX_GROUP_N,
    group_n: int | None = None,
    k_steps: int = 1,
    vmem_limit_bytes: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """`gate_up_swiglu` also returning the bf16 `(gate, up)` projections.

  Args:
    x: See `gate_up_swiglu`.
    w_gate: See `gate_up_swiglu`.
    w_up: See `gate_up_swiglu`.
    gamma: See `gate_up_swiglu`.
    epsilon: See `gate_up_swiglu`.
    interpret: See `gate_up_swiglu`.
    shape_invariant_numerics: See `gate_up_swiglu`.
    block_m: See `gate_up_swiglu`.
    block_n: See `gate_up_swiglu`.
    block_k: See `gate_up_swiglu`.
    max_group_n: See `gate_up_swiglu`.
    group_n: See `gate_up_swiglu`.
    k_steps: See `gate_up_swiglu`.
    vmem_limit_bytes: See `gate_up_swiglu`.

  Returns:
    `(act, gate, up)`, each `[M, F]` bf16.
  """
  out = _launch(
      x,
      w_gate,
      w_up,
      gamma=gamma,
      epsilon=epsilon,
      emit_gate_up=True,
      interpret=interpret,
      shape_invariant_numerics=shape_invariant_numerics,
      block_m=block_m,
      block_n=block_n,
      block_k=block_k,
      max_group_n=max_group_n,
      group_n=group_n,
      k_steps=k_steps,
      vmem_limit_bytes=vmem_limit_bytes,
  )
  assert isinstance(out, tuple)
  return out
