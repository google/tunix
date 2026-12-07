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
"""Op-bench cases: `qk_norm_rope`, `o_proj` and `down_proj` (Qwen3-8B, TP=4).

`qk_norm_rope` runs on one device with the per-rank shapes (`q [M, 8 * 128]`,
`k [M, 2 * 128]`; the op is column-parallel, so no collective is involved):

* `zero_tim`: `qwen3_model_canon.canon_qk_norm_rope` (one
  `pallas_qk_norm_rope` launch; Pallas backward via `qk_norm_rope_vjp`).
* `zero_tim_glue`: the pre-P2 path (`FUSED_QK_NORM_ROPE = False`):
  `_canon_rmsnorm_nd` on q and on k, then `apply_rope_canonical_qk` (XLA RoPE
  with `ROPE_PAD_ROWS` padding, `optimization_barrier`s and hard rounding).
* `xla`: the stock Qwen3 `RMSNorm` + `apply_rope`, fused freely by XLA.

Decode cases use the model's `[B=M, T=1]` view and train cases `[B=1, T=M]`
(the glue pads `T` to `ROPE_PAD_ROWS`, so the view matters for it). Every impl
derives `sin / cos` from the int32 positions inside the timed program.

Tokamax `deepseek_rope` is not a baseline: it rotates GPT-J interleaved pairs
and its `qnorm_rope` norm has no weight, so it does not compute Qwen3's
weighted q/k norm + half-split (NeoX) RoPE.

`o_proj` (`[M, 4096] x [4096, 4096]`) and `down_proj` (`[M, 12288] x
[12288, 4096]`) are contract-parallel at TP=4 on a 4-device mesh: activations
sharded on K (`P(None, 'tp')`), weights on rows (`P('tp', None)`), replicated
`[M, 4096]` bf16 output:

* `zero_tim`: `_contract_parallel_sum` with the canonical local matmul inside
  a `check_vma=False` shard_map, exactly as `CanonEinsum` / `CanonMLP` do; the
  reducer form (`_forward_tp_sum_mode`: GATHER / SCATTER / COLLECTIVE_MATMUL)
  is in the case note.
  Only the forward is Zero-TIM-specific: the backward is the transpose of one
  plain bf16 dot (`canonical_vjp.plain_matmul_pullback`, the default
  `CANON_MATMUL_VJP_PLAIN=1`) and the TP sum's VJP broadcasts the cotangent,
  so the gradients are bitwise those of the XLA baselines and any fwd+bwd
  delta comes from the forward.
* `xla`: local `jnp.dot` + `lax.psum` in a shard_map.
* `xla_gspmd`: `jnp.dot` of the sharded global arrays; GSPMD inserts the
  all-reduce (output constrained to replicated).
"""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
from tunix.experimental.zero_tim_kernel.bench.qwen3 import qwen3_model_canon as canon
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib as lib
from tunix.models.qwen3 import model as qwen3_stock

_TP = lib.TP
_D = lib.HEAD_DIM
_QH = lib.NUM_Q_HEADS // _TP  # 8 query heads per rank
_KH = lib.NUM_KV_HEADS // _TP  # 2 kv heads per rank
_EPS = lib.NORM_EPS
_THETA = int(lib.ROPE_THETA)  # the XLA RoPE functions take an int base
# Decode positions are drawn below this (a KV cache of this length).
_DECODE_MAX_POS = 1024
# The f64 matmul reference runs on the host; skip it above this many rows.
_REF_MAX_M = 4096


def _interpret(interpret: bool | None) -> bool:
  return canon.is_interpret_default() if interpret is None else interpret


def _invariance_sizes(m: int) -> tuple[int, ...]:
  return tuple(s for s in (1, 8) if s < m)


# ----------------------------------------------------------------------------
# qk_norm_rope
# ----------------------------------------------------------------------------


def _view(decode: bool, m: int) -> tuple[int, int]:
  """The model's `(B, T)` view of `m` rows."""
  return (m, 1) if decode else (1, m)


def _qk_zero_tim(q, k, gq, gk, pos, *, decode: bool, interpret: bool):
  """`canon_qk_norm_rope` (the P2 path, `FUSED_QK_NORM_ROPE = True`)."""
  b, t = _view(decode, int(q.shape[0]))
  q_out, k_out = canon.canon_qk_norm_rope(
      q.reshape(b, t, _QH, _D),
      k.reshape(b, t, _KH, _D),
      gq,
      gk,
      pos.reshape(b, t),
      norm_eps=_EPS,
      rope_theta=_THETA,
      interpret=interpret,
  )
  return q_out.reshape(b * t, -1), k_out.reshape(b * t, -1)


def _qk_glue(q, k, gq, gk, pos, *, decode: bool, interpret: bool):
  """`CanonAttention._norm_and_rope_glue` with `use_canon_rmsnorm/rope`."""
  b, t = _view(decode, int(q.shape[0]))
  norm = functools.partial(
      canon._canon_rmsnorm_nd,  # pylint: disable=protected-access
      norm_eps=_EPS,
      interpret=interpret,
      out_dtype=jnp.bfloat16,
  )
  q_n = norm(q.reshape(b, t, _QH, _D), gq)
  k_n = norm(k.reshape(b, t, _KH, _D), gk)
  q_out, k_out = canon.apply_rope_canonical_qk(
      q_n, k_n, pos.reshape(b, t), head_dim=_D, rope_theta=_THETA
  )
  return q_out.reshape(b * t, -1), k_out.reshape(b * t, -1)


def _stock_rmsnorm(x: jax.Array, w: jax.Array) -> jax.Array:
  """The arithmetic of `qwen3_stock.RMSNorm.__call__` (bf16 activations)."""
  x = jnp.astype(x, jnp.float32)
  rms = jnp.sqrt(jnp.mean(x**2, axis=-1, keepdims=True) + _EPS)
  return jnp.astype(jnp.astype(w, jnp.float32) * (x / rms), jnp.bfloat16)


def _qk_xla(q, k, gq, gk, pos, *, decode: bool):
  """Stock `Attention.block`: `q_norm / k_norm` then `apply_rope` (XLA)."""
  b, t = _view(decode, int(q.shape[0]))
  pos = pos.reshape(b, t)
  q_out = qwen3_stock.apply_rope(
      _stock_rmsnorm(q.reshape(b, t, _QH, _D), gq),
      pos,
      head_dim=_D,
      rope_theta=_THETA,
  )
  k_out = qwen3_stock.apply_rope(
      _stock_rmsnorm(k.reshape(b, t, _KH, _D), gk),
      pos,
      head_dim=_D,
      rope_theta=_THETA,
  )
  return q_out.reshape(b * t, -1), k_out.reshape(b * t, -1)


def _qk_reference(q, k, gq, gk, pos):
  """float64 RMSNorm (gamma) + half-split RoPE, no intermediate rounding."""
  pos = np.asarray(pos, np.float64).reshape(-1)
  half = _D // 2
  timescale = _THETA ** (2 * np.arange(half, dtype=np.float64) / _D)
  angle = pos[:, None] / timescale[None, :]
  cos = np.cos(angle)[:, None, :]
  sin = np.sin(angle)[:, None, :]

  def one(x, g):
    r = x.shape[0]
    x = np.asarray(x, np.float64).reshape(r, -1, _D)
    g = np.asarray(g, np.float64)
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + _EPS) * g
    y1, y2 = y[..., :half], y[..., half:]
    out = np.concatenate([y1 * cos - y2 * sin, y2 * cos + y1 * sin], axis=-1)
    return out.reshape(r, -1)

  return one(q, gq), one(k, gk)


def _qk_make_args(key: jax.Array, *, m: int, decode: bool) -> tuple[Any, ...]:
  kq, kk, kgq, kgk, kp = jax.random.split(key, 5)
  q = lib.random_bf16(kq, (m, _QH * _D))
  k = lib.random_bf16(kk, (m, _KH * _D))
  gq = (1.0 + 0.1 * jax.random.normal(kgq, (_D,))).astype(jnp.bfloat16)
  gk = (1.0 + 0.1 * jax.random.normal(kgk, (_D,))).astype(jnp.bfloat16)
  if decode:
    pos = jax.random.randint(kp, (m,), 0, _DECODE_MAX_POS, jnp.int32)
  else:
    pos = jnp.arange(m, dtype=jnp.int32)
  return tuple(jax.device_put(x) for x in (q, k, gq, gk, pos))


def qk_norm_rope_case(
    label: str, m: int, *, interpret: bool | None = None
) -> lib.OpCase:
  """`qk_norm_rope` at `m` rows; `decode_*` labels use the `[M, 1]` view."""
  decode = label.startswith('decode')
  interp = _interpret(interpret)
  make_args = functools.partial(_qk_make_args, m=m, decode=decode)
  sizes = _invariance_sizes(m)

  def invariance(fn: Callable[..., Any], key: jax.Array) -> dict[str, bool]:
    if not sizes:
      return {}
    args = make_args(key)
    return {
        'rows': lib.rows_invariant(fn, args, row_argnums=(0, 1, 4), sizes=sizes)
    }

  b, t = _view(decode, m)
  return lib.OpCase(
      op='qk_norm_rope',
      label=label,
      make_args=make_args,
      impls=(
          lib.Impl(
              lib.ZERO_TIM,
              functools.partial(_qk_zero_tim, decode=decode, interpret=interp),
          ),
          lib.Impl(
              'zero_tim_glue',
              functools.partial(_qk_glue, decode=decode, interpret=interp),
          ),
          lib.Impl('xla', functools.partial(_qk_xla, decode=decode)),
      ),
      grad_argnums=(0, 1, 2, 3),
      invariance=invariance,
      reference=_qk_reference,
      note=(
          f'{label}: 1 device, per-rank q [{m}, {_QH * _D}] k [{m},'
          f' {_KH * _D}], view [B={b}, T={t}]'
      ),
  )


# ----------------------------------------------------------------------------
# o_proj / down_proj (contract-parallel TP sum)
# ----------------------------------------------------------------------------

_A_SPEC = P(None, 'tp')
_W_SPEC = P('tp', None)


def _contract_zero_tim(a, w, *, mesh, interpret: bool):
  """`CanonEinsum` (o_proj) / `CanonMLP._linear_proj` (down_proj), Zero-TIM."""
  rows = int(a.shape[0])

  def local_mm(a2: jax.Array, w2: jax.Array) -> jax.Array:
    return canon._canon_matmul_2d(  # pylint: disable=protected-access
        a2,
        w2,
        contract=lib.CONTRACT,
        interpret=interpret,
        out_dtype=jnp.bfloat16,
    )

  def local(a_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
    return canon._contract_parallel_sum(  # pylint: disable=protected-access
        a_loc, w_loc, local_mm, tp_size=_TP, rows=rows
    )

  return jax.shard_map(
      local,
      mesh=mesh,
      in_specs=(_A_SPEC, _W_SPEC),
      out_specs=P(None, None),
      check_vma=False,
  )(a, w)


def _contract_xla(a, w, *, mesh):
  """Local bf16 `jnp.dot` + `lax.psum` (the model's non-fixed-order form)."""

  def local(a_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
    return lax.psum(jnp.dot(a_loc, w_loc), 'tp')

  return jax.shard_map(
      local,
      mesh=mesh,
      in_specs=(_A_SPEC, _W_SPEC),
      out_specs=P(None, None),
  )(a, w)


def _contract_xla_gspmd(a, w, *, mesh):
  """`jnp.dot` of the sharded arrays; GSPMD partitions and all-reduces."""
  return lax.with_sharding_constraint(
      jnp.dot(a, w), NamedSharding(mesh, P(None, None))
  )


def _contract_reference(a, w):
  return np.asarray(a, np.float64) @ np.asarray(w, np.float64)


def _contract_make_args(
    key: jax.Array, *, mesh, m: int, k: int, n: int
) -> tuple[jax.Array, jax.Array]:
  ka, kw = jax.random.split(key)
  a = lib.random_bf16(ka, (m, k))
  w = lib.random_bf16(kw, (k, n), scale=k**-0.5)
  return lib.put(a, mesh, *_A_SPEC), lib.put(w, mesh, *_W_SPEC)


def contract_parallel_case(
    op: str,
    label: str,
    m: int,
    *,
    k: int,
    n: int = lib.HIDDEN,
    mesh: jax.sharding.Mesh | None = None,
    interpret: bool | None = None,
) -> lib.OpCase:
  """`[m, k] x [k, n]` contract-parallel over the mesh's `tp` axis."""
  mesh = lib.tp_mesh() if mesh is None else mesh
  interp = _interpret(interpret)
  make_args = functools.partial(_contract_make_args, mesh=mesh, m=m, k=k, n=n)
  sizes = _invariance_sizes(m)

  def invariance(fn: Callable[..., Any], key: jax.Array) -> dict[str, bool]:
    if not sizes:
      return {}
    args = make_args(key)
    return {'rows': lib.rows_invariant(fn, args, row_argnums=(0,), sizes=sizes)}

  mode = canon._forward_tp_sum_mode(m)  # pylint: disable=protected-access
  return lib.OpCase(
      op=op,
      label=label,
      make_args=make_args,
      impls=(
          lib.Impl(
              lib.ZERO_TIM,
              functools.partial(
                  _contract_zero_tim, mesh=mesh, interpret=interp
              ),
          ),
          lib.Impl('xla', functools.partial(_contract_xla, mesh=mesh)),
          lib.Impl(
              'xla_gspmd', functools.partial(_contract_xla_gspmd, mesh=mesh)
          ),
      ),
      grad_argnums=(0, 1),
      mesh=mesh,
      invariance=invariance,
      reference=_contract_reference if m <= _REF_MAX_M else None,
      note=(
          f'{label}: TP={_TP} [{m}, {k}] x [{k}, {n}], zero_tim TP-sum'
          f' mode={mode}'
      ),
  )


def cases(
    sweep: list[tuple[str, int]] | None = None,
    *,
    interpret: bool | None = None,
) -> list[lib.OpCase]:
  """All cases over `sweep` (default `lib.m_sweep()`)."""
  sweep = lib.m_sweep() if sweep is None else sweep
  mesh = lib.tp_mesh()
  out = [qk_norm_rope_case(lb, m, interpret=interpret) for lb, m in sweep]
  out += [
      contract_parallel_case(
          'o_proj', lb, m, k=lib.HIDDEN, mesh=mesh, interpret=interpret
      )
      for lb, m in sweep
  ]
  out += [
      contract_parallel_case(
          'down_proj', lb, m, k=lib.INTERMEDIATE, mesh=mesh, interpret=interpret
      )
      for lb, m in sweep
  ]
  return out
