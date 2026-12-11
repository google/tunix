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
"""Axis-agnostic SSOT canonical Qwen3 layer primitives for Zero-TIM.

This module provides stateless, axis-parameterized implementations of every
canonical Qwen3 Dense and MoE operator so both Tunix (`Qwen3Canon`, mesh axes
`('fsdp', 'tp')`) and vLLM-TPU (`tpu-inference`, mesh axes `('data', 'model')`
or 7D `ShardingAxisNameBase`) execute the identical Pallas kernels, tile
schedules, virtual-shard TP reduction trees, and `bf16` rounding points.

All operators take an explicit `CanonicalAxisSpec` (never thread-local global
axis state) and fail fast on unsupported mesh topologies or shapes.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import dataclasses
import math
from typing import Literal

import jax
from jax import lax
from jax.interpreters import pxla
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_kernel import canonical_logsoftmax
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import fixed_lm_head
from tunix.experimental.zero_tim_kernel import fixed_order_reduce
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import pallas_qk_norm_rope
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel.moe import moe_block
from tunix.experimental.zero_tim_kernel.moe import moe_params

MeshLike = jax.sharding.Mesh | jax.sharding.AbstractMesh
AxisSpec = str | tuple[str, ...] | None
LmHeadEndpoint = Literal["tied_embed", "untied_lm_head"]

FORWARD_TP_SUM_SCATTER_MIN_M = 4096
_TPU_LANES = 128


def resolve_qwen3_contract(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    num_kv_heads: int,
    head_dim: int,
    vocab_size: int,
    tp_size: int = 1,
) -> model_contracts.ModelContract:
  """Returns a registered `ModelContract` or builds the matching Qwen3 contract."""
  for contract in model_contracts.CONTRACTS.values():
    if (
        contract.hidden_size == hidden_size
        and contract.intermediate_size == intermediate_size
        and contract.num_attention_heads == num_attention_heads
        and contract.num_kv_heads == num_kv_heads
        and contract.head_dim == head_dim
        and contract.tp_size == tp_size
        and contract.vocab_size == vocab_size
    ):
      return contract
  tiles = (128, 256, 256) if (hidden_size >= 1024 and tp_size <= 4) else (128, 128, 128)
  return model_contracts.build_contract(
      f"qwen3_d{hidden_size}_f{intermediate_size}_tp{tp_size}",
      hidden_size=hidden_size,
      intermediate_size=intermediate_size,
      num_attention_heads=num_attention_heads,
      num_kv_heads=num_kv_heads,
      head_dim=head_dim,
      tp_size=tp_size,
      tiles=tiles,
      vocab_size=vocab_size,
  )


def _normalize_axes(axes: AxisSpec) -> tuple[str, ...]:
  if axes is None:
    return ()
  if isinstance(axes, str):
    return (axes,)
  return tuple(axes)


@dataclasses.dataclass(frozen=True)
class CanonicalAxisSpec:
  """Explicit mesh and sharding-axis contract for canonical Qwen3 ops.

  Attributes:
    mesh: Active JAX physical or abstract mesh, or `None` for single-device.
    tp_axis: Head / MLP tensor-parallel axis name(s) (e.g. `'tp'` in Tunix,
      `'model'` or `ShardingAxisName.ATTN_HEAD` in `tpu-inference`). At most one
      axis may have size > 1 on `mesh`.
    data_axes: Row / token data-parallel axis name(s) (e.g. `('dp', 'fsdp')` in
      Tunix or `ShardingAxisName.ATTN_DATA` in `tpu-inference`).
    ep_axes: Expert-parallel axis name(s) (used by MoE layers).
    vocab_axes: Vocabulary-parallel axis name(s) for LM head / log-softmax.
    virtual_tp_shards: Optional total contract-parallel shard count decoupling
      physical TP degrees between trainer and sampler.
  """

  mesh: MeshLike | None
  tp_axis: AxisSpec = "tp"
  data_axes: tuple[str, ...] = ()
  ep_axes: tuple[str, ...] = ()
  vocab_axes: AxisSpec = "tp"
  virtual_tp_shards: int | None = None

  def _active_axes(self, axes: AxisSpec) -> tuple[str, ...]:
    if self.mesh is None or self.mesh.empty:
      return ()
    manual = set(self.mesh.manual_axes)
    return tuple(
        ax
        for ax in _normalize_axes(axes)
        if ax in self.mesh.shape
        and ax not in manual
        and int(self.mesh.shape[ax]) > 1
    )

  def resolve_tp_axis(self) -> tuple[str | None, int]:
    """Returns `(single_tp_axis, tp_size)`; fails fast on >1 active TP axis."""
    active = self._active_axes(self.tp_axis)
    if not active:
      return None, 1
    if len(active) > 1:
      raise ValueError(
          "Zero-TIM fixed_order_reduce requires at most one non-trivial TP"
          f" axis, got active axes {active} on mesh {self.mesh}."
      )
    ax = active[0]
    assert self.mesh is not None
    return ax, int(self.mesh.shape[ax])

  def resolve_data_axes(self) -> tuple[tuple[str, ...], int]:
    """Returns `(active_data_axes, dp_size)`."""
    active = self._active_axes(self.data_axes)
    if not active:
      return (), 1
    assert self.mesh is not None
    return active, math.prod(int(self.mesh.shape[ax]) for ax in active)

  def resolve_vocab_axis(
      self, *, exclude: tuple[str, ...] = ()
  ) -> tuple[str | None, int]:
    """Returns `(single_vocab_axis, vocab_tp_size)` disjoint from `exclude`."""
    excluded = set(exclude)
    active = tuple(
        ax for ax in self._active_axes(self.vocab_axes) if ax not in excluded
    )
    if not active:
      return None, 1
    if len(active) > 1:
      raise ValueError(
          "Zero-TIM vocab-parallel head/log-softmax requires at most one"
          f" non-trivial vocab axis, got {active} (excluding {exclude}) on mesh"
          f" {self.mesh}."
      )
    ax = active[0]
    assert self.mesh is not None
    return ax, int(self.mesh.shape[ax])

  def mesh_context(self) -> contextlib.AbstractContextManager[object]:
    """Sets the physical mesh when not already active (safe under `jax.jit`)."""
    if (
        self.mesh is None
        or self.mesh.empty
        or isinstance(self.mesh, jax.sharding.AbstractMesh)
    ):
      return contextlib.nullcontext()
    if jax.sharding.get_abstract_mesh() == self.mesh.abstract_mesh:
      return contextlib.nullcontext()
    if pxla.thread_resources.env.physical_mesh == self.mesh:
      return contextlib.nullcontext()
    if not jax.core.trace_ctx.is_top_level():
      return self.mesh
    return jax.set_mesh(self.mesh)

  @classmethod
  def from_tunix_mesh(
      cls,
      mesh: MeshLike | None,
      *,
      tp_axis: str = "tp",
      data_axes: tuple[str, ...] = ("dp", "fsdp"),
      ep_axes: tuple[str, ...] = ("fsdp", "tp"),
      virtual_tp_shards: int | None = None,
  ) -> CanonicalAxisSpec:
    return cls(
        mesh=mesh,
        tp_axis=tp_axis,
        data_axes=data_axes,
        ep_axes=ep_axes,
        vocab_axes=tp_axis,
        virtual_tp_shards=virtual_tp_shards,
    )

  @classmethod
  def from_tpu_inference_axes(
      cls,
      mesh: MeshLike | None,
      *,
      tp_axes: AxisSpec,
      data_axes: AxisSpec,
      ep_axes: AxisSpec,
      vocab_axes: AxisSpec,
      virtual_tp_shards: int | None = None,
  ) -> CanonicalAxisSpec:
    return cls(
        mesh=mesh,
        tp_axis=tp_axes,
        data_axes=_normalize_axes(data_axes),
        ep_axes=_normalize_axes(ep_axes),
        vocab_axes=vocab_axes,
        virtual_tp_shards=virtual_tp_shards,
    )


def _row_spec_for(
    axes: CanonicalAxisSpec, rows: int, *, sharded_rows: bool
) -> tuple[str, ...] | None:
  if not sharded_rows:
    return None
  data_axes, dp_size = axes.resolve_data_axes()
  if not data_axes:
    return None
  if rows % dp_size != 0:
    raise ValueError(
        f"Row count {rows} is not divisible by active data_axes={data_axes}"
        f" (dp_size={dp_size})."
    )
  return data_axes


def hard_add(a: jax.Array, b: jax.Array) -> jax.Array:
  """`hard_bf16_add` invariant to `--xla_allow_excess_precision`."""
  return fixed_order_reduce.hard_bf16_add(a, b)


def canon_residual_add(a: jax.Array, b: jax.Array) -> jax.Array:
  """Canonical residual connection `bf16(f32(a) + f32(b))` with hard round."""
  return fixed_order_reduce.hard_bf16_add(a, b)


def virtual_shards_per_rank(
    tp_size: int,
    k_local: int,
    *,
    virtual_tp_shards: int | None = None,
    split_units: int | None = None,
) -> int:
  """Virtual contract-parallel shards per physical TP rank.

  Matches `qwen3_model_canon.virtual_shards_per_rank`: when
  `virtual_tp_shards` is `None`, `tp_size > 1` uses `1` shard per rank, and
  `tp_size == 1` defaults to `2` virtual shards whenever the site admits an
  even 2-way split (`units >= 2` for heads or `>= 256` for MLP width).

  Args:
    tp_size: Physical TP degree (`>= 1`).
    k_local: Per-rank contracted width.
    virtual_tp_shards: Optional explicit total virtual shard count.
    split_units: Optional coarse unit count (e.g. `num_heads` for `o_proj`).

  Returns:
    Virtual shard count per physical rank (`>= 1`).
  """
  tp = max(1, int(tp_size))
  if virtual_tp_shards is None:
    if tp > 1:
      return 1
    units = k_local if split_units is None else split_units
    min_units = 256 if split_units is None else 2
    if units >= min_units and units % 2 == 0 and k_local % 2 == 0:
      return 2
    return 1
  shards = int(virtual_tp_shards)
  if shards < tp or shards % tp:
    raise ValueError(
        f"virtual_tp_shards={shards} must be a positive multiple of TP={tp}."
    )
  per_rank = shards // tp
  if k_local % per_rank:
    raise ValueError(
        f"Contracted width {k_local} is not divisible by {per_rank} virtual"
        f" shards (virtual_tp_shards={shards}, TP={tp})."
    )
  return per_rank


def _virtual_partials(
    a2: jax.Array,
    w2: jax.Array,
    per_rank: int,
    local_mm: Callable[[jax.Array, jax.Array], jax.Array],
) -> tuple[jax.Array, ...]:
  m, k = map(int, a2.shape)
  n = int(w2.shape[1])
  ks = k // per_rank
  a_tp = a2.reshape(m, per_rank, ks)
  w_tp = w2.reshape(per_rank, ks, n)
  return tuple(local_mm(a_tp[:, j, :], w_tp[j, :, :]) for j in range(per_rank))


def _fixed_order_tp_sum_with_vjp(
    partial: jax.Array | tuple[jax.Array, ...],
    axis_name: str | None,
    count: int,
    *,
    mode: str,
) -> jax.Array:
  """Rank-ordered `bf16` TP sum with full-cotangent backward broadcast."""
  if axis_name is None and count != 1:
    raise ValueError(f"axis_name is required when count={count} != 1.")
  per_rank = len(partial) if isinstance(partial, tuple) else None

  @jax.custom_vjp
  def op(p):
    return fixed_order_reduce.fixed_order_tp_sum(
        p, axis_name or "", count, mode=mode, add=hard_add
    )

  def fwd(p):
    return op(p), None

  def bwd(_, cotangent):
    full = cotangent * jnp.asarray(count, dtype=cotangent.dtype)
    if per_rank is not None:
      return ((full,) * per_rank,)
    return (full,)

  op.defvjp(fwd, bwd)
  return op(partial)


def contract_parallel_sum(
    a2: jax.Array,
    w2: jax.Array,
    local_mm: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    tp_axis: str | None,
    tp_size: int,
    rows: int,
    virtual_tp_shards: int | None = None,
    split_units: int | None = None,
    scatter_min_m: int | None = FORWARD_TP_SUM_SCATTER_MIN_M,
) -> jax.Array:
  """Fixed-order TP sum of a contract-parallel site (`o_proj` / `down_proj`)."""
  per_rank = virtual_shards_per_rank(
      tp_size,
      int(a2.shape[1]),
      virtual_tp_shards=virtual_tp_shards,
      split_units=split_units,
  )
  if per_rank == 1 and tp_size == 1:
    return local_mm(a2, w2)
  partials = (
      local_mm(a2, w2)
      if per_rank == 1
      else _virtual_partials(a2, w2, per_rank, local_mm)
  )
  mode = (
      fixed_order_reduce.SCATTER
      if (scatter_min_m is not None and rows >= scatter_min_m)
      else fixed_order_reduce.GATHER
  )
  return _fixed_order_tp_sum_with_vjp(
      partials,
      tp_axis if tp_size > 1 else None,
      tp_size,
      mode=mode,
  )


def _canon_matmul_2d(
    x_2d: jax.Array,
    w_2d: jax.Array,
    *,
    contract: model_contracts.ModelContract,
    interpret: bool,
    out_dtype: jax.typing.DTypeLike,
) -> jax.Array:
  x_bf16 = x_2d.astype(jnp.bfloat16)
  w_bf16 = w_2d.astype(jnp.bfloat16)

  def forward(a: jax.Array, b: jax.Array) -> jax.Array:
    return padded_matmul.matmul(
        a,
        b,
        contract=contract,
        interpret=interpret,
    )

  return canonical_vjp.matmul(x_bf16, w_bf16, forward=forward).astype(out_dtype)


def canon_rmsnorm_2d(
    x_2d: jax.Array,  # [M, D]
    weight: jax.Array,  # [D]
    *,
    norm_eps: float,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Canonical Pallas RMSNorm over 2D `[M, D]` rows."""
  m, f = map(int, x_2d.shape)
  if f % pallas_rmsnorm.BF != 0:
    raise ValueError(
        f"canon_rmsnorm_2d requires hidden_size % {pallas_rmsnorm.BF} == 0, got"
        f" {f}."
    )
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)
  x_cast = x_2d.astype(jnp.bfloat16)
  w_cast = weight.astype(jnp.bfloat16)

  def _local(a: jax.Array, g: jax.Array) -> jax.Array:
    def _fwd(x_: jax.Array, w_: jax.Array) -> jax.Array:
      return pallas_rmsnorm.rmsnorm(
          x_,
          w_,
          epsilon=norm_eps,
          interpret=interpret,
          shape_invariant_numerics=True,
      )

    return canonical_vjp.rmsnorm(
        a, g, epsilon=norm_eps, forward=_fwd
    ).astype(out_dtype)

  if axes.mesh is not None and (row_spec is not None or axes.mesh.size > 1):
    in_spec = P(row_spec, None)
    return jax.shard_map(
        _local,
        mesh=axes.mesh,
        in_specs=(in_spec, P(None)),
        out_specs=in_spec,
        check_vma=False,
    )(x_cast, w_cast)
  return _local(x_cast, w_cast)


def canon_qkv_proj_2d(
    x_2d: jax.Array,  # [M, D]
    w_q: jax.Array,  # [D, QH, H]
    w_k: jax.Array,  # [D, KH, H]
    w_v: jax.Array,  # [D, KH, H]
    *,
    input_norm_w: jax.Array | None,  # [D] or None
    norm_eps: float,
    contract: model_contracts.ModelContract,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Fused canonical (optional RMSNorm +) Q/K/V projection over `[M, D]` rows.

  Uses `canonical_vjp.fused_norm_matmul_split` when `input_norm_w` is supplied
  and `norm_matmul_admits(D, contract)` holds; otherwise runs standalone
  `canon_rmsnorm_2d` (if `input_norm_w` is provided) followed by
  `canonical_vjp.fused_matmul`.

  Returns:
    `(q, k, v)` of shapes `[M, QH, H]`, `[M, KH, H]`, `[M, KH, H]`.
  """
  m, d = map(int, x_2d.shape)
  _, q_heads, head_dim = map(int, w_q.shape)
  _, kv_heads, _ = map(int, w_k.shape)
  tp_axis, tp_size = axes.resolve_tp_axis()
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)

  use_fused_norm = input_norm_w is not None and canonical_vjp.norm_matmul_admits(
      d, contract
  )
  if input_norm_w is not None and not use_fused_norm:
    x_in = canon_rmsnorm_2d(
        x_2d,
        input_norm_w,
        norm_eps=norm_eps,
        axes=axes,
        interpret=interpret,
        sharded_rows=sharded_rows,
        out_dtype=out_dtype,
    )
    gamma = None
  else:
    x_in = x_2d.astype(out_dtype)
    gamma = None if input_norm_w is None else input_norm_w.astype(out_dtype)

  wq = w_q.astype(out_dtype)
  wk = w_k.astype(out_dtype)
  wv = w_v.astype(out_dtype)

  def _qkv_local(
      x_loc: jax.Array,
      wq_loc: jax.Array,
      wk_loc: jax.Array,
      wv_loc: jax.Array,
      g_loc: jax.Array | None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    m_loc = int(x_loc.shape[0])
    qh_loc = int(wq_loc.shape[1])
    kh_loc = int(wk_loc.shape[1])
    q_dim = qh_loc * head_dim
    kv_dim = kh_loc * head_dim
    ws = (
        wq_loc.reshape(d, q_dim),
        wk_loc.reshape(d, kv_dim),
        wv_loc.reshape(d, kv_dim),
    )
    if g_loc is not None:
      q_2d, k_2d, v_2d = canonical_vjp.fused_norm_matmul_split(
          x_loc,
          g_loc,
          ws,
          norm_eps=norm_eps,
          contract=contract,
          interpret=interpret,
          out_dtype=out_dtype,
      )
    else:
      qkv = canonical_vjp.fused_matmul(
          x_loc,
          ws,
          contract=contract,
          interpret=interpret,
          out_dtype=out_dtype,
      )
      q_2d, k_2d, v_2d = jnp.split(qkv, [q_dim, q_dim + kv_dim], axis=1)
    return (
        q_2d.reshape(m_loc, qh_loc, head_dim),
        k_2d.reshape(m_loc, kh_loc, head_dim),
        v_2d.reshape(m_loc, kh_loc, head_dim),
    )

  if axes.mesh is not None and (tp_size > 1 or row_spec is not None):
    if tp_size > 1 and (q_heads % tp_size != 0 or kv_heads % tp_size != 0):
      raise ValueError(
          f"Head counts (qh={q_heads}, kh={kv_heads}) must be divisible by"
          f" TP={tp_size}."
      )
    return jax.shard_map(
        _qkv_local,
        mesh=axes.mesh,
        in_specs=(
            P(row_spec, None),
            P(None, tp_axis, None),
            P(None, tp_axis, None),
            P(None, tp_axis, None),
            P(None) if gamma is not None else None,
        ),
        out_specs=(
            P(row_spec, tp_axis, None),
            P(row_spec, tp_axis, None),
            P(row_spec, tp_axis, None),
        ),
        check_vma=False,
    )(x_in, wq, wk, wv, gamma)
  return _qkv_local(x_in, wq, wk, wv, gamma)


def canon_qk_norm_rope_2d(
    q_raw: jax.Array,  # [M, QH, H]
    k_raw: jax.Array,  # [M, KH, H]
    positions: jax.Array,  # [M]
    w_q_norm: jax.Array,  # [H]
    w_k_norm: jax.Array,  # [H]
    *,
    norm_eps: float,
    rope_theta: float,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Fused single-launch QK RMSNorm + RoPE (`head_dim == 128`) over `[M, H]`."""
  m, qh, head_dim = map(int, q_raw.shape)
  _, kh, k_head_dim = map(int, k_raw.shape)
  if head_dim != pallas_qk_norm_rope.HEAD_DIM or k_head_dim != head_dim:
    raise ValueError(
        f"canon_qk_norm_rope_2d requires head_dim={pallas_qk_norm_rope.HEAD_DIM}"
        f", got q={head_dim}, k={k_head_dim}."
    )
  tp_axis, tp_size = axes.resolve_tp_axis()
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)

  def _local(
      q_loc: jax.Array,
      k_loc: jax.Array,
      gq: jax.Array,
      gk: jax.Array,
      pos_loc: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    m_loc, qh_loc, _ = map(int, q_loc.shape)
    kh_loc = int(k_loc.shape[1])
    q_out, k_out = pallas_qk_norm_rope.qk_norm_rope_vjp(
        q_loc.reshape(m_loc, qh_loc * head_dim).astype(jnp.bfloat16),
        k_loc.reshape(m_loc, kh_loc * head_dim).astype(jnp.bfloat16),
        gq.astype(jnp.bfloat16),
        gk.astype(jnp.bfloat16),
        pos_loc,
        epsilon=norm_eps,
        rope_theta=rope_theta,
        interpret=interpret,
    )
    return (
        q_out.reshape(m_loc, qh_loc, head_dim),
        k_out.reshape(m_loc, kh_loc, head_dim),
    )

  if axes.mesh is not None and (tp_size > 1 or row_spec is not None):
    if tp_size > 1 and (qh % tp_size != 0 or kh % tp_size != 0):
      raise ValueError(
          f"Head counts (qh={qh}, kh={kh}) must be divisible by TP={tp_size}."
      )
    qkv_spec = P(row_spec, tp_axis, None)
    return jax.shard_map(
        _local,
        mesh=axes.mesh,
        in_specs=(qkv_spec, qkv_spec, P(None), P(None), P(row_spec)),
        out_specs=(qkv_spec, qkv_spec),
        check_vma=False,
    )(q_raw, k_raw, w_q_norm, w_k_norm, positions)
  return _local(q_raw, k_raw, w_q_norm, w_k_norm, positions)


def canon_o_proj_2d(
    attn_out: jax.Array,  # [M, QH, H]
    w_o: jax.Array,  # [QH, H, D]
    *,
    contract: model_contracts.ModelContract,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Canonical row-parallel O projection + fixed-order TP sum over `[M, D]`."""
  m, n_heads, head_dim = map(int, attn_out.shape)
  d = int(w_o.shape[2])
  tp_axis, tp_size = axes.resolve_tp_axis()
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)
  x_arr = attn_out.astype(out_dtype)
  w_arr = w_o.astype(out_dtype)

  def _local_mm(a: jax.Array, b: jax.Array) -> jax.Array:
    return _canon_matmul_2d(
        a, b, contract=contract, interpret=interpret, out_dtype=jnp.bfloat16
    )

  def _local(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
    m_loc, nh_loc, _ = map(int, x_loc.shape)
    a2 = x_loc.reshape(m_loc, nh_loc * head_dim).astype(jnp.bfloat16)
    w2 = w_loc.reshape(nh_loc * head_dim, d).astype(jnp.bfloat16)
    acc = contract_parallel_sum(
        a2,
        w2,
        _local_mm,
        tp_axis=tp_axis,
        tp_size=tp_size,
        rows=m_loc,
        virtual_tp_shards=axes.virtual_tp_shards,
        split_units=nh_loc if tp_size == 1 else None,
    )
    return acc.astype(out_dtype)

  if axes.mesh is not None and (tp_size > 1 or row_spec is not None):
    if tp_size > 1 and n_heads % tp_size != 0:
      raise ValueError(
          f"num_heads={n_heads} must be divisible by TP={tp_size}."
      )
    return jax.shard_map(
        _local,
        mesh=axes.mesh,
        in_specs=(P(row_spec, tp_axis, None), P(tp_axis, None, None)),
        out_specs=P(row_spec, None),
        check_vma=False,
    )(x_arr, w_arr)
  return _local(x_arr, w_arr)


def canon_dense_mlp_2d(
    x_2d: jax.Array,  # [M, D]
    w_gate: jax.Array,  # [D, F]
    w_up: jax.Array,  # [D, F]
    w_down: jax.Array,  # [F, D]
    *,
    post_norm_w: jax.Array | None,  # [D] or None
    norm_eps: float,
    contract: model_contracts.ModelContract,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Canonical (optional Post-Norm +) fused Gate/Up SwiGLU + Down projection."""
  m, d_in = map(int, x_2d.shape)
  f_dim = int(w_gate.shape[1])
  tp_axis, tp_size = axes.resolve_tp_axis()
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)

  use_fused_norm = post_norm_w is not None and canonical_vjp.norm_matmul_admits(
      d_in, contract
  )
  if post_norm_w is not None and not use_fused_norm:
    x_in = canon_rmsnorm_2d(
        x_2d,
        post_norm_w,
        norm_eps=norm_eps,
        axes=axes,
        interpret=interpret,
        sharded_rows=sharded_rows,
        out_dtype=out_dtype,
    )
    gamma = None
  else:
    x_in = x_2d.astype(out_dtype)
    gamma = None if post_norm_w is None else post_norm_w.astype(out_dtype)

  wg = w_gate.astype(out_dtype)
  wu = w_up.astype(out_dtype)
  wd = w_down.astype(out_dtype)

  def _local_mm(a: jax.Array, b: jax.Array) -> jax.Array:
    return _canon_matmul_2d(
        a, b, contract=contract, interpret=interpret, out_dtype=jnp.bfloat16
    )

  def _local_gate_up_swiglu(
      x_loc: jax.Array,
      wg_loc: jax.Array,
      wu_loc: jax.Array,
      g_loc: jax.Array | None,
  ) -> jax.Array:
    return canonical_vjp.fused_gate_up_swiglu(
        x_loc,
        wg_loc,
        wu_loc,
        gamma=g_loc,
        norm_eps=norm_eps,
        contract=contract,
        interpret=interpret,
        out_dtype=out_dtype,
    )

  def _local_down(act_loc: jax.Array, wd_loc: jax.Array) -> jax.Array:
    m_loc = int(act_loc.shape[0])
    acc = contract_parallel_sum(
        act_loc.astype(jnp.bfloat16),
        wd_loc.astype(jnp.bfloat16),
        _local_mm,
        tp_axis=tp_axis,
        tp_size=tp_size,
        rows=m_loc,
        virtual_tp_shards=axes.virtual_tp_shards,
    )
    return acc.astype(out_dtype)

  if axes.mesh is not None and (tp_size > 1 or row_spec is not None):
    if tp_size > 1 and f_dim % tp_size != 0:
      raise ValueError(
          f"intermediate_size={f_dim} must be divisible by TP={tp_size}."
      )
    act = jax.shard_map(
        _local_gate_up_swiglu,
        mesh=axes.mesh,
        in_specs=(
            P(row_spec, None),
            P(None, tp_axis),
            P(None, tp_axis),
            P(None) if gamma is not None else None,
        ),
        out_specs=P(row_spec, tp_axis),
        check_vma=False,
    )(x_in, wg, wu, gamma)
    return jax.shard_map(
        _local_down,
        mesh=axes.mesh,
        in_specs=(P(row_spec, tp_axis), P(tp_axis, None)),
        out_specs=P(row_spec, None),
        check_vma=False,
    )(act, wd)

  act = _local_gate_up_swiglu(x_in, wg, wu, gamma)
  return _local_down(act, wd)


def canon_moe_block_2d(
    x_mid_2d: jax.Array,  # [M, D]
    h2_2d: jax.Array,  # [M, D]
    w_router: jax.Array,  # [D, E]
    w_gate: jax.Array,  # [E, D, F]
    w_up: jax.Array,  # [E, D, F]
    w_down: jax.Array,  # [E, F, D]
    *,
    top_k: int,
    row_mask_1d: jax.Array | None,  # [M] bool
    axes: CanonicalAxisSpec,
    interpret: bool,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> jax.Array:
  """Canonical full-mesh EP MoE block computing `bf16(x_mid + MoE(h2))`."""
  params = moe_params.MoeParams(
      w_router=w_router,
      w_gate=w_gate,
      w_up=w_up,
      w_down=w_down,
  )
  x_mid_f32 = fixed_order_reduce.hard_upcast(x_mid_2d)[None, :, :]
  h2_bf16 = h2_2d.astype(out_dtype)[None, :, :]
  rm = None if row_mask_1d is None else row_mask_1d[None, :]
  with axes.mesh_context():
    out = moe_block.moe_block(
        x_mid_f32,
        h2_bf16,
        params,
        top_k=top_k,
        interpret=interpret,
        row_mask=rm,
    )
  return out[0].astype(out_dtype)


def _lm_head_weight_is_column_major(
    endpoint: LmHeadEndpoint, vocab_local: int
) -> bool:
  if endpoint == "tied_embed":
    return True
  if endpoint == "untied_lm_head":
    return vocab_local % _TPU_LANES != 0
  raise ValueError(
      f"Unrecognized LM head endpoint {endpoint!r}; expected 'tied_embed' or"
      " 'untied_lm_head'."
  )


def canon_lm_head_2d(
    hidden_2d: jax.Array,  # [M, D]
    weight: jax.Array,  # [D, V] if untied else [V, D]
    *,
    endpoint: LmHeadEndpoint,
    contract: model_contracts.ModelContract,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
) -> jax.Array:
  """Canonical single-launch wide-tile LM head returning `bf16[M, V]`."""
  m, hidden = map(int, hidden_2d.shape)
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)
  vocab_axis, vocab_tp = axes.resolve_vocab_axis(exclude=row_spec or ())

  x_bf16 = hidden_2d.astype(jnp.bfloat16)
  w_dv = (
      weight.T.astype(jnp.bfloat16)
      if endpoint == "tied_embed"
      else weight.astype(jnp.bfloat16)
  )
  vocab = int(w_dv.shape[1])

  def _local_head(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
    v_loc = int(w_loc.shape[1])
    local_mm = fixed_lm_head.canonical_local_matmul(
        contract,
        interpret=interpret,
        transpose_rhs=_lm_head_weight_is_column_major(endpoint, v_loc),
    )
    bk = fixed_lm_head.BK if hidden >= 1024 else contract.block_k
    return fixed_lm_head.fixed_m_lm_head_local(
        x_loc,
        w_loc,
        local_matmul=local_mm,
        fixed_m=fixed_lm_head.FIXED_M,
        block_k=bk,
    )

  if axes.mesh is not None and (vocab_tp > 1 or row_spec is not None):
    if vocab_tp > 1 and vocab % vocab_tp != 0:
      raise ValueError(
          f"vocab_size={vocab} must be divisible by vocab TP={vocab_tp}."
      )
    return jax.shard_map(
        _local_head,
        mesh=axes.mesh,
        in_specs=(P(row_spec, None), P(None, vocab_axis)),
        out_specs=P(row_spec, vocab_axis),
        check_vma=False,
    )(x_bf16, w_dv)
  return _local_head(x_bf16, w_dv)


def canon_log_softmax_2d(
    logits_2d: jax.Array,  # [M, V]
    *,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
) -> jax.Array:
  """Canonical two-stage `VOCAB_TILE=1024` log-softmax returning `f32[M, V]`."""
  m, vocab = map(int, logits_2d.shape)
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)
  vocab_axis, vocab_tp = axes.resolve_vocab_axis(exclude=row_spec or ())
  flat_in = (
      logits_2d
      if logits_2d.dtype in (jnp.bfloat16, jnp.float32)
      else logits_2d.astype(jnp.float32)
  )

  if (
      axes.mesh is not None
      and vocab_axis is not None
      and vocab_tp > 1
      and canonical_logsoftmax.vocab_parallel_logsoftmax_admitted(
          vocab, vocab_tp
      )
  ):
    return canonical_logsoftmax.vocab_parallel_log_softmax(
        flat_in,
        mesh=axes.mesh,
        tp_axis=vocab_axis,
        tp_size=vocab_tp,
        data_axes=row_spec or (),
        interpret=interpret,
    )

  def _local(mat: jax.Array) -> jax.Array:
    return canonical_logsoftmax.log_softmax(mat, interpret=interpret)

  if axes.mesh is not None and (row_spec is not None or axes.mesh.size > 1):
    spec = P(row_spec, None)
    return jax.shard_map(
        _local,
        mesh=axes.mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )(flat_in)
  return _local(flat_in)


def canon_token_logprobs_2d(
    logits_2d: jax.Array,  # [M, V]
    tokens_1d: jax.Array,  # [M]
    *,
    axes: CanonicalAxisSpec,
    interpret: bool,
    sharded_rows: bool = False,
) -> jax.Array:
  """Canonical `VOCAB_TILE=1024` target token logprobs returning `f32[M]`."""
  m, vocab = map(int, logits_2d.shape)
  row_spec = _row_spec_for(axes, m, sharded_rows=sharded_rows)
  vocab_axis, vocab_tp = axes.resolve_vocab_axis(exclude=row_spec or ())
  flat_in = (
      logits_2d
      if logits_2d.dtype in (jnp.bfloat16, jnp.float32)
      else logits_2d.astype(jnp.float32)
  )
  tok_i32 = tokens_1d.astype(jnp.int32)

  if (
      axes.mesh is not None
      and vocab_axis is not None
      and vocab_tp > 1
      and canonical_logsoftmax.vocab_parallel_logsoftmax_admitted(
          vocab, vocab_tp
      )
  ):
    return canonical_logsoftmax.vocab_parallel_token_logprobs(
        flat_in,
        tok_i32,
        mesh=axes.mesh,
        tp_axis=vocab_axis,
        tp_size=vocab_tp,
        data_axes=row_spec or (),
        interpret=interpret,
    )

  def _local(mat: jax.Array, tok: jax.Array) -> jax.Array:
    return canonical_logsoftmax.token_logprobs(mat, tok, interpret=interpret)

  if axes.mesh is not None and (row_spec is not None or axes.mesh.size > 1):
    return jax.shard_map(
        _local,
        mesh=axes.mesh,
        in_specs=(P(row_spec, None), P(row_spec)),
        out_specs=P(row_spec),
        check_vma=False,
    )(flat_in, tok_i32)
  return _local(flat_in, tok_i32)
