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
"""Op-bench cases for MoE: Zero-TIM vs Stock MegaBlox vs Tokamax GMM v1/v2.

Benchmarks Qwen3-30B-A3B MoE geometry (`D=2048, F=768, E=128, K=8`) at two
apples-to-apples levels:

1. `moe_expert_ffn` (1 TPU chip, `E_loc = 32` local experts, pure SwiGLU FFN):
   Given identical pre-sorted grouped rows `xs [M_total, D]` and 16-aligned
   `group_sizes [E_loc]` (zero layout/padding overhead on any impl), compares:
   * `zero_tim`: `expert_ffn.expert_ffn` + `moe_bwd.expert_bwd` (single fused
     Pallas SwiGLU kernel forward and backward).
   * `megablox_gmm`: Stock Tunix `qwen3.MoELayer` 3x `megablox.gmm` calls.
   * `tokamax_gmm_v1`: 3x `tokamax.ragged_dot(..., implementation='mosaic_tpu')`.
   * `tokamax_gmm_v2`: 3x `tokamax.ragged_dot(..., implementation='mosaic_tpu_v2')`.
   * `tokamax_gmm_v2_fused_gu` (fwd-only cases): 1x `tokamax.ragged_dot(...,
     implementation='mosaic_tpu_v2', fuse_gateup_activation='silu')` on
     pre-packed `[gate | up]` weights + 1x `mosaic_tpu_v2` down projection.
   * `xla_ragged_dot`: 3x `jax.lax.ragged_dot`.

2. `moe_layer_ep4` (4 TPU chips, `Mesh(2, 2)` full-mesh `EP=4`, `E=128, K=8`):
   Full MoE block (router -> EP dispatch/exchange -> expert FFN -> return
   exchange -> weighted combine + residual) under the EXACT same `EP=4`
   sharding (`P(('fsdp', 'tp'), None, None)` for experts,
   `P(None, ('fsdp', 'tp'), None)` for tokens) across all implementations:
   * `zero_tim`: production `moe_block.moe_block` (`moe_decode` on small
     decode steps; `FUSED_RETURN` remote DMA on prefill/train).
   * `stock_megablox`: Stock Tunix `MoELayer` `ragged_all_to_all` + `megablox.gmm`
     adapted to multi-axis `EP=4`.
   * `tokamax_gmm_v1`: Same `EP=4` `ragged_all_to_all` + Tokamax `mosaic_tpu`.
   * `tokamax_gmm_v2`: Same `EP=4` `ragged_all_to_all` + Tokamax `mosaic_tpu_v2`.
   * `tokamax_gmm_v2_fused_gu` (fwd-only cases): Same `EP=4` `ragged_all_to_all`
     + Tokamax `mosaic_tpu_v2` with `fuse_gateup_activation='silu'`.
   * `xla_ragged_dot`: Same `EP=4` `ragged_all_to_all` + `jax.lax.ragged_dot`.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Literal

import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
import tokamax
from tunix.experimental.zero_tim_kernel.bench.qwen3.op_bench import op_bench_lib as lib
from tunix.experimental.zero_tim_kernel.moe import dispatch
from tunix.experimental.zero_tim_kernel.moe import expert_ffn
from tunix.experimental.zero_tim_kernel.moe import moe_block
from tunix.experimental.zero_tim_kernel.moe import moe_bwd
from tunix.experimental.zero_tim_kernel.moe import moe_params
from tunix.models.qwen3 import model as qwen3_stock

# Qwen3-30B-A3B MoE geometry.
MOE_D = 2048
MOE_F = 768
MOE_E = 128
MOE_K = 8
MOE_EP = 4
MOE_E_LOC = MOE_E // MOE_EP  # 32 local experts per chip on EP=4.

_EP_AXES = ('fsdp', 'tp')
_ROWS_SPEC = P(None, _EP_AXES, None)
_EXP_SPEC = P(_EP_AXES, None, None)
_REP_SPEC = P(None, None)


def ep_mesh(n_dev: int = MOE_EP) -> jax.sharding.Mesh:
  """2x2 `('fsdp', 'tp')` mesh for `EP=4` MoE benchmarks."""
  devices = jax.devices()
  if len(devices) < n_dev:
    raise ValueError(f'need {n_dev} devices, have {len(devices)}')
  return jax.sharding.Mesh(
      np.asarray(devices[:n_dev]).reshape(2, n_dev // 2), _EP_AXES
  )


def _interpret(interpret: bool | None) -> bool:
  return jax.default_backend() != 'tpu' if interpret is None else interpret


_TokamaxImpl = Literal['mosaic', 'mosaic_tpu_v2', 'xla']


def _tokamax_impl(tpu_impl: _TokamaxImpl, interpret: bool) -> _TokamaxImpl:
  return 'xla' if interpret else tpu_impl


def _megablox_tiling(m: int, k_dim: int, n: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
  """Matches Stock Tunix `qwen3.MoELayer` MegaBlox tiling heuristic."""
  ffn0 = (
      qwen3_stock.round_up_to_base(min(128, m), base=8, threshold=8),
      qwen3_stock.round_up_to_base(min(128, k_dim), base=128, threshold=128),
      qwen3_stock.round_up_to_base(min(128, n), base=128, threshold=128),
  )
  ffn1 = (ffn0[0], ffn0[2], ffn0[1])
  return ffn0, ffn1


# ----------------------------------------------------------------------------
# Op 1: Single-device grouped expert SwiGLU FFN (`moe_expert_ffn`)
# ----------------------------------------------------------------------------


def _zero_tim_expert_ffn(
    xs: jax.Array,
    group_sizes: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    w_gu: jax.Array | None = None,
    *,
    interpret: bool,
) -> jax.Array:
  """Zero-TIM fused Pallas `expert_ffn` with `moe_bwd.expert_bwd` custom VJP."""
  del w_gu
  m_total = int(xs.shape[0])
  e_loc = int(w_gate.shape[0])
  tm_fwd = moe_block.auto_tm(max(1, m_total // max(1, e_loc)))
  tm_bwd = min(moe_bwd.TM_BWD, max(dispatch.ALIGN, tm_fwd))
  seg_len = group_sizes.astype(jnp.int32)[:, None]
  seg_start = (jnp.cumsum(group_sizes, dtype=jnp.int32) - group_sizes)[:, None]

  @jax.custom_vjp
  def _fn(x, wg, wu, wd):
    return expert_ffn.expert_ffn(
        x, seg_start, seg_len, wg, wu, wd, tm=tm_fwd, interpret=interpret
    )

  def _fwd(x, wg, wu, wd):
    y = expert_ffn.expert_ffn(
        x, seg_start, seg_len, wg, wu, wd, tm=tm_fwd, interpret=interpret
    )
    return y, (x, wg, wu, wd)

  def _bwd(res, dy):
    x, wg, wu, wd = res
    dx, dwg, dwu, dwd = moe_bwd.expert_bwd(
        x,
        dy.astype(jnp.bfloat16),
        seg_start,
        seg_len,
        wg,
        wu,
        wd,
        tm=tm_bwd,
        interpret=interpret,
    )
    return (
        dx.astype(x.dtype),
        dwg.astype(wg.dtype),
        dwu.astype(wu.dtype),
        dwd.astype(wd.dtype),
    )

  _fn.defvjp(_fwd, _bwd)
  return _fn(xs, w_gate, w_up, w_down)


def _megablox_expert_ffn(
    xs: jax.Array,
    group_sizes: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    w_gu: jax.Array | None = None,
    *,
    interpret: bool,
) -> jax.Array:
  """Stock Tunix `qwen3.MoELayer` 3x `megablox.gmm` expert FFN."""
  del w_gu
  m, d = int(xs.shape[0]), int(xs.shape[1])
  f = int(w_gate.shape[-1])
  ffn0, ffn1 = _megablox_tiling(m, d, f)
  g = qwen3_stock.megablox.gmm(
      xs,
      w_gate,
      group_sizes=group_sizes,
      tiling=ffn0,
      preferred_element_type=xs.dtype,
      interpret=interpret,
  )
  u = qwen3_stock.megablox.gmm(
      xs,
      w_up,
      group_sizes=group_sizes,
      tiling=ffn0,
      preferred_element_type=xs.dtype,
      interpret=interpret,
  )
  act = (jax.nn.silu(g) * u).astype(xs.dtype)
  return qwen3_stock.megablox.gmm(
      act,
      w_down,
      group_sizes=group_sizes,
      tiling=ffn1,
      preferred_element_type=xs.dtype,
      interpret=interpret,
  )


def _tokamax_expert_ffn(
    xs: jax.Array,
    group_sizes: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    w_gu: jax.Array | None = None,
    *,
    tpu_impl: _TokamaxImpl,
    fused_gateup: bool = False,
    interpret: bool,
) -> jax.Array:
  """Tokamax `ragged_dot` (`mosaic_tpu` v1 or `mosaic_tpu_v2`) expert FFN."""
  impl = _tokamax_impl(tpu_impl, interpret)
  if fused_gateup:
    if w_gu is None:
      w_gu = jnp.concatenate([w_gate, w_up], axis=-1)
    act = tokamax.ragged_dot(
        xs,
        w_gu,
        group_sizes=group_sizes,
        preferred_element_type=xs.dtype,
        implementation=impl,
        fuse_gateup_activation='silu',
    )
  else:
    g = tokamax.ragged_dot(
        xs,
        w_gate,
        group_sizes=group_sizes,
        preferred_element_type=jnp.float32,
        implementation=impl,
    )
    u = tokamax.ragged_dot(
        xs,
        w_up,
        group_sizes=group_sizes,
        preferred_element_type=jnp.float32,
        implementation=impl,
    )
    act = (jax.nn.silu(g) * u).astype(xs.dtype)
  return tokamax.ragged_dot(
      act,
      w_down,
      group_sizes=group_sizes,
      preferred_element_type=xs.dtype,
      implementation=impl,
  )


def _xla_expert_ffn(
    xs: jax.Array,
    group_sizes: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    w_gu: jax.Array | None = None,
) -> jax.Array:
  """Pure XLA `jax.lax.ragged_dot` expert FFN."""
  del w_gu
  g = lax.ragged_dot(xs, w_gate, group_sizes, preferred_element_type=jnp.float32)
  u = lax.ragged_dot(xs, w_up, group_sizes, preferred_element_type=jnp.float32)
  act = (jax.nn.silu(g) * u).astype(xs.dtype)
  return lax.ragged_dot(
      act, w_down, group_sizes, preferred_element_type=jnp.float32
  ).astype(xs.dtype)


def _aligned_group_sizes(
    key: jax.Array, *, m_total: int, e_loc: int, align: int = dispatch.ALIGN
) -> jax.Array:
  """Draws slightly imbalanced `align`-aligned group sizes summing to `m_total`."""
  n_blocks = m_total // align
  if n_blocks * align != m_total:
    raise ValueError(f'm_total={m_total} must be divisible by align={align}')
  rng = np.random.default_rng(int(jax.random.bits(key)))
  # Draw block assignments uniformly across local experts (matches balanced
  # random routing with realistic multinomial variance, zero padding needed).
  picks = rng.integers(0, e_loc, size=n_blocks)
  counts = np.bincount(picks, minlength=e_loc).astype(np.int32) * align
  return jnp.asarray(counts, dtype=jnp.int32)


def _ffn_make_args(
    key: jax.Array,
    *,
    m_total: int,
    e_loc: int,
    d: int,
    f: int,
    include_w_gu: bool,
) -> tuple[Any, ...]:
  kx, kg, ku, kd, ks = jax.random.split(key, 5)
  xs = lib.random_bf16(kx, (m_total, d))
  group_sizes = _aligned_group_sizes(ks, m_total=m_total, e_loc=e_loc)
  w_gate = lib.random_bf16(kg, (e_loc, d, f), scale=d**-0.5)
  w_up = lib.random_bf16(ku, (e_loc, d, f), scale=d**-0.5)
  w_down = lib.random_bf16(kd, (e_loc, f, d), scale=f**-0.5)
  args: list[Any] = [xs, group_sizes, w_gate, w_up, w_down]
  if include_w_gu:
    args.append(jnp.concatenate([w_gate, w_up], axis=-1))
  return tuple(jax.device_put(a) for a in args)


def expert_ffn_case(
    label: str,
    m_total: int,
    *,
    e_loc: int = MOE_E_LOC,
    d: int = MOE_D,
    f: int = MOE_F,
    with_bwd: bool = False,
    interpret: bool | None = None,
) -> lib.OpCase:
  """Pure grouped expert SwiGLU FFN on 1 chip (zero layout/padding overhead)."""
  interp = _interpret(interpret)
  include_w_gu = not with_bwd
  impls: list[lib.Impl] = [
      lib.Impl(
          lib.ZERO_TIM,
          functools.partial(_zero_tim_expert_ffn, interpret=interp),
      ),
      lib.Impl(
          'megablox_gmm',
          functools.partial(_megablox_expert_ffn, interpret=interp),
      ),
      lib.Impl(
          'tokamax_gmm_v1',
          functools.partial(
              _tokamax_expert_ffn,
              tpu_impl='mosaic',
              fused_gateup=False,
              interpret=interp,
          ),
      ),
      lib.Impl(
          'tokamax_gmm_v2',
          functools.partial(
              _tokamax_expert_ffn,
              tpu_impl='mosaic_tpu_v2',
              fused_gateup=False,
              interpret=interp,
          ),
      ),
  ]
  if not with_bwd:
    impls.append(
        lib.Impl(
            'tokamax_gmm_v2_fused_gu',
            functools.partial(
                _tokamax_expert_ffn,
                tpu_impl='mosaic_tpu_v2',
                fused_gateup=True,
                interpret=interp,
            ),
        )
    )
  impls.append(lib.Impl('xla_ragged_dot', _xla_expert_ffn))
  return lib.OpCase(
      op='moe_expert_ffn',
      label=label,
      make_args=functools.partial(
          _ffn_make_args,
          m_total=m_total,
          e_loc=e_loc,
          d=d,
          f=f,
          include_w_gu=include_w_gu,
      ),
      impls=tuple(impls),
      grad_argnums=(0, 2, 3, 4) if with_bwd else (),
      note=(
          f'{label}: 1 chip, E_loc={e_loc}, M_total={m_total} rows, D={d},'
          f' F={f}, aligned random group_sizes (zero padding overhead).'
          + (' fwd+bwd.' if with_bwd else ' fwd-only (incl. fused gate+up).')
      ),
  )


# ----------------------------------------------------------------------------
# Op 2: Full 4-chip EP=4 MoE layer (`moe_layer_ep4`)
# ----------------------------------------------------------------------------


@jax.custom_vjp
def _custom_permute(x: jax.Array, permute_indices: jax.Array) -> jax.Array:
  return x[permute_indices]


def _custom_permute_fwd(x: jax.Array, permute_indices: jax.Array):
  return _custom_permute(x, permute_indices), permute_indices


def _custom_permute_bwd(res: jax.Array, g: jax.Array):
  return g[jnp.argsort(res)], None


_custom_permute.defvjp(_custom_permute_fwd, _custom_permute_bwd)


def _zero_tim_moe_layer_ep4(
    x_mid: jax.Array,
    h2: jax.Array,
    w_router: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    w_gu: jax.Array | None = None,
    *,
    top_k: int,
    interpret: bool,
) -> jax.Array:
  """Production `moe_block.moe_block` under active 4-chip EP mesh."""
  del w_gu
  params = moe_params.MoeParams(
      w_router=w_router, w_gate=w_gate, w_up=w_up, w_down=w_down
  )
  return moe_block.moe_block(
      x_mid, h2, params, top_k=top_k, interpret=interpret
  )


def _ep_ragged_all_to_all(
    operand: jax.Array,
    output_buffer: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    *,
    ep_shard_idx: jax.Array,
    n_dev: int,
    interpret: bool,
) -> jax.Array:
  """`lax.ragged_all_to_all` on TPU; `all_gather` equivalent for CPU tests."""
  if not interpret:
    return lax.ragged_all_to_all(
        operand,
        output_buffer,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        axis_name=_EP_AXES,
        axis_index_groups=None,
    )
  all_ops = lax.all_gather(operand, axis_name=_EP_AXES, tiled=False, axis=0)
  all_in_off = lax.all_gather(
      input_offsets, axis_name=_EP_AXES, tiled=False, axis=0
  )
  all_out_off = lax.all_gather(
      output_offsets, axis_name=_EP_AXES, tiled=False, axis=0
  )
  out = jnp.zeros_like(output_buffer)
  out_len = int(output_buffer.shape[0])
  for src in range(n_dev):
    src_start = all_in_off[src, ep_shard_idx]
    dst_start = all_out_off[src, ep_shard_idx]
    count = recv_sizes[src]
    idx = jnp.arange(out_len, dtype=jnp.int32)
    mask = (idx >= dst_start) & (idx < dst_start + count)
    src_idx = jnp.clip(src_start + (idx - dst_start), 0, operand.shape[0] - 1)
    out = jnp.where(mask[:, None], all_ops[src, src_idx], out)
  return out


def _stock_style_ep4_moe_layer(
    x_mid: jax.Array,
    h2: jax.Array,
    w_router: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    w_gu: jax.Array | None = None,
    *,
    mesh: jax.sharding.Mesh,
    top_k: int,
    expert_fn: Callable[..., jax.Array],
    interpret: bool,
) -> jax.Array:
  """Full-mesh EP=4 Stock-style MoE (`ragged_all_to_all` + pluggable `expert_fn`).

  Uses the exact same `EP=4` multi-axis `('fsdp', 'tp')` sharding as
  `moe_block.moe_block` so every MoE layer baseline is evaluated at identical
  parallelism and HBM weight footprint.
  """
  num_experts = int(w_router.shape[1])
  n_dev = int(mesh.devices.size)
  num_local_experts = num_experts // n_dev

  def _local_ep(xm, hh, wr, wg, wu, wd, wgu):
    b, t, d_global = hh.shape
    logits = jnp.dot(
        hh.astype(jnp.bfloat16),
        wr.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    probs = jax.nn.softmax(logits, axis=-1)
    weights, indices = lax.top_k(probs, top_k)
    weights = weights / jnp.sum(weights, axis=-1, keepdims=True)

    ep_shard_idx = lax.axis_index(_EP_AXES)
    flat_repeated_inputs = jnp.repeat(
        hh.reshape(b * t, d_global), top_k, axis=0
    )
    flat_selected_indices = indices.reshape(-1)
    sort_indices = jnp.argsort(flat_selected_indices)
    unsort_indices = jnp.argsort(sort_indices)

    sorted_inputs = _custom_permute(flat_repeated_inputs, sort_indices)
    sorted_expert_indices = flat_selected_indices[sort_indices]
    group_sizes = jnp.bincount(sorted_expert_indices, length=num_experts)

    global_group_sizes = lax.all_gather(
        group_sizes, axis_name=_EP_AXES, tiled=False, axis=0
    )
    global_send_sizes = jnp.sum(
        jnp.reshape(global_group_sizes, (n_dev, n_dev, num_local_experts)),
        axis=-1,
        keepdims=False,
    )
    local_send_sizes = global_send_sizes[ep_shard_idx]
    local_recv_sizes = global_send_sizes[:, ep_shard_idx]

    global_in_offsets, global_out_offsets = (
        qwen3_stock.get_global_input_output_offsets(global_send_sizes, n_dev)
    )
    output_buffer_size = min(top_k, num_local_experts) * b * t * n_dev
    output_buffer = lax.empty(
        shape=(output_buffer_size, d_global), dtype=hh.dtype
    )
    sorted_inputs = _ep_ragged_all_to_all(
        sorted_inputs,
        output_buffer,
        global_in_offsets[ep_shard_idx],
        local_send_sizes,
        global_out_offsets[ep_shard_idx],
        local_recv_sizes,
        ep_shard_idx=ep_shard_idx,
        n_dev=n_dev,
        interpret=interpret,
    )

    group_start_idx = ep_shard_idx * num_local_experts
    local_expert_group_sizes = lax.dynamic_slice_in_dim(
        global_group_sizes, group_start_idx, num_local_experts, axis=1
    )
    local_group_sizes = jnp.sum(local_expert_group_sizes, axis=0)
    flat_local_sizes = local_expert_group_sizes.reshape(-1)
    local_expert_indices = jnp.mod(
        jnp.arange(flat_local_sizes.shape[0]), num_local_experts
    )
    local_expert_indices = jnp.repeat(
        local_expert_indices,
        flat_local_sizes,
        total_repeat_length=sorted_inputs.shape[0],
    )
    local_sort_indices = jnp.argsort(local_expert_indices)
    sorted_inputs = _custom_permute(sorted_inputs, local_sort_indices)

    sorted_outputs = expert_fn(
        sorted_inputs, local_group_sizes, wg, wu, wd, wgu
    )

    sorted_outputs = _custom_permute(
        sorted_outputs, jnp.argsort(local_sort_indices)
    )
    rev_in_offsets, rev_out_offsets = (
        qwen3_stock.get_global_input_output_offsets(global_send_sizes.T, n_dev)
    )
    rev_buffer = lax.empty(shape=(b * t * top_k, d_global), dtype=hh.dtype)
    sorted_outputs = _ep_ragged_all_to_all(
        sorted_outputs,
        rev_buffer,
        rev_in_offsets[ep_shard_idx],
        local_recv_sizes,
        rev_out_offsets[ep_shard_idx],
        local_send_sizes,
        ep_shard_idx=ep_shard_idx,
        n_dev=n_dev,
        interpret=interpret,
    )

    outputs = _custom_permute(sorted_outputs, unsort_indices)
    outputs = outputs.reshape(b, t, top_k, d_global)
    moe_out = jnp.einsum(
        'btkd,btk->btd',
        outputs.astype(jnp.float32),
        weights.astype(jnp.float32),
    )
    return (xm.astype(jnp.float32) + moe_out).astype(jnp.bfloat16)

  in_specs = (
      _ROWS_SPEC,
      _ROWS_SPEC,
      _REP_SPEC,
      _EXP_SPEC,
      _EXP_SPEC,
      _EXP_SPEC,
      _EXP_SPEC if w_gu is not None else None,
  )
  return jax.shard_map(
      _local_ep,
      mesh=mesh,
      in_specs=in_specs,
      out_specs=_ROWS_SPEC,
      axis_names=set(_EP_AXES),
      check_vma=False,
  )(x_mid, h2, w_router, w_gate, w_up, w_down, w_gu)


def _ep4_make_args(
    key: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    n_rows: int,
    e: int,
    d: int,
    f: int,
    include_w_gu: bool,
) -> tuple[Any, ...]:
  kxm, kh, kr, kg, ku, kd = jax.random.split(key, 6)
  x_mid = jax.random.normal(kxm, (1, n_rows, d), jnp.float32)
  h2 = lib.random_bf16(kh, (1, n_rows, d))
  w_router = lib.random_bf16(kr, (d, e), scale=d**-0.5)
  w_gate = lib.random_bf16(kg, (e, d, f), scale=d**-0.5)
  w_up = lib.random_bf16(ku, (e, d, f), scale=d**-0.5)
  w_down = lib.random_bf16(kd, (e, f, d), scale=f**-0.5)
  args: list[Any] = [
      lib.put(x_mid, mesh, *_ROWS_SPEC),
      lib.put(h2, mesh, *_ROWS_SPEC),
      lib.put(w_router, mesh, *_REP_SPEC),
      lib.put(w_gate, mesh, *_EXP_SPEC),
      lib.put(w_up, mesh, *_EXP_SPEC),
      lib.put(w_down, mesh, *_EXP_SPEC),
  ]
  if include_w_gu:
    w_gu = jnp.concatenate([w_gate, w_up], axis=-1)
    args.append(lib.put(w_gu, mesh, *_EXP_SPEC))
  return tuple(args)


def moe_layer_ep4_case(
    label: str,
    n_rows: int,
    *,
    mesh: jax.sharding.Mesh | None = None,
    e: int = MOE_E,
    top_k: int = MOE_K,
    d: int = MOE_D,
    f: int = MOE_F,
    with_bwd: bool = False,
    interpret: bool | None = None,
) -> lib.OpCase:
  """Full 4-chip EP=4 MoE layer (router + AllToAll + FFN + combine + residual)."""
  interp = _interpret(interpret)
  mesh = ep_mesh() if mesh is None else mesh
  include_w_gu = not with_bwd
  make_args = functools.partial(
      _ep4_make_args,
      mesh=mesh,
      n_rows=n_rows,
      e=e,
      d=d,
      f=f,
      include_w_gu=include_w_gu,
  )

  def _invariance(fn: Callable[..., Any], key: jax.Array) -> dict[str, bool]:
    # Compare the first `small` rows when evaluated in a `small`-row batch vs
    # the full `n_rows`-row batch (both multiples of EP=4).
    small = min(16, n_rows // 2)
    if small < int(mesh.devices.size) or small % int(mesh.devices.size) != 0:
      return {}
    full_args = make_args(key)
    small_args = (
        lib.put(full_args[0][:, :small, :], mesh, *_ROWS_SPEC),
        lib.put(full_args[1][:, :small, :], mesh, *_ROWS_SPEC),
        *full_args[2:],
    )
    with mesh:
      out_full = np.asarray(jax.jit(fn)(*full_args))[:, :small, :]
      out_small = np.asarray(jax.jit(fn)(*small_args))
    return {'rows': bool(np.array_equal(
        out_full.view(np.uint16), out_small.view(np.uint16)
    ))}

  impls: list[lib.Impl] = [
      lib.Impl(
          lib.ZERO_TIM,
          functools.partial(
              _zero_tim_moe_layer_ep4, top_k=top_k, interpret=interp
          ),
      ),
      lib.Impl(
          'stock_megablox',
          functools.partial(
              _stock_style_ep4_moe_layer,
              mesh=mesh,
              top_k=top_k,
              expert_fn=functools.partial(_megablox_expert_ffn, interpret=interp),
              interpret=interp,
          ),
      ),
      lib.Impl(
          'tokamax_gmm_v1',
          functools.partial(
              _stock_style_ep4_moe_layer,
              mesh=mesh,
              top_k=top_k,
              expert_fn=functools.partial(
                  _tokamax_expert_ffn,
                  tpu_impl='mosaic',
                  fused_gateup=False,
                  interpret=interp,
              ),
              interpret=interp,
          ),
      ),
      lib.Impl(
          'tokamax_gmm_v2',
          functools.partial(
              _stock_style_ep4_moe_layer,
              mesh=mesh,
              top_k=top_k,
              expert_fn=functools.partial(
                  _tokamax_expert_ffn,
                  tpu_impl='mosaic_tpu_v2',
                  fused_gateup=False,
                  interpret=interp,
              ),
              interpret=interp,
          ),
      ),
  ]
  if not with_bwd:
    impls.append(
        lib.Impl(
            'tokamax_gmm_v2_fused_gu',
            functools.partial(
                _stock_style_ep4_moe_layer,
                mesh=mesh,
                top_k=top_k,
                expert_fn=functools.partial(
                    _tokamax_expert_ffn,
                    tpu_impl='mosaic_tpu_v2',
                    fused_gateup=True,
                    interpret=interp,
                ),
                interpret=interp,
            ),
        )
    )
  impls.append(
      lib.Impl(
          'xla_ragged_dot',
          functools.partial(
              _stock_style_ep4_moe_layer,
              mesh=mesh,
              top_k=top_k,
              expert_fn=_xla_expert_ffn,
              interpret=interp,
          ),
      )
  )
  return lib.OpCase(
      op='moe_layer_ep4',
      label=label,
      make_args=make_args,
      impls=tuple(impls),
      grad_argnums=(0, 1, 2, 3, 4, 5) if with_bwd else (),
      mesh=mesh,
      invariance=_invariance if n_rows <= 512 else None,
      note=(
          f'{label}: 4 chips EP=4 Mesh(2,2), E={e}, K={top_k}, N={n_rows} total'
          f' ({n_rows // MOE_EP}/chip), D={d}, F={f}. Identical EP=4 sharding'
          ' across all impls.'
          + (' fwd+bwd.' if with_bwd else ' fwd-only (incl. fused gate+up).')
      ),
  )


def cases() -> list[lib.OpCase]:
  """Qwen3-30B-A3B MoE cases: single-chip expert FFN + full 4-chip EP=4 layer."""
  mesh = ep_mesh()
  return [
      # Op 1: Pure grouped expert SwiGLU FFN on 1 chip (E_loc=32, D=2048, F=768).
      expert_ffn_case('decode_m64', 512, with_bwd=False),
      expert_ffn_case('decode_m128', 1024, with_bwd=False),
      expert_ffn_case('prefill_m1024', 8192, with_bwd=False),
      expert_ffn_case('train_m4096_fwd', 32768, with_bwd=False),
      expert_ffn_case('train_m4096', 32768, with_bwd=True),
      # Op 2: Full 4-chip EP=4 MoE layer (E=128, K=8, D=2048, F=768).
      moe_layer_ep4_case('decode_n64', 64, mesh=mesh, with_bwd=False),
      moe_layer_ep4_case('decode_n512', 512, mesh=mesh, with_bwd=False),
      moe_layer_ep4_case('prefill_n4096', 4096, mesh=mesh, with_bwd=False),
      moe_layer_ep4_case('train_n16384_fwd', 16384, mesh=mesh, with_bwd=False),
      moe_layer_ep4_case('train_n16384', 16384, mesh=mesh, with_bwd=True),
  ]
