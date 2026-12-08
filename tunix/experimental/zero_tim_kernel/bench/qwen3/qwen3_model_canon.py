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

"""Canonical Qwen3 model integrating Zero-TIM batch-invariant kernels.

This module provides `Qwen3Canon`, a drop-in counterpart to
`tunix.models.qwen3.model.Qwen3` (same parameter tree and call signature;
the one interface difference is the logits dtype, see "Logits contract"
below) that replaces individual operations with Zero-TIM kernels from
`tunix.experimental.zero_tim_kernel` to eliminate training-inference
mismatch (TIM):

1. `use_canon_rmsnorm`: Fixed-BF=128 left-to-right f32 accumulation RMSNorm
   (`pallas_rmsnorm` + `canonical_vjp.rmsnorm`) for `input_layernorm`,
   `post_attention_layernorm`, `q_norm`, `k_norm`, and `final_norm`.
2. `use_canon_qkv_proj`: Fixed-tile padded matmul + canonical VJP
   (`padded_matmul` + `canonical_vjp.matmul`) for `q_proj`, `k_proj`, `v_proj`.
3. `use_canon_rope`: Fused Pallas `q_norm`/`k_norm` + RoPE
   (`pallas_qk_norm_rope` when `head_dim == 128` and `use_canon_rmsnorm` is
   also on), with a barriered float32 XLA fallback (`apply_rope_canonical_qk`)
   for other geometries.
4. `use_canon_attention`: Fixed-tile exp2 online softmax attention
   (`canon_attention.flash_fwd_pallas`, with `flash_fwd_pallas_decode` for
   packed decode and `flash_bwd_pallas` for the backward): every query row is
   processed as part of a fixed `128-row x 128-key` Pallas tile program in key
   order with strict no-op masking, making KV-cached decode bitwise identical
   to cacheless prefill and learner forward whatever `T`, `S`, or `B` are.
   (`canon_attention.ATTENTION_FWD = RPA_FWD` instead routes this switch's
   attention to the engine's ragged paged attention kernel through
   `rpa_backend`.)
5. `use_canon_o_proj`: Fixed-tile padded matmul + canonical VJP for `o_proj`.
6. `use_canon_mlp_proj`: Fixed-tile padded matmul + canonical VJP for
   `gate_proj`, `up_proj`, and `down_proj`.
7. `use_canon_swiglu`: Pallas SwiGLU (`pallas_swiglu` + `canonical_vjp.swiglu`),
   or fused `Gate + Up + SwiGLU` (`pallas_gate_up_swiglu`) when
   `use_canon_mlp_proj` is also on.
8. `use_fixed_lm_head`: Single-launch wide-tile Pallas output head with
   fixed `BK = 256` (`fixed_lm_head`).
9. `use_canon_logsoftmax`: Fixed 1024-tile 2-stage log-softmax / gathered
   logprobs (`canonical_logsoftmax`), running vocab-parallel on `[M, V/TP]`
   logits whenever `V / TP >= 1024` (`vocab_parallel_logsoftmax_admitted`).
10. `use_fixed_order_reduce`: Rank-0-to-(TP-1) bf16 TP reduction
    (`fixed_order_reduce` GATHER / SCATTER or `COLLECTIVE_MATMUL`, selected by
    `FORWARD_TP_SUM_SCATTER_MIN_M` / `FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M`)
    when running over a tensor-parallel mesh.
11. `use_canon_norm_matmul`: Fused RMSNorm-prologue + fixed-tile matmul
    (`pallas_norm_matmul` / `norm_matmul_parts`) for `input_layernorm -> QKV`
    and `post_attention_layernorm -> Gate/Up`; the normalized rows live in VMEM
    scratch instead of an HBM tensor (requires 1, 2 and 6 at the same site).

All 11 switches are individually configurable via `CanonKernelConfig` to
support fine-grained per-kernel numeric and performance ablation studies while
sharing the exact same `nnx.Param` state tree as stock `Qwen3`.

XLA-glue rounding boundaries (fallback RoPE casts, rank-ordered TP-sum adds,
and decoder residual adds) use `lax.reduce_precision` via `fixed_order_reduce`
so `--xla_allow_excess_precision` cannot move rounding points across programs
with different shapes.

Logits contract: `Qwen3Canon.compute_final_logits` returns the LM head's
native dtype (`config.dtype`, bf16; stock returns the same values upcast to
f32). `compute_log_softmax` / `compute_token_logprobs` / `next_token_logprobs`
accept either and upcast exactly where f32 is needed, so no f32 copy of the
logits is materialized in front of the Pallas log-softmax.

TP gradient convention: every `jax.shard_map` in this module runs with
`check_vma=False` and the learner differentiates OUTSIDE the maps
(`score_sequence_fwd_bwd`). JAX's transpose rule for such a map divides the
cotangent of an output whose spec leaves the TP axis unmentioned by the axis
size and `psum`s the cotangent of every input whose spec leaves it unmentioned.
`_fixed_order_tp_sum_with_vjp`, `_column_parallel_local` and
`_shard_map_with_local_vjp` are written against exactly that rule (see their
docstrings); `qwen3_model_canon_test.test_param_grads_match_stock_tp4` pins the
parameter gradients to stock `Qwen3` at TP=4.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import dataclasses
import functools
import math
import typing
from typing import Any, Literal, Tuple

import flax
from flax import nnx
import jax
from jax import lax
from jax import numpy as jnp
from jax.interpreters import pxla
from jax.sharding import PartitionSpec as P
import jaxtyping
from tunix.common import datatypes
from tunix.experimental.zero_tim_kernel import canonical_logsoftmax
from tunix.experimental.zero_tim_kernel import canonical_vjp
from tunix.experimental.zero_tim_kernel import fixed_lm_head
from tunix.experimental.zero_tim_kernel import fixed_order_reduce
from tunix.experimental.zero_tim_kernel import model_contracts
from tunix.experimental.zero_tim_kernel import padded_matmul
from tunix.experimental.zero_tim_kernel import pallas_qk_norm_rope
from tunix.experimental.zero_tim_kernel import pallas_rmsnorm
from tunix.experimental.zero_tim_kernel import pallas_swiglu
from tunix.experimental.zero_tim_kernel import rpa_canonical
from tunix.experimental.zero_tim_kernel.bench.qwen3 import canon_attention
from tunix.experimental.zero_tim_kernel.bench.qwen3 import rpa_backend
from tunix.experimental.zero_tim_kernel.moe import moe_block
from tunix.experimental.zero_tim_kernel.moe import moe_params
from tunix.generate.mappings import BackendMappingMixin
from tunix.models import paged_attention
from tunix.models.qwen3 import model as qwen3_stock
from tunix.utils import compat

K_MASK = qwen3_stock.K_MASK
LayerCache = qwen3_stock.LayerCache
Cache = qwen3_stock.Cache
PagedCache = qwen3_stock.PagedCache
RematConfig = qwen3_stock.RematConfig
ShardingConfig = qwen3_stock.ShardingConfig
ModelConfig = qwen3_stock.ModelConfig
# The physical mesh of `with mesh:`, or the context's abstract mesh inside the
# learner bridge's data-parallel map (see `_active_tp_size_and_mesh`).
MeshLike = jax.sharding.Mesh | jax.sharding.AbstractMesh
LEARNER_DATA_PARALLEL = True


def shard(x: jax.Array, s: Tuple[str, ...]) -> jax.Array:
  """`qwen3_stock.shard`; a no-op inside a partially manual `shard_map`."""
  if _manual_context_mesh() is not None:
    return x
  return qwen3_stock.shard(x, s)


def _remat_is(config: ModelConfig, kind: RematConfig) -> bool:
  """Whether `config.remat_config` is `kind` (stock accepts the enum or its value)."""
  return config.remat_config == kind or config.remat_config == kind.value


LOG2_E = canon_attention.LOG2_E

# Fixed KV-block granularity (`bkv_csz`) of `canonical_online_attention`; the
# rationale (fixed, not small: `bkv=512` mirrors `rpa_canonical`'s
# `(128, 512, 128, 512)` bundle and turns every `S <= 512` attention into one
# scan step) is documented next to the definition in `canon_attention`.
DEFAULT_ATTENTION_KV_BLOCK_SIZE = (
    canon_attention.DEFAULT_ATTENTION_KV_BLOCK_SIZE
)

# Forward reducer for the contract-parallel TP sums of `o_proj` / `down_proj`.
#
# All `fixed_order_reduce` modes add the identical operands in the identical
# Contract-parallel TP sum schedule (`o_proj` / `down_proj`): all forms reduce
# the exact same rank-ordered bf16 chain `((p0 + p1) + p2) + p3`, so the choice
# is bitwise neutral:
# - Below 128 rows (decode up to `B=64`): GATHER avoids the extra collective
#   latency of SCATTER.
# - From 128 rows: SCATTER (`all_to_all` + `all_gather`, each moving one
#   partial) avoids GATHER's `[TP, M, N]` stack in HBM.
# - From 2048 rows: `COLLECTIVE_MATMUL` splits rows statically into
#   `_COLLECTIVE_MATMUL_CHUNKS` chunks and overlaps each chunk's full-bandwidth
#   `all_to_all` + rank-ordered sum + `all_gather` with the next chunk's local
#   matmul (bitwise identical to GATHER / SCATTER).
FORWARD_TP_SUM_MODE = fixed_order_reduce.GATHER
FORWARD_TP_SUM_SCATTER_MIN_M: int | None = 128
FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M: int | None = 2048
_COLLECTIVE_MATMUL_CHUNKS = 4

# Contract-parallel reducer form (besides `fixed_order_reduce.MODES`) that
# interleaves the local matmul with the SCATTER collectives
# (`_collective_matmul_tp_sum_forward`).
COLLECTIVE_MATMUL = 'collective_matmul'


def _forward_tp_sum_mode(rows: int) -> str:
  """Reducer form of a contract-parallel TP sum over `rows` (= `B * T`) rows."""
  cm_min_m = FORWARD_TP_SUM_COLLECTIVE_MATMUL_MIN_M
  if cm_min_m is not None and rows >= cm_min_m:
    return COLLECTIVE_MATMUL
  min_m = FORWARD_TP_SUM_SCATTER_MIN_M
  if min_m is not None and rows >= min_m:
    return fixed_order_reduce.SCATTER
  return FORWARD_TP_SUM_MODE


# TPU vector lane width: the minor-dimension tile of TPU array layouts (see
# `_lm_head_weight_is_column_major`).
_TPU_LANES = 128

# Virtual contract-parallel shards. `None` keeps one shard per physical TP rank
# when `TP > 1` and defaults to 2 virtual shards on a single device (`TP = 1`)
# whenever the site admits an even split (`virtual_shards_per_rank`). An integer
# `V` splits every contract-parallel site (`o_proj`, `down_proj`) into `V` equal
# contiguous K slices -- `V / TP` per rank -- each projected and rounded to bf16
# on its own, then summed in global slice order
# (`_fixed_order_tp_sum_with_vjp`). Every other site is column-parallel or
# row-independent, and the vocab-parallel log-softmax combines tile summaries in
# global tile order already, so the forward is bitwise identical for every TP
# degree dividing `V` (e.g. a `TP=1/2` sampler and a `TP=4` learner with `V=4`).
# Requires `use_fixed_order_reduce`; costs `V / TP - 1` extra partial rounds per
# site.
VIRTUAL_TP_SHARDS: int | None = None

# Sequence-axis padding inside the fallback XLA RoPE body
# (`_apply_rope_canonical_local`) so `T=1` decode and `T=L` prefill stay
# bitwise identical on TPU (`None` disables padding for tests).
ROPE_PAD_ROWS: int | None = 64


def _hard_add(a: jax.Array, b: jax.Array) -> jax.Array:
  """`a + b` (in the promoted dtype) with the bf16 sum hard-rounded."""
  out_dtype = jnp.result_type(a, b)
  if out_dtype == jnp.bfloat16:
    return fixed_order_reduce.hard_bf16_add(a, b)
  total = fixed_order_reduce.hard_upcast(a) + fixed_order_reduce.hard_upcast(b)
  return fixed_order_reduce.hard_round(total, out_dtype)


def _residual_add(a: jax.Array, b: jax.Array, hard: bool) -> jax.Array:
  """The decoder layer's residual add (`a + b`), hard-rounded when `hard`."""
  return _hard_add(a, b) if hard else a + b


# Per-op `jax.named_scope`s (metadata only: no effect on the compiled
# arithmetic). Every Zero-TIM op boundary of the forward is wrapped in
# `op_scope(<op>)`, so the HLO `op_name` of each instruction (forward, and its
# `transpose(jvp(...))` backward) carries `OP_<op>`; the e2e benchmark
# (`op_bench/e2e_bench.py`) uses the same names on the stock model to
# attribute profiled device time per op.
OP_SCOPE_PREFIX = 'OP_'
OP_EMBED = 'embed'
OP_INPUT_NORM = 'input_norm'
OP_QKV_PROJ = 'qkv_proj'
OP_QK_NORM_ROPE = 'qk_norm_rope'
OP_ATTENTION = 'attention'
OP_O_PROJ = 'o_proj'
OP_RESIDUAL = 'residual'
OP_POST_NORM = 'post_norm'
OP_GATE_UP_SWIGLU = 'gate_up_swiglu'
OP_DOWN_PROJ = 'down_proj'
OP_FINAL_NORM = 'final_norm'
OP_LM_HEAD = 'lm_head'
OP_LOGPROB = 'logprob'
OP_NAMES: tuple[str, ...] = (
    OP_EMBED,
    OP_INPUT_NORM,
    OP_QKV_PROJ,
    OP_QK_NORM_ROPE,
    OP_ATTENTION,
    OP_O_PROJ,
    OP_RESIDUAL,
    OP_POST_NORM,
    OP_GATE_UP_SWIGLU,
    OP_DOWN_PROJ,
    OP_FINAL_NORM,
    OP_LM_HEAD,
    OP_LOGPROB,
)


def op_scope(op: str):
  """`jax.named_scope` marking one model op (`OP_NAMES`) for attribution."""
  return jax.named_scope(OP_SCOPE_PREFIX + op)


ABLATION_SWITCH_NAMES: tuple[str, ...] = (
    'use_canon_rmsnorm',
    'use_canon_qkv_proj',
    'use_canon_rope',
    'use_canon_attention',
    'use_canon_o_proj',
    'use_canon_mlp_proj',
    'use_canon_swiglu',
    'use_fixed_lm_head',
    'use_canon_logsoftmax',
    'use_fixed_order_reduce',
    'use_canon_norm_matmul',
)


def is_interpret_default() -> bool:
  """Default interpret mode: True on CPU, False on TPU."""
  return jax.default_backend() != 'tpu'


@dataclasses.dataclass(slots=True, frozen=True)
class CanonKernelConfig:
  """Per-kernel switches for Zero-TIM canonical execution and ablation tests.

  `use_canon_norm_matmul` is a pure fusion switch: it only takes effect at a
  site where `use_canon_rmsnorm` and the site's projection switch
  (`use_canon_qkv_proj` / `use_canon_mlp_proj`) are also on, so the Add-One-In
  row `only_use_canon_norm_matmul` is by construction identical to
  `canon_all_disabled` (bitwise under strict XLA precision: as an `only_*` row
  it carries hard-rounded residual adds, which `canon_all_disabled` leaves to
  XLA), and the Leave-One-Out row
  `without_use_canon_norm_matmul` is the un-fused two-kernel chain whose
  `|LP - Canon|` must be `0.000e+00`.
  """

  use_canon_rmsnorm: bool = True
  use_canon_qkv_proj: bool = True
  use_canon_rope: bool = True
  use_canon_attention: bool = True
  use_canon_o_proj: bool = True
  use_canon_mlp_proj: bool = True
  use_canon_swiglu: bool = True
  use_fixed_lm_head: bool = True
  use_canon_logsoftmax: bool = True
  use_fixed_order_reduce: bool = True
  use_canon_norm_matmul: bool = True
  attention_kv_block_size: int = DEFAULT_ATTENTION_KV_BLOCK_SIZE
  interpret: bool | None = None

  def resolve_interpret(self) -> bool:
    if self.interpret is not None:
      return self.interpret
    return is_interpret_default()

  def any_enabled(self) -> bool:
    """Whether at least one ablation switch is on (`all_disabled` is stock)."""
    return any(getattr(self, name) for name in ABLATION_SWITCH_NAMES)

  @classmethod
  def all_enabled(
      cls,
      *,
      attention_kv_block_size: int = DEFAULT_ATTENTION_KV_BLOCK_SIZE,
      interpret: bool | None = None,
  ) -> CanonKernelConfig:
    return cls(
        attention_kv_block_size=attention_kv_block_size,
        interpret=interpret,
    )

  @classmethod
  def all_disabled(
      cls,
      *,
      attention_kv_block_size: int = DEFAULT_ATTENTION_KV_BLOCK_SIZE,
      interpret: bool | None = None,
  ) -> CanonKernelConfig:
    kwargs = {name: False for name in ABLATION_SWITCH_NAMES}
    return cls(
        **kwargs,
        attention_kv_block_size=attention_kv_block_size,
        interpret=interpret,
    )

  @classmethod
  def only(
      cls,
      switch_name: str,
      *,
      attention_kv_block_size: int = DEFAULT_ATTENTION_KV_BLOCK_SIZE,
      interpret: bool | None = None,
  ) -> CanonKernelConfig:
    """Enables ONLY `switch_name` (Add-One-In ablation)."""
    if switch_name not in ABLATION_SWITCH_NAMES:
      raise ValueError(
          f'Unknown switch {switch_name!r}; valid: {ABLATION_SWITCH_NAMES}'
      )
    kwargs = {name: name == switch_name for name in ABLATION_SWITCH_NAMES}
    return cls(
        **kwargs,
        attention_kv_block_size=attention_kv_block_size,
        interpret=interpret,
    )

  @classmethod
  def without(
      cls,
      switch_name: str,
      *,
      attention_kv_block_size: int = DEFAULT_ATTENTION_KV_BLOCK_SIZE,
      interpret: bool | None = None,
  ) -> CanonKernelConfig:
    """Enables all canonical kernels EXCEPT `switch_name` (Leave-One-Out)."""
    if switch_name not in ABLATION_SWITCH_NAMES:
      raise ValueError(
          f'Unknown switch {switch_name!r}; valid: {ABLATION_SWITCH_NAMES}'
      )
    kwargs = {name: name != switch_name for name in ABLATION_SWITCH_NAMES}
    return cls(
        **kwargs,
        attention_kv_block_size=attention_kv_block_size,
        interpret=interpret,
    )


def resolve_or_build_contract(
    config: ModelConfig,
    tp_size: int = 1,
) -> model_contracts.ModelContract:
  """Returns a registered `ModelContract` or builds a compatible one."""
  for contract in model_contracts.CONTRACTS.values():
    if (
        contract.hidden_size == config.embed_dim
        and contract.intermediate_size == config.hidden_dim
        and contract.num_attention_heads == config.num_heads
        and contract.num_kv_heads == config.num_kv_heads
        and contract.head_dim == config.head_dim
        and contract.tp_size == tp_size
        and contract.vocab_size == config.vocab_size
    ):
      return contract

  # TODO(tunix-dev): Derive fallback matmul tiles from a hardware/model profile
  # instead of this embed_dim/tp_size heuristic.
  if config.embed_dim >= 1024 and tp_size <= 4:
    tiles = (128, 256, 256)
  else:
    tiles = (128, 128, 128)
  return model_contracts.build_contract(
      f'qwen3_d{config.embed_dim}_f{config.hidden_dim}_tp{tp_size}',
      hidden_size=config.embed_dim,
      intermediate_size=config.hidden_dim,
      num_attention_heads=config.num_heads,
      num_kv_heads=config.num_kv_heads,
      head_dim=config.head_dim,
      tp_size=tp_size,
      tiles=tiles,
      vocab_size=config.vocab_size,
  )


def _manual_context_mesh() -> jax.sharding.AbstractMesh | None:
  """The context mesh while tracing inside a (partially) manual `shard_map`."""
  context = jax.sharding.get_abstract_mesh()
  if context.empty or not context.manual_axes:
    return None
  return context


def _active_mesh() -> MeshLike | None:
  """Returns the active context or non-empty physical mesh, or `None`."""
  context = _manual_context_mesh()
  if context is not None:
    return context
  mesh = pxla.thread_resources.env.physical_mesh
  if mesh is not None and not mesh.empty:
    return mesh
  abs_mesh = jax.sharding.get_abstract_mesh()
  if not abs_mesh.empty:
    return abs_mesh
  return None


def _active_tp_size_and_mesh(
    tp_axis: str = 'tp',
) -> tuple[int, MeshLike | None]:
  """Returns `(tp_size, mesh)` if a mesh with `tp_axis` is active."""
  mesh = _active_mesh()
  if mesh is not None and tp_axis in mesh.shape:
    return int(mesh.shape[tp_axis]), mesh
  return 1, None


def _data_axes(
    mesh: MeshLike | None, tp_axis: str = 'tp'
) -> tuple[tuple[str, ...], int]:
  """The automatic axes of `mesh` other than `tp_axis` spanning >1 device."""
  if mesh is None:
    return (), 1
  manual = set(mesh.manual_axes)
  axes = tuple(
      name
      for name in mesh.axis_names
      if name != tp_axis and name not in manual and int(mesh.shape[name]) > 1
  )
  return axes, math.prod(int(mesh.shape[name]) for name in axes)


def _fixed_order_tp_sum_with_vjp(
    partial: jax.Array | tuple[jax.Array, ...],
    axis_name: str | None,
    count: int,
    *,
    mode: str,
) -> jax.Array:
  """Fixed-order sum of per-rank or virtual-shard partials with exact TP VJP.

  Forward: delegates to `fixed_order_reduce.fixed_order_tp_sum` to sum all
  `count * per_rank` `[M, N]` partials in global slice order
  `((s_0 + s_1) + s_2) + ...` (`partial` is either a single `[M, N]` array for
  `per_rank == 1` or a `per_rank`-tuple of `[M, N]` arrays when virtual shards
  are split per rank). Single-device (`axis_name is None` or `count == 1`)
  chains locally with no collective and no `custom_vjp`, so `mode=RING` is
  valid at `TP=1` too.

  Backward: `y = sum_s partial_s`, so every partial receives the full output
  cotangent `ct`. The learner differentiates OUTSIDE the `check_vma=False`
  shard_map that calls this, and JAX's transpose rule for such a map
  (`_shard_map_transpose`) divides the cotangent of an output whose `out_specs`
  leaves a mesh axis unmentioned by that axis' size and `psum`s the input
  cotangents over the axes *their* specs leave unmentioned. Multiplying by
  `count` (the TP axis size only, never the full mesh size) restores `ct`
  exactly for power-of-two TP degrees without an extra collective.

  Args:
    partial: This rank's `[M, N]` bf16 partial or `per_rank`-tuple of `[M, N]`
      partials.
    axis_name: TP mesh axis (`None` for `TP=1`).
    count: TP degree (the size of `axis_name`, or `1` for single-device).
    mode: `fixed_order_reduce.GATHER` / `SCATTER` (or `RING` for a single 2D
      `partial` or `count == 1`).

  Returns:
    The replicated `[M, N]` sum.
  """
  is_tuple = isinstance(partial, tuple)
  first = partial[0] if is_tuple else partial
  per_rank = len(partial) if is_tuple else 1
  if axis_name is None or count == 1:
    return _fixed_order_tp_sum_forward(partial, axis_name, count, mode=mode)

  @jax.custom_vjp
  def op(p):
    return _fixed_order_tp_sum_forward(p, axis_name, count, mode=mode)

  def fwd(p):
    return op(p), None

  def bwd(_, cotangent):
    full = (cotangent * jnp.asarray(count, dtype=cotangent.dtype)).astype(
        first.dtype
    )
    if is_tuple:
      return ((full,) * per_rank,)
    return (full,)

  op.defvjp(fwd, bwd)
  return op(partial)


def _fixed_order_tp_sum_forward(
    partial: jax.Array | tuple[jax.Array, ...],
    axis_name: str | None,
    count: int,
    *,
    mode: str,
) -> jax.Array:
  """Forward of `_fixed_order_tp_sum_with_vjp` (the slice-ordered bf16 chain).

  Args:
    partial: See `_fixed_order_tp_sum_with_vjp`.
    axis_name: See `_fixed_order_tp_sum_with_vjp`.
    count: See `_fixed_order_tp_sum_with_vjp`.
    mode: See `_fixed_order_tp_sum_with_vjp`.

  Returns:
    The replicated `[M, N]` sum.
  """
  if axis_name is None and count != 1:
    raise ValueError(f'axis_name is required when count={count} != 1')
  return fixed_order_reduce.fixed_order_tp_sum(
      partial, axis_name or '', count, mode=mode, add=_hard_add
  )


def _collective_matmul_tp_sum_forward(
    a2: jax.Array,
    w2: jax.Array,
    local_mm: Callable[[jax.Array, jax.Array], jax.Array],
    count: int,
) -> jax.Array:
  """`COLLECTIVE_MATMUL`: chunked static-sliced SCATTER overlapped with matmul.

  Splits `[M, K_local]` statically along rows into `_COLLECTIVE_MATMUL_CHUNKS`
  chunks and runs SCATTER (`local_mm` -> full-bandwidth `all_to_all` ->
  rank-ordered chain `0 .. TP - 1` -> tiled `all_gather`) per chunk before
  concatenating. Because the canonical local matmul is row-invariant, every
  row's partial bits match the one-launch partial and the result is bitwise
  identical to GATHER / SCATTER, while overlapping each chunk's collectives
  with the next chunk's matmul and reducing temporary HBM. When `M` is not
  divisible by `_COLLECTIVE_MATMUL_CHUNKS * count`, falls back to `SCATTER`
  (which itself falls back to `GATHER` if `M % count != 0`).

  Args:
    a2: `[M, K_local]` bf16 rows of this rank.
    w2: `[K_local, N]` bf16 weight slice of this rank.
    local_mm: The canonical local matmul.
    count: TP degree.

  Returns:
    The replicated `[M, N]` bf16 rank-ordered sum.
  """
  m = int(a2.shape[0])
  chunks = _COLLECTIVE_MATMUL_CHUNKS
  if m % (chunks * count):
    return _fixed_order_tp_sum_forward(
        local_mm(a2, w2), 'tp', count, mode=fixed_order_reduce.SCATTER
    )
  n = int(w2.shape[1])
  chunk_m = m // chunks
  sub_m = chunk_m // count
  gathered = []
  for c in range(chunks):
    partial = local_mm(a2[c * chunk_m : (c + 1) * chunk_m], w2)
    stacked = lax.all_to_all(
        partial.reshape((count, sub_m, n)),
        'tp',
        split_axis=0,
        concat_axis=0,
        tiled=False,
    )
    acc = stacked[0]
    for q in range(1, count):
      acc = _hard_add(acc, stacked[q])
    gathered.append(lax.all_gather(acc, 'tp', axis=0, tiled=True))
  return jnp.concatenate(gathered, axis=0)


def _collective_matmul_tp_sum_with_vjp(
    a2: jax.Array,
    w2: jax.Array,
    local_mm: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    count: int,
) -> jax.Array:
  """`COLLECTIVE_MATMUL` forward with the plain one-launch backward.

  Forward runs `_collective_matmul_tp_sum_forward` (bitwise identical to the
  GATHER / SCATTER rank-ordered chain). Backward matches
  `_fixed_order_tp_sum_with_vjp` (hands `count * ct` to the local matmul's
  pullback over the full operands), so gradients are unchanged.

  Args:
    a2: `[M, K_local]` bf16 rows of this rank.
    w2: `[K_local, N]` bf16 weight slice of this rank.
    local_mm: The canonical local matmul.
    count: TP degree.

  Returns:
    The replicated `[M, N]` bf16 sum.
  """

  @jax.custom_vjp
  def op(a, w):
    return _collective_matmul_tp_sum_forward(a, w, local_mm, count)

  def fwd(a, w):
    return _collective_matmul_tp_sum_forward(a, w, local_mm, count), (a, w)

  def bwd(residual, cotangent):
    a, w = residual
    partial_dtype = jax.eval_shape(local_mm, a, w).dtype
    full = cotangent * jnp.asarray(count, dtype=cotangent.dtype)
    _, pullback = jax.vjp(local_mm, a, w)
    return pullback(full.astype(partial_dtype))

  op.defvjp(fwd, bwd)
  return op(a2, w2)


def virtual_shards_per_rank(
    tp_size: int, k_local: int, *, split_units: int | None = None
) -> int:
  """Virtual contract-parallel shards per physical TP rank (`VIRTUAL_TP_SHARDS`).

  When `VIRTUAL_TP_SHARDS` is `None`:
  - `tp_size > 1` uses `1` shard per physical TP rank;
  - `tp_size == 1` defaults to `2` virtual shards whenever the site admits an
    even 2-way split (`split_units >= 2` and even when given, e.g. `n_heads` in
    `o_proj`, or `k_local >= 256` and even in `down_proj`), falling back to `1`
    (the unsplit local matmul) otherwise.

  Args:
    tp_size: Physical TP degree (`1` without a TP mesh).
    k_local: This rank's contracted width at the site.
    split_units: Optional coarse unit count that a default single-device split
      must divide evenly (e.g. `n_heads` for `o_proj`).

  Returns:
    Virtual shards per rank (`>= 1`).

  Raises:
    ValueError: If an explicit `VIRTUAL_TP_SHARDS` is not a multiple of
      `tp_size` or `k_local` does not split into that many equal slices.
  """
  tp = max(1, int(tp_size))
  if VIRTUAL_TP_SHARDS is None:
    if tp > 1:
      return 1
    units = k_local if split_units is None else split_units
    min_units = 256 if split_units is None else 2
    if units >= min_units and units % 2 == 0 and k_local % 2 == 0:
      return 2
    return 1
  shards = int(VIRTUAL_TP_SHARDS)
  if shards < tp or shards % tp:
    raise ValueError(
        f'VIRTUAL_TP_SHARDS={shards} must be a positive multiple of the TP'
        f' degree {tp}'
    )
  per_rank = shards // tp
  if k_local % per_rank:
    raise ValueError(
        f'contracted width {k_local} does not split into {per_rank} virtual'
        f' shards (VIRTUAL_TP_SHARDS={shards}, TP={tp})'
    )
  return per_rank


def _virtual_partials(
    a2: jax.Array,
    w2: jax.Array,
    per_rank: int,
    local_mm: Callable[[jax.Array, jax.Array], jax.Array],
) -> tuple[jax.Array, ...]:
  """Per-slice `[M, N]` bf16 partials of equal, contiguous K slices."""
  m, k = map(int, a2.shape)
  n = int(w2.shape[1])
  ks = k // per_rank
  a_tp = a2.reshape(m, per_rank, ks)
  w_tp = w2.reshape(per_rank, ks, n)
  return tuple(local_mm(a_tp[:, j, :], w_tp[j, :, :]) for j in range(per_rank))


def _contract_parallel_sum(
    a2: jax.Array,
    w2: jax.Array,
    local_mm: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    tp_size: int,
    rows: int,
    mode: str | None = None,
    split_units: int | None = None,
) -> jax.Array:
  """Fixed-order sum of a contract-parallel site (`o_proj` / `down_proj`).

  Inside the TP `shard_map` (`tp_size > 1`) or on one device (`tp_size == 1`,
  where the default is 2 virtual shards when admitted, or `VIRTUAL_TP_SHARDS`
  when set).

  Args:
    a2: `[M, K_local]` bf16 rows of this rank.
    w2: `[K_local, N]` bf16 weight slice of this rank.
    local_mm: The canonical local matmul.
    tp_size: TP degree (`1` without a TP mesh).
    rows: `M`, selects the collective form (`_forward_tp_sum_mode`).
    mode: Optional override of the collective form (bitwise neutral; tests).
    split_units: Optional coarse unit count for single-device default splitting.

  Returns:
    The replicated `[M, N]` bf16 sum.
  """
  per_rank = virtual_shards_per_rank(
      tp_size, int(a2.shape[1]), split_units=split_units
  )
  if per_rank == 1 and tp_size == 1:
    return local_mm(a2, w2)
  selected_mode = _forward_tp_sum_mode(rows) if mode is None else mode
  if per_rank == 1:
    if selected_mode == COLLECTIVE_MATMUL:
      return _collective_matmul_tp_sum_with_vjp(a2, w2, local_mm, count=tp_size)
    return _fixed_order_tp_sum_with_vjp(
        local_mm(a2, w2), 'tp', tp_size, mode=selected_mode
    )
  if selected_mode == COLLECTIVE_MATMUL:
    # The virtual-shard chain has its own (gather / scatter) exchange.
    selected_mode = fixed_order_reduce.SCATTER
  return _fixed_order_tp_sum_with_vjp(
      _virtual_partials(a2, w2, per_rank, local_mm),
      'tp' if tp_size > 1 else None,
      tp_size,
      mode=selected_mode,
  )


def _column_parallel_local(local, *args):
  """Runs a TP-local column-parallel body; replicated-operand grads come from JAX.

  The TP-replicated operands (hidden state `x`, RMSNorm gamma) enter the
  enclosing shard_map with `P(None, ...)`. Their TP-sharded consumer yields one
  partial cotangent per rank, and JAX's transpose of a `check_vma=False`
  shard_map `psum`s the cotangent of every input whose spec leaves the TP axis
  unmentioned -- exactly the column-parallel `dx` all-reduce. Completing those
  cotangents with an explicit f32 TP sum *inside* the body would stack on top of
  the transpose `psum` and multiply `dx` / `dgamma` by TP (measured `4.0x` on
  every RMSNorm gamma in `canon_all_enabled` and up to `11x` on the embedding in
  single-switch ablations at TP=4). Letting the transpose `psum` handle it also
  avoids an f32 `[TP, M, D]` `all_gather` plus its barriered sum per site in the
  backward (`-4.TP.M.D` bytes transient HBM, `(TP-1).M.D.4` fewer ICI bytes);
  the `psum` moves `~2(TP-1)/TP.M.D.2` bytes.

  Args:
    local: The TP-local body.
    *args: Its operands (replicated or TP-sharded alike).

  Returns:
    `local(*args)`.
  """
  return local(*args)


def _shard_map_with_local_vjp(
    local_fn,
    *,
    mesh: MeshLike | None,
    in_specs: Tuple[P, ...],
    out_spec: P,
    differentiable: Tuple[bool, ...],
    residual_dtypes: Tuple[jaxtyping.DTypeLike | None, ...] | None = None,
):
  """`jax.shard_map` of a TP-replicated-in/out body with a collective-free VJP.

  `final_norm` (3D RMSNorm) and the canonical log-softmax see identical inputs
  on every TP rank and produce identical outputs; they only run under
  `shard_map` so that their Pallas kernels see the per-device array. JAX's
  transpose rule for a `check_vma=False` shard_map cannot know that: it divides
  the output cotangent by TP and `psum`s the input cotangents over TP, i.e. one
  all-reduce of an already rank-identical `[M, V]` f32 (log-softmax, 32 MB at
  `M=1024, V=8192`) or `[M, D]` bf16 (RMSNorm) tensor per site -- pure ICI
  traffic, a second `[M, V]` transient for the all-reduce output, and a
  re-rounding of the `(c/4 + c/4) + c/4 + c/4` chain.

  This coat keeps the forward shard_map verbatim (bitwise identical primal) and
  defines the VJP explicitly: the residual is the replicated primal inputs
  themselves (no copy; optionally stored in `residual_dtypes` when the caller
  guarantees an exact round trip, e.g. bf16 for logits that were produced in
  bf16), and the backward evaluates `jax.vjp(local_fn)` inside a second
  *forward* shard_map, so no transpose rule is ever applied to the mapped body.
  Reduced-precision residuals are upcast to the primal dtype *before*
  differentiating, so the cotangents keep the primal dtype and value. Cost: the
  body's primal is re-traced in the backward (`plain_rmsnorm` in XLA; the
  log-softmax Stages 1+2 normalizer, one HBM pass over `[M, V]`), far below the
  all-reduce it replaces. With `mesh=None` (TP=1) the body runs unmapped and
  only the residual policy applies.

  Args:
    local_fn: The per-rank body, returning a single array.
    mesh: The TP mesh, or `None` when not running tensor-parallel.
    in_specs: One spec per operand, replicated over TP (a row-independent body
      may shard its rows over data axes).
    out_spec: The output spec, replicated over TP.
    differentiable: Per operand, whether a cotangent must be produced (False for
      integer operands such as token ids).
    residual_dtypes: Optional per-operand storage dtype of the residual; `None`
      keeps the primal.

  Returns:
    A callable `f(*args)` equal to `shard_map(local_fn)(*args)` in forward.
  """
  n = len(in_specs)
  differentiable = tuple(bool(flag) for flag in differentiable)
  if len(differentiable) != n:
    raise ValueError(
        f'differentiable has {len(differentiable)} flags for {n} operands'
    )
  if residual_dtypes is None:
    residual_dtypes = (None,) * n
  if len(residual_dtypes) != n:
    raise ValueError(
        f'residual_dtypes has {len(residual_dtypes)} entries for {n} operands'
    )
  diff_idx = tuple(i for i in range(n) if differentiable[i])

  def run_fwd(*args):
    if mesh is None:
      return local_fn(*args)
    return jax.shard_map(
        local_fn,
        mesh=mesh,
        in_specs=tuple(in_specs),
        out_specs=out_spec,
        check_vma=False,
    )(*args)

  def call(*args):
    if len(args) != n:
      raise ValueError(f'expected {n} operands, got {len(args)}')
    primal_dtypes = tuple(a.dtype for a in args)

    def local_vjp(*flat):
      operands = list(flat[:n])
      cotangent = flat[n]
      # Upcast reduced-precision residuals BEFORE differentiating so that the
      # pullback produces cotangents in the primal dtype (an exact round trip
      # by the caller's guarantee), not in the storage dtype.
      for i in diff_idx:
        operands[i] = operands[i].astype(primal_dtypes[i])

      def body(*diff_args):
        full = list(operands)
        for i, value in zip(diff_idx, diff_args):
          full[i] = value
        return local_fn(*full)

      _, pullback = jax.vjp(body, *[operands[i] for i in diff_idx])
      return pullback(cotangent)

    def run_bwd(*flat):
      if mesh is None:
        return local_vjp(*flat)
      return jax.shard_map(
          local_vjp,
          mesh=mesh,
          in_specs=(*in_specs, out_spec),
          out_specs=tuple(in_specs[i] for i in diff_idx),
          check_vma=False,
      )(*flat)

    @jax.custom_vjp
    def op(*a):
      return run_fwd(*a)

    def fwd(*a):
      residual = tuple(
          value if dtype is None else value.astype(dtype)
          for value, dtype in zip(a, residual_dtypes)
      )
      return run_fwd(*a), residual

    def bwd(residual, cotangent):
      cts = run_bwd(*residual, cotangent)
      out: list[jax.Array | None] = [None] * n
      for i, ct in zip(diff_idx, cts):
        out[i] = ct
      return tuple(out)

    op.defvjp(fwd, bwd)
    return op(*args)

  return call


def _canon_matmul_2d(
    x_2d: jax.Array,
    w_2d: jax.Array,
    *,
    contract: model_contracts.ModelContract,
    interpret: bool,
    out_dtype: jaxtyping.DTypeLike,
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
) -> jax.Array:
  """Runs 2D bf16 fixed-tile padded matmul with canonical VJP."""
  x_bf16 = x_2d.astype(jnp.bfloat16)
  w_bf16 = w_2d.astype(jnp.bfloat16)
  bm = contract.block_m if block_m is None else block_m
  bn = contract.block_n if block_n is None else block_n
  bk = contract.block_k if block_k is None else block_k
  bm, bn, bk, ks, vmem = padded_matmul.matmul_tiles(
      int(x_bf16.shape[0]),
      int(x_bf16.shape[1]),
      int(w_bf16.shape[1]),
      contract=contract,
      block_m=bm,
      block_n=bn,
      block_k=bk,
      interpret=interpret,
  )

  def forward(a: jax.Array, b: jax.Array) -> jax.Array:
    return padded_matmul.matmul(
        a,
        b,
        contract=contract,
        interpret=interpret,
        shape_invariant_numerics=True,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        k_steps=ks,
        vmem_limit_bytes=vmem,
    )

  out_bf16 = canonical_vjp.matmul(x_bf16, w_bf16, forward=forward)
  return out_bf16.astype(out_dtype)


def _canon_rmsnorm_nd_local(
    x: jax.Array,
    w: jax.Array,
    *,
    norm_eps: float,
    interpret: bool,
    out_dtype: jaxtyping.DTypeLike,
) -> jax.Array:
  """Runs fixed-BF=128 Pallas RMSNorm on a local (per-rank) array."""
  orig_shape = x.shape
  f = int(orig_shape[-1])
  m = int(x.size // f)
  x_2d = x.reshape(m, f).astype(jnp.bfloat16)
  w_1d = w.reshape(f).astype(jnp.bfloat16)

  if f % pallas_rmsnorm.BF != 0:
    xf = x_2d.astype(jnp.float32)
    wf = w_1d.astype(jnp.float32)
    rms = lax.rsqrt(
        jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(norm_eps)
    )
    return (xf * rms * wf[None, :]).astype(out_dtype).reshape(orig_shape)

  def forward(a: jax.Array, weight: jax.Array) -> jax.Array:
    return pallas_rmsnorm.rmsnorm(
        a,
        weight,
        epsilon=norm_eps,
        interpret=interpret,
        shape_invariant_numerics=True,
    )

  out_2d = canonical_vjp.rmsnorm(x_2d, w_1d, epsilon=norm_eps, forward=forward)
  return out_2d.astype(out_dtype).reshape(orig_shape)


def _canon_rmsnorm_nd(
    x: jax.Array,
    w: jax.Array,
    *,
    norm_eps: float,
    interpret: bool,
    out_dtype: jaxtyping.DTypeLike,
) -> jax.Array:
  """Runs fixed-BF=128 Pallas RMSNorm with batch/TP shard_map support."""
  tp_size, _ = _active_tp_size_and_mesh('tp')
  mesh = _active_mesh()
  data_axes, num_shards = _data_axes(mesh)
  batch_spec = (
      data_axes if (data_axes and int(x.shape[0]) % num_shards == 0) else None
  )

  def local_nd(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
    return _canon_rmsnorm_nd_local(
        x_loc,
        w_loc,
        norm_eps=norm_eps,
        interpret=interpret,
        out_dtype=out_dtype,
    )

  if mesh is not None and (tp_size > 1 or batch_spec is not None):
    if x.ndim == 4:
      # q_norm / k_norm: batch may be data-sharded, heads are TP-sharded, and
      # gamma is replicated. JAX's transpose of `P(None)` `psum`s the per-shard
      # partial `dgamma` over `(data_axes, 'tp')` (`_column_parallel_local`).
      head_spec = 'tp' if tp_size > 1 else None
      spec_4d = P(batch_spec, None, head_spec, None)
      return jax.shard_map(
          lambda a, g: _column_parallel_local(local_nd, a, g),
          mesh=mesh,
          in_specs=(spec_4d, P(None)),
          out_specs=spec_4d,
          check_vma=False,
      )(x, w)
    if x.ndim in (2, 3):
      x_spec = P(batch_spec, *([None] * (x.ndim - 1)))
      if batch_spec is None:
        # final_norm (and layer norms when `use_canon_norm_matmul` is off):
        # input, gamma, and output are all TP-replicated.
        return _shard_map_with_local_vjp(
            local_nd,
            mesh=mesh,
            in_specs=(x_spec, P(None)),
            out_spec=x_spec,
            differentiable=(True, True),
        )(x, w)

      fwd_shmap = jax.shard_map(
          local_nd,
          mesh=mesh,
          in_specs=(x_spec, P(None)),
          out_specs=x_spec,
          check_vma=False,
      )

      def _bwd_local(res_loc: tuple[jax.Array, jax.Array], cot_loc: jax.Array):
        x_loc, w_loc = res_loc
        _, pullback = jax.vjp(local_nd, x_loc, w_loc)
        dx_loc, dw_loc = pullback(cot_loc)
        dw_sum = lax.psum(dw_loc.astype(jnp.float32), batch_spec).astype(
            w_loc.dtype
        )
        return dx_loc, dw_sum

      bwd_shmap = jax.shard_map(
          _bwd_local,
          mesh=mesh,
          in_specs=((x_spec, P(None)), x_spec),
          out_specs=(x_spec, P(None)),
          check_vma=False,
      )

      @jax.custom_vjp
      def op(x_in: jax.Array, w_in: jax.Array) -> jax.Array:
        return fwd_shmap(x_in, w_in)

      def _fwd(x_in: jax.Array, w_in: jax.Array):
        return fwd_shmap(x_in, w_in), (x_in, w_in)

      def _bwd(residual: tuple[jax.Array, jax.Array], cotangent: jax.Array):
        return bwd_shmap(residual, cotangent)

      op.defvjp(_fwd, _bwd)
      return op(x, w)
  return local_nd(x, w)


def _apply_rope_canonical_local(
    inputs: jaxtyping.Array,  # [B, L, N, H]
    positions: jaxtyping.Array,  # [B, L]
    head_dim: int,
    rope_theta: int = 1_000_000,
) -> jaxtyping.Array:
  """Local per-rank body of canonical RoPE (sequence padded to `ROPE_PAD_ROWS`)."""
  l = int(inputs.shape[1])
  lp = model_contracts.round_up(l, ROPE_PAD_ROWS) if ROPE_PAD_ROWS else l
  if lp != l:
    pad_l = lp - l
    inp_pad = jnp.pad(
        inputs, ((0, 0), (0, pad_l), (0, 0), (0, 0)), constant_values=0
    )
    pos_pad = jnp.pad(positions, ((0, 0), (0, pad_l)), constant_values=0)
  else:
    inp_pad = inputs
    pos_pad = positions

  fraction = 2 * jnp.arange(0, head_dim // 2, dtype=jnp.float32) / head_dim
  timescale = jnp.float32(rope_theta) ** fraction

  sinusoid_inp = (
      pos_pad.astype(jnp.float32)[..., jnp.newaxis]
      / timescale[jnp.newaxis, jnp.newaxis, :]
  )
  sinusoid_inp = sinusoid_inp[..., jnp.newaxis, :]
  # Pin the sin / cos round trip through `inputs.dtype`, input upcast, and
  # output casts with `reduce_precision` so XLA excess precision cannot move
  # rounding points across compilation units.
  sin = fixed_order_reduce.hard_upcast(
      jnp.sin(sinusoid_inp).astype(inputs.dtype)
  )
  cos = fixed_order_reduce.hard_upcast(
      jnp.cos(sinusoid_inp).astype(inputs.dtype)
  )

  inp_f32 = fixed_order_reduce.hard_upcast(inp_pad)
  first_half, second_half = jnp.split(inp_f32, 2, axis=-1)
  # Separate products via optimization_barrier so XLA cannot fuse
  # `a*cos - b*sin` into `fmsub` in one compilation unit and separate
  # `mul + sub` in another.
  first_cos = lax.optimization_barrier(first_half * cos)
  second_sin = lax.optimization_barrier(second_half * sin)
  second_cos = lax.optimization_barrier(second_half * cos)
  first_sin = lax.optimization_barrier(first_half * sin)

  first_part = fixed_order_reduce.hard_round(
      first_cos - second_sin, inputs.dtype
  )
  second_part = fixed_order_reduce.hard_round(
      second_cos + first_sin, inputs.dtype
  )
  out_pad = jnp.concatenate([first_part, second_part], axis=-1)
  return out_pad[:, :l, :, :]


def apply_rope_canonical(
    inputs: jaxtyping.Array,  # [B, L, N, H]
    positions: jaxtyping.Array,  # [B, L]
    head_dim: int,
    rope_theta: int = 1_000_000,
) -> jaxtyping.Array:
  """Applies RoPE with barriered f32 arithmetic and TP shard_map support."""
  tp_size, mesh = _active_tp_size_and_mesh('tp')
  if mesh is not None and tp_size > 1 and int(inputs.shape[2]) % tp_size == 0:
    return jax.shard_map(
        lambda x_loc, p_loc: _apply_rope_canonical_local(
            x_loc, p_loc, head_dim=head_dim, rope_theta=rope_theta
        ),
        mesh=mesh,
        in_specs=(P(None, None, 'tp', None), P(None, None)),
        out_specs=P(None, None, 'tp', None),
        check_vma=False,
    )(inputs, positions)
  return _apply_rope_canonical_local(
      inputs, positions, head_dim=head_dim, rope_theta=rope_theta
  )


def _apply_rope_canonical_qk_local(
    query: jaxtyping.Array,  # [B, L, QH_local, H]
    key: jaxtyping.Array,  # [B, L, KH_local, H]
    positions: jaxtyping.Array,  # [B, L]
    head_dim: int,
    rope_theta: int,
) -> tuple[jaxtyping.Array, jaxtyping.Array]:
  """Rotates the query and key heads of one rank in a single RoPE body."""
  num_query_heads = int(query.shape[2])
  rotated = _apply_rope_canonical_local(
      jnp.concatenate([query, key], axis=2),
      positions,
      head_dim=head_dim,
      rope_theta=rope_theta,
  )
  return rotated[:, :, :num_query_heads, :], rotated[:, :, num_query_heads:, :]


def apply_rope_canonical_qk(
    query: jaxtyping.Array,  # [B, L, QH, H]
    key: jaxtyping.Array,  # [B, L, KH, H]
    positions: jaxtyping.Array,  # [B, L]
    head_dim: int,
    rope_theta: int = 1_000_000,
) -> tuple[jaxtyping.Array, jaxtyping.Array]:
  """Fused `apply_rope_canonical` of `query` and `key`.

  RoPE is element-wise per head, so stacking the query heads in front of the
  key heads and rotating once is bitwise identical to two separate calls
  (`qwen3_model_canon_test.test_apply_rope_canonical_qk_matches_separate_calls`).
  When the two tensors cannot share one `shard_map` (different dtypes, or a
  head count that is not a multiple of the TP size), it falls back to two
  separate calls.

  Args:
    query: Queries `[B, L, QH, H]`.
    key: Keys `[B, L, KH, H]`.
    positions: Token positions `[B, L]`.
    head_dim: Head dimension `H`.
    rope_theta: RoPE base frequency.

  Returns:
    The rotated `(query, key)`, same shapes and dtypes as the inputs.
  """
  if query.dtype != key.dtype:
    return (
        apply_rope_canonical(
            query, positions, head_dim=head_dim, rope_theta=rope_theta
        ),
        apply_rope_canonical(
            key, positions, head_dim=head_dim, rope_theta=rope_theta
        ),
    )
  tp_size, mesh = _active_tp_size_and_mesh('tp')
  if (
      mesh is not None
      and tp_size > 1
      and int(query.shape[2]) % tp_size == 0
      and int(key.shape[2]) % tp_size == 0
  ):
    return jax.shard_map(
        lambda q_loc, k_loc, p_loc: _apply_rope_canonical_qk_local(
            q_loc, k_loc, p_loc, head_dim=head_dim, rope_theta=rope_theta
        ),
        mesh=mesh,
        in_specs=(
            P(None, None, 'tp', None),
            P(None, None, 'tp', None),
            P(None, None),
        ),
        out_specs=(P(None, None, 'tp', None), P(None, None, 'tp', None)),
        check_vma=False,
    )(query, key, positions)
  if mesh is not None and tp_size > 1:
    # Only one of the two tensors is TP-divisible: let each call decide.
    return (
        apply_rope_canonical(
            query, positions, head_dim=head_dim, rope_theta=rope_theta
        ),
        apply_rope_canonical(
            key, positions, head_dim=head_dim, rope_theta=rope_theta
        ),
    )
  return _apply_rope_canonical_qk_local(
      query, key, positions, head_dim=head_dim, rope_theta=rope_theta
  )


def fused_qk_norm_rope_admitted(
    cc: CanonKernelConfig,
    q_norm: CanonRMSNorm,
    k_norm: CanonRMSNorm,
    query: jax.Array,
    key: jax.Array,
) -> bool:
  """Whether `canon_qk_norm_rope` replaces `q_norm / k_norm -> RoPE` here.

  Requires both canonical switches, the kernel's geometry (`head_dim == 128`,
  bf16 outputs, one epsilon for q and k) and head counts the TP mesh splits.

  Args:
    cc: The kernel switches.
    q_norm: The `q_norm` module.
    k_norm: The `k_norm` module.
    query: Raw query projections `[B, T, QH, H]`.
    key: Raw key projections `[B, T, KH, H]`.

  Returns:
    `True` if the fused kernel applies.
  """
  if not (cc.use_canon_rmsnorm and cc.use_canon_rope):
    return False
  tp_size, mesh = _active_tp_size_and_mesh('tp')
  if mesh is not None and tp_size > 1:
    if int(query.shape[2]) % tp_size or int(key.shape[2]) % tp_size:
      return False
  head = pallas_qk_norm_rope.HEAD_DIM
  return (
      int(query.shape[-1]) == head
      and int(key.shape[-1]) == head
      and float(q_norm.norm_eps) == float(k_norm.norm_eps)
      and jnp.dtype(q_norm.dtype) == jnp.bfloat16
      and jnp.dtype(k_norm.dtype) == jnp.bfloat16
  )


def canon_qk_norm_rope(
    q_raw: jax.Array,  # [B, T, QH, H]
    k_raw: jax.Array,  # [B, T, KH, H]
    q_weight: jax.Array,  # [H]
    k_weight: jax.Array,  # [H]
    positions: jax.Array,  # [B, T]
    *,
    norm_eps: float,
    rope_theta: float,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
  """`q_norm / k_norm -> RoPE` as one Pallas launch.

  Replaces `_canon_rmsnorm_nd` (twice) and `apply_rope_canonical_qk`: per TP
  shard (heads over `tp`, batch over the data axes when divisible) the raw
  projections are viewed as `[B*T_local, heads * H]` rows and normalized +
  rotated in VMEM (`pallas_qk_norm_rope`). The `(cos, sin)` tables depend on
  the positions only (XLA shares identical subgraphs across layers). Decode
  (`T=1`) and prefill (`T=L`) rows run the same tile program without
  `ROPE_PAD_ROWS` or XLA `optimization_barrier`s.

  Args:
    q_raw: Raw query projections.
    k_raw: Raw key projections.
    q_weight: `q_norm` gamma.
    k_weight: `k_norm` gamma.
    positions: Token positions.
    norm_eps: RMSNorm epsilon (shared by `q_norm` and `k_norm`).
    rope_theta: RoPE base frequency.
    interpret: Pallas interpret mode.

  Returns:
    The normalized, rotated `(query, key)` in bf16.
  """
  b, t = int(q_raw.shape[0]), int(q_raw.shape[1])
  head = pallas_qk_norm_rope.HEAD_DIM
  tp_size, _ = _active_tp_size_and_mesh('tp')
  mesh = _active_mesh()
  data_axes, num_shards = _data_axes(mesh)
  batch_spec = data_axes if (data_axes and b % num_shards == 0) else None

  def local(q_loc, k_loc, gq, gk, pos_loc):
    b_loc = int(q_loc.shape[0])
    qh_loc, kh_loc = int(q_loc.shape[2]), int(k_loc.shape[2])
    # Tables are derived from the positions inside the body in both the
    # forward and the VJP so only the int32 positions are kept as a residual.
    q_out, k_out = pallas_qk_norm_rope.qk_norm_rope_vjp(
        q_loc.reshape(b_loc * t, qh_loc * head).astype(jnp.bfloat16),
        k_loc.reshape(b_loc * t, kh_loc * head).astype(jnp.bfloat16),
        gq.astype(jnp.bfloat16),
        gk.astype(jnp.bfloat16),
        pos_loc,
        epsilon=norm_eps,
        rope_theta=rope_theta,
        interpret=interpret,
    )
    return (
        q_out.reshape(b_loc, t, qh_loc, head),
        k_out.reshape(b_loc, t, kh_loc, head),
    )

  if mesh is not None and (tp_size > 1 or batch_spec is not None):
    head_spec = 'tp' if tp_size > 1 else None
    spec = P(batch_spec, None, head_spec, None)
    return jax.shard_map(
        lambda *a: _column_parallel_local(local, *a),
        mesh=mesh,
        in_specs=(spec, spec, P(None), P(None), P(batch_spec, None)),
        out_specs=(spec, spec),
        check_vma=False,
    )(q_raw, k_raw, q_weight, k_weight, positions)
  return local(q_raw, k_raw, q_weight, k_weight, positions)


def _canonical_online_attention_local(
    query_proj: jax.Array,  # [B, T, QH, D]
    key_proj: jax.Array,  # [B, S, KH, D]
    value_proj: jax.Array,  # [B, S, KH, D]
    *,
    scale: float,
    attn_mask: jax.Array | None,  # [B, T, S]
    segment_ids: jax.Array | None = None,  # [B, T]
    kv_block_size: int = DEFAULT_ATTENTION_KV_BLOCK_SIZE,
    interpret: bool = False,
) -> jax.Array:
  """Local per-rank body of the fixed-tile online softmax attention.

  Builds the GQA-grouped operands and the merged boolean mask, then runs
  `canon_attention.attention_core` (`flash_fwd_pallas` forward with
  `flash_bwd_pallas` backward). `interpret` runs both Pallas kernels in
  interpret mode (CPU).

  Args:
    query_proj: Queries `[B, T, QH, D]`.
    key_proj: Keys `[B, S, KH, D]`.
    value_proj: Values `[B, S, KH, D]`.
    scale: Softmax temperature (`1 / sqrt(D)`).
    attn_mask: Optional attention mask `[B, T, S]`; `None` attends everywhere.
    segment_ids: Optional segment ids `[B, T]`, merged into the mask for
      self-attention (`T == S`).
    kv_block_size: Fixed key block (`bkv_csz`).
    interpret: Pallas interpret mode of the forward and backward kernels (CPU
      tests).

  Returns:
    Attention output `[B, T, QH, D]` in the query dtype.
  """
  b, t, qh, d = query_proj.shape
  _, s, kh, _ = key_proj.shape
  g = qh // kh

  if attn_mask is not None:
    mask_bts = attn_mask.astype(jnp.bool_)
  else:
    mask_bts = jnp.ones((b, t, s), dtype=jnp.bool_)

  if segment_ids is not None:
    if t != s:
      raise ValueError(
          'segment_ids are only supported for self-attention (T == S), got'
          f' T={t}, S={s}'
      )
    seg_mask = segment_ids[:, :, None] == segment_ids[:, None, :]
    mask_bts = jnp.logical_and(mask_bts, seg_mask)

  if canon_attention.packed_decode_admits(t, g):
    # Decode-sized launch: all G * T rows of a KV head in one packed tile,
    # K / V read in place from the cache layout (bitwise the grouped kernel's
    # rows; see `canon_attention.flash_fwd_pallas_decode`).
    return canon_attention.attention_decode(
        query_proj,
        key_proj,
        value_proj,
        mask_bts,
        scale=scale,
        kv_block_size=kv_block_size,
        interpret=interpret,
    )

  q_grouped = query_proj.reshape(b, t, kh, g, d).transpose(0, 2, 3, 1, 4)
  k_grouped = key_proj.transpose(0, 2, 1, 3)  # [B, KH, S, D]
  v_grouped = value_proj.transpose(0, 2, 1, 3)  # [B, KH, S, D]
  out = canon_attention.attention_core(
      q_grouped,
      k_grouped,
      v_grouped,
      mask_bts,
      scale=scale,
      kv_block_size=kv_block_size,
      interpret=interpret,
  )  # [B, KH, G, T, D]
  return out.transpose(0, 3, 1, 2, 4).reshape(b, t, qh, d)


def canonical_online_attention(
    query_proj: jax.Array,  # [B, T, QH, D]
    key_proj: jax.Array,  # [B, S, KH, D]
    value_proj: jax.Array,  # [B, S, KH, D]
    *,
    scale: float,
    attn_mask: jax.Array | None,  # [B, T, S]
    segment_ids: jax.Array | None = None,  # [B, T]
    kv_block_size: int = DEFAULT_ATTENTION_KV_BLOCK_SIZE,
    interpret: bool = False,
) -> jax.Array:
  """Fixed-tile online softmax attention (`bkv_csz=512`; Pallas forward, A4)."""
  tp_size, mesh = _active_tp_size_and_mesh('tp')
  if mesh is not None and tp_size > 1 and int(key_proj.shape[2]) % tp_size == 0:
    mask_spec = P(None, None, None) if attn_mask is not None else None
    seg_spec = P(None, None) if segment_ids is not None else None

    def local_attn(q_loc, k_loc, v_loc, m_loc, s_loc):
      return _canonical_online_attention_local(
          q_loc,
          k_loc,
          v_loc,
          scale=scale,
          attn_mask=m_loc,
          segment_ids=s_loc,
          kv_block_size=kv_block_size,
          interpret=interpret,
      )

    return jax.shard_map(
        local_attn,
        mesh=mesh,
        in_specs=(
            P(None, None, 'tp', None),
            P(None, None, 'tp', None),
            P(None, None, 'tp', None),
            mask_spec,
            seg_spec,
        ),
        out_specs=P(None, None, 'tp', None),
        check_vma=False,
    )(query_proj, key_proj, value_proj, attn_mask, segment_ids)
  return _canonical_online_attention_local(
      query_proj,
      key_proj,
      value_proj,
      scale=scale,
      attn_mask=attn_mask,
      segment_ids=segment_ids,
      kv_block_size=kv_block_size,
      interpret=interpret,
  )


def rpa_attention_selected() -> bool:
  """Whether `canon_attention.ATTENTION_FWD` routes attention to the RPA kernel."""
  return canon_attention.ATTENTION_FWD == canon_attention.RPA_FWD


@flax.struct.dataclass
class RaggedSpec:
  """One layer's paged-attention inputs and call-site controls."""

  metadata: paged_attention.PagedAttnMetadata | None
  kv_cache: jax.Array | None
  cache_name: str = flax.struct.field(pytree_node=False)
  mesh: MeshLike | None = flax.struct.field(pytree_node=False)
  fresh_cache_shape: tuple[int, ...] | None = flax.struct.field(
      pytree_node=False, default=None
  )
  max_q_len: int | None = flax.struct.field(pytree_node=False, default=None)
  kv_compute_size: int = flax.struct.field(pytree_node=False, default=128)
  use_splash: bool = flax.struct.field(pytree_node=False, default=False)


def _mesh_context(mesh: MeshLike | None):
  """`with mesh:` when a physical mesh is given (the kernels read it)."""
  if mesh is None or isinstance(mesh, jax.sharding.AbstractMesh):
    return contextlib.nullcontext()
  return mesh


def _scale_query_canonical(query_proj: jax.Array, scale: float) -> jax.Array:
  """Pre-scales Q identically for Batched RPA (`sm_scale=1.0`) and Splash."""
  scaled = fixed_order_reduce.hard_upcast(query_proj) * jnp.float32(scale)
  return fixed_order_reduce.hard_round(scaled, query_proj.dtype)


def _canonical_splash_attention(
    query_proj: jax.Array,  # [B, S, QH, D]
    key_proj: jax.Array,  # [B, S, KH, D]
    value_proj: jax.Array,  # [B, S, KH, D]
    *,
    mesh: MeshLike | None,
    scale: float,
    kv_compute_size: int,
) -> jax.Array:
  """Right-padded causal Splash Attention bit-exact with Batched RPA."""
  # pylint: disable=g-import-not-at-top
  q_scaled = _scale_query_canonical(query_proj, scale)
  s = int(q_scaled.shape[1])
  # Forward bitwise parity depends only on `block_kv_compute == kv_compute_size`
  # (matching Batched RPA's reduction chain); larger `block_q` / `block_kv`
  # and backward (`dkv` / `dq`) tiles cut Splash grid launches with zero
  # forward bit drift.
  block_q = 512 if s % 512 == 0 else (256 if s % 256 == 0 else 128)
  block_kv = 512 if s % 512 == 0 else (
      256 if s % 256 == 0 else kv_compute_size
  )
  block_bwd = 256 if s % 256 == 0 else kv_compute_size
  try:
    from tokamax._src.ops.splash_attention import splash_attention_kernel as splash_lib
    from tokamax._src.ops.splash_attention import splash_attention_mask as mask_lib

    splash_fn = splash_lib.make_splash_mqa_single_device(
        mask=mask_lib.CausalMask((s, s)),
        config=splash_lib.SplashConfig(
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=kv_compute_size,
            block_q_dkv=block_bwd,
            block_kv_dkv=block_bwd,
            block_kv_dkv_compute=block_bwd,
            block_q_dq=block_bwd,
            block_kv_dq=block_bwd,
            use_base2_exp=False,
            fuse_reciprocal=True,
        ),
    )
  except ImportError:
    from jax.experimental.pallas.ops.tpu import splash_attention as jax_splash

    q_per_kv = int(q_scaled.shape[2]) // int(key_proj.shape[2])
    causal_mask = jax_splash.CausalMask((s, s))
    splash_fn = jax_splash.make_splash_mqa_single_device(
        mask=jax_splash.MultiHeadMask([causal_mask] * q_per_kv),
        block_sizes=jax_splash.BlockSizes(
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=kv_compute_size,
            block_q_dkv=block_bwd,
            block_kv_dkv=block_bwd,
            block_kv_dkv_compute=block_bwd,
            block_q_dq=block_bwd,
            block_kv_dq=block_bwd,
        ),
    )

  def _run_local(q_l, k_l, v_l):
    b_l, s_l, qh_l, d_l = q_l.shape
    kh_l = k_l.shape[2]
    q_mqa = jnp.transpose(q_l, (0, 2, 1, 3)).reshape(
        b_l, kh_l, qh_l // kh_l, s_l, d_l
    )
    k_mqa = jnp.transpose(k_l, (0, 2, 1, 3))
    v_mqa = jnp.transpose(v_l, (0, 2, 1, 3))
    out_raw = jax.vmap(jax.vmap(splash_fn))(q_mqa, k_mqa, v_mqa)
    return jnp.transpose(
        out_raw.reshape(b_l, qh_l, s_l, d_l), (0, 2, 1, 3)
    )

  if mesh is not None:
    manual = set(mesh.manual_axes)
    tp_spec = 'tp' if 'tp' in mesh.shape and 'tp' not in manual else None
    if tp_spec is not None:
      spec = P(None, None, tp_spec, None)
      return jax.shard_map(
          _run_local,
          mesh=mesh,
          in_specs=(spec, spec, spec),
          out_specs=spec,
          check_vma=False,
      )(q_scaled, key_proj, value_proj)
  return _run_local(q_scaled, key_proj, value_proj)


def ragged_rpa_attention(
    query_proj: jax.Array,  # [num_groups, tokens_per_group, QH, D]
    key_proj: jax.Array,  # [num_groups, tokens_per_group, KH, D]
    value_proj: jax.Array,  # [num_groups, tokens_per_group, KH, D]
    spec: RaggedSpec,
    *,
    scale: float,
    canonical: bool,
) -> tuple[jax.Array, jax.Array | None]:
  """Ragged paged attention (Batched RPA) or Splash attention of one layer."""
  if spec.use_splash:
    return (
        _canonical_splash_attention(
            query_proj,
            key_proj,
            value_proj,
            mesh=spec.mesh,
            scale=scale,
            kv_compute_size=spec.kv_compute_size,
        ),
        None,
    )
  assert spec.metadata is not None
  kv_cache = spec.kv_cache
  if kv_cache is None:
    if spec.fresh_cache_shape is None:
      raise ValueError('RaggedSpec needs `kv_cache` or `fresh_cache_shape`')
    kv_cache = jnp.zeros(spec.fresh_cache_shape, key_proj.dtype)
  num_groups, tokens_per_group, qh, d = query_proj.shape
  num_tokens = num_groups * tokens_per_group
  kh = key_proj.shape[2]
  if canonical:
    query_proj = _scale_query_canonical(query_proj, scale)
    sm_scale = 1.0
  else:
    sm_scale = scale
  out, new_kv_cache = paged_attention.paged_attention(
      query_proj.reshape(num_tokens, qh, d),
      key_proj.reshape(num_tokens, kh, d),
      value_proj.reshape(num_tokens, kh, d),
      kv_cache,
      spec.metadata,
      cache_name=spec.cache_name,
      mesh=spec.mesh,
      sm_scale=sm_scale,
      max_q_len=spec.max_q_len,
      canonical=canonical,
      kv_compute_size=spec.kv_compute_size,
  )
  return out.reshape(num_groups, tokens_per_group, qh, d), new_kv_cache


def _dense_rpa_mesh() -> jax.sharding.Mesh | None:
  """The physical TP mesh of the bench's dense `RPA_FWD` forms."""
  _, mesh = _active_tp_size_and_mesh('tp')
  if isinstance(mesh, jax.sharding.AbstractMesh):
    raise NotImplementedError(
        f'the dense {canon_attention.RPA_FWD!r} forms do not run inside a'
        ' manual shard_map'
    )
  return mesh


def _check_rpa_contract(
    attn_mask: jax.Array | None, segment_ids: jax.Array | None
) -> None:
  """The RPA backend only runs the bench's prefix-causal programs."""
  if attn_mask is None:
    raise ValueError(
        f'{canon_attention.RPA_FWD!r} implements prefix-causal attention;'
        ' attn_mask=None (unmasked attention) is not supported'
    )
  if segment_ids is not None:
    raise ValueError(
        f'{canon_attention.RPA_FWD!r} does not support segment_ids (packed'
        ' sequences)'
    )


def rpa_attention_cacheless(
    query_proj: jax.Array,  # [B, T, QH, D]
    key_proj: jax.Array,  # [B, T, KH, D]
    value_proj: jax.Array,  # [B, T, KH, D]
    *,
    scale: float,
    attn_mask: jax.Array | None,
    segment_ids: jax.Array | None = None,
) -> jax.Array:
  """Cacheless causal attention on the engine's RPA kernel (`RPA_FWD`).

  `attn_mask` must be the causal mask implied by the positions (the kernel
  masks causally on absolute positions and the mask is not re-validated).

  Args:
    query_proj: Queries `[B, T, QH, D]`.
    key_proj: Keys `[B, T, KH, D]`.
    value_proj: Values `[B, T, KH, D]`.
    scale: Softmax scale.
    attn_mask: The bench's `[B, T, T]` causal mask (required).
    segment_ids: Unsupported (raises).

  Returns:
    `out[B, T, QH, D]`; see `rpa_backend.attention_cacheless`.
  """
  _check_rpa_contract(attn_mask, segment_ids)
  return rpa_backend.attention_cacheless(
      query_proj,
      key_proj,
      value_proj,
      scale=scale,
      mesh=_dense_rpa_mesh(),
      tp_axis='tp',
  )


def rpa_attention_cached(
    cache: LayerCache,
    query_proj: jax.Array,  # [B, T, QH, D]
    key_proj: jax.Array,  # [B, T, KH, D]
    value_proj: jax.Array,  # [B, T, KH, D]
    *,
    scale: float,
    attn_mask: jax.Array | None,
    segment_ids: jax.Array | None = None,
) -> tuple[LayerCache, jax.Array]:
  """KV-cached attention on the engine's RPA kernel (`RPA_FWD`).

  The new rows are written at `[end_index, end_index + T)` of every
  sequence's page table (`attn_mask` must be the prefix-causal mask of those
  positions); the dense `init_cache` layout is converted to the paged layout
  on the first call, see `rpa_backend.attention_cached`.

  Args:
    cache: The layer cache (`'k'`, `'v'`, `'end_index'`).
    query_proj: Queries `[B, T, QH, D]`.
    key_proj: New keys `[B, T, KH, D]`.
    value_proj: New values `[B, T, KH, D]`.
    scale: Softmax scale.
    attn_mask: The bench's `[B, T, S]` mask (required).
    segment_ids: Unsupported (raises).

  Returns:
    `(new_cache, out[B, T, QH, D])`.
  """
  _check_rpa_contract(attn_mask, segment_ids)
  return rpa_backend.attention_cached(
      cache,
      query_proj,
      key_proj,
      value_proj,
      scale=scale,
      mesh=_dense_rpa_mesh(),
      tp_axis='tp',
  )


_LmHeadEndpoint = Literal['tied_embed', 'untied_lm_head']


def _lm_head_weight_is_column_major(
    endpoint: _LmHeadEndpoint, vocab_local: int
) -> bool:
  """Whether XLA holds the per-rank `[D, V_local]` head weight column-major.

  The tied head multiplies by `embedding.T`, a transposed view of the
  row-major `[V, D]` table. The untied `[D, V]` parameter gets TPU's default
  device layout, which is column-major (`{0, 1}`) when `V_local` is not a
  multiple of the 128-lane tile (Qwen3's `151936 / TP` for `TP in {2, 4, 8}`;
  `151936 = 1187 * 128`, so untied `TP = 1` is row-major) and row-major
  otherwise. For a column-major weight the
  head's NT kernel (`transpose_rhs`) reads `W.T` as a bitcast instead of
  paying a row-major relayout copy of the shard per call; for a row-major one
  it would add a transpose, so it is only selected here. This is a layout
  heuristic that affects performance only: both kernel forms are bitwise
  identical, so a wrong guess costs one transpose copy of the shard per call,
  never different numbers.

  Args:
    endpoint: `'tied_embed'` or `'untied_lm_head'`.
    vocab_local: `V / TP`.

  Returns:
    Whether to run the head's matmul on `W.T`.

  Raises:
    ValueError: If `endpoint` is neither `'tied_embed'` nor `'untied_lm_head'`.
  """
  if endpoint == 'tied_embed':
    return True
  if endpoint == 'untied_lm_head':
    return vocab_local % _TPU_LANES != 0
  raise ValueError(
      f'Unrecognized LM head endpoint {endpoint!r}; expected'
      " 'tied_embed' or 'untied_lm_head'."
  )


def _fixed_m_lm_head_2d_local(
    x_bf16: jax.Array,  # [M, D]
    w_bf16: jax.Array,  # [D, V_local]
    *,
    contract: model_contracts.ModelContract,
    interpret: bool,
    endpoint: _LmHeadEndpoint,
) -> jax.Array:
  """Local per-rank `FIXED_M=256` padded/chunked LM head."""
  hidden = int(x_bf16.shape[1])
  vocab = int(w_bf16.shape[1])
  local_matmul = fixed_lm_head.canonical_local_matmul(
      contract,
      interpret=interpret,
      transpose_rhs=_lm_head_weight_is_column_major(endpoint, vocab),
  )
  bk = fixed_lm_head.BK if hidden >= 1024 else contract.block_k
  return fixed_lm_head.fixed_m_lm_head_local(
      x_bf16,
      w_bf16,
      local_matmul=local_matmul,
      fixed_m=fixed_lm_head.FIXED_M,
      block_k=bk,
  )


def _fixed_m_lm_head_2d(
    x_2d: jax.Array,  # [M, D]
    w_dv: jax.Array,  # [D, V]
    *,
    contract: model_contracts.ModelContract,
    interpret: bool,
    endpoint: _LmHeadEndpoint,
) -> jax.Array:
  """Runs the `FIXED_M=256` padded/chunked LM head on `[M, D] @ [D, V]`."""
  x_bf16 = x_2d.astype(jnp.bfloat16)
  w_bf16 = w_dv.astype(jnp.bfloat16)
  tp_size, _ = _active_tp_size_and_mesh('tp')
  mesh = _active_mesh()
  data_axes, num_shards = _data_axes(mesh)
  use_tp = (
      mesh is not None and tp_size > 1 and int(w_bf16.shape[1]) % tp_size == 0
  )
  if mesh is not None and (use_tp or data_axes):
    vocab_spec = 'tp' if use_tp else None
    m = int(x_bf16.shape[0])
    mp = model_contracts.round_up(m, num_shards) if data_axes else m
    x_in = (
        jnp.pad(x_bf16, ((0, mp - m), (0, 0)))
        if mp != m
        else x_bf16
    )
    row_spec = data_axes if data_axes else None

    def local_head(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
      # Vocab-parallel head: `x` data-sharded / TP-replicated, `W`
      # column-sharded on TP and replicated on data axes. JAX's transpose
      # supplies the TP `psum` on `dx` and data-axis `psum` on `dw`.
      return _column_parallel_local(
          lambda a, weight: _fixed_m_lm_head_2d_local(
              a,
              weight,
              contract=contract,
              interpret=interpret,
              endpoint=endpoint,
          ),
          x_loc,
          w_loc,
      )

    out = jax.shard_map(
        local_head,
        mesh=mesh,
        in_specs=(P(row_spec, None), P(None, vocab_spec)),
        out_specs=P(row_spec, vocab_spec),
        check_vma=False,
    )(x_in, w_bf16)
    return out[:m] if mp != m else out

  return _fixed_m_lm_head_2d_local(
      x_bf16, w_bf16, contract=contract, interpret=interpret, endpoint=endpoint
  )


class CanonEinsum(nnx.Module):
  """Einsum module supporting both stock `jnp.einsum` and Zero-TIM matmul."""

  def __init__(
      self,
      einsum_str: str,
      shape: flax.typing.Shape,
      *,
      rngs: nnx.Rngs,
      sharding: Tuple[str | None, ...],
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
  ):
    self.einsum_str = einsum_str
    self.shape = shape
    self.dtype = dtype
    self.w = nnx.Param(
        nnx.initializers.glorot_uniform()(
            rngs.params(), shape, dtype=param_dtype
        ),
        sharding=sharding,
    )

  @jax.named_scope('einsum')
  def __call__(
      self,
      x: jaxtyping.ArrayLike,
      *,
      use_canon: bool = False,
      use_fixed_order_reduce: bool = False,
      contract: model_contracts.ModelContract | None = None,
      interpret: bool = False,
  ) -> jaxtyping.Array:
    x_arr = jnp.astype(x, self.dtype)
    w_arr = jnp.astype(self.w.value, self.dtype)

    if self.einsum_str == 'BTNH,NHD->BTD':
      b, t, n_heads, head_dim = x_arr.shape
      _, _, d = w_arr.shape
      tp_size, mesh = _active_tp_size_and_mesh('tp')

      def local_mm(a2: jax.Array, w2: jax.Array) -> jax.Array:
        if use_canon and contract is not None:
          return _canon_matmul_2d(
              a2,
              w2,
              contract=contract,
              interpret=interpret,
              out_dtype=jnp.bfloat16,
          )
        return jnp.dot(a2.astype(jnp.bfloat16), w2.astype(jnp.bfloat16)).astype(
            jnp.bfloat16
        )

      if VIRTUAL_TP_SHARDS is not None and not use_fixed_order_reduce:
        raise ValueError(
            f'VIRTUAL_TP_SHARDS={VIRTUAL_TP_SHARDS} requires'
            ' use_fixed_order_reduce=True'
        )
      if not use_canon and not use_fixed_order_reduce:
        return jnp.einsum(self.einsum_str, x_arr, w_arr)

      if mesh is not None and tp_size > 1:

        def local_o_proj(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
          a2 = x_loc.reshape(b * t, -1).astype(jnp.bfloat16)
          w2 = w_loc.reshape(a2.shape[1], d).astype(jnp.bfloat16)
          if use_fixed_order_reduce:
            # Contract-parallel site: the bf16 per-rank (or per virtual shard,
            # `VIRTUAL_TP_SHARDS`) partials are summed in fixed order (bitwise
            # identical to every other reducer mode); the VJP broadcasts the
            # full cotangent to every partial.
            acc = _contract_parallel_sum(
                a2, w2, local_mm, tp_size=tp_size, rows=b * t
            )
          else:
            acc = lax.psum(local_mm(a2, w2), 'tp')
          return acc.astype(self.dtype).reshape(b, t, d)

        return jax.shard_map(
            local_o_proj,
            mesh=mesh,
            in_specs=(P(None, None, 'tp', None), P('tp', None, None)),
            out_specs=P(None, None, None),
            check_vma=False,
        )(x_arr, w_arr)

      if use_fixed_order_reduce:
        a2 = x_arr.reshape(b * t, n_heads * head_dim).astype(jnp.bfloat16)
        w2 = w_arr.reshape(n_heads * head_dim, d).astype(jnp.bfloat16)
        acc = _contract_parallel_sum(
            a2, w2, local_mm, tp_size=1, rows=b * t, split_units=n_heads
        )
        return acc.astype(self.dtype).reshape(b, t, d)

      if not use_canon or contract is None:
        return jnp.einsum(self.einsum_str, x_arr, w_arr)

      x_2d = x_arr.reshape(b * t, n_heads * head_dim)
      w_2d = w_arr.reshape(n_heads * head_dim, d)
      out_2d = _canon_matmul_2d(
          x_2d,
          w_2d,
          contract=contract,
          interpret=interpret,
          out_dtype=self.dtype,
      )
      return out_2d.reshape(b, t, d)

    if not use_canon or contract is None:
      return jnp.einsum(self.einsum_str, x_arr, w_arr)

    if self.einsum_str in ('BTD,DNH->BTNH', 'BSD,DKH->BSKH'):
      b, t, d = x_arr.shape
      _, n_heads, head_dim = w_arr.shape
      tp_size, mesh = _active_tp_size_and_mesh('tp')
      if mesh is not None and tp_size > 1 and n_heads % tp_size == 0:

        def local_qkv(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
          n_h_loc = int(w_loc.shape[1])

          def _mm(a_3d: jax.Array, weight_3d: jax.Array) -> jax.Array:
            out_2d = _canon_matmul_2d(
                a_3d.reshape(b * t, d),
                weight_3d.reshape(d, n_h_loc * head_dim),
                contract=contract,
                interpret=interpret,
                out_dtype=self.dtype,
            )
            return out_2d.reshape(b, t, n_h_loc, head_dim)

          return _column_parallel_local(_mm, x_loc, w_loc)

        return jax.shard_map(
            local_qkv,
            mesh=mesh,
            in_specs=(P(None, None, None), P(None, 'tp', None)),
            out_specs=P(None, None, 'tp', None),
            check_vma=False,
        )(x_arr, w_arr)

      x_2d = x_arr.reshape(b * t, d)
      w_2d = w_arr.reshape(d, n_heads * head_dim)
      out_2d = _canon_matmul_2d(
          x_2d,
          w_2d,
          contract=contract,
          interpret=interpret,
          out_dtype=self.dtype,
      )
      return out_2d.reshape(b, t, n_heads, head_dim)

    if self.einsum_str == 'BTD,DV->BTV':
      b, t, d = x_arr.shape
      _, vocab = w_arr.shape
      x_2d = x_arr.reshape(b * t, d)
      out_2d = _fixed_m_lm_head_2d(
          x_2d,
          w_arr,
          contract=contract,
          interpret=interpret,
          endpoint='untied_lm_head',
      )
      return out_2d.astype(self.dtype).reshape(b, t, vocab)

    return jnp.einsum(self.einsum_str, x_arr, w_arr)


class CanonEmbedder(nnx.Module):
  """Embedder module supporting stock decode and fixed_lm_head decode."""

  def __init__(
      self,
      vocab_size: int,
      embed_dim: int,
      *,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
  ):
    self.input_embedding = nnx.Param(
        nnx.initializers.normal(dtype=param_dtype)(
            rngs.params(), (vocab_size, embed_dim)
        ),
        sharding=shd_config.emb_vd,
    )
    self.shd_config = shd_config
    self.dtype = dtype

  @jax.named_scope('embedder_encode')
  def encode(
      self,
      x: jaxtyping.ArrayLike,
      *,
      use_canon: bool = True,
  ) -> jaxtyping.Array:
    if not use_canon:
      out = self.input_embedding[(x,)]
      out = jnp.astype(out, self.dtype)
      return shard(out, self.shd_config.act_btd)  # pyrefly: ignore[bad-argument-type]
    x_ids = jnp.asarray(x, dtype=jnp.int32)
    out = self.input_embedding[(x_ids,)]
    if jnp.dtype(out.dtype) != jnp.dtype(self.dtype):
      out = fixed_order_reduce.hard_round(out, self.dtype)
    axes = tuple(self.shd_config.act_btd)
    axes = axes + (None,) * max(0, out.ndim - len(axes))
    act_spec = (*axes[: out.ndim - 1], None)
    return shard(out, act_spec)  # pyrefly: ignore[bad-argument-type]

  @jax.named_scope('embedder_decode')
  def decode(
      self,
      x: jaxtyping.ArrayLike,
      *,
      use_fixed_lm_head: bool = False,
      contract: model_contracts.ModelContract | None = None,
      interpret: bool = False,
  ) -> jaxtyping.Array:
    x_arr = jnp.astype(x, self.dtype)
    w_arr = jnp.astype(self.input_embedding.value, self.dtype)
    if not use_fixed_lm_head or contract is None:
      return jnp.dot(x_arr, w_arr.T)

    b, t, d = x_arr.shape
    vocab = w_arr.shape[0]
    x_2d = x_arr.reshape(b * t, d)
    out_2d = _fixed_m_lm_head_2d(
        x_2d,
        w_arr.T,
        contract=contract,
        interpret=interpret,
        endpoint='tied_embed',
    )
    return out_2d.astype(self.dtype).reshape(b, t, vocab)


class CanonRMSNorm(nnx.Module):
  """RMSNorm layer supporting stock JAX and the `pallas_rmsnorm` kernel."""

  def __init__(
      self,
      dim: int,
      *,
      norm_eps: float = 1e-06,
      rngs: nnx.Rngs,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
  ):
    self.w = nnx.Param(
        nnx.initializers.ones_init()(
            rngs.params(), dim, param_dtype  # pyrefly: ignore[bad-argument-type]
        ),  # pyrefly: ignore[bad-argument-type]
        sharding=shd_config.rms_norm_weight,
    )
    self.norm_eps = norm_eps
    self.dtype = dtype

  @jax.named_scope('rms_norm')
  def __call__(
      self,
      x: jaxtyping.Array,
      *,
      use_canon: bool = False,
      interpret: bool = False,
  ) -> jaxtyping.Array:
    if not use_canon:
      x_f32 = jnp.astype(x, jnp.float32)
      rms = jnp.sqrt(jnp.mean(x_f32**2, axis=-1, keepdims=True) + self.norm_eps)
      return jnp.astype(
          jnp.astype(self.w.value, jnp.float32) * (x_f32 / rms), self.dtype
      )
    return _canon_rmsnorm_nd(
        x,
        self.w.value,
        norm_eps=self.norm_eps,
        interpret=interpret,
        out_dtype=self.dtype,
    )


class CanonAttention(nnx.Module):
  """Attention module with Zero-TIM kernel switches."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      canon_config: CanonKernelConfig,
      contract: model_contracts.ModelContract,
  ):
    self.config = config
    self.shd_config = config.shd_config
    self.canon_config = canon_config
    self.contract = contract
    self.q_proj = CanonEinsum(
        einsum_str='BTD,DNH->BTNH',
        shape=(config.embed_dim, config.num_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.q_weight_dnh,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.k_proj = CanonEinsum(
        einsum_str='BSD,DKH->BSKH',
        shape=(config.embed_dim, config.num_kv_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.kv_weight_dnh,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.v_proj = CanonEinsum(
        einsum_str='BSD,DKH->BSKH',
        shape=(config.embed_dim, config.num_kv_heads, config.head_dim),
        rngs=rngs,
        sharding=self.shd_config.kv_weight_dnh,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.o_proj = CanonEinsum(
        einsum_str='BTNH,NHD->BTD',
        shape=(config.num_heads, config.head_dim, config.embed_dim),
        rngs=rngs,
        sharding=self.shd_config.o_weight_nhd,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.q_norm = CanonRMSNorm(
        config.head_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=self.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.k_norm = CanonRMSNorm(
        config.head_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=self.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.n_rep = config.num_heads // config.num_kv_heads
    self.scale = self.head_dim**-0.5

  def _qkv_proj(
      self,
      x: jaxtyping.Array,
      *,
      use_canon: bool,
      interpret: bool,
      norm_weight: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes `(q, k, v)` projections, fusing into 1 Pallas call when canonical.

    Latency & HBM Optimization (Horizontal QKV Fusion):
      - Forward Latency: `q_proj`, `k_proj`, and `v_proj` share the exact same
        input `x` `[B, T, D]` and contracting dimension `D`. Concatenating
        `[W_q, W_k, W_v]` along the output column axis on each TP shard and
        invoking one fixed-tile matmul eliminates 2 Pallas kernel launches
        and 2 redundant M-dimension paddings per layer in every Decode step
        and Prefill pass, while keeping output tiles 100% bitwise identical.
      - HBM Residuals: the fused coat saves the input activation `x_2d` only
        ONCE per layer instead of 3 times (-66% QKV activation memory), and
        `canonical_vjp.fused_matmul` keeps the un-fused `W_q/W_k/W_v` parameter
        views (not the concatenated copy) as its backward residual, so the
        fusion adds no persistent weight memory in `Remat=NONE` training.
      - Backward: `dx` is one fused Pallas matmul (`dy_qkv @ W_qkv.T`) whose
        TP partials JAX reduces with the single column-parallel `psum` of the
        replicated `x` (see `_column_parallel_local`).

    Latency & HBM Optimization (RMSNorm prologue fusion,
    `use_canon_norm_matmul`):
      With `norm_weight` (the `input_layernorm` gamma) given, `x` is the
      UN-normalized residual stream and the norm is applied inside the
      projection kernel by `canonical_vjp.fused_norm_matmul`
      (pallas_norm_matmul):
      the normalized rows never leave VMEM, saving one kernel launch and one
      `[M, D]` bf16 HBM round trip per layer in the forward, and the matmul's
      `[M, D]` normalized-row residual in `Remat=NONE` training (the norm is
      re-derived via `plain_rmsnorm` in the backward). Forward is bitwise
      identical to the un-fused `input_layernorm -> _qkv_proj` chain.

    Args:
      x: `[B, T, D]` hidden states (un-normalized iff `norm_weight` is given).
      use_canon: Use the fixed-tile Pallas matmul.
      interpret: Pallas interpret mode.
      norm_weight: Optional `[D]` RMSNorm gamma to fuse as a prologue (requires
        `use_canon`; the caller checks `canonical_vjp.norm_matmul_admits`).

    Returns:
      `(q, k, v)` as `[B, T, N_q, H]`, `[B, T, N_kv, H]`, `[B, T, N_kv, H]`.
    """
    if not use_canon:
      if norm_weight is not None:
        raise ValueError('norm fusion requires the canonical QKV projection')
      return (
          self.q_proj(
              x, use_canon=False, contract=self.contract, interpret=interpret
          ),
          self.k_proj(
              x, use_canon=False, contract=self.contract, interpret=interpret
          ),
          self.v_proj(
              x, use_canon=False, contract=self.contract, interpret=interpret
          ),
      )

    x_arr = jnp.astype(x, self.config.dtype)
    wq = jnp.astype(self.q_proj.w.value, self.config.dtype)
    wk = jnp.astype(self.k_proj.w.value, self.config.dtype)
    wv = jnp.astype(self.v_proj.w.value, self.config.dtype)
    gamma = (
        None
        if norm_weight is None
        else jnp.astype(norm_weight, self.config.dtype)
    )
    b, t, d = x_arr.shape
    _, q_heads, head_dim = wq.shape
    _, kv_heads, _ = wk.shape
    tp_size, mesh = _active_tp_size_and_mesh('tp')

    def fused_2d(
        a_2d: jax.Array, g: jax.Array | None, ws: Tuple[jax.Array, ...]
    ) -> jax.Array:
      if g is None:
        return canonical_vjp.fused_matmul(
            a_2d,
            ws,
            contract=self.contract,
            interpret=interpret,
            out_dtype=self.config.dtype,
        )
      # `norm_eps` is a static Python float shared by every norm of the model
      # (never a traced operand, so the fusion is safe under `jax.checkpoint`).
      return canonical_vjp.fused_norm_matmul(
          a_2d,
          g,
          ws,
          norm_eps=self.config.norm_eps,
          contract=self.contract,
          interpret=interpret,
          out_dtype=self.config.dtype,
      )

    def qkv_2d(
        a_2d: jax.Array, g: jax.Array | None, ws: Tuple[jax.Array, ...]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      if g is not None:
        # One output per projection straight from the kernel (no weight
        # concatenation or output slices on training plans; same bits).
        q_, k_, v_ = canonical_vjp.fused_norm_matmul_split(
            a_2d,
            g,
            ws,
            norm_eps=self.config.norm_eps,
            contract=self.contract,
            interpret=interpret,
            out_dtype=self.config.dtype,
        )
        return q_, k_, v_
      n_q, n_k = int(ws[0].shape[1]), int(ws[1].shape[1])
      q_, k_, v_ = jnp.split(fused_2d(a_2d, g, ws), [n_q, n_q + n_k], axis=1)
      return q_, k_, v_

    if (
        mesh is not None
        and tp_size > 1
        and q_heads % tp_size == 0
        and kv_heads % tp_size == 0
    ):

      def local_qkv_fused(
          x_loc: jax.Array,
          wq_loc: jax.Array,
          wk_loc: jax.Array,
          wv_loc: jax.Array,
          g_loc: jax.Array | None,
      ) -> tuple[jax.Array, jax.Array, jax.Array]:
        qh_loc = int(wq_loc.shape[1])
        kh_loc = int(wk_loc.shape[1])
        q_dim = qh_loc * head_dim
        kv_dim = kh_loc * head_dim

        def _mm_qkv(
            a_3d: jax.Array,
            wq_3d: jax.Array,
            wk_3d: jax.Array,
            wv_3d: jax.Array,
            g_1d: jax.Array | None,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
          # The fused coats concatenate `[W_q | W_k | W_v]` inside the forward
          # only; their VJP residuals keep the un-fused parameter views so the
          # fusion adds no persistent weight copy (see the helpers).
          q_2d, k_2d, v_2d = qkv_2d(
              a_3d.reshape(b * t, d),
              g_1d,
              (
                  wq_3d.reshape(d, q_dim),
                  wk_3d.reshape(d, kv_dim),
                  wv_3d.reshape(d, kv_dim),
              ),
          )
          return (
              q_2d.reshape(b, t, qh_loc, head_dim),
              k_2d.reshape(b, t, kh_loc, head_dim),
              v_2d.reshape(b, t, kh_loc, head_dim),
          )

        return _column_parallel_local(
            _mm_qkv, x_loc, wq_loc, wk_loc, wv_loc, g_loc
        )

      return jax.shard_map(
          local_qkv_fused,
          mesh=mesh,
          in_specs=(
              P(None, None, None),
              P(None, 'tp', None),
              P(None, 'tp', None),
              P(None, 'tp', None),
              P(None) if gamma is not None else None,
          ),
          out_specs=(
              P(None, None, 'tp', None),
              P(None, None, 'tp', None),
              P(None, None, 'tp', None),
          ),
          check_vma=False,
      )(x_arr, wq, wk, wv, gamma)

    q_dim = q_heads * head_dim
    kv_dim = kv_heads * head_dim
    q_2d, k_2d, v_2d = qkv_2d(
        x_arr.reshape(b * t, d),
        gamma,
        (
            wq.reshape(d, q_dim),
            wk.reshape(d, kv_dim),
            wv.reshape(d, kv_dim),
        ),
    )
    return (
        q_2d.reshape(b, t, q_heads, head_dim),
        k_2d.reshape(b, t, kv_heads, head_dim),
        v_2d.reshape(b, t, kv_heads, head_dim),
    )

  def block(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
      segment_ids: jaxtyping.Array | None = None,
      norm_weight: jax.Array | None = None,
      ragged: RaggedSpec | None = None,
  ) -> tuple[LayerCache | jax.Array | None, jaxtyping.Array]:
    seq_len = x.shape[1]
    cc = self.canon_config
    interpret = cc.resolve_interpret()
    if ragged is not None and cache is not None:
      raise ValueError('`ragged` (paged cache) and `cache` are exclusive')

    with op_scope(OP_QKV_PROJ):
      q_raw, k_raw, value_proj = self._qkv_proj(
          x,
          use_canon=cc.use_canon_qkv_proj,
          interpret=interpret,
          norm_weight=norm_weight,
      )

    def _run_qk_norm(
        inp: jax.Array,
        w_val: jax.Array,
        *,
        norm_eps: float,
        dtype: jnp.dtype,
    ) -> jax.Array:
      if not cc.use_canon_rmsnorm:
        inp_f32 = jnp.astype(inp, jnp.float32)
        rms = jnp.sqrt(jnp.mean(inp_f32**2, axis=-1, keepdims=True) + norm_eps)
        return jnp.astype(
            jnp.astype(w_val, jnp.float32) * (inp_f32 / rms), dtype
        )
      return _canon_rmsnorm_nd(
          inp,
          w_val,
          norm_eps=norm_eps,
          interpret=interpret,
          out_dtype=dtype,
      )

    def _norm_and_rope(
        q_in: jax.Array,
        k_in: jax.Array,
        q_w: jax.Array,
        k_w: jax.Array,
        seg_pos: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
      if fused_qk_norm_rope_admitted(cc, self.q_norm, self.k_norm, q_in, k_in):
        query_proj, key_proj = canon_qk_norm_rope(
            q_in,
            k_in,
            q_w,
            k_w,
            seg_pos,
            norm_eps=self.q_norm.norm_eps,
            rope_theta=self.config.rope_theta,
            interpret=interpret,
        )
      else:
        query_proj = shard(
            _run_qk_norm(
                q_in,
                q_w,
                norm_eps=self.q_norm.norm_eps,
                dtype=self.q_norm.dtype,
            ),
            self.shd_config.act_btnh,  # pyrefly: ignore[bad-argument-type]
        )
        key_proj = shard(
            _run_qk_norm(
                k_in,
                k_w,
                norm_eps=self.k_norm.norm_eps,
                dtype=self.k_norm.dtype,
            ),
            self.shd_config.act_btnh,  # pyrefly: ignore[bad-argument-type]
        )
        if cc.use_canon_rope:
          query_proj, key_proj = apply_rope_canonical_qk(
              query_proj,
              key_proj,
              seg_pos,
              head_dim=self.head_dim,
              rope_theta=self.config.rope_theta,
          )
        else:
          query_proj = qwen3_stock.apply_rope(
              query_proj,
              seg_pos,
              head_dim=self.head_dim,
              rope_theta=self.config.rope_theta,
          )
          key_proj = qwen3_stock.apply_rope(
              key_proj,
              seg_pos,
              head_dim=self.head_dim,
              rope_theta=self.config.rope_theta,
          )
      return (
          shard(
              query_proj, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
          ),
          shard(
              key_proj, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
          ),
      )

    def _norm_rope_and_attend_cacheless(
        q_in: jax.Array,
        k_in: jax.Array,
        v_in: jax.Array,
        q_w: jax.Array,
        k_w: jax.Array,
        seg_pos: jax.Array,
        mask: jax.Array | None,
        seg_ids: jax.Array | None,
    ) -> jax.Array:
      with op_scope(OP_QK_NORM_ROPE):
        query_proj, key_proj = _norm_and_rope(q_in, k_in, q_w, k_w, seg_pos)
        v_sharded = shard(
            v_in, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
        )
      with op_scope(OP_ATTENTION):
        return _attend(query_proj, key_proj, v_sharded, mask, seg_ids)

    def _attend(
        query_proj: jax.Array,
        key_proj: jax.Array,
        v_sharded: jax.Array,
        mask: jax.Array | None,
        seg_ids: jax.Array | None,
    ) -> jax.Array:
      b, t, qh, d = query_proj.shape
      _, _, kh, _ = key_proj.shape
      if cc.use_canon_attention:
        if rpa_attention_selected():
          return rpa_attention_cacheless(
              query_proj,
              key_proj,
              v_sharded,
              scale=self.scale,
              attn_mask=mask,
              segment_ids=seg_ids,
          )
        return canonical_online_attention(
            query_proj,
            key_proj,
            v_sharded,
            scale=self.scale,
            attn_mask=mask,
            segment_ids=seg_ids,
            kv_block_size=cc.attention_kv_block_size,
            interpret=interpret,
        )
      query_grouped = query_proj.reshape((b, t, kh, qh // kh, d))
      attn = (
          jnp.einsum('BTHGD,BSHD->BHGTS', query_grouped, key_proj) * self.scale
      )
      if mask is not None:
        attn = jnp.where(mask[:, None, None, :, :], attn, K_MASK)
      if seg_ids is not None:
        seg_mask = seg_ids[:, :, None] == seg_ids[:, None, :]
        attn = jnp.where(seg_mask[:, None, None, :, :], attn, K_MASK)
      attn = jax.nn.softmax(attn.astype(jnp.float32), axis=-1).astype(
          key_proj.dtype
      )
      qkv_out = jnp.einsum('BHGTS,BSHD->BTHGD', attn, v_sharded)
      return qkv_out.reshape((b, t, qh, d))

    def _norm_rope_and_attend_ragged(
        q_in: jax.Array,
        k_in: jax.Array,
        v_in: jax.Array,
        q_w: jax.Array,
        k_w: jax.Array,
        seg_pos: jax.Array,
        spec: RaggedSpec,
    ) -> tuple[jax.Array, jax.Array | None]:
      """The engine / Splash form: fused QK-norm + RoPE -> Batched RPA / Splash."""
      with op_scope(OP_QK_NORM_ROPE):
        query_proj, key_proj = _norm_and_rope(q_in, k_in, q_w, k_w, seg_pos)
        v_sharded = shard(
            v_in, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
        )
      with op_scope(OP_ATTENTION):
        return ragged_rpa_attention(
            query_proj,
            key_proj,
            v_sharded,
            spec,
            scale=self.scale,
            canonical=cc.use_canon_attention,
        )

    is_outer_remat = _remat_is(self.config, RematConfig.BLOCK) or _remat_is(
        self.config, RematConfig.DECODER
    )
    use_any_canon_attn = (
        cc.use_canon_rmsnorm or cc.use_canon_rope or cc.use_canon_attention
    )
    checkpoint_core = use_any_canon_attn and not is_outer_remat
    if ragged is not None:
      attend = _norm_rope_and_attend_ragged
      if checkpoint_core:
        attend = jax.checkpoint(attend)
      qkv, new_cache = attend(
          q_raw,
          k_raw,
          value_proj,
          self.q_norm.w.value,
          self.k_norm.w.value,
          segment_pos,
          ragged,
      )
    elif cache is None and checkpoint_core:
      qkv = jax.checkpoint(_norm_rope_and_attend_cacheless)(
          q_raw,
          k_raw,
          value_proj,
          self.q_norm.w.value,
          self.k_norm.w.value,
          segment_pos,
          attn_mask,
          segment_ids,
      )
      new_cache = None
    elif cache is None:
      qkv = _norm_rope_and_attend_cacheless(
          q_raw,
          k_raw,
          value_proj,
          self.q_norm.w.value,
          self.k_norm.w.value,
          segment_pos,
          attn_mask,
          segment_ids,
      )
      new_cache = None
    else:
      with op_scope(OP_QK_NORM_ROPE):
        query_proj, key_proj = _norm_and_rope(
            q_raw, k_raw, self.q_norm.w.value, self.k_norm.w.value, segment_pos
        )
        value_proj = shard(
            value_proj, self.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
        )

      with op_scope(OP_ATTENTION):
        if cc.use_canon_attention and rpa_attention_selected():
          # The engine kernel writes the new rows into its paged cache itself
          # (the dense `dynamic_update_slice` cache below is not materialized).
          new_cache, qkv = rpa_attention_cached(
              cache,
              query_proj,
              key_proj,
              value_proj,
              scale=self.scale,
              attn_mask=attn_mask,
              segment_ids=segment_ids,
          )
        else:
          end_index = cache['end_index'][0]
          slice_indices = (0, end_index % cache['v'].shape[1], 0, 0)
          value_proj = jax.lax.dynamic_update_slice(
              cache['v'],
              value_proj,
              slice_indices,
          )
          key_proj = jax.lax.dynamic_update_slice(
              cache['k'], key_proj, slice_indices
          )
          cache_value_proj = value_proj
          cache_key_proj = key_proj

          b, t, qh, d = query_proj.shape
          _, _, kh, _ = key_proj.shape

          if cc.use_canon_attention:
            qkv = canonical_online_attention(
                query_proj,
                key_proj,
                value_proj,
                scale=self.scale,
                attn_mask=attn_mask,
                segment_ids=segment_ids,
                kv_block_size=cc.attention_kv_block_size,
                interpret=interpret,
            )
          else:
            query_grouped = query_proj.reshape((b, t, kh, qh // kh, d))
            attn = (
                jnp.einsum('BTHGD,BSHD->BHGTS', query_grouped, key_proj)
                * self.scale
            )
            if attn_mask is not None:
              attn = jnp.where(attn_mask[:, None, None, :, :], attn, K_MASK)
            if segment_ids is not None:
              seg_mask = segment_ids[:, :, None] == segment_ids[:, None, :]
              attn = jnp.where(seg_mask[:, None, None, :, :], attn, K_MASK)
            attn = jax.nn.softmax(attn.astype(jnp.float32), axis=-1).astype(
                key_proj.dtype
            )
            qkv = jnp.einsum('BHGTS,BSHD->BTHGD', attn, value_proj)
            qkv = qkv.reshape((b, t, qh, d))

          new_cache = {
              'v': cache_value_proj,
              'k': cache_key_proj,
              'end_index': cache['end_index'] + seq_len,
          }

    with op_scope(OP_O_PROJ):
      outputs = self.o_proj(
          qkv,
          use_canon=cc.use_canon_o_proj,
          use_fixed_order_reduce=cc.use_fixed_order_reduce,
          contract=self.contract,
          interpret=interpret,
      )
      outputs = shard(
          outputs, self.shd_config.act_btd  # pyrefly: ignore[bad-argument-type]
      )

    return new_cache, outputs

  @jax.named_scope('attention')
  def __call__(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
      segment_ids: jaxtyping.Array | None = None,
      norm_weight: jax.Array | None = None,
      ragged: RaggedSpec | None = None,
  ) -> tuple[LayerCache | jax.Array | None, jaxtyping.Array]:
    if _remat_is(self.config, RematConfig.BLOCK):
      graphdef, state = nnx.split(self)

      def _checkpointed_block(state, *args, **kwargs):
        module = nnx.merge(graphdef, state)
        return module.block(*args, **kwargs)

      return jax.checkpoint(_checkpointed_block)(
          state,
          x,
          segment_pos,
          cache,
          attn_mask,
          segment_ids=segment_ids,
          norm_weight=norm_weight,
          ragged=ragged,
      )
    return self.block(
        x,
        segment_pos,
        cache,
        attn_mask,
        segment_ids=segment_ids,
        norm_weight=norm_weight,
        ragged=ragged,
    )

  @property
  def head_dim(self):
    return self.o_proj.shape[1]

  @property
  def num_heads(self):
    return self.q_proj.shape[0]

  @property
  def num_kv_heads(self):
    return self.k_proj.shape[1]


class CanonMLP(nnx.Module):
  """MLP module with Zero-TIM `padded_matmul` and `pallas_swiglu` switches."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      canon_config: CanonKernelConfig,
      contract: model_contracts.ModelContract,
  ):
    self.config = config
    self.shd_config = config.shd_config
    self.canon_config = canon_config
    self.contract = contract
    self.gate_proj = nnx.Linear(
        in_features=config.embed_dim,
        out_features=config.hidden_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(),
            self.shd_config.ffw_weight_df,
        ),
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.up_proj = nnx.Linear(
        in_features=config.embed_dim,
        out_features=config.hidden_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(),
            self.shd_config.ffw_weight_df,
        ),
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.down_proj = nnx.Linear(
        in_features=config.hidden_dim,
        out_features=config.embed_dim,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(),
            self.shd_config.ffw_weight_fd,
        ),
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )

  def _linear_proj(
      self,
      x: jax.Array,
      linear_mod: nnx.Linear,
      *,
      use_canon: bool,
      use_fixed_order_reduce: bool = False,
      contract_parallel: bool = False,
      interpret: bool,
  ) -> jax.Array:
    b, t, d_in = x.shape
    w = jnp.astype(linear_mod.kernel.value, self.config.dtype)
    d_out = w.shape[1]
    tp_size, mesh = _active_tp_size_and_mesh('tp')

    def local_mm(a2: jax.Array, w2: jax.Array) -> jax.Array:
      if use_canon:
        return _canon_matmul_2d(
            a2,
            w2,
            contract=self.contract,
            interpret=interpret,
            out_dtype=jnp.bfloat16,
        )
      return jnp.dot(a2.astype(jnp.bfloat16), w2.astype(jnp.bfloat16)).astype(
          jnp.bfloat16
      )

    if contract_parallel:
      if VIRTUAL_TP_SHARDS is not None and not use_fixed_order_reduce:
        raise ValueError(
            f'VIRTUAL_TP_SHARDS={VIRTUAL_TP_SHARDS} requires'
            ' use_fixed_order_reduce=True'
        )
      if not use_canon and not use_fixed_order_reduce:
        return linear_mod(x)
      if mesh is not None and tp_size > 1:

        def local_down_proj(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
          a2 = x_loc.reshape(b * t, -1).astype(jnp.bfloat16)
          w2 = w_loc.astype(jnp.bfloat16)
          if use_fixed_order_reduce:
            # Contract-parallel site (see `o_proj`): fixed-order sum of the
            # bf16 (virtual-shard) partials, full-cotangent broadcast in the
            # VJP.
            acc = _contract_parallel_sum(
                a2, w2, local_mm, tp_size=tp_size, rows=b * t
            )
          else:
            acc = lax.psum(local_mm(a2, w2), 'tp')
          return acc.astype(self.config.dtype).reshape(b, t, d_out)

        return jax.shard_map(
            local_down_proj,
            mesh=mesh,
            in_specs=(P(None, None, 'tp'), P('tp', None)),
            out_specs=P(None, None, None),
            check_vma=False,
        )(x, w)
      if use_fixed_order_reduce:
        a2 = x.reshape(b * t, d_in).astype(jnp.bfloat16)
        w2 = w.astype(jnp.bfloat16)
        acc = _contract_parallel_sum(a2, w2, local_mm, tp_size=1, rows=b * t)
        return acc.astype(self.config.dtype).reshape(b, t, d_out)

    if not use_canon:
      return linear_mod(x)

    if mesh is not None and tp_size > 1 and d_out % tp_size == 0:

      def local_col_proj(x_loc: jax.Array, w_loc: jax.Array) -> jax.Array:
        d_out_loc = int(w_loc.shape[1])

        def _mm(a_3d: jax.Array, weight_2d: jax.Array) -> jax.Array:
          out_2d = _canon_matmul_2d(
              a_3d.reshape(b * t, d_in),
              weight_2d,
              contract=self.contract,
              interpret=interpret,
              out_dtype=self.config.dtype,
          )
          return out_2d.reshape(b, t, d_out_loc)

        return _column_parallel_local(_mm, x_loc, w_loc)

      return jax.shard_map(
          local_col_proj,
          mesh=mesh,
          in_specs=(P(None, None, None), P(None, 'tp')),
          out_specs=P(None, None, 'tp'),
          check_vma=False,
      )(x, w)

    out_2d = _canon_matmul_2d(
        x.reshape(b * t, d_in),
        w,
        contract=self.contract,
        interpret=interpret,
        out_dtype=self.config.dtype,
    )
    return out_2d.reshape(b, t, d_out)

  def _gate_up_proj(
      self,
      x: jax.Array,
      *,
      use_canon: bool,
      interpret: bool,
      norm_weight: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    """Computes `(gate, up)` projections, fusing into 1 Pallas call when canonical.

    Latency & HBM Optimization (Horizontal Gate+Up Fusion):
      - Forward Latency: `gate_proj` and `up_proj` share the exact same input
        `x` `[B, T, D]` and contracting dimension `D`. Concatenating
        `[W_gate, W_up]` along the output column axis on each TP shard and
        invoking one fixed-tile matmul eliminates 1 Pallas kernel launch and
        1 redundant M-dimension padding per layer, while keeping output tiles
        100% bitwise identical.
      - HBM Residuals: the fused coat saves the input activation `x_2d` only
        ONCE per layer instead of twice (-50% MLP input residual memory), and
        `canonical_vjp.fused_matmul` keeps the un-fused `W_gate/W_up` parameter
        views (not the concatenated copy) as its backward residual.
      - Backward: `dx` is one fused Pallas matmul (`dy_gu @ W_gu.T`) whose TP
        partials JAX reduces with the single column-parallel `psum` of the
        replicated `x` (see `_column_parallel_local`).

    Latency & HBM Optimization (RMSNorm prologue fusion,
    `use_canon_norm_matmul`):
      With `norm_weight` (the `post_attention_layernorm` gamma) given, `x` is
      the UN-normalized residual stream and the norm runs inside the
      projection kernel (`canonical_vjp.fused_norm_matmul`,
      pallas_norm_matmul); see
      `CanonAttention._qkv_proj` for the launch / HBM accounting. Bitwise
      identical to the un-fused `post_attention_layernorm -> _gate_up_proj`
      chain.

    Args:
      x: `[B, T, D]` hidden states (un-normalized iff `norm_weight` is given).
      use_canon: Use the fixed-tile Pallas matmul.
      interpret: Pallas interpret mode.
      norm_weight: Optional `[D]` RMSNorm gamma to fuse as a prologue (requires
        `use_canon`; the caller checks `canonical_vjp.norm_matmul_admits`).

    Returns:
      `(gate, up)`, each `[B, T, F]`.
    """
    if not use_canon:
      if norm_weight is not None:
        raise ValueError(
            'norm fusion requires the canonical Gate/Up projection'
        )
      return self.gate_proj(x), self.up_proj(x)

    b, t, d_in = x.shape
    w_gate = jnp.astype(self.gate_proj.kernel.value, self.config.dtype)
    w_up = jnp.astype(self.up_proj.kernel.value, self.config.dtype)
    gamma = (
        None
        if norm_weight is None
        else jnp.astype(norm_weight, self.config.dtype)
    )
    d_out = w_gate.shape[1]
    tp_size, mesh = _active_tp_size_and_mesh('tp')

    def fused_2d(
        a_2d: jax.Array, g: jax.Array | None, ws: Tuple[jax.Array, ...]
    ) -> jax.Array:
      if g is None:
        return canonical_vjp.fused_matmul(
            a_2d,
            ws,
            contract=self.contract,
            interpret=interpret,
            out_dtype=self.config.dtype,
        )
      return canonical_vjp.fused_norm_matmul(
          a_2d,
          g,
          ws,
          norm_eps=self.config.norm_eps,
          contract=self.contract,
          interpret=interpret,
          out_dtype=self.config.dtype,
      )

    if mesh is not None and tp_size > 1 and d_out % tp_size == 0:

      def local_gate_up_fused(
          x_loc: jax.Array,
          wg_loc: jax.Array,
          wu_loc: jax.Array,
          g_loc: jax.Array | None,
      ) -> tuple[jax.Array, jax.Array]:
        d_out_loc = int(wg_loc.shape[1])

        def _mm_gu(
            a_3d: jax.Array,
            wg_2d: jax.Array,
            wu_2d: jax.Array,
            g_1d: jax.Array | None,
        ) -> tuple[jax.Array, jax.Array]:
          # Copy-free fused `[W_gate | W_up]` matmul (residual = param views).
          out_gu_2d = fused_2d(a_3d.reshape(b * t, d_in), g_1d, (wg_2d, wu_2d))
          g_2d, u_2d = jnp.split(out_gu_2d, [d_out_loc], axis=1)
          return (
              g_2d.reshape(b, t, d_out_loc),
              u_2d.reshape(b, t, d_out_loc),
          )

        return _column_parallel_local(_mm_gu, x_loc, wg_loc, wu_loc, g_loc)

      return jax.shard_map(
          local_gate_up_fused,
          mesh=mesh,
          in_specs=(
              P(None, None, None),
              P(None, 'tp'),
              P(None, 'tp'),
              P(None) if gamma is not None else None,
          ),
          out_specs=(P(None, None, 'tp'), P(None, None, 'tp')),
          check_vma=False,
      )(x, w_gate, w_up, gamma)

    out_gu_2d = fused_2d(x.reshape(b * t, d_in), gamma, (w_gate, w_up))
    g_2d, u_2d = jnp.split(out_gu_2d, [d_out], axis=1)
    return g_2d.reshape(b, t, d_out), u_2d.reshape(b, t, d_out)

  def _gate_up_swiglu_fused(
      self,
      x: jax.Array,
      *,
      interpret: bool,
      norm_weight: jax.Array | None,
  ) -> jax.Array:
    """`swiglu(gate_proj(x), up_proj(x))` as one Pallas launch per TP shard.

    Bitwise identical to the `_gate_up_proj -> pallas_swiglu` chain; with
    `norm_weight` the RMSNorm prologue runs in the same kernel like
    `_gate_up_proj(norm_weight=...)`.

    Args:
      x: `[B, T, D]` hidden states (un-normalized iff `norm_weight` is given).
      interpret: Pallas interpret mode.
      norm_weight: Optional `[D]` RMSNorm gamma fused as a prologue.

    Returns:
      `[B, T, F]` activations (TP-sharded over `F` under a TP mesh).
    """
    b, t, d_in = x.shape
    w_gate = jnp.astype(self.gate_proj.kernel.value, self.config.dtype)
    w_up = jnp.astype(self.up_proj.kernel.value, self.config.dtype)
    gamma = (
        None
        if norm_weight is None
        else jnp.astype(norm_weight, self.config.dtype)
    )
    d_out = int(w_gate.shape[1])
    tp_size, mesh = _active_tp_size_and_mesh('tp')

    def local(
        x_loc: jax.Array,
        wg_loc: jax.Array,
        wu_loc: jax.Array,
        g_loc: jax.Array | None,
    ) -> jax.Array:
      f_loc = int(wg_loc.shape[1])

      def body(a_3d, wg_2d, wu_2d, g_1d):
        act_2d = canonical_vjp.fused_gate_up_swiglu(
            a_3d.reshape(b * t, d_in),
            wg_2d,
            wu_2d,
            gamma=g_1d,
            norm_eps=self.config.norm_eps,
            contract=self.contract,
            interpret=interpret,
            out_dtype=self.config.dtype,
        )
        return act_2d.reshape(b, t, f_loc)

      return _column_parallel_local(body, x_loc, wg_loc, wu_loc, g_loc)

    if mesh is not None and tp_size > 1 and d_out % tp_size == 0:
      return jax.shard_map(
          local,
          mesh=mesh,
          in_specs=(
              P(None, None, None),
              P(None, 'tp'),
              P(None, 'tp'),
              P(None) if gamma is not None else None,
          ),
          out_specs=P(None, None, 'tp'),
          check_vma=False,
      )(x, w_gate, w_up, gamma)
    return local(x, w_gate, w_up, gamma)

  def block(
      self,
      x: jaxtyping.Array,
      norm_weight: jax.Array | None = None,
  ) -> jaxtyping.Array:
    cc = self.canon_config
    interpret = cc.resolve_interpret()

    with op_scope(OP_GATE_UP_SWIGLU):
      if cc.use_canon_mlp_proj and cc.use_canon_swiglu:
        activations = self._gate_up_swiglu_fused(
            x, interpret=interpret, norm_weight=norm_weight
        )
      else:
        activations = self._gate_up_then_swiglu(
            x, interpret=interpret, norm_weight=norm_weight
        )

      activations = shard(
          activations, self.shd_config.act_btf  # pyrefly: ignore[bad-argument-type]
      )
    with op_scope(OP_DOWN_PROJ):
      return self._linear_proj(
          activations,
          self.down_proj,
          use_canon=cc.use_canon_mlp_proj,
          use_fixed_order_reduce=cc.use_fixed_order_reduce,
          contract_parallel=True,
          interpret=interpret,
      )

  def _gate_up_then_swiglu(
      self,
      x: jax.Array,
      *,
      interpret: bool,
      norm_weight: jax.Array | None,
  ) -> jax.Array:
    """The two-launch chain `_gate_up_proj -> swiglu` (stock or Pallas)."""
    cc = self.canon_config
    gate, up = self._gate_up_proj(
        x,
        use_canon=cc.use_canon_mlp_proj,
        interpret=interpret,
        norm_weight=norm_weight,
    )

    if cc.use_canon_swiglu:
      b, t, f = gate.shape
      tp_size, mesh = _active_tp_size_and_mesh('tp')

      def swiglu_fwd(g: jax.Array, u: jax.Array) -> jax.Array:
        return pallas_swiglu.swiglu(
            g,
            u,
            interpret=interpret,
            shape_invariant_numerics=True,
        )

      if mesh is not None and tp_size > 1 and f % tp_size == 0:

        def local_swiglu(g_loc: jax.Array, u_loc: jax.Array) -> jax.Array:
          f_loc = int(g_loc.shape[-1])
          g_2d = g_loc.reshape(b * t, f_loc).astype(jnp.bfloat16)
          u_2d = u_loc.reshape(b * t, f_loc).astype(jnp.bfloat16)
          act_2d = canonical_vjp.swiglu(g_2d, u_2d, forward=swiglu_fwd)
          return act_2d.astype(self.config.dtype).reshape(b, t, f_loc)

        activations = jax.shard_map(
            local_swiglu,
            mesh=mesh,
            in_specs=(P(None, None, 'tp'), P(None, None, 'tp')),
            out_specs=P(None, None, 'tp'),
            check_vma=False,
        )(gate, up)
      else:
        gate_2d = gate.reshape(b * t, f).astype(jnp.bfloat16)
        up_2d = up.reshape(b * t, f).astype(jnp.bfloat16)
        act_2d = canonical_vjp.swiglu(gate_2d, up_2d, forward=swiglu_fwd)
        activations = act_2d.astype(self.config.dtype).reshape(b, t, f)
    else:
      activations = nnx.silu(gate) * up
    return activations

  @jax.named_scope('feed_forward')
  def __call__(
      self,
      x: jaxtyping.ArrayLike,
      norm_weight: jax.Array | None = None,
  ) -> jaxtyping.Array:
    if _remat_is(self.config, RematConfig.BLOCK):
      graphdef, state = nnx.split(self)

      def _checkpointed_block(state, *args, **kwargs):
        module = nnx.merge(graphdef, state)
        return module.block(*args, **kwargs)

      return jax.checkpoint(_checkpointed_block)(
          state, x, norm_weight=norm_weight
      )
    return self.block(x, norm_weight=norm_weight)  # pyrefly: ignore[bad-argument-type]


class CanonMoELayer(nnx.Module):
  """Canonical MoE layer backed by `zero_tim_kernel.moe.moe_block`.

  Shares the exact `nnx.Param` tree of `qwen3_stock.MoELayer` (`router.kernel`,
  `gate_proj`, `up_proj`, `down_proj`) so `qwen3.params.build_from_hf_manifest`
  and `safetensors_loader` load HF Qwen3 MoE checkpoints unchanged.
  """

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      canon_config: CanonKernelConfig,
  ):
    if config.num_experts is None or config.num_experts_per_tok is None:
      raise ValueError(
          'CanonMoELayer requires num_experts and num_experts_per_tok.'
      )
    self.config = config
    self.shd_config = config.shd_config
    self.canon_config = canon_config
    self.experts_per_tok = int(config.num_experts_per_tok)
    self.num_experts = int(config.num_experts)
    self.dtype = config.dtype
    self.router = nnx.Linear(
        in_features=config.embed_dim,
        out_features=self.num_experts,
        use_bias=False,
        rngs=rngs,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.lecun_normal(),
            (None, None),
        ),
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.gate_proj = nnx.Param(
        nnx.initializers.normal(dtype=config.param_dtype)(
            rngs.params(),
            (self.num_experts, config.embed_dim, config.hidden_dim),
        ),
        sharding=self.shd_config.exp_weight_edf,
    )
    self.up_proj = nnx.Param(
        nnx.initializers.normal(dtype=config.param_dtype)(
            rngs.params(),
            (self.num_experts, config.embed_dim, config.hidden_dim),
        ),
        sharding=self.shd_config.exp_weight_edf,
    )
    self.down_proj = nnx.Param(
        nnx.initializers.normal(dtype=config.param_dtype)(
            rngs.params(),
            (self.num_experts, config.hidden_dim, config.embed_dim),
        ),
        sharding=self.shd_config.exp_weight_efd,
    )

  def block(
      self,
      x_mid: jaxtyping.Array,
      h2: jaxtyping.Array,
      *,
      row_mask: jax.Array | None = None,
  ) -> jaxtyping.Array:
    """Computes `bf16(x_mid + MoE(h2))` with router + expert FFN + combine."""
    cc = self.canon_config
    interpret = cc.resolve_interpret()
    params = moe_params.MoeParams(
        w_router=self.router.kernel.value,
        w_gate=self.gate_proj.value,
        w_up=self.up_proj.value,
        w_down=self.down_proj.value,
    )
    x_mid_f32 = fixed_order_reduce.hard_upcast(x_mid)
    h2_bf16 = jnp.astype(h2, self.dtype)
    if cc.use_canon_mlp_proj:
      out = moe_block.moe_block(
          x_mid_f32,
          h2_bf16,
          params,
          top_k=self.experts_per_tok,
          interpret=interpret,
          row_mask=row_mask,
      )
    else:
      out = moe_block.moe_block_reference(
          x_mid_f32,
          h2_bf16,
          params,
          top_k=self.experts_per_tok,
      )
      if row_mask is not None:
        out = jnp.where(
            row_mask[:, :, None], out, x_mid_f32.astype(self.dtype)
        )
    out = jnp.astype(out, self.dtype)
    return shard(out, self.shd_config.act_btd)  # pyrefly: ignore[bad-argument-type]

  @jax.named_scope('feed_forward')
  def __call__(
      self,
      x_mid: jaxtyping.Array,
      h2: jaxtyping.Array,
      *,
      row_mask: jax.Array | None = None,
  ) -> jaxtyping.Array:
    if _remat_is(self.config, RematConfig.BLOCK):
      graphdef, state = nnx.split(self)

      def _checkpointed_block(state, xm, hh, rm):
        module = nnx.merge(graphdef, state)
        return module.block(xm, hh, row_mask=rm)

      return jax.checkpoint(_checkpointed_block)(state, x_mid, h2, row_mask)
    return self.block(x_mid, h2, row_mask=row_mask)


def _run_attn_half_local(
    input_layernorm: CanonRMSNorm,
    attn: CanonAttention,
    post_attention_layernorm: CanonRMSNorm,
    x: jaxtyping.Array,
    segment_pos: jaxtyping.Array,
    cache: LayerCache | None,
    attn_mask: jaxtyping.Array | None,
    segment_ids: jaxtyping.Array | None,
    ragged: RaggedSpec | None,
    *,
    canon_config: CanonKernelConfig,
    contract: model_contracts.ModelContract,
) -> tuple[LayerCache | jax.Array | None, jax.Array, jax.Array]:
  """Runs input_layernorm -> attn -> residual_add -> post_attention_layernorm."""
  cc = canon_config
  interpret = cc.resolve_interpret()
  fuse_norm = (
      cc.use_canon_norm_matmul
      and cc.use_canon_rmsnorm
      and canonical_vjp.norm_matmul_admits(int(x.shape[-1]), contract)
  )
  fuse_attn_norm = fuse_norm and cc.use_canon_qkv_proj
  if fuse_attn_norm:
    inputs_normalized = x
    attn_norm_weight = input_layernorm.w.value
  else:
    with op_scope(OP_INPUT_NORM):
      inputs_normalized = input_layernorm(
          x, use_canon=cc.use_canon_rmsnorm, interpret=interpret
      )
    attn_norm_weight = None
  new_cache, attn_output = attn(
      inputs_normalized,
      segment_pos,
      cache,
      attn_mask,
      segment_ids=segment_ids,
      norm_weight=attn_norm_weight,
      ragged=ragged,
  )
  hard_residual = cc.any_enabled()
  with op_scope(OP_RESIDUAL):
    residual = _residual_add(attn_output, x, hard_residual)
  with op_scope(OP_POST_NORM):
    h2 = post_attention_layernorm(
        residual, use_canon=cc.use_canon_rmsnorm, interpret=interpret
    )
  return new_cache, residual, h2


class CanonDecoderLayer(nnx.Module):
  """DecoderLayer with Zero-TIM kernel switches."""

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      canon_config: CanonKernelConfig,
      contract: model_contracts.ModelContract,
  ):
    self.config = config
    self.canon_config = canon_config
    self.contract = contract
    self.input_layernorm = CanonRMSNorm(
        config.embed_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.attn = CanonAttention(
        config=config,
        rngs=rngs,
        canon_config=canon_config,
        contract=contract,
    )
    self.post_attention_layernorm = CanonRMSNorm(
        config.embed_dim,
        norm_eps=config.norm_eps,
        rngs=rngs,
        shd_config=config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    if config.num_experts is None:
      self.mlp = CanonMLP(
          config=config,
          rngs=rngs,
          canon_config=canon_config,
          contract=contract,
      )
    else:
      self.mlp = CanonMoELayer(
          config=config,
          rngs=rngs,
          canon_config=canon_config,
      )

  def _attn_half_moe(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
      segment_ids: jaxtyping.Array | None,
      ragged: RaggedSpec | None,
  ) -> tuple[LayerCache | jax.Array | None, jax.Array, jax.Array]:
    """Attention half for MoE layers: data-parallel over `data_axes`, TP inside."""
    mesh = _active_mesh()
    data_axes, shards = _data_axes(mesh)
    if data_axes and int(x.shape[0]) % shards == 0:
      assert mesh is not None
      attn_modules = (
          self.input_layernorm,
          self.attn,
          self.post_attention_layernorm,
      )
      graphdef, params, rest = nnx.split(attn_modules, nnx.Param, ...)
      copies = jax.tree.map(
          lambda p: jnp.broadcast_to(p[None], (shards, *p.shape)), params
      )
      rows_spec = P(data_axes)
      kv_cache = None if ragged is None else ragged.kv_cache
      meta = None if ragged is None else ragged.metadata
      kv_spec = (
          P(data_axes, None, None, None, None) if kv_cache is not None else None
      )
      meta_spec = (
          jax.tree.map(lambda _: rows_spec, meta) if meta is not None else None
      )
      cache_spec = rows_spec if cache is not None else None
      mask_spec = rows_spec if attn_mask is not None else None
      seg_spec = rows_spec if segment_ids is not None else None
      if ragged is not None:
        out_cache_spec = (
            None if ragged.use_splash else P(data_axes, None, None, None, None)
        )
      else:
        out_cache_spec = cache_spec

      def _attn_shard(
          param_copies,
          x_loc,
          pos_loc,
          c_loc,
          m_loc,
          s_loc,
          kv_loc,
          meta_loc,
      ):
        local_params = jax.tree.map(lambda p: p[0], param_copies)
        in_norm, attn_mod, post_norm = nnx.merge(graphdef, local_params, rest)
        ctx_mesh = _manual_context_mesh()
        local_ragged = (
            None
            if ragged is None
            else dataclasses.replace(
                ragged, kv_cache=kv_loc, metadata=meta_loc, mesh=ctx_mesh
            )
        )
        return _run_attn_half_local(
            in_norm,
            attn_mod,
            post_norm,
            x_loc,
            pos_loc,
            c_loc,
            m_loc,
            s_loc,
            local_ragged,
            canon_config=self.canon_config,
            contract=self.contract,
        )

      return jax.shard_map(
          _attn_shard,
          mesh=mesh,
          in_specs=(
              rows_spec,
              P(data_axes, None, None),
              P(data_axes, None),
              cache_spec,
              mask_spec,
              seg_spec,
              kv_spec,
              meta_spec,
          ),
          out_specs=(
              out_cache_spec,
              P(data_axes, None, None),
              P(data_axes, None, None),
          ),
          axis_names=frozenset(data_axes),
          check_vma=False,
      )(copies, x, segment_pos, cache, attn_mask, segment_ids, kv_cache, meta)

    return _run_attn_half_local(
        self.input_layernorm,
        self.attn,
        self.post_attention_layernorm,
        x,
        segment_pos,
        cache,
        attn_mask,
        segment_ids,
        ragged,
        canon_config=self.canon_config,
        contract=self.contract,
    )

  def block(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
      segment_ids: jaxtyping.Array | None = None,
      ragged: RaggedSpec | None = None,
      row_mask: jax.Array | None = None,
  ) -> tuple[LayerCache | jax.Array | None, jaxtyping.Array]:
    mlp = self.mlp
    if isinstance(mlp, CanonMoELayer):
      new_cache, residual, h2 = self._attn_half_moe(
          x, segment_pos, cache, attn_mask, segment_ids, ragged
      )
      outputs = mlp(residual, h2, row_mask=row_mask)
      return new_cache, outputs

    cc = self.canon_config
    interpret = cc.resolve_interpret()
    # pallas_norm_matmul RMSNorm-prologue fusion (`use_canon_norm_matmul`): a
    # static, per-site decision. It only replaces a chain that is *already*
    # canonical at both ends (Pallas norm -> fixed-tile projection) and whose
    # contracting width the fused kernel admits unpadded
    # (`canonical_vjp.norm_matmul_admits`); every other combination keeps the
    # two-kernel chain, so flipping this switch alone never changes which
    # arithmetic runs -- only where the normalized rows live (VMEM scratch vs
    # an HBM tensor + residual).
    fuse_norm = (
        cc.use_canon_norm_matmul
        and cc.use_canon_rmsnorm
        and canonical_vjp.norm_matmul_admits(int(x.shape[-1]), self.contract)
    )
    fuse_attn_norm = fuse_norm and cc.use_canon_qkv_proj
    fuse_mlp_norm = fuse_norm and cc.use_canon_mlp_proj

    if fuse_attn_norm:
      inputs_normalized = x
      attn_norm_weight = self.input_layernorm.w.value
    else:
      with op_scope(OP_INPUT_NORM):
        inputs_normalized = self.input_layernorm(
            x, use_canon=cc.use_canon_rmsnorm, interpret=interpret
        )
      attn_norm_weight = None
    new_cache, attn_output = self.attn(
        inputs_normalized,
        segment_pos,
        cache,
        attn_mask,
        segment_ids=segment_ids,
        norm_weight=attn_norm_weight,
        ragged=ragged,
    )
    # Hard-round the two residual adds through `reduce_precision` whenever any
    # canonical switch is enabled; `canon_all_disabled` stays the stock program.
    hard_residual = cc.any_enabled()
    with op_scope(OP_RESIDUAL):
      attn_output = _residual_add(attn_output, x, hard_residual)
    residual = attn_output
    if isinstance(mlp, CanonMLP) and fuse_mlp_norm:
      outputs = mlp(
          attn_output, norm_weight=self.post_attention_layernorm.w.value
      )
    else:
      with op_scope(OP_POST_NORM):
        attn_output = self.post_attention_layernorm(
            attn_output, use_canon=cc.use_canon_rmsnorm, interpret=interpret
        )
      outputs = mlp(attn_output)
    with op_scope(OP_RESIDUAL):
      outputs = _residual_add(residual, outputs, hard_residual)
    return new_cache, outputs

  def __call__(
      self,
      x: jaxtyping.Array,
      segment_pos: jaxtyping.Array,
      cache: LayerCache | None,
      attn_mask: jaxtyping.Array | None,
      segment_ids: jaxtyping.Array | None = None,
      ragged: RaggedSpec | None = None,
      row_mask: jax.Array | None = None,
  ) -> tuple[LayerCache | jax.Array | None, jaxtyping.Array]:
    if _remat_is(self.config, RematConfig.DECODER):
      graphdef, state = nnx.split(self)

      def _checkpointed_block(state, *args, **kwargs):
        module = nnx.merge(graphdef, state)
        return module.block(*args, **kwargs)

      return jax.checkpoint(_checkpointed_block)(
          state,
          x,
          segment_pos,
          cache,
          attn_mask,
          segment_ids=segment_ids,
          ragged=ragged,
          row_mask=row_mask,
      )
    return self.block(
        x,
        segment_pos,
        cache,
        attn_mask,
        segment_ids=segment_ids,
        ragged=ragged,
        row_mask=row_mask,
    )


class Qwen3Canon(BackendMappingMixin, nnx.Module):
  """Canonical Qwen3 model with configurable Zero-TIM kernel switches."""

  BACKEND_PACKAGE_PATH = qwen3_stock.__name__

  def __init__(
      self,
      config: ModelConfig,
      *,
      rngs: nnx.Rngs,
      canon_config: CanonKernelConfig = CanonKernelConfig.all_enabled(),
      contract: model_contracts.ModelContract | None = None,
      ragged_learner_bridge: bool = False,
  ):
    self.config = config
    self.canon_config = canon_config
    self.ragged_learner_bridge = ragged_learner_bridge
    tp_size, _ = _active_tp_size_and_mesh('tp')
    effective_tp = (
        tp_size if VIRTUAL_TP_SHARDS is None else int(VIRTUAL_TP_SHARDS)
    )
    self.contract = (
        resolve_or_build_contract(config, tp_size=effective_tp)
        if contract is None
        else contract
    )
    self.embedder = CanonEmbedder(
        vocab_size=config.vocab_size,
        embed_dim=config.embed_dim,
        rngs=rngs,
        shd_config=self.config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    self.layers = compat.ModuleList([
        CanonDecoderLayer(
            config=config,
            rngs=rngs,
            canon_config=canon_config,
            contract=self.contract,
        )
        for _ in range(config.num_layers)
    ])
    self.final_norm = CanonRMSNorm(
        config.embed_dim,
        rngs=rngs,
        norm_eps=config.norm_eps,
        shd_config=self.config.shd_config,
        dtype=config.dtype,
        param_dtype=config.param_dtype,
    )
    if not config.use_tied_embedding:
      self.lm_head = CanonEinsum(
          einsum_str='BTD,DV->BTV',
          shape=(config.embed_dim, config.vocab_size),
          rngs=rngs,
          sharding=self.config.shd_config.emb_dv,
          dtype=config.dtype,
          param_dtype=config.param_dtype,
      )

  def _is_moe(self) -> bool:
    """Whether this model uses MoE decoder layers (`CanonMoELayer`)."""
    return self.config.num_experts is not None

  def set_canon_config(self, canon_config: CanonKernelConfig) -> None:
    """Updates `canon_config` across the model and all decoder layers in-place."""
    self.canon_config = canon_config
    for layer in self.layers:
      layer.canon_config = canon_config
      layer.attn.canon_config = canon_config
      if isinstance(layer.mlp, (CanonMLP, CanonMoELayer)):
        layer.mlp.canon_config = canon_config

  def init_cache(
      self, batch_size: int, cache_size: int, dtype: jnp.dtype
  ) -> Cache:
    """Initializes the KV cache for the model."""
    config = self.config
    shape = (batch_size, cache_size, config.num_kv_heads, config.head_dim)
    return {
        f'layer_{i}': {
            'k': jnp.zeros(shape, dtype=config.dtype),
            'v': jnp.zeros(shape, dtype=config.dtype),
            'end_index': jnp.zeros((batch_size,), dtype=jnp.int32),
        }
        for i in range(config.num_layers)
    }

  def cache_geometries(self) -> dict[str, datatypes.CacheGeometry]:
    """Returns the geometry of each layer's paged KV cache (as stock `Qwen3`)."""
    geometry = datatypes.CacheGeometry(
        num_kv_heads=self.config.num_kv_heads,
        head_dim=self.config.head_dim,
    )
    return {f'layer_{i}': geometry for i in range(self.config.num_layers)}

  def __call__(
      self,
      input_tokens: jaxtyping.Array,  # [B, L]
      positions: jaxtyping.Array | None = None,  # [B, L]
      cache: Cache | PagedCache | None = None,  # (sequence length L')
      attention_mask: jaxtyping.Array | None = None,  # [B, L, L']
      output_hidden_states: bool = False,
      segment_ids: jaxtyping.Array | None = None,  # [B, L]
      skip_lm_head: bool = False,
      *,
      metadata: paged_attention.PagedAttnMetadata | None = None,
      mesh: MeshLike | None = None,
      logits_idxs: jaxtyping.Array | None = None,
  ) -> tuple[jaxtyping.Array, Cache | PagedCache | None]:
    if metadata is not None:
      if cache is None or positions is None:
        raise ValueError('`metadata` requires `cache` and `positions`.')
      return self._paged_call(
          input_tokens,
          positions,
          typing.cast(PagedCache, cache),
          metadata,
          mesh,
          logits_idxs,
      )
    if positions is None:
      b, t = input_tokens.shape
      positions = jnp.broadcast_to(jnp.arange(t)[None, :], (b, t))
    if cache is None and self.ragged_learner_bridge:
      return self._dense_via_ragged(
          input_tokens,
          positions,
          attention_mask,
          segment_ids,
          mesh=mesh,
          output_hidden_states=output_hidden_states,
          skip_lm_head=skip_lm_head,
      )

    dense_cache = typing.cast(Cache | None, cache)
    new_cache: Cache | None = None if dense_cache is None else {}
    cc = self.canon_config
    row_mask = (
        jnp.asarray(segment_ids) != 0
        if self._is_moe() and segment_ids is not None
        else None
    )
    with op_scope(OP_EMBED):
      x = self.embedder.encode(input_tokens, use_canon=cc.any_enabled())

    for i, layer in enumerate(self.layers):
      layer_name = f'layer_{i}'
      layer_cache = dense_cache[layer_name] if dense_cache else None
      layer_cache, x = layer(
          x,
          positions,
          layer_cache,
          attention_mask,
          segment_ids=segment_ids,
          row_mask=row_mask,
      )
      if new_cache is not None and layer_cache is not None:
        new_cache[layer_name] = typing.cast(LayerCache, layer_cache)

    interpret = cc.resolve_interpret()
    with op_scope(OP_FINAL_NORM):
      x = self.final_norm(
          x, use_canon=cc.use_canon_rmsnorm, interpret=interpret
      )
    if output_hidden_states:
      self.sow(nnx.Intermediate, 'all_hidden_states', x)

    if skip_lm_head:
      return x, new_cache

    with op_scope(OP_LM_HEAD):
      logits = self.compute_final_logits(x)
    return logits, new_cache

  def _check_ragged_mesh(self, mesh: MeshLike | None) -> None:
    """The kernels' TP contract must be the mesh's (fail closed)."""
    if mesh is not None and not mesh.empty and 'tp' in mesh.shape:
      tp_size = int(mesh.shape['tp'])
    else:
      tp_size = 1
    if tp_size != self.contract.tp_size:
      raise ValueError(
          f'Qwen3Canon was built for TP={self.contract.tp_size} (build it'
          f' under `with mesh:`), but the ragged call runs on TP={tp_size}'
      )

  def _ragged_backbone(
      self,
      tokens: jaxtyping.Array,  # [num_groups, tokens_per_group] or [B, S]
      positions: jaxtyping.Array,  # [num_groups, tokens_per_group] or [B, S]
      cache: PagedCache | None,
      metadata: paged_attention.PagedAttnMetadata | None,
      mesh: MeshLike | None,
      *,
      fresh_cache_shape: tuple[int, ...] | None = None,
      max_q_len: int | None = None,
      kv_compute_size: int = 128,
      use_splash: bool = False,
      row_mask: jax.Array | None = None,
  ) -> tuple[jaxtyping.Array, PagedCache | None]:
    """Embedding, decoder layers and final norm of the ragged or Splash form."""
    self._check_ragged_mesh(mesh)
    cc = self.canon_config
    with _mesh_context(mesh):
      with op_scope(OP_EMBED):
        x = self.embedder.encode(tokens, use_canon=cc.any_enabled())
      new_cache: PagedCache | None = None if cache is None else {}
      for i, layer in enumerate(self.layers):
        cache_name = f'layer_{i}'
        spec = RaggedSpec(
            metadata=metadata,
            kv_cache=None if cache is None else cache[cache_name],
            cache_name=cache_name,
            mesh=mesh,
            fresh_cache_shape=fresh_cache_shape,
            max_q_len=max_q_len,
            kv_compute_size=kv_compute_size,
            use_splash=use_splash,
        )
        layer_cache, x = layer(
            x, positions, None, None, ragged=spec, row_mask=row_mask
        )
        if new_cache is not None:
          new_cache[cache_name] = typing.cast(jax.Array, layer_cache)
      with op_scope(OP_FINAL_NORM):
        x = self.final_norm(
            x, use_canon=cc.use_canon_rmsnorm, interpret=cc.resolve_interpret()
        )
    return x, new_cache

  def _paged_call(
      self,
      tokens: jaxtyping.Array,
      positions: jaxtyping.Array,
      cache: PagedCache,
      metadata: paged_attention.PagedAttnMetadata,
      mesh: MeshLike | None,
      logits_idxs: jaxtyping.Array | None = None,
  ) -> tuple[jaxtyping.Array, PagedCache]:
    """Runs a ragged batch through the paged KV caches (the engine form)."""
    if tokens.ndim != 2 or positions.ndim != 2:
      raise ValueError(
          '`_paged_call` expects 2D `[num_groups, tokens_per_group]` tokens'
          f' and positions, got {tokens.shape} and {positions.shape}.'
      )
    num_groups = int(tokens.shape[0])
    data_axes, shards = _data_axes(mesh)
    if data_axes and num_groups == shards and not self._is_moe():
      assert mesh is not None
      graphdef, state = nnx.split(self)
      rows_spec = P(data_axes)
      tokens_spec = P(data_axes, None)
      cache_specs = {
          name: P(data_axes, None, None, None, None) for name in cache
      }
      meta_spec = jax.tree.map(lambda _: rows_spec, metadata)
      idxs_spec = tokens_spec if logits_idxs is not None else None

      def _run_group(grp_state, tok, pos, grp_cache, grp_meta, grp_idxs):
        model = nnx.merge(graphdef, grp_state)
        ctx_mesh = _manual_context_mesh()
        x, grp_new_cache = model._ragged_backbone(
            tok, pos, dict(grp_cache), grp_meta, ctx_mesh
        )
        if grp_idxs is not None:
          x = jnp.take_along_axis(x, grp_idxs[..., None], axis=1)
        with _mesh_context(ctx_mesh):
          with op_scope(OP_LM_HEAD):
            grp_logits = model.compute_final_logits(x)
        return grp_logits, grp_new_cache

      logits, new_cache = jax.shard_map(
          _run_group,
          mesh=mesh,
          in_specs=(
              P(),
              tokens_spec,
              tokens_spec,
              cache_specs,
              meta_spec,
              idxs_spec,
          ),
          out_specs=(P(data_axes, None, None), cache_specs),
          axis_names=frozenset(data_axes),
          check_vma=False,
      )(state, tokens, positions, dict(cache), metadata, logits_idxs)
      assert new_cache is not None
      return logits.reshape(-1, logits.shape[-1]), new_cache

    row_mask = None
    if self._is_moe():
      group_q_lens = jnp.asarray(metadata.query_lens, jnp.int32).reshape(
          num_groups, -1
      )
      live = jnp.sum(group_q_lens, axis=-1)
      row_mask = (
          jnp.arange(int(tokens.shape[1]), dtype=jnp.int32)[None, :]
          < live[:, None]
      )
    x, new_cache = self._ragged_backbone(
        tokens,
        positions,
        dict(cache),
        metadata,
        mesh,
        row_mask=row_mask,
    )
    if logits_idxs is not None:
      x = jnp.take_along_axis(x, logits_idxs[..., None], axis=1)
    with _mesh_context(mesh):
      with op_scope(OP_LM_HEAD):
        logits = self.compute_final_logits(x)
    assert new_cache is not None
    return logits.reshape(-1, logits.shape[-1]), new_cache

  def _dense_via_ragged(
      self,
      input_tokens: jaxtyping.Array,  # [B, T]
      positions: jaxtyping.Array,  # [B, T]
      attention_mask: jaxtyping.Array | None,  # [B, T, T]
      segment_ids: jaxtyping.Array | None,  # [B, T]
      *,
      mesh: MeshLike | None,
      output_hidden_states: bool,
      skip_lm_head: bool,
  ) -> tuple[jaxtyping.Array, None]:
    """The learner bridge: a padded dense batch scored via Splash / ragged."""
    if mesh is None:
      mesh = _active_mesh()
    b, t = (int(s) for s in input_tokens.shape)
    if segment_ids is not None:
      valid = jnp.asarray(segment_ids) != 0
    elif attention_mask is not None:
      diag = jnp.arange(t)
      valid = jnp.asarray(attention_mask)[:, diag, diag]
    else:
      valid = jnp.ones((b, t), jnp.bool_)
    tokens = jnp.asarray(input_tokens, jnp.int32)
    positions = jnp.asarray(positions, jnp.int32)

    def score(
        model: Qwen3Canon,
        tokens: jax.Array,
        positions: jax.Array,
        valid: jax.Array,
        score_mesh: MeshLike | None,
    ) -> tuple[jax.Array, jax.Array]:
      x = model._score_packed_rows(tokens, positions, valid, mesh=score_mesh)
      if skip_lm_head:
        return x, x
      with _mesh_context(score_mesh):
        with op_scope(OP_LM_HEAD):
          return x, model.compute_final_logits(x)

    data_axes, shards = _data_axes(mesh)
    if (
        LEARNER_DATA_PARALLEL
        and data_axes
        and b % shards == 0
        and not self._is_moe()
    ):
      assert mesh is not None
      graphdef, params, rest = nnx.split(self, nnx.Param, ...)
      copies = jax.tree.map(
          lambda p: jnp.broadcast_to(p[None], (shards, *p.shape)), params
      )
      rows_spec = P(data_axes)

      def score_shard(copies, tok, pos, val):
        local = jax.tree.map(lambda p: p[0], copies)
        model = nnx.merge(graphdef, local, rest)
        return score(model, tok, pos, val, _manual_context_mesh())

      x, out = jax.shard_map(
          score_shard,
          mesh=mesh,
          in_specs=(rows_spec, rows_spec, rows_spec, rows_spec),
          out_specs=(rows_spec, rows_spec),
          axis_names=frozenset(data_axes),
          check_vma=False,
      )(copies, tokens, positions, valid)
    else:
      x, out = score(self, tokens, positions, valid, mesh)
    if output_hidden_states:
      self.sow(nnx.Intermediate, 'all_hidden_states', x)
    return out, None

  def _score_packed_rows(
      self,
      tokens: jax.Array,  # [B, T]
      positions: jax.Array,  # [B, T]
      valid: jax.Array,  # [B, T]
      *,
      mesh: MeshLike | None,
  ) -> jax.Array:
    """Scores `[B, T]` rows bit-exact with the Batched RPA sampler."""
    b, t = (int(s) for s in tokens.shape)
    rank = jnp.cumsum(valid, axis=1) - 1
    if jax.default_backend() == 'tpu' and self.canon_config.use_canon_attention:
      s = max(256, model_contracts.round_up(t, 256))
      row_ids = jnp.arange(b, dtype=jnp.int32)[:, None]
      dest_col = jnp.where(valid, rank, s).astype(jnp.int32)
      aligned_tokens = (
          jnp.zeros((b, s), jnp.int32)
          .at[row_ids, dest_col]
          .set(tokens, mode='drop')
      )
      aligned_positions = (
          jnp.zeros((b, s), jnp.int32)
          .at[row_ids, dest_col]
          .set(positions, mode='drop')
      )
      row_mask = None
      b_pad = b
      if self._is_moe():
        lens = jnp.sum(valid, axis=1).astype(jnp.int32)
        row_mask = jnp.arange(s, dtype=jnp.int32)[None, :] < lens[:, None]
        _, shards = _data_axes(mesh)
        if shards > 1 and b % shards != 0:
          b_pad = model_contracts.round_up(b, shards)
          pad_b = b_pad - b
          aligned_tokens = jnp.pad(aligned_tokens, ((0, pad_b), (0, 0)))
          aligned_positions = jnp.pad(aligned_positions, ((0, pad_b), (0, 0)))
          row_mask = jnp.pad(row_mask, ((0, pad_b), (0, 0)))
      x, _ = self._ragged_backbone(
          aligned_tokens,
          aligned_positions,
          None,
          None,
          mesh,
          kv_compute_size=128,
          use_splash=True,
          row_mask=row_mask,
      )
      if b_pad != b:
        x = x[:b]
      gather_col = jnp.where(valid, rank, 0)
      return jnp.where(
          valid[:, :, None], x[row_ids, gather_col], jnp.zeros((), x.dtype)
      )

    lens = jnp.sum(valid, axis=1).astype(jnp.int32)  # [B]
    rows = model_contracts.round_up(
        b * t, rpa_canonical.CANONICAL_MIN_TOKEN_BUCKET
    )
    starts = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(lens)[:-1]])
    dest = jnp.where(valid, starts[:, None] + rank, rows).astype(jnp.int32)
    flat_tokens = (
        jnp.zeros((rows,), jnp.int32).at[dest].set(tokens, mode='drop')
    )
    flat_positions = (
        jnp.zeros((rows,), jnp.int32).at[dest].set(positions, mode='drop')
    )
    page_size = rpa_backend.PAGE_SIZE
    pages_per_seq = (t + page_size - 1) // page_size
    page_table = jnp.arange(b * pages_per_seq, dtype=jnp.int32).reshape(
        b, pages_per_seq
    )
    metadata = paged_attention.PagedAttnMetadata(
        page_indices={
            f'layer_{i}': page_table for i in range(self.config.num_layers)
        },
        kv_lens=lens,
        query_lens=lens,
        distribution=jnp.array([[0, 0, b]], jnp.int32),
    )
    fresh_cache_shape = rpa_backend.paged_cache_shape(
        b * pages_per_seq,
        page_size,
        self.config.num_kv_heads,
        self.config.head_dim,
        self.config.dtype,
    )
    row_mask = None
    if self._is_moe():
      total_live = jnp.sum(lens)
      row_mask = (jnp.arange(rows, dtype=jnp.int32) < total_live)[None, :]
    x, _ = self._ragged_backbone(
        flat_tokens[None],
        flat_positions[None],
        None,
        metadata,
        mesh,
        fresh_cache_shape=fresh_cache_shape,
        max_q_len=t,
        kv_compute_size=128,
        row_mask=row_mask,
    )
    gather = jnp.where(valid, dest, 0)
    return jnp.where(valid[:, :, None], x[0][gather], jnp.zeros((), x.dtype))

  def token_logprobs(
      self,
      logits: jaxtyping.Array,  # [..., V]
      tokens: jaxtyping.Array,  # [...]
      temperature: jaxtyping.Array,  # [...] float32
      *,
      mesh: MeshLike | None = None,
  ) -> jax.Array:
    """Canonical log-probabilities of `tokens` at a per-row `temperature`."""
    scaled = jnp.astype(logits, jnp.float32) / jnp.asarray(
        temperature, jnp.float32
    )[..., None]
    with _mesh_context(mesh):
      return self.compute_token_logprobs(scaled, tokens)

  def compute_final_logits(
      self,
      x: jaxtyping.Array,
  ) -> jaxtyping.Array:
    """Computes final logits in the LM head's dtype (`config.dtype`, bf16).

    Stock `Qwen3` returns `astype(bf16_head_output, f32)`. The values are the
    same (the upcast is exact) and every consumer of this model upcasts exactly
    where it needs f32: `compute_token_logprobs` / `compute_log_softmax` do so
    in-kernel on the vocab-parallel path and before the library call
    otherwise, and `jnp.argmax` is dtype-agnostic on exact values.

    HBM & Latency Optimization (A1): on the stock model XLA fuses that convert
    into the `log_softmax` reductions, but on the canonical model the f32
    `[B, T, V/TP]` tensor is an operand of a Pallas custom call and therefore
    a materialized copy (8 MB per device at `M=1024, V/TP=2048`), which before
    A1 was re-copied by the `[:, :-1, :]` scoring slice and the row padding
    downstream (both removed by `next_token_logprobs`). Returning the native
    dtype removes the copy chain and halves the bytes the logprob kernels,
    their residual and their cotangent move.

    Args:
      x: Final-norm output `[B, T, D]`.

    Returns:
      Logits `[B, T, V]` in `config.dtype`.
    """
    cc = self.canon_config
    interpret = cc.resolve_interpret()
    if self.config.use_tied_embedding:
      logits = self.embedder.decode(
          x,
          use_fixed_lm_head=cc.use_fixed_lm_head,
          contract=self.contract,
          interpret=interpret,
      )
    else:
      logits = self.lm_head(
          x,
          use_canon=cc.use_fixed_lm_head,
          contract=self.contract,
          interpret=interpret,
      )
    return jnp.astype(logits, self.config.dtype)

  def compute_log_softmax(
      self,
      logits: jaxtyping.Array,
      *,
      exact_residual_dtype: jaxtyping.DTypeLike | None = None,
  ) -> jaxtyping.Array:
    """Computes log-probabilities over the vocabulary.

    Args:
      logits: `[..., V]` float logits.
      exact_residual_dtype: See `compute_log_softmax`; pass `self.config.dtype`
        only for logits produced by this model's `compute_final_logits`.

    Returns:
      `float32` log-probabilities of the same shape.
    """
    return compute_log_softmax(
        logits,
        use_canon_logsoftmax=self.canon_config.use_canon_logsoftmax,
        interpret=self.canon_config.resolve_interpret(),
        exact_residual_dtype=exact_residual_dtype,
    )

  def compute_token_logprobs(
      self,
      logits: jaxtyping.Array,
      token_ids: jaxtyping.Array,
      *,
      exact_residual_dtype: jaxtyping.DTypeLike | None = None,
  ) -> jaxtyping.Array:
    """Computes gathered log-probabilities for specific `token_ids`.

    Args:
      logits: `[..., V]` float logits.
      token_ids: `[...]` integer targets.
      exact_residual_dtype: See `compute_token_logprobs`; pass
        `self.config.dtype` only for logits produced by this model's
        `compute_final_logits`.

    Returns:
      `float32[...]` per-token log-probabilities.
    """
    return compute_token_logprobs(
        logits,
        token_ids,
        use_canon_logsoftmax=self.canon_config.use_canon_logsoftmax,
        interpret=self.canon_config.resolve_interpret(),
        exact_residual_dtype=exact_residual_dtype,
    )

  def get_model_input(self):
    dummy_batch_size = 2
    dummy_seq_len = 1
    return {
        'input_tokens': jnp.ones(
            (dummy_batch_size, dummy_seq_len), dtype=jnp.int32
        ),
        'positions': jnp.ones(
            (dummy_batch_size, dummy_seq_len), dtype=jnp.int32
        ),
        'cache': None,
        'attention_mask': jnp.ones(
            (dummy_batch_size, 1, dummy_seq_len), dtype=jnp.bool
        ),
    }


def _logsoftmax_vjp_coat(
    local_fn,
    *,
    mesh: MeshLike | None,
    in_specs: Tuple[P, ...],
    out_spec: P,
    differentiable: Tuple[bool, ...],
    exact_residual_dtype: jaxtyping.DTypeLike | None,
):
  """Wraps a canonical log-softmax body for TP and/or a reduced residual.

  HBM & Latency Optimization (Fwd+Bwd, `use_canon_logsoftmax`):
    Under TP the log-softmax runs in a `check_vma=False` shard_map with
    replicated `[M, V]` logits on every rank. Differentiating *through* that
    map makes JAX divide the (rank-identical) cotangent by TP and `psum` the
    `[M, V]` f32 logits cotangent back over TP: one all-reduce of `4.M.V` bytes
    per rank (`32 MB` at `M=1024, V=8192`, the TPU bench; `~600 MB` for
    Qwen3's `V=151936` at `M=1024`), a second `[M, V]` transient for its
    output, and a re-rounded `(c/4 + c/4) + c/4 + c/4` chain.
    `_shard_map_with_local_vjp` keeps the forward program verbatim and
    evaluates the body's own `custom_vjp` inside a second forward map: no
    collective, exact cotangent.

    `exact_residual_dtype` additionally lets the caller store the logits
    residual in the dtype the LM head produced them in (`model.config.dtype`,
    bf16): `compute_final_logits` returns `astype(bf16_logits, f32)` for both
    the stock and the canonical head, so the bf16 round trip is bit-exact and
    the residual shrinks from `4.M.V` to `2.M.V` bytes while the cotangent
    stays f32 (the coat upcasts before differentiating). It also replaces the
    kernel's own `(logits f32, normalizer)` residual, which would otherwise be
    kept by the inner `custom_vjp`. The cost is one re-run of the Stages 1+2
    normalizer pass over `[M, V]` in the backward, i.e. the same HBM traffic
    the removed all-reduce had to perform anyway. The coat is only attached
    when it buys one of the two (TP > 1 or a reduced residual dtype); at TP=1
    with the primal dtype the body runs bare, exactly as before.

  Args:
    local_fn: The per-rank body (`log_softmax` or `token_logprobs`).
    mesh: Active TP mesh, or `None`.
    in_specs: Per-operand specs: replicated over TP; the row dimension may be
      sharded over data axes (the bodies are row-independent).
    out_spec: Output spec, replicated over TP with the rows of `in_specs`.
    differentiable: Per-operand cotangent flags (False for token ids).
    exact_residual_dtype: Optional storage dtype of the logits residual (operand
      0); `None` keeps f32.

  Returns:
    A callable with the forward semantics of `shard_map(local_fn)` (or
    `local_fn` when `mesh` is None).
  """
  if mesh is None and exact_residual_dtype is None:
    return local_fn
  residual_dtypes = (exact_residual_dtype,) + (None,) * (len(in_specs) - 1)
  return _shard_map_with_local_vjp(
      local_fn,
      mesh=mesh,
      in_specs=in_specs,
      out_spec=out_spec,
      differentiable=differentiable,
      residual_dtypes=residual_dtypes,
  )


vocab_parallel_logsoftmax_admitted = (
    canonical_logsoftmax.vocab_parallel_logsoftmax_admitted
)
_vocab_parallel_log_softmax = canonical_logsoftmax.vocab_parallel_log_softmax
_vocab_parallel_token_logprobs = (
    canonical_logsoftmax.vocab_parallel_token_logprobs
)


def compute_log_softmax(
    logits: jaxtyping.Array,
    *,
    use_canon_logsoftmax: bool = True,
    interpret: bool | None = None,
    exact_residual_dtype: jaxtyping.DTypeLike | None = None,
) -> jax.Array:
  """Computes full-vocabulary log-softmax (stock or Zero-TIM canonical).

  Handles arbitrary batch/sequence dimensions by flattening to 2D `[M, V]` and
  invoking `canonical_logsoftmax.log_softmax` (or
  `canonical_logsoftmax.vocab_parallel_log_softmax` under a TP mesh whenever
  `vocab_parallel_logsoftmax_admitted(V, TP)` holds, including Qwen3's
  `V = 151936` at `TP = 2 / 4 / 8`). Both paths accept `bf16` and `f32`
  operands of any row count `M >= 1` directly and preserve data-axis row
  sharding (`fsdp`).

  Args:
    logits: Float array `[..., V]`.
    use_canon_logsoftmax: Whether to use Zero-TIM `canonical_logsoftmax`.
    interpret: Optional Pallas interpret mode override.
    exact_residual_dtype: Optional dtype in which `logits` are known to be
      exactly representable (e.g. `model.config.dtype` for logits returned by
      `compute_final_logits`); the backward residual is stored in it. See
      `_logsoftmax_vjp_coat`. Canonical path only.

  Returns:
    Log-probabilities of the same shape as `logits` in `float32`.
  """
  if not use_canon_logsoftmax:
    return jax.nn.log_softmax(jnp.astype(logits, jnp.float32), axis=-1)

  if interpret is None:
    interpret = is_interpret_default()
  vocab = int(logits.shape[-1])
  orig_shape = logits.shape
  m = int(logits.size // vocab)

  tp_size, _ = _active_tp_size_and_mesh('tp')
  mesh = _active_mesh()
  data_axes, num_shards = _data_axes(mesh)

  flat_in = (
      logits.reshape(m, vocab)
      if logits.dtype in (jnp.bfloat16, jnp.float32)
      else jnp.astype(logits, jnp.float32).reshape(m, vocab)
  )

  if mesh is not None and vocab_parallel_logsoftmax_admitted(vocab, tp_size):
    out_2d = _vocab_parallel_log_softmax(
        flat_in,
        mesh=mesh,
        tp_axis='tp',
        tp_size=tp_size,
        data_axes=data_axes,
        num_shards=num_shards,
        interpret=interpret,
        exact_residual_dtype=exact_residual_dtype,
    )
    return out_2d.reshape(orig_shape)

  def _run_2d(mat_2d: jax.Array) -> jax.Array:
    return canonical_logsoftmax.log_softmax(mat_2d, interpret=interpret)

  if data_axes:
    mp = model_contracts.round_up(m, num_shards)
    if mp != m:
      padded = jnp.pad(
          flat_in,
          ((0, mp - m), (0, 0)),
          constant_values=jnp.zeros((), dtype=flat_in.dtype),
      )
    else:
      padded = flat_in
    run_rows = _logsoftmax_vjp_coat(
        _run_2d,
        mesh=mesh,
        in_specs=(P(data_axes, None),),
        out_spec=P(data_axes, None),
        differentiable=(True,),
        exact_residual_dtype=exact_residual_dtype,
    )
    return run_rows(padded)[:m, :].reshape(orig_shape)

  coat_mesh = mesh if (mesh is not None and tp_size > 1) else None
  same_res_dtype = (
      exact_residual_dtype is not None
      and jnp.dtype(exact_residual_dtype) == flat_in.dtype
  )
  coat_res_dtype = (
      None if (coat_mesh is None and same_res_dtype) else exact_residual_dtype
  )
  run_2d = _logsoftmax_vjp_coat(
      _run_2d,
      mesh=coat_mesh,
      in_specs=(P(None, None),),
      out_spec=P(None, None),
      differentiable=(True,),
      exact_residual_dtype=coat_res_dtype,
  )
  return run_2d(flat_in).reshape(orig_shape)


@op_scope(OP_LOGPROB)
def compute_token_logprobs(
    logits: jaxtyping.Array,
    token_ids: jaxtyping.Array,
    *,
    use_canon_logsoftmax: bool = True,
    interpret: bool | None = None,
    exact_residual_dtype: jaxtyping.DTypeLike | None = None,
) -> jax.Array:
  """Computes per-token log-probabilities for `token_ids` (shape `[...]`).

  HBM & Latency Optimization:
  When `use_canon_logsoftmax=True`, routes directly to
  `canonical_logsoftmax.token_logprobs` (or
  `canonical_logsoftmax.vocab_parallel_token_logprobs` under a TP mesh when
  `vocab_parallel_logsoftmax_admitted(V, TP)`) instead of materializing the
  full `[M, V]` `float32` `compute_log_softmax(logits)` tensor and slicing with
  `jnp.take_along_axis`:
  - Forward subtracts the per-row Stages 1+2 `log_normalizer[M]` directly from
    the gathered target column `logits[row, token_ids[row]]` while remaining
    100% bitwise identical to `take_along_axis(compute_log_softmax(logits),
    token_ids)`.
  - Under TP > 1 (admitted whenever `V / TP >= 1024`, including Qwen3's
    `V = 151936` at `TP = 2 / 4 / 8`),
    `vocab_parallel_token_logprobs` consumes `logits` directly in its native
    `P(data_axes, 'tp')` sharding `[M, V/TP]` AND in its native dtype (`bf16`
    from `compute_final_logits`) without all-gathering `[M, V]`: non-aligned
    shard boundaries exchange a single 1024-column halo via `lax.ppermute`,
    only the compact `[2, M, tiles_local]` summaries are all-gathered across TP
    for Stage 2, and backward computes `dL/dlogits` locally in `[M, V/TP]`
    without re-running Stages 1+2 or executing any collectives.

  Args:
    logits: Logits tensor `[..., V]` (any float dtype; `bf16` and `f32` are
      consumed directly without an upcast copy).
    token_ids: Integer token IDs `[...]`.
    use_canon_logsoftmax: Whether to use Zero-TIM `canonical_logsoftmax`.
    interpret: Optional Pallas interpret mode override.
    exact_residual_dtype: Optional dtype in which `logits` are known to be
      exactly representable (`model.config.dtype` for `compute_final_logits`
      outputs); see `_logsoftmax_vjp_coat`. Canonical path only.

  Returns:
    Per-token log-probabilities `float32[...]` matching `token_ids.shape`.
  """
  if not use_canon_logsoftmax:
    log_probs = compute_log_softmax(
        logits,
        use_canon_logsoftmax=False,
        interpret=interpret,
    )
    return jnp.take_along_axis(
        log_probs, token_ids.astype(jnp.int32)[..., None], axis=-1
    )[..., 0]

  if interpret is None:
    interpret = is_interpret_default()
  vocab = int(logits.shape[-1])
  orig_token_shape = token_ids.shape
  m = int(logits.size // vocab)
  flat_tokens = token_ids.astype(jnp.int32).reshape(m)

  tp_size, _ = _active_tp_size_and_mesh('tp')
  mesh = _active_mesh()
  data_axes, num_shards = _data_axes(mesh)

  flat_logits = (
      logits.reshape(m, vocab)
      if logits.dtype in (jnp.bfloat16, jnp.float32)
      else jnp.astype(logits, jnp.float32).reshape(m, vocab)
  )

  if mesh is not None and vocab_parallel_logsoftmax_admitted(vocab, tp_size):
    out_1d = _vocab_parallel_token_logprobs(
        flat_logits,
        flat_tokens,
        mesh=mesh,
        tp_axis='tp',
        tp_size=tp_size,
        data_axes=data_axes,
        num_shards=num_shards,
        interpret=interpret,
        exact_residual_dtype=exact_residual_dtype,
    )
    return out_1d.reshape(orig_token_shape)

  def _run_2d(mat_2d: jax.Array, tok_1d: jax.Array) -> jax.Array:
    return canonical_logsoftmax.token_logprobs(
        mat_2d, tok_1d, interpret=interpret
    )

  if data_axes:
    mp = model_contracts.round_up(m, num_shards)
    if mp != m:
      padded_logits = jnp.pad(
          flat_logits,
          ((0, mp - m), (0, 0)),
          constant_values=jnp.zeros((), dtype=flat_logits.dtype),
      )
      padded_tokens = jnp.pad(
          flat_tokens, ((0, mp - m),), constant_values=jnp.int32(0)
      )
    else:
      padded_logits = flat_logits
      padded_tokens = flat_tokens
    run_rows = _logsoftmax_vjp_coat(
        _run_2d,
        mesh=mesh,
        in_specs=(P(data_axes, None), P(data_axes)),
        out_spec=P(data_axes),
        differentiable=(True, False),
        exact_residual_dtype=exact_residual_dtype,
    )
    return run_rows(padded_logits, padded_tokens)[:m].reshape(orig_token_shape)

  coat_mesh = mesh if (mesh is not None and tp_size > 1) else None
  same_res_dtype = (
      exact_residual_dtype is not None
      and jnp.dtype(exact_residual_dtype) == flat_logits.dtype
  )
  coat_res_dtype = (
      None if (coat_mesh is None and same_res_dtype) else exact_residual_dtype
  )
  run_2d = _logsoftmax_vjp_coat(
      _run_2d,
      mesh=coat_mesh,
      in_specs=(P(None, None), P(None)),
      out_spec=P(None),
      differentiable=(True, False),
      exact_residual_dtype=coat_res_dtype,
  )
  return run_2d(flat_logits, flat_tokens).reshape(orig_token_shape)


def get_tp_sharding_config(tp_axis: str = 'tp') -> ShardingConfig:
  """Returns TP-sharded weights and activations with replicated residual stream."""
  return ShardingConfig(
      emb_vd=P(tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      emb_dv=P(None, tp_axis),  # pyrefly: ignore[bad-argument-type]
      q_weight_dnh=P(None, tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      kv_weight_dnh=P(None, tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      o_weight_nhd=P(tp_axis, None, None),  # pyrefly: ignore[bad-argument-type]
      ffw_weight_df=P(None, tp_axis),  # pyrefly: ignore[bad-argument-type]
      ffw_weight_fd=P(tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      rms_norm_weight=P(None),  # pyrefly: ignore[bad-argument-type]
      act_btd=P(None, None, None),  # pyrefly: ignore[bad-argument-type]
      act_btf=P(None, None, tp_axis),  # pyrefly: ignore[bad-argument-type]
      act_btnh=P(None, None, tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      score_weight_d1=P(None, None),  # pyrefly: ignore[bad-argument-type]
      exp_weight_edf=P(None, None, tp_axis),  # pyrefly: ignore[bad-argument-type]
      exp_weight_efd=P(None, tp_axis, None),  # pyrefly: ignore[bad-argument-type]
  )


def get_tp_ep_sharding_config(
    tp_axis: str = 'tp',
    ep_axes: str | tuple[str, ...] = ('fsdp', 'tp'),
    data_axis: str | None = 'fsdp',
) -> ShardingConfig:
  """Returns TP attention / full-mesh EP expert sharding with replicated D."""
  return ShardingConfig(
      emb_vd=P(tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      emb_dv=P(None, tp_axis),  # pyrefly: ignore[bad-argument-type]
      q_weight_dnh=P(None, tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      kv_weight_dnh=P(None, tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      o_weight_nhd=P(tp_axis, None, None),  # pyrefly: ignore[bad-argument-type]
      ffw_weight_df=P(None, tp_axis),  # pyrefly: ignore[bad-argument-type]
      ffw_weight_fd=P(tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      rms_norm_weight=P(None),  # pyrefly: ignore[bad-argument-type]
      act_btd=P(data_axis, None, None),  # pyrefly: ignore[bad-argument-type]
      act_btf=P(data_axis, None, tp_axis),  # pyrefly: ignore[bad-argument-type]
      act_btnh=P(data_axis, None, tp_axis, None),  # pyrefly: ignore[bad-argument-type]
      score_weight_d1=P(None, None),  # pyrefly: ignore[bad-argument-type]
      exp_weight_edf=P(ep_axes, None, None),  # pyrefly: ignore[bad-argument-type]
      exp_weight_efd=P(ep_axes, None, None),  # pyrefly: ignore[bad-argument-type]
  )


def init_non_zero_mlp_weights(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    *,
    seed: int = 42,
) -> None:
  """Initializes synthetic model weights with realistic fan-in scaling.

  Stock `Qwen3` initializes MLP linear kernels to zeros (expecting checkpoint
  restore) and 3D `Einsum` weights with default `glorot_uniform` (which treats
  the leading dimension as a spatial receptive field, yielding `stddev ~ 0.007`
  relative to `embedder` `stddev = 1.0`). Populating balanced fan-in scaled
  weights ensures that every sub-layer (`qkv_proj`, `o_proj`, `mlp_proj`,
  `swiglu`, `lm_head`) contributes at realistic magnitude to the residual
  stream in `bfloat16`.

  Args:
    model: A `Qwen3` or `Qwen3Canon` instance to initialize in-place.
    seed: PRNG seed.
  """
  mesh = _active_mesh()
  shd_cfg = model.config.shd_config

  def _place(arr: jax.Array, spec) -> jax.Array:
    if mesh is None or mesh.size <= 1:
      return arr
    pspec = spec if isinstance(spec, P) else P(*spec)
    return jax.device_put(arr, jax.sharding.NamedSharding(mesh, pspec))

  key = jax.random.PRNGKey(seed)
  emb_key, key = jax.random.split(key)
  emb_w = model.embedder.input_embedding.value
  emb_scale = (float(emb_w.shape[1]) ** -0.5) * 0.8
  model.embedder.input_embedding.value = _place(
      (
          jax.random.normal(emb_key, emb_w.shape, dtype=jnp.float32) * emb_scale
      ).astype(emb_w.dtype),
      shd_cfg.emb_vd,
  )

  if hasattr(model, 'lm_head'):
    lm_key, key = jax.random.split(key)
    lm_w = model.lm_head.w.value
    lm_scale = float(lm_w.shape[0]) ** -0.5
    model.lm_head.w.value = _place(
        (
            jax.random.normal(lm_key, lm_w.shape, dtype=jnp.float32) * lm_scale
        ).astype(lm_w.dtype),
        shd_cfg.emb_dv,
    )

  model.final_norm.w.value = _place(model.final_norm.w.value, P(None))

  for layer in model.layers:
    layer.input_layernorm.w.value = _place(
        layer.input_layernorm.w.value, P(None)
    )
    layer.post_attention_layernorm.w.value = _place(
        layer.post_attention_layernorm.w.value, P(None)
    )
    layer.attn.q_norm.w.value = _place(layer.attn.q_norm.w.value, P(None))
    layer.attn.k_norm.w.value = _place(layer.attn.k_norm.w.value, P(None))

    k_q, k_k, k_v, k_o, key = jax.random.split(key, 5)
    for proj_mod, k_proj, fan_in, w_spec in (
        (
            layer.attn.q_proj,
            k_q,
            layer.attn.q_proj.w.value.shape[0],
            shd_cfg.q_weight_dnh,
        ),
        (
            layer.attn.k_proj,
            k_k,
            layer.attn.k_proj.w.value.shape[0],
            shd_cfg.kv_weight_dnh,
        ),
        (
            layer.attn.v_proj,
            k_v,
            layer.attn.v_proj.w.value.shape[0],
            shd_cfg.kv_weight_dnh,
        ),
        (
            layer.attn.o_proj,
            k_o,
            layer.attn.o_proj.w.value.shape[0]
            * layer.attn.o_proj.w.value.shape[1],
            shd_cfg.o_weight_nhd,
        ),
    ):
      w_val = proj_mod.w.value
      scale = (float(fan_in) ** -0.5) * 0.8
      proj_mod.w.value = _place(
          (
              jax.random.normal(k_proj, w_val.shape, dtype=jnp.float32) * scale
          ).astype(w_val.dtype),
          w_spec,
      )

    if hasattr(layer.mlp, 'gate_proj') and isinstance(
        layer.mlp.gate_proj, nnx.Linear
    ):
      k1, k2, k3, key = jax.random.split(key, 4)
      gate_w = layer.mlp.gate_proj.kernel.value
      up_w = layer.mlp.up_proj.kernel.value
      down_w = layer.mlp.down_proj.kernel.value
      scale_in = (float(gate_w.shape[0]) ** -0.5) * 0.8
      scale_down = (float(down_w.shape[0]) ** -0.5) * 0.8
      layer.mlp.gate_proj.kernel.value = _place(
          (
              jax.random.normal(k1, gate_w.shape, dtype=jnp.float32) * scale_in
          ).astype(gate_w.dtype),
          shd_cfg.ffw_weight_df,
      )
      layer.mlp.up_proj.kernel.value = _place(
          (
              jax.random.normal(k2, up_w.shape, dtype=jnp.float32) * scale_in
          ).astype(up_w.dtype),
          shd_cfg.ffw_weight_df,
      )
      layer.mlp.down_proj.kernel.value = _place(
          (
              jax.random.normal(k3, down_w.shape, dtype=jnp.float32)
              * scale_down
          ).astype(down_w.dtype),
          shd_cfg.ffw_weight_fd,
      )
    elif isinstance(layer.mlp, (CanonMoELayer, qwen3_stock.MoELayer)):
      moe_mlp = layer.mlp
      k0, k1, k2, k3, key = jax.random.split(key, 5)
      router_w = moe_mlp.router.kernel.value
      gate_w = moe_mlp.gate_proj.value
      up_w = moe_mlp.up_proj.value
      down_w = moe_mlp.down_proj.value
      scale_r = float(router_w.shape[0]) ** -0.5
      scale_in = (float(gate_w.shape[1]) ** -0.5) * 0.8
      scale_down = (float(down_w.shape[1]) ** -0.5) * 0.8
      moe_mlp.router.kernel.value = _place(
          (
              jax.random.normal(k0, router_w.shape, dtype=jnp.float32)
              * scale_r
          ).astype(router_w.dtype),
          P(None, None),
      )
      moe_mlp.gate_proj.value = _place(
          (
              jax.random.normal(k1, gate_w.shape, dtype=jnp.float32) * scale_in
          ).astype(gate_w.dtype),
          shd_cfg.exp_weight_edf,
      )
      moe_mlp.up_proj.value = _place(
          (
              jax.random.normal(k2, up_w.shape, dtype=jnp.float32) * scale_in
          ).astype(up_w.dtype),
          shd_cfg.exp_weight_edf,
      )
      moe_mlp.down_proj.value = _place(
          (
              jax.random.normal(k3, down_w.shape, dtype=jnp.float32)
              * scale_down
          ).astype(down_w.dtype),
          shd_cfg.exp_weight_efd,
      )


def copy_weights(
    src_model: qwen3_stock.Qwen3 | Qwen3Canon,
    dst_model: qwen3_stock.Qwen3 | Qwen3Canon,
) -> None:
  """Copies all `nnx.Param` weights from `src_model` into `dst_model`."""
  _, src_params = nnx.split(src_model, nnx.Param)
  nnx.update(dst_model, src_params)


def next_token_logprobs(
    logits: jax.Array,  # [B, T, V]
    tokens: jax.Array,  # [B, T]
    *,
    use_canon_logsoftmax: bool,
    exact_residual_dtype: jaxtyping.DTypeLike | None = None,
    last_targets: jax.Array | None = None,  # [B, 1]
) -> tuple[jax.Array, jax.Array]:
  """Scores `tokens[:, 1:]` against rows `[0, T-1)` and `last_targets` against row `T-1`.

  HBM & Latency Optimization (A1): all `B*T` rows are scored in ONE
  `compute_token_logprobs` call instead of slicing `logits[:, :-1, :]` first.
  Every stage of the canonical log-softmax is row-independent, so each row's
  logprob is bitwise the value the sliced call produced, while
  - the `[B, T-1, V]` slice -- a full copy when its consumer is a Pallas
    custom call rather than a fusible XLA op (`4 MB` per device at `M=1024,
    V/TP=2048` bf16, `8 MB` as f32 before A1) -- is gone,
  - `B*T` rows (`256` / `1024` in the bench) already are the kernel's padded
    row count, so the `B*(T-1) -> B*T` row padding copy is gone as well, and
  - the sampler's first generated token is scored by the same call (its logit
    row is the last prompt row), saving a second normalizer launch and its
    collectives.
  The last row is a real row for the kernel either way; without
  `last_targets` it is scored against token 0 and discarded (one row of work,
  zero cotangent in the backward).

  Args:
    logits: `[B, T, V]` logits (any float dtype).
    tokens: `[B, T]` token ids; `tokens[:, t + 1]` is row `t`'s target.
    use_canon_logsoftmax: Whether to use Zero-TIM `canonical_logsoftmax`.
    exact_residual_dtype: See `compute_token_logprobs`.
    last_targets: Optional `[B, 1]` targets for the last row.

  Returns:
    `(next_token_logprobs[B, T-1], last_row_logprobs[B, 1])`, both f32.
  """
  b, t = tokens.shape
  if last_targets is None:
    last_targets = jnp.zeros((b, 1), dtype=jnp.int32)
  targets = jnp.concatenate(
      [tokens[:, 1:].astype(jnp.int32), last_targets.astype(jnp.int32)],
      axis=1,
  )
  if targets.shape != (b, t):
    raise ValueError(f'targets {targets.shape} must match tokens {(b, t)}')
  lps = compute_token_logprobs(
      logits,
      targets,
      use_canon_logsoftmax=use_canon_logsoftmax,
      exact_residual_dtype=exact_residual_dtype,
  )
  return lps[:, :-1], lps[:, -1:]


def _forward_sample(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    prompt_tokens: jax.Array,  # [B, L_prompt]
    *,
    max_new_tokens: int,
    cache_size: int,
    use_canon_logsoftmax: bool,
    return_logits: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """KV-cached prefill + greedy decode shared by the two sampler entry points.

  The scan body is the same in both modes; `return_logits` only adds the
  stacked per-step logits as an extra scan output.

  Args:
    model: `Qwen3` or `Qwen3Canon` model.
    prompt_tokens: Input prompt tokens `[B, L_prompt]`.
    max_new_tokens: Number of tokens to generate autoregressively.
    cache_size: Total KV cache length (`>= L_prompt + max_new_tokens`).
    use_canon_logsoftmax: Whether to use `canonical_logsoftmax` for scoring.
    return_logits: Also return the per-step logits.

  Returns:
    `(full_tokens, decode_step_logprobs, prefill_prompt_logprobs, step_logits)`
    as documented on `forward_sample_with_logprobs`; `step_logits` is `[B,
    max_new_tokens, V]` in the model's logits dtype when `return_logits` is set
    (row 0 is the last prompt row of the prefill program, the rest are the
    decode steps) and `None` otherwise.
  """
  b, l_prompt = prompt_tokens.shape
  cache = model.init_cache(b, cache_size, model.config.dtype)
  for layer_cache in cache.values():
    layer_cache['k'] = shard(
        layer_cache['k'], model.config.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
    )
    layer_cache['v'] = shard(
        layer_cache['v'], model.config.shd_config.act_btnh  # pyrefly: ignore[bad-argument-type]
    )

  # 1. Prefill over prompt_tokens [B, L_prompt] with the KV cache
  #    (attention mask [B, L_prompt, cache_size]).
  prompt_pos = jnp.broadcast_to(
      jnp.arange(l_prompt, dtype=jnp.int32)[None, :], (b, l_prompt)
  )
  cache_positions = jnp.arange(cache_size, dtype=jnp.int32)[None, None, :]
  prefill_mask = jnp.logical_and(
      cache_positions <= prompt_pos[:, :, None],
      cache_positions < l_prompt,
  )
  prefill_logits, cache = model(prompt_tokens, prompt_pos, cache, prefill_mask)

  # First generated token comes from the last prompt position's logits.
  first_next_token = jnp.argmax(prefill_logits[:, -1:, :], axis=-1).astype(
      jnp.int32
  )  # [B, 1]
  # One row-complete scoring call: rows `[0, L-1)` against the prompt tokens
  # `[1, L)` and the last prompt row against `first_next_token` (A1).
  prefill_prompt_logprobs, first_logprob = next_token_logprobs(
      prefill_logits,
      prompt_tokens,
      use_canon_logsoftmax=use_canon_logsoftmax,
      exact_residual_dtype=model.config.dtype,
      last_targets=first_next_token,
  )  # [B, L_prompt - 1], [B, 1]
  first_logits = prefill_logits[:, -1:, :]  # [B, 1, V]

  if max_new_tokens == 1:
    full_tokens = jnp.concatenate([prompt_tokens, first_next_token], axis=1)
    return (
        full_tokens,
        first_logprob,
        prefill_prompt_logprobs,
        first_logits if return_logits else None,
    )

  # 2. Autoregressive Decode loop for steps 1 .. max_new_tokens - 1
  def decode_step(carry, step_idx):
    curr_cache, prev_token = carry
    cur_pos = jnp.full((b, 1), l_prompt + step_idx, dtype=jnp.int32)
    step_mask = cache_positions <= cur_pos[:, :, None]
    step_logits, next_cache = model(prev_token, cur_pos, curr_cache, step_mask)
    next_token = jnp.argmax(step_logits, axis=-1).astype(jnp.int32)
    step_logprob = compute_token_logprobs(
        step_logits,
        next_token,
        use_canon_logsoftmax=use_canon_logsoftmax,
        exact_residual_dtype=model.config.dtype,
    )
    outputs = (next_token[:, 0], step_logprob[:, 0])
    if return_logits:
      outputs += (step_logits[:, 0, :],)
    return (next_cache, next_token), outputs

  _, scan_outputs = lax.scan(
      decode_step,
      (cache, first_next_token),
      jnp.arange(max_new_tokens - 1, dtype=jnp.int32),
  )
  rest_tokens, rest_logprobs = scan_outputs[0], scan_outputs[1]
  # rest_tokens / rest_logprobs are [max_new_tokens - 1, B]; transpose them
  # to [B, max_new_tokens - 1].
  gen_tokens = jnp.concatenate([first_next_token, rest_tokens.T], axis=1)
  decode_logprobs = jnp.concatenate([first_logprob, rest_logprobs.T], axis=1)
  full_tokens = jnp.concatenate([prompt_tokens, gen_tokens], axis=1)
  if not return_logits:
    return full_tokens, decode_logprobs, prefill_prompt_logprobs, None
  # [max_new_tokens - 1, B, V] -> [B, max_new_tokens - 1, V].
  rest_logits = jnp.swapaxes(scan_outputs[2], 0, 1)
  step_logits = jnp.concatenate([first_logits, rest_logits], axis=1)
  return full_tokens, decode_logprobs, prefill_prompt_logprobs, step_logits


CANON_COMPILER_OPTIONS: dict[str, Any] = {'xla_allow_excess_precision': False}


@functools.partial(
    jax.jit,
    static_argnames=('max_new_tokens', 'cache_size', 'use_canon_logsoftmax'),
    compiler_options=CANON_COMPILER_OPTIONS,
)
def forward_sample_with_logprobs(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    prompt_tokens: jax.Array,  # [B, L_prompt]
    *,
    max_new_tokens: int,
    cache_size: int,
    use_canon_logsoftmax: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs KV-cached prefill + greedy decode sampling and returns logprobs.

  Args:
    model: `Qwen3` or `Qwen3Canon` model.
    prompt_tokens: Input prompt tokens `[B, L_prompt]`.
    max_new_tokens: Number of tokens to generate autoregressively.
    cache_size: Total KV cache length (`>= L_prompt + max_new_tokens`).
    use_canon_logsoftmax: Whether to use `canonical_logsoftmax` for scoring.

  Returns:
    Tuple of `(full_tokens, decode_step_logprobs, prefill_prompt_logprobs)`:
      - `full_tokens`: `[B, L_prompt + max_new_tokens]` int32 token IDs
      - `decode_step_logprobs`: `[B, max_new_tokens]` float32 logprobs computed
        at each step during KV-cached decoding (Path A: Rollout / Sampler)
      - `prefill_prompt_logprobs`: `[B, L_prompt - 1]` float32 logprobs of
        prompt tokens `[1..L_prompt-1]` computed during prefill
  """
  full_tokens, decode_logprobs, prefill_prompt_logprobs, _ = _forward_sample(
      model,
      prompt_tokens,
      max_new_tokens=max_new_tokens,
      cache_size=cache_size,
      use_canon_logsoftmax=use_canon_logsoftmax,
      return_logits=False,
  )
  return full_tokens, decode_logprobs, prefill_prompt_logprobs


@functools.partial(
    jax.jit,
    static_argnames=('max_new_tokens', 'cache_size', 'use_canon_logsoftmax'),
    compiler_options=CANON_COMPILER_OPTIONS,
)
def forward_sample_with_logits(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    prompt_tokens: jax.Array,  # [B, L_prompt]
    *,
    max_new_tokens: int,
    cache_size: int,
    use_canon_logsoftmax: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """`forward_sample_with_logprobs` that also returns the sampler's logits.

  Attribution helper: the prefill and the decode scan are the same program
  body as `forward_sample_with_logprobs` (same model calls, same scoring), with
  the per-step logits stacked as an additional scan output, so a
  decode-vs-prefill logprob drift can be split into "the sampler's logits
  already differ from the prefill's" and "the scoring differs".

  Args:
    model: `Qwen3` or `Qwen3Canon` model.
    prompt_tokens: Input prompt tokens `[B, L_prompt]`.
    max_new_tokens: Number of tokens to generate autoregressively.
    cache_size: Total KV cache length (`>= L_prompt + max_new_tokens`).
    use_canon_logsoftmax: Whether to use `canonical_logsoftmax` for scoring.

  Returns:
    The `(full_tokens, decode_step_logprobs, prefill_prompt_logprobs)` of
    `forward_sample_with_logprobs` followed by `step_logits`: `[B,
    max_new_tokens, V]` logits in the model's logits dtype; row 0 is the last
    prompt row of the prefill program (the first generated token's logits),
    rows `1..` are the decode steps.
  """
  full_tokens, decode_logprobs, prefill_prompt_logprobs, step_logits = (
      _forward_sample(
          model,
          prompt_tokens,
          max_new_tokens=max_new_tokens,
          cache_size=cache_size,
          use_canon_logsoftmax=use_canon_logsoftmax,
          return_logits=True,
      )
  )
  assert step_logits is not None
  return full_tokens, decode_logprobs, prefill_prompt_logprobs, step_logits


def kv_cached_decode_step(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    cache: Cache,
    prev_tokens: jax.Array,  # [B, 1]
    *,
    use_canon_logsoftmax: bool = False,
) -> tuple[jax.Array, jax.Array, Cache]:
  """One KV-cached greedy decode step (the body of `_forward_sample`'s scan).

  The step writes `prev_tokens`' K/V at slot `end_index` of every layer cache
  and attends over slots `[0, end_index]` (the decode program of a rollout
  whose context has `end_index` tokens), then scores its greedy next token.
  Unjitted so that callers can jit it with their own options (e.g. donating
  `cache`, which a standalone step otherwise copies: `B * S * 2 * L * N_kv *
  H` elements per call).

  Args:
    model: `Qwen3` or `Qwen3Canon` model.
    cache: Per-layer `{'k', 'v': [B, S, N_kv, H], 'end_index': [B]}`.
    prev_tokens: `[B, 1]` int32 tokens of the step.
    use_canon_logsoftmax: Whether to use `canonical_logsoftmax` for scoring.

  Returns:
    `(next_token[B, 1], next_token_logprob[B, 1] f32, new_cache)`.
  """
  b = prev_tokens.shape[0]
  first = next(iter(cache.values()))
  cache_size = int(first['k'].shape[1])
  cache = {
      name: dict(
          layer_cache,
          k=shard(layer_cache['k'], model.config.shd_config.act_btnh),  # pyrefly: ignore[bad-argument-type]
          v=shard(layer_cache['v'], model.config.shd_config.act_btnh),  # pyrefly: ignore[bad-argument-type]
      )
      for name, layer_cache in cache.items()
  }
  cur_pos = first['end_index'].astype(jnp.int32).reshape(b, 1)
  cache_positions = jnp.arange(cache_size, dtype=jnp.int32)[None, None, :]
  step_mask = cache_positions <= cur_pos[:, :, None]
  step_logits, next_cache = model(prev_tokens, cur_pos, cache, step_mask)
  assert next_cache is not None
  next_token = jnp.argmax(step_logits, axis=-1).astype(jnp.int32)
  step_logprob = compute_token_logprobs(
      step_logits,
      next_token,
      use_canon_logsoftmax=use_canon_logsoftmax,
      exact_residual_dtype=model.config.dtype,
  )
  return next_token, step_logprob, typing.cast(Cache, next_cache)


@functools.partial(
    jax.jit,
    static_argnames=('use_canon_logsoftmax',),
    compiler_options=CANON_COMPILER_OPTIONS,
)
def score_sequence_prefill(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    full_tokens: jax.Array,  # [B, L_total]
    *,
    use_canon_logsoftmax: bool = False,
) -> jax.Array:
  """Computes next-token logprobs over `full_tokens` via cacheless prefill (Path B)."""
  return score_sequence_prefill_body(
      model, full_tokens, use_canon_logsoftmax=use_canon_logsoftmax
  )


def score_sequence_prefill_body(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    full_tokens: jax.Array,  # [B, L_total]
    *,
    use_canon_logsoftmax: bool = False,
) -> jax.Array:
  """Unjitted `score_sequence_prefill` (for callers' own top-level jit)."""
  b, l_total = full_tokens.shape
  positions = jnp.broadcast_to(
      jnp.arange(l_total, dtype=jnp.int32)[None, :], (b, l_total)
  )
  idx = jnp.arange(l_total, dtype=jnp.int32)
  causal_mask = jnp.broadcast_to(
      (idx[:, None] >= idx[None, :])[None, :, :], (b, l_total, l_total)
  )
  logits, _ = model(full_tokens, positions, None, causal_mask)
  # Row-complete scoring (A1): no `logits[:, :-1, :]` slice copy.
  token_lps, _ = next_token_logprobs(
      logits,
      full_tokens,
      use_canon_logsoftmax=use_canon_logsoftmax,
      exact_residual_dtype=model.config.dtype,
  )
  return token_lps


@functools.partial(
    jax.jit,
    static_argnames=('use_canon_logsoftmax',),
    compiler_options=CANON_COMPILER_OPTIONS,
)
def score_sequence_fwd_bwd(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    full_tokens: jax.Array,  # [B, L_total]
    *,
    use_canon_logsoftmax: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Computes next-token logprobs inside a `nnx.value_and_grad` trace (Path C).

  In RL training (GRPO/PPO), the learner computes `old_logprobs` /
  `current_logprobs` inside a forward+backward autodiff compilation unit.
  Without Zero-TIM custom VJPs and canonical kernels, XLA re-fuses the primal
  forward graph differently when paired with a backward pass.

  Args:
    model: `Qwen3` or `Qwen3Canon` model.
    full_tokens: Sequence tokens `[B, L_total]`.
    use_canon_logsoftmax: Whether to use `canonical_logsoftmax`.

  Returns:
    Tuple `(token_logprobs, grad_norm)`:
      - `token_logprobs`: `[B, L_total - 1]` float32 next-token logprobs
      - `grad_norm`: scalar float32 L2 norm of parameter gradients
  """
  return score_sequence_fwd_bwd_body(
      model, full_tokens, use_canon_logsoftmax=use_canon_logsoftmax
  )


def score_sequence_fwd_bwd_body(
    model: qwen3_stock.Qwen3 | Qwen3Canon,
    full_tokens: jax.Array,  # [B, L_total]
    *,
    use_canon_logsoftmax: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Unjitted `score_sequence_fwd_bwd` (for callers' own top-level jit)."""
  b, l_total = full_tokens.shape
  positions = jnp.broadcast_to(
      jnp.arange(l_total, dtype=jnp.int32)[None, :], (b, l_total)
  )
  idx = jnp.arange(l_total, dtype=jnp.int32)
  causal_mask = jnp.broadcast_to(
      (idx[:, None] >= idx[None, :])[None, :, :], (b, l_total, l_total)
  )

  graphdef, params, other_state = nnx.split(model, nnx.Param, ...)

  def loss_fn(param_state):
    m = nnx.merge(graphdef, param_state, other_state)
    logits, _ = m(full_tokens, positions, None, causal_mask)
    # Logits hold exact bf16 values for both models (canon: native bf16 head
    # output, stock: bf16 head output cast to f32), so the bf16 residual of
    # the canonical log-softmax VJP is an exact round trip (see
    # `_logsoftmax_vjp_coat`). Row-complete scoring (A1): no slice copy, and
    # the discarded last row receives a zero cotangent.
    token_lps, _ = next_token_logprobs(
        logits,
        full_tokens,
        use_canon_logsoftmax=use_canon_logsoftmax,
        exact_residual_dtype=model.config.dtype,
    )
    loss = -jnp.mean(token_lps)
    return loss, token_lps

  (_, token_logprobs), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
  grad_leaves = jax.tree_util.tree_leaves(grads)
  grad_sq = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in grad_leaves)
  return token_logprobs, jnp.sqrt(grad_sq)
