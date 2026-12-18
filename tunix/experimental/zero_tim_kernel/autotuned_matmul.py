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
"""Tokamax autotunable `Op` wrapper for `pallas_matmul.matmul`.

Only numerics-neutral tile sizes (`block_m`, `block_n`, `block_k`) are tunable;
`dot_k` and `k_groups` remain fixed op arguments so autotuning never alters the
per-element floating-point reduction order.
"""

import dataclasses
import itertools
from typing import Any, ClassVar, override

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp
import tokamax
from tunix.experimental.zero_tim_kernel import pallas_matmul

_DEFAULT_SCOPED_VMEM_BYTES = 16 * 1024 * 1024
_VMEM_UTILIZE_RATIO = 0.75
_BLOCK_M_SEARCH = (128, 256, 512)
_BLOCK_N_SEARCH = (256, 512, 640, 1024, 1280, 2048)


@dataclasses.dataclass(frozen=True)
class MatmulConfig:
  """Numerics-neutral tile sizes for `pallas_matmul.matmul`."""

  block_m: int
  block_n: int
  block_k: int


def _estimate_vmem_bytes(
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    dot_k: int,
    k_groups: int,
    group_size: int,
    in_itemsize: int,
    out_itemsize: int,
) -> int:
  """Conservative scoped-VMEM estimate for `pallas_matmul.matmul`."""
  num_levels = (k_groups - 1).bit_length()
  # Double-buffered LHS/RHS tiles.
  inputs = 2 * (block_m * block_k + block_k * block_n) * in_itemsize
  # Double-buffered output tile + f32 accumulator + binary-tree stack.
  outputs = block_m * block_n * ((2 + num_levels) * out_itemsize + 4)
  # Carry buffers when tiles straddle group boundaries.
  carry = (
      (block_m * dot_k + 2 * dot_k * block_n) * in_itemsize
      if group_size % block_k != 0
      else 0
  )
  return inputs + outputs + carry


@dataclasses.dataclass(frozen=True)
class PallasMatmulOp(tokamax.Op[Any, jax.Array, None, MatmulConfig, Any]):
  """Tokamax autotunable `Op` around `pallas_matmul.matmul`."""

  config_cls: ClassVar[type[MatmulConfig]] = MatmulConfig

  _: dataclasses.KW_ONLY
  interpret: bool = False
  shape_invariant_numerics: bool = True
  vmem_limit_bytes: int | None = None

  @override
  def bind(
      self,
      lhs: jax.Array | jax.ShapeDtypeStruct,
      rhs: jax.Array | jax.ShapeDtypeStruct,
      *,
      dot_k: int = pallas_matmul.BK,
      k_groups: int = 1,
      out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
      rhs_transposed: bool = False,
      return_residuals: bool = False,
  ) -> tokamax.BoundArguments:
    return super().bind(
        lhs,
        rhs,
        dot_k=int(dot_k),
        k_groups=int(k_groups),
        out_dtype=jnp.dtype(out_dtype),
        rhs_transposed=bool(rhs_transposed),
        return_residuals=return_residuals,
    )

  @override
  def _abstract_eval(self, ba: tokamax.BoundArguments) -> tuple[Any, None]:
    lhs = ba.arguments["lhs"]
    rhs = ba.arguments["rhs"]
    rhs_transposed = ba.arguments["rhs_transposed"]
    out_dtype = jnp.dtype(ba.arguments["out_dtype"])
    m = lhs.shape[0]
    n = rhs.shape[0] if rhs_transposed else rhs.shape[1]
    return jax.core.ShapedArray((m, n), out_dtype), None

  @override
  def _fwd(
      self,
      lhs: jax.Array,
      rhs: jax.Array,
      *,
      dot_k: int,
      k_groups: int,
      out_dtype: jnp.dtype,
      rhs_transposed: bool,
      return_residuals: bool,
      config: MatmulConfig,
  ) -> tuple[jax.Array, None]:
    del return_residuals
    out = pallas_matmul.matmul(
        lhs,
        rhs,
        interpret=self.interpret,
        shape_invariant_numerics=self.shape_invariant_numerics,
        block_m=config.block_m,
        block_n=config.block_n,
        block_k=config.block_k,
        dot_k=dot_k,
        k_groups=k_groups,
        out_dtype=out_dtype,
        rhs_transposed=rhs_transposed,
        vmem_limit_bytes=self.vmem_limit_bytes,
    )
    return out, None

  @override
  def _get_heuristics_config(self, ba: tokamax.BoundArguments) -> MatmulConfig:
    lhs = ba.arguments["lhs"]
    rhs = ba.arguments["rhs"]
    dot_k = ba.arguments["dot_k"]
    k_groups = ba.arguments["k_groups"]
    rhs_transposed = ba.arguments["rhs_transposed"]

    m, k = map(int, lhs.shape)
    n = int(rhs.shape[0] if rhs_transposed else rhs.shape[1])
    group_size = k // k_groups

    max_block_k = 512 if jnp.dtype(lhs.dtype).itemsize >= 4 else 1024
    align_target = group_size if group_size % dot_k == 0 else k
    block_k = dot_k
    for mult in (4, 2):
      if dot_k * mult <= max_block_k and align_target % (dot_k * mult) == 0:
        block_k = dot_k * mult
        break

    _, block_m = pallas_matmul.adaptive_row_bucket(m)
    if block_m == pallas_matmul.BM and pl.cdiv(m, block_m) * block_m % 256 == 0:
      block_m = 256
    block_n = pallas_matmul.BN
    n_tiled = pl.cdiv(n, block_n) * block_n
    for target in (n, n_tiled):
      for candidate in pallas_matmul.BLOCK_N_CANDIDATES:
        if target % candidate == 0:
          block_n = candidate
          break
      if block_n != pallas_matmul.BN:
        break
    return MatmulConfig(block_m=block_m, block_n=block_n, block_k=block_k)

  @override
  def _get_autotuning_configs(
      self, ba: tokamax.BoundArguments
  ) -> set[MatmulConfig]:
    lhs = ba.arguments["lhs"]
    rhs = ba.arguments["rhs"]
    dot_k = ba.arguments["dot_k"]
    k_groups = ba.arguments["k_groups"]
    out_dtype = jnp.dtype(ba.arguments["out_dtype"])
    rhs_transposed = ba.arguments["rhs_transposed"]

    m, k = map(int, lhs.shape)
    n = int(rhs.shape[0] if rhs_transposed else rhs.shape[1])
    group_size = k // k_groups
    in_itemsize = jnp.dtype(lhs.dtype).itemsize
    out_itemsize = out_dtype.itemsize

    heuristic = self._get_heuristics_config(ba)
    _, bucket_m = pallas_matmul.adaptive_row_bucket(m)
    if m < pallas_matmul.BM:
      bm_candidates = (bucket_m,)
    else:
      m_cap = pl.cdiv(m, pallas_matmul.BM) * pallas_matmul.BM
      bm_candidates = tuple(bm for bm in _BLOCK_M_SEARCH if bm <= m_cap)

    n_cap = max(pallas_matmul.BN, pl.cdiv(n, pallas_matmul.BN) * pallas_matmul.BN)
    bn_candidates = {
        bn for bn in _BLOCK_N_SEARCH if bn <= n_cap or bn == n
    } | {heuristic.block_n}

    max_block_k = 1024 if in_itemsize >= 4 else 2048
    align_target = group_size if group_size % dot_k == 0 else k
    bk_candidates = {
        dot_k * mult
        for mult in (1, 2, 4, 8)
        if dot_k * mult <= max_block_k and align_target % (dot_k * mult) == 0
    } | {dot_k}

    vmem_budget = int(
        (self.vmem_limit_bytes or _DEFAULT_SCOPED_VMEM_BYTES)
        * _VMEM_UTILIZE_RATIO
    )
    configs = {heuristic}
    for bm, bn, bk in itertools.product(
        bm_candidates, bn_candidates, bk_candidates
    ):
      est = _estimate_vmem_bytes(
          block_m=bm,
          block_n=bn,
          block_k=bk,
          dot_k=dot_k,
          k_groups=k_groups,
          group_size=group_size,
          in_itemsize=in_itemsize,
          out_itemsize=out_itemsize,
      )
      if est <= vmem_budget:
        configs.add(MatmulConfig(block_m=bm, block_n=bn, block_k=bk))
    return configs


_DEFAULT_OP = PallasMatmulOp()


def matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    dot_k: int = pallas_matmul.BK,
    k_groups: int = 1,
    out_dtype: jax.typing.DTypeLike = jnp.bfloat16,
    rhs_transposed: bool = False,
    interpret: bool = False,
    shape_invariant_numerics: bool = True,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """Runs `pallas_matmul.matmul` with Tokamax tile selection / autotuning."""
  if (
      not interpret
      and shape_invariant_numerics
      and vmem_limit_bytes is None
  ):
    op = _DEFAULT_OP
  else:
    op = PallasMatmulOp(
        interpret=interpret,
        shape_invariant_numerics=shape_invariant_numerics,
        vmem_limit_bytes=vmem_limit_bytes,
    )
  return op(
      lhs,
      rhs,
      dot_k=dot_k,
      k_groups=k_groups,
      out_dtype=out_dtype,
      rhs_transposed=rhs_transposed,
  )
