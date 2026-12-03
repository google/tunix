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
"""The canonical dot, sharded by XLA (Shardy).

`dot_utils.local_dot` (fixed K blocks, fixed tree) wrapped in
`custom_partitioning` with the Shardy rule `m k, k n -> m n` (`k` a reduction
factor). Shardy propagates and picks the operands' shardings; the partition
callback keeps them, except that it

- replicates K when its shards would not hold whole canonical blocks, and
- sums the chips' sub-trees over K's axes in a fixed order (the only
  hand-written collective).

Rows and columns are independent, so any lane-aligned M/N sharding Shardy
picks gives the same bits.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
from jax.experimental.custom_partitioning import ArrayMapping
from jax.experimental.custom_partitioning import custom_partitioning
from jax.experimental.custom_partitioning import SdyShardingRule
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import dot_utils
from tunix.experimental.zero_tim_hijax.utils import reduce_utils


class _Plan(NamedTuple):
  k_axes: tuple[str, ...]
  w_free: dict[int, tuple[str, ...]]
  m_axes: tuple[str, ...]
  num_blocks: int
  k_dim: int


def _plan(
    mesh: common.Mesh,
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    x_spec: common.Spec,
    w_spec: common.Spec,
    w_nk: bool,
) -> _Plan:
  """The shardings the canonical dot takes, from the ones Shardy suggests."""
  m, k = x_shape
  ndim = len(w_shape)
  k_dim, n_dim = (1, 0) if w_nk else (ndim - 2, ndim - 1)
  x_spec = tuple(x_spec) + (None,) * (2 - len(x_spec))
  w_spec = tuple(w_spec) + (None,) * (ndim - len(w_spec))
  num_blocks = dot_utils.k_blocks(k) or 1
  # The weight's sharding decides (weights are large; activations move):
  # K is split only where the weight splits it.
  k_axes = common.spec_axes(w_spec[k_dim])
  s = common.axes_size(mesh, k_axes)
  if s > 1 and (num_blocks % s or k % s):
    k_axes = ()
  # As XLA does for FSDP: when the rows are sharded over K's axes, keep them
  # and gather the weight's K rather than move the activations.
  if set(k_axes) & set(common.spec_axes(x_spec[0])):
    k_axes = ()
  used = set(k_axes)
  # Every output column is an independent dot over K, so any lane-aligned
  # N sharding (whole 128-lane tiles per chip) gives the same bits.
  w_free: dict[int, tuple[str, ...]] = {}
  for d in range(ndim):
    if d == k_dim:
      continue
    axes = tuple(a for a in common.spec_axes(w_spec[d]) if a not in used)
    unit = dot_utils.LANES if d == n_dim else 1
    if w_shape[d] % (common.axes_size(mesh, axes) * unit):
      axes = ()
    used |= set(axes)
    w_free[d] = axes
  m_axes = tuple(a for a in common.spec_axes(x_spec[0]) if a not in used)
  if m % common.axes_size(mesh, m_axes):
    m_axes = ()
  return _Plan(
      k_axes=k_axes,
      w_free=w_free,
      m_axes=m_axes,
      num_blocks=num_blocks,
      k_dim=k_dim,
  )


def _shardings(
    mesh: common.Mesh, plan: _Plan, ndim: int
) -> tuple[NamedSharding, NamedSharding, NamedSharding]:
  w_entries = [
      common.spec_entry(plan.k_axes)
      if d == plan.k_dim
      else common.spec_entry(plan.w_free[d])
      for d in range(ndim)
  ]
  x_sh = NamedSharding(
      mesh,
      P(common.spec_entry(plan.m_axes), common.spec_entry(plan.k_axes)),
  )
  w_sh = NamedSharding(mesh, P(*w_entries))
  out_sh = NamedSharding(
      mesh,
      P(
          common.spec_entry(plan.m_axes),
          *(common.spec_entry(plan.w_free[d]) for d in sorted(plan.w_free)),
      ),
  )
  return x_sh, w_sh, out_sh


def _local(
    x: jax.Array,
    w: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    w_nk: bool,
) -> jax.Array:
  return dot_utils.local_dot(x, w, out_dtype, w_nk=w_nk)


def _partition(
    out_dtype: jax.typing.DTypeLike,
    w_nk: bool,
    mesh: common.Mesh,
    arg_shapes: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct],
    result_shape: jax.ShapeDtypeStruct,
) -> tuple[
    common.Mesh,
    Callable[[jax.Array, jax.Array], jax.Array],
    NamedSharding,
    tuple[NamedSharding, NamedSharding],
]:
  del result_shape
  x_s, w_s = arg_shapes
  plan = _plan(
      mesh, x_s.shape, w_s.shape, x_s.sharding.spec, w_s.sharding.spec, w_nk
  )
  x_sh, w_sh, out_sh = _shardings(mesh, plan, len(w_s.shape))
  s = common.axes_size(mesh, plan.k_axes)

  def lower_fn(x: jax.Array, w: jax.Array) -> jax.Array:
    local = dot_utils.local_dot(
        x,
        w,
        out_dtype,
        num_blocks=plan.num_blocks // s,
        w_nk=w_nk,
    )
    if plan.k_axes:
      local = reduce_utils.fixed_order_gather_sum(
          local, common.spec_entry(plan.k_axes)
      )
    return local

  return mesh, lower_fn, out_sh, (x_sh, w_sh)


def _infer(
    out_dtype: jax.typing.DTypeLike,
    w_nk: bool,
    mesh: common.Mesh,
    arg_shapes: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct],
    result_shape: jax.ShapeDtypeStruct,
) -> NamedSharding:
  del out_dtype, result_shape
  x_s, w_s = arg_shapes
  plan = _plan(
      mesh, x_s.shape, w_s.shape, x_s.sharding.spec, w_s.sharding.spec, w_nk
  )
  return _shardings(mesh, plan, len(w_s.shape))[2]


_FNS: dict[tuple[int, bool], Any] = {}


def _fn(w_ndim: int, w_nk: bool) -> Any:
  """The `custom_partitioning` op for a weight of rank `w_ndim`."""
  key = (w_ndim, w_nk)
  if key not in _FNS:
    lead = tuple(f'l{i}' for i in range(w_ndim - 2))
    rule = SdyShardingRule(
        operand_mappings=(
            ArrayMapping('m', 'k'),
            ArrayMapping('n', 'k') if w_nk else ArrayMapping(*lead, 'k', 'n'),
        ),
        result_mappings=(
            ArrayMapping('m', 'n') if w_nk else ArrayMapping('m', *lead, 'n'),
        ),
        reduction_factors=('k',),
    )
    fn = custom_partitioning(_local, static_argnums=(2, 3))
    fn.def_partition(
        partition=_partition,
        infer_sharding_from_operands=_infer,
        sharding_rule=rule,
    )
    _FNS[key] = fn
  return _FNS[key]


def dot(
    x: jax.Array,
    w: jax.Array,
    out_dtype: jax.typing.DTypeLike,
    *,
    w_nk: bool = False,
) -> jax.Array:
  """Canonical `x @ w` (`x @ w.T` if `w_nk`), sharded by XLA.

  Gives the bits of one chip's `dot_utils.local_dot` for any operand
  shardings.

  Args:
    x: `[M, K]`.
    w: `[*L, K, N]`, or `[N, K]` if `w_nk`.
    out_dtype: the output (and partials') dtype.
    w_nk: whether `w` is `[N, K]`.

  Returns:
    `[M, *L, N]`.
  """
  return _fn(w.ndim, w_nk)(x, w, jax.numpy.dtype(out_dtype), w_nk)
