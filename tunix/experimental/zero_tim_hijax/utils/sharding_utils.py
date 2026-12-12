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
"""Trace-time PartitionSpec propagation helpers for `shard_map`-based ops.

TODO(yatlas): Delete this module (and `TrackedVal.spec`) once OSS `libtpu`
supports `jax.experimental.custom_partitioning` and Shardy handles sharding
propagation automatically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
from jax import lax
from jax.sharding import PartitionSpec as P
from tunix.experimental.zero_tim_hijax.utils import common


def _clean_entry(entry: Any) -> Any:
  return None if entry is P.UNCONSTRAINED else entry


def spec_from_val(val: Any) -> tuple[Any, ...] | None:
  """Returns a normalized PartitionSpec tuple extracted from ``val``, if sharded."""
  shd = getattr(val, 'sharding', None)
  ndim = getattr(val, 'ndim', None)
  if shd is None:
    try:
      aval = jax.typeof(val)
    except TypeError:
      return None
    shd = getattr(aval, 'sharding', None)
    ndim = getattr(aval, 'ndim', None)
  spec = getattr(shd, 'spec', None)
  if spec is None:
    return None
  cleaned = tuple(_clean_entry(e) for e in spec)
  if not any(e is not None for e in cleaned):
    return None
  ndim = len(cleaned) if ndim is None else ndim
  return cleaned + (None,) * (ndim - len(cleaned))


def normalize_spec(spec: Any, ndim: int) -> tuple[Any, ...] | None:
  """Returns ``spec`` padded to ``ndim`` with None, or None if unconstrained."""
  if isinstance(spec, jax.sharding.Sharding):
    spec = getattr(spec, 'spec', None)
  if not isinstance(spec, (P, tuple, list)):
    return None
  t = tuple(_clean_entry(e) for e in spec) + (None,) * (ndim - len(spec))
  return t if any(e is not None for e in t) else None


def transpose_spec(
    spec: tuple[Any, ...] | None, perm: Sequence[int]
) -> tuple[Any, ...] | None:
  """Returns ``spec`` permuted according to ``perm``."""
  if spec is None:
    return None
  return tuple(spec[p] for p in perm)


def reshape_spec(
    spec: tuple[Any, ...] | None,
    old_shape: Sequence[int],
    new_shape: Sequence[int],
) -> tuple[Any, ...] | None:
  """Returns ``spec`` propagated across a reshape from ``old_shape`` to ``new_shape``."""
  if spec is None:
    return None
  old_s = tuple(old_shape)
  new_s = tuple(new_shape)
  if old_s == new_s:
    return spec
  out: list[Any] = []
  i = j = 0
  while i < len(old_s) and j < len(new_s):
    if old_s[i] == new_s[j]:
      out.append(spec[i])
      i += 1
      j += 1
      continue
    p_old, p_new = old_s[i], new_s[j]
    i0, j0 = i, j
    i += 1
    j += 1
    while p_old != p_new:
      if p_old < p_new and i < len(old_s):
        p_old *= old_s[i]
        i += 1
      elif j < len(new_s):
        p_new *= new_s[j]
        j += 1
      else:
        return None
    # Group old[i0:i] maps to new[j0:j].
    n_new = j - j0
    if n_new == 1:
      # Merge: keep leading axis's sharding only if trailing axes are unsharded.
      out.append(
          spec[i0] if all(spec[k] is None for k in range(i0 + 1, i)) else None
      )
    elif i - i0 == 1:
      # Split: keep sharding on the first output axis of the split.
      out.append(spec[i0])
      out.extend([None] * (n_new - 1))
    else:
      out.extend([None] * n_new)
  while j < len(new_s):
    out.append(None)
    j += 1
  if len(out) != len(new_s) or not any(e is not None for e in out):
    return None
  return tuple(out)


def dot_spec(
    lhs_spec: tuple[Any, ...] | None,
    lhs_ndim: int,
    rhs_spec: tuple[Any, ...] | None,
    rhs_ndim: int,
    dimension_numbers: lax.DotDimensionNumbers,
) -> tuple[Any, ...] | None:
  """Returns the output PartitionSpec propagated through ``dot_general``."""
  if lhs_spec is None and rhs_spec is None:
    return None
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  l_spec = lhs_spec or (None,) * lhs_ndim
  r_spec = rhs_spec or (None,) * rhs_ndim

  batch = tuple(l_spec[l] or r_spec[r] for l, r in zip(lhs_b, rhs_b))
  lhs_free = tuple(
      l_spec[d] for d in range(lhs_ndim) if d not in lhs_b and d not in lhs_c
  )
  used = {a for e in (*batch, *lhs_free) for a in common.spec_axes(e)}
  rhs_free = tuple(
      common.spec_entry(tuple(a for a in common.spec_axes(r_spec[d]) if a not in used))
      for d in range(rhs_ndim)
      if d not in rhs_b and d not in rhs_c
  )
  out = batch + lhs_free + rhs_free
  return out if any(e is not None for e in out) else None
