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

"""Sharded, fused chunked log-prob head for packed rows.

Under GSPMD, `compute_chunked_logps` pays per chunk: an all-gather of every
head weight (a [4096, 248320] vocab table is 2 GB in bf16) in the forward and
again in the rematerialized backward, and an all-reduce of the full-size table
gradient. And because `lax.scan` iterates over the sequence axis, a sequence
sharded over a context-parallel axis is gathered, so every context rank
computes every chunk.

This module runs the same per-chunk math inside `jax.shard_map`:
  * Each head parameter is all-gathered once in the forward and reused by the
    backward.
  * Each device scans only its local token shard, using explicit `ppermute`
    one-token boundary shifts across sequence shards.
  * Forward scoring (`_head_logps_stats`) avoids `take_along_axis` gather by
    scoring the target logit with a one-hot select-sum, keeping per-token max
    and exp-sum (8 bytes/token) for the backward.
  * When only log-probs are differentiated (e.g. GRPO), the backward
    (`_head_logps_cotangent`) forms the logits cotangent in a single
    elementwise pass without a scatter op or reductions. If entropy is also
    differentiated, the backward differentiates `_head_logps_stats` via
    `jax.vjp`.
  * Each chunk's parameter gradient is cast to `float32` and reduce-scattered
    inside the backward chunk loop (`optimization_barrier` prevents XLA from
    hoisting it out), so each device accumulates only its `1 / num_devices`
    float32 shard instead of a full-size accumulator.
"""

from collections.abc import Callable, Sequence
import contextlib
import dataclasses
import functools
import math
import numbers
from typing import Any, Literal, Protocol, cast

from absl import logging
import flax
from flax import nnx
import jax
from jax import numpy as jnp
from jax.custom_derivatives import SymbolicZero  # pylint: disable=g-importing-member
from jax.interpreters import pxla
import numpy as np

# Logical names of the hidden states' batch and length axes. When the active
# flax logical-axis rules (e.g. MaxText's) map them, the head uses that layout.
_LOGICAL_BATCH_AXIS = "activation_batch"
_LOGICAL_LENGTH_AXIS = "activation_length"


class _LogitsHead(Protocol):
  """Model subset required by the chunked vocab head."""

  def compute_final_logits(self, hidden_states: jax.Array) -> jax.Array:
    ...


class _UnusedLeafPlaceholder(jax.ShapeDtypeStruct):
  """Placeholder for unread state leaves; allows `leaf[...]` metadata reads."""

  def __getitem__(self, key: Any) -> Any:
    if key is Ellipsis:
      return self
    raise TypeError(
        f"Unread state leaf placeholder does not support indexing {key!r}."
    )


def sanitize_logits_f32(logits: jax.Array) -> jax.Array:
  """Casts logits to float32, replaces NaNs with -1e9, and clips to [-1e9, 1e9]."""
  return jnp.where(
      jnp.isnan(logits),
      -1e9,
      jnp.clip(logits.astype(jnp.float32), min=-1e9, max=1e9),
  )


def _target_hit(
    ids: jax.Array, shape: tuple[int, ...]
) -> tuple[jax.Array, jax.Array]:
  """One-hot of `ids` over the last axis of `shape`, as take_along_axis reads it.

  Args:
    ids: [...] target ids.
    shape: Shape [..., V] of the logits the ids index.

  Returns:
    (hit, valid): `hit[..., v]` is True where v is the target, a negative id
    counting from the end as in take_along_axis; `valid` is False for an id
    outside [-V, V), which take_along_axis's default "fill" mode reads as NaN
    and whose scatter, in its transpose, drops the cotangent.
  """
  vocab = shape[-1]
  # Widen narrow integer token dtypes (int8/uint8/int16/uint16) to int32 before
  # negative wrapping and broadcasted_iota so iota never wraps around when vocab
  # exceeds the narrow dtype's range (unlike take_along_axis).
  if ids.dtype.itemsize < 4:
    ids = ids.astype(jnp.int32)
  if jnp.issubdtype(ids.dtype, jnp.signedinteger):
    # take_along_axis wraps negative ids from the end of the vocab.
    ids = jnp.where(ids < 0, ids + vocab, ids)
  hit = (
      jax.lax.broadcasted_iota(ids.dtype, shape, len(shape) - 1)
      == ids[..., None]
  )
  return hit, (ids >= 0) & (ids < vocab)


def _head_logps_stats(
    logits: jax.Array, ids: jax.Array, with_entropy: bool
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array]:
  """`selective_log_softmax` (and the entropy) of a chunk, keeping max and sum.

  Args:
    logits: [..., V] logits, as `selective_log_softmax` receives them.
    ids: [...] target ids.
    with_entropy: Also compute the entropy of `compute_entropy_from_logits`.

  Returns:
    (logps, entropy, m, s): `selective_log_softmax(logits, ids)` by the same f32
    operations; the entropy of `compute_entropy_from_logits(logits)` up to f32
    rounding, or None; and the logsumexp's per-token max `m` and exp-sum `s`
    (f32 [...]) for `_head_logps_cotangent`.
  """
  x = sanitize_logits_f32(logits)
  # jax.nn.logsumexp(x, axis=-1), op for op (jax/_src/ops/special.py, b=None),
  # with its max and exp-sum kept. The max is a stop_gradient there too.
  amax = jnp.max(x, axis=-1, initial=-jnp.inf)
  m = jax.lax.stop_gradient(
      jax.lax.select(jnp.isfinite(amax), amax, jax.lax.full_like(amax, 0))
  )
  shifted = x - m[..., None]
  e = jnp.exp(shifted)
  s = jnp.abs(jnp.sum(e, axis=-1))
  log_s = jnp.log(s)
  if ids.ndim == x.ndim:
    if ids.dtype.itemsize < 4:
      ids = ids.astype(jnp.int32)
    target = jnp.take_along_axis(x, ids, axis=-1, mode="fill")
    logps = target - (log_s + m)[..., None]
  else:
    # The target logit as a select-sum over the one-hot. It has one non-zero
    # term, so it is exactly the gathered value, and its transpose is a select
    # instead of take_along_axis's scatter-add.
    hit, valid = _target_hit(ids, x.shape)
    target = jnp.sum(jnp.where(hit, x, 0.0), axis=-1)
    target = jnp.where(valid, target, jnp.nan)
    logps = target - (log_s + m)
  entropy = None
  if with_entropy:
    # Entropy from the same exponentials so the forward is one pass over logits:
    # with p = e / s, -sum(p * log p) = log(s) - sum(e * (x - m)) / s.
    entropy = log_s - jnp.sum(e * shifted, axis=-1) / s
  return logps, entropy, m, s


def _head_logps_cotangent(
    logits: jax.Array,
    ids: jax.Array,
    g: jax.Array,
    m: jax.Array,
    s: jax.Array,
) -> jax.Array:
  """Cotangent of `logits` for `selective_log_softmax(logits, ids)` and `g`.

  Computes the VJP of `selective_log_softmax` as one elementwise expression
  using the forward's saved max `m` and exp-sum `s`, replacing the gather
  transpose's scatter-add with a one-hot select. Matches
  `jax.vjp(selective_log_softmax)` for all finite `g` (and at `NaN` logits even
  for non-finite `g`), and selects clean `0.0` at `|logits| > 1e9` even when
  `g` is non-finite (avoiding `jnp.clip` VJP's `0 * nonfinite -> NaN` leak).

  Args:
    logits: [..., V] logits, as `selective_log_softmax` received them.
    ids: [...] target ids.
    g: [...] cotangent of the log-probs.
    m: [...] max from `_head_logps_stats`.
    s: [...] exp-sum from `_head_logps_stats`.

  Returns:
    f32 [..., V] cotangent of `logits`.
  """
  x = sanitize_logits_f32(logits)
  logits_f32 = logits.astype(jnp.float32)
  g = g.astype(jnp.float32)
  if ids.ndim == x.ndim:
    if ids.dtype.itemsize < 4:
      ids = ids.astype(jnp.int32)
    (d_target,) = jax.linear_transpose(
        lambda z: jnp.take_along_axis(z, ids, axis=-1, mode="fill"),
        jax.ShapeDtypeStruct(x.shape, jnp.float32),
    )(g)
    d_x = d_target + (-jnp.sum(g, axis=-1) / s)[..., None] * jnp.exp(
        x - m[..., None]
    )
  else:
    hit, _ = _target_hit(ids, x.shape)
    d_x = jnp.where(hit, g[..., None], 0.0) + (-g / s)[..., None] * jnp.exp(
        x - m[..., None]
    )
  # VJP of `sanitize_logits_f32`: NaN -> 0 (via `where`); JAX's `clip`
  # (`min(max(x, -1e9), 1e9)`) gives 0.5 at exact `±1e9` ties, 0 outside
  # `[-1e9, 1e9]`, and `d_x` strictly inside. Selecting literal `0.0` via
  # `jnp.where` (instead of `d_x * 0.0`) returns clean `0.0` at masked/clipped
  # entries even when `d_x` is non-finite (avoiding `jnp.clip` VJP's NaN leak).
  zeroed = jnp.isnan(logits_f32) | (logits_f32 < -1e9) | (logits_f32 > 1e9)
  at_bound = (logits_f32 == -1e9) | (logits_f32 == 1e9)
  return jnp.where(zeroed, 0.0, jnp.where(at_bound, 0.5 * d_x, d_x))


def _normalize_mesh_axes(entry: Any) -> tuple[Any, ...]:
  if entry is None:
    return ()
  if isinstance(entry, (tuple, list)):
    return tuple(entry)
  return (entry,)


def _token_partition(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    batch: int,
    seq_len: int,
) -> (
    tuple[
        tuple[str, ...],
        tuple[str, ...],
        Literal["logical-axis-rules", "mesh-order"],
    ]
    | None
):
  """Mesh axes sharding the [batch, seq] dims of the hidden states.

  Every mesh axis of size > 1 must shard one of the two, so that every device
  holds distinct tokens and the gradient sum runs over all devices. Tries the
  layout the active flax logical-axis rules give `activation_batch` and
  `activation_length`, then one greedy pass over the mesh axes in mesh order.

  Args:
    mesh: Mesh or abstract mesh to shard tokens across.
    batch: Global batch size of the packed rows.
    seq_len: Sequence length of the packed rows.

  Returns:
    `(batch_axes, seq_axes, source)`, with source `"logical-axis-rules"` or
    `"mesh-order"`; or None if both steps fail.
  """
  sizes = dict(mesh.shape)
  nontrivial = {a for a, n in sizes.items() if n > 1}
  rules = flax.linen.get_logical_axis_rules()
  spec = None
  if rules:
    spec = flax.linen.logical_to_mesh_axes(
        (_LOGICAL_BATCH_AXIS, _LOGICAL_LENGTH_AXIS), rules
    )
  if spec is not None:
    b, s = _normalize_mesh_axes(spec[0]), _normalize_mesh_axes(spec[1])
    used = set(b + s)
    if (
        not (set(b) & set(s))
        and used <= set(sizes)
        and nontrivial <= used
        and batch % math.prod(sizes[a] for a in b) == 0
        and seq_len % math.prod(sizes[a] for a in s) == 0
    ):
      return b, s, "logical-axis-rules"

  b_list: list[str] = []
  s_list: list[str] = []
  for a in mesh.axis_names:
    n = sizes[a]
    if n == 1:
      continue
    if batch % (math.prod(sizes[x] for x in b_list) * n) == 0:
      b_list.append(a)
    elif seq_len % (math.prod(sizes[x] for x in s_list) * n) == 0:
      s_list.append(a)
    else:
      return None
  return tuple(b_list), tuple(s_list), "mesh-order"


def _var_dtype(var: Any) -> np.dtype:
  if isinstance(var.aval, jax.core.ShapedArray):
    return jnp.dtype(var.aval.dtype)
  raise TypeError(
      f"Expected ShapedArray aval for jaxpr var, got {type(var.aval)}."
  )


def _extract_inner_jaxpr(
    eqn: Any, closed_cls: type[Any], jaxpr_cls: type[Any]
) -> Any | None:
  """Returns `eqn`'s inner Jaxpr if its invars map 1-to-1 with `eqn.invars`."""
  # `jaxpr` and `call_jaxpr` are JAX IR eqn.params keys, not a Tunix contract.
  inner = None
  for key in ("jaxpr", "call_jaxpr"):
    if key in eqn.params:
      inner = eqn.params[key]
      break
  if isinstance(inner, closed_cls):
    inner = inner.jaxpr
  if isinstance(inner, jaxpr_cls) and len(inner.invars) == len(eqn.invars):
    return inner
  return None


def _trace_inner_eqn(
    eqn: Any,
    inner: Any,
    matched: list[tuple[int, Any]],
    closed_cls: type[Any],
    jaxpr_cls: type[Any],
) -> tuple[set[np.dtype], set[int]]:
  """Traces `matched` operands through an equation's inner Jaxpr."""
  is_scan = eqn.primitive.name == "scan"
  if is_scan:
    if "num_consts" in eqn.params:
      num_consts = eqn.params["num_consts"]
    elif "ft_in" in eqn.params:
      num_consts = len(eqn.params["ft_in"].unpack()[0])
    else:
      num_consts = 0
  else:
    num_consts = len(eqn.invars)
  dtypes: set[np.dtype] = set()
  out_indices: set[int] = set()
  for k, v in matched:
    if k >= num_consts:
      dtypes.add(_var_dtype(v))
      continue
    inner_dtypes, inner_outs, _ = _trace_var_uses(
        inner, inner.invars[k], closed_cls, jaxpr_cls
    )
    dtypes |= inner_dtypes
    out_indices |= inner_outs
  if not out_indices:
    return dtypes, set()
  if not is_scan and len(inner.outvars) == len(eqn.outvars):
    return dtypes, {id(eqn.outvars[j]) for j in out_indices}
  dtypes.add(_var_dtype(matched[0][1]))
  return dtypes, set()


def _trace_var_uses(
    sub_jaxpr: Any,
    var: Any,
    closed_cls: type[Any],
    jaxpr_cls: type[Any],
) -> tuple[set[np.dtype], set[int], bool]:
  """Returns `(use_dtypes, passthrough_out_indices, touched)` in `sub_jaxpr`.

  Tracks aliases by object `id` (never hashing `eqn.invars`, which may hold
  unhashable `jax.core.Literal`s). When an inner call (`jax.jit`,
  `jax.checkpoint`, `custom_jvp`, `custom_vjp`) returns an input var unchanged
  (directly or through nested inner calls), the corresponding `eqn.outvars` are
  added to `alias_ids` so subsequent outer equations continue to be traced. For
  `scan`, recursion is restricted to loop-invariant consts (`k < num_consts`) so
  carry swaps cannot unsoundly narrow a carry's gather dtype.

  Args:
    sub_jaxpr: Jaxpr to inspect.
    var: Input variable to trace within `sub_jaxpr`.
    closed_cls: Concrete `ClosedJaxpr` class for unwrapping inner equations.
    jaxpr_cls: Concrete `Jaxpr` class for recognizing inner equations.

  Returns:
    Tuple `(use_dtypes, passthrough_out_indices, touched)` of observed
    consumption dtypes, indices into `sub_jaxpr.outvars` that pass `var` through
    unchanged, and whether any equation referenced `var` (even if unused inside
    an inner call).
  """
  dtypes: set[np.dtype] = set()
  alias_ids: set[int] = {id(var)}
  touched = False
  for eqn in sub_jaxpr.eqns:
    matched = [(k, v) for k, v in enumerate(eqn.invars) if id(v) in alias_ids]
    if not matched:
      continue
    touched = True
    if eqn.primitive.name == "convert_element_type":
      dtypes.add(jnp.dtype(eqn.params["new_dtype"]))
      continue
    inner = _extract_inner_jaxpr(eqn, closed_cls, jaxpr_cls)
    if inner is None:
      dtypes.add(_var_dtype(matched[0][1]))
      continue
    inner_dtypes, new_aliases = _trace_inner_eqn(
        eqn, inner, matched, closed_cls, jaxpr_cls
    )
    dtypes |= inner_dtypes
    alias_ids |= new_aliases
  passthrough_outs = {
      j for j, out_v in enumerate(sub_jaxpr.outvars) if id(out_v) in alias_ids
  }
  return dtypes, passthrough_outs, touched


# Primitives that bind a value to mesh axes. `jax.shard_map` makes every mesh
# axis Manual (size-1 axes included), where none of these trace or lower.
_MESH_PRIMITIVES = ("shard_map", "xmap", "sharding_constraint")
_CUSTOM_DERIVATIVE_PRIMITIVES = ("custom_jvp_call", "custom_vjp_call")


def _eqn_incompatible_reason(eqn: Any, mesh_axes: frozenset[str]) -> str | None:
  """Returns a fallback reason if `eqn` conflicts with manual `mesh_axes`."""
  name = eqn.primitive.name
  if name in _MESH_PRIMITIVES:
    return name
  if name == "reshard":
    # Ignore empty-mesh no-op reshards synthesized by JAX AD when instantiating
    # zeros for unsharded `ShapeDtypeStruct` inputs; user `jax.sharding.reshard`
    # always requires a non-empty mesh.
    dst = eqn.params["dst_sharding"]
    if not isinstance(dst, jax.sharding.NamedSharding) or not dst.mesh.empty:
      return name
  if name in ("jit", "pjit") and any(
      isinstance(s, jax.sharding.Sharding)
      for s in (*eqn.params["in_shardings"], *eqn.params["out_shardings"])
  ):
    return f"{name} with explicit in_shardings/out_shardings"
  for key in ("axis_name", "axis_names"):
    if key in eqn.params:
      overlap = set(_normalize_mesh_axes(eqn.params[key])) & mesh_axes
      if overlap:
        return f"{name} over {sorted(overlap)}"
  return None


def _child_jaxprs(
    eqn: Any, closed_cls: type[Any], jaxpr_cls: type[Any]
) -> list[Any]:
  """Extracts all nested Jaxpr objects from `eqn.params`."""
  children: list[Any] = []
  for val in eqn.params.values():
    items = val if isinstance(val, (tuple, list)) else (val,)
    for item in items:
      inner = item.jaxpr if isinstance(item, closed_cls) else item
      if isinstance(inner, jaxpr_cls):
        children.append(inner)
  return children


def _incompatible_head_primitive(
    sub_jaxpr: Any,
    mesh_axes: frozenset[str],
    closed_cls: type[Any],
    jaxpr_cls: type[Any],
) -> str | None:
  """Returns a fallback reason if `sub_jaxpr` uses conflicting mesh ops."""
  for eqn in sub_jaxpr.eqns:
    reason = _eqn_incompatible_reason(eqn, mesh_axes)
    if reason is not None:
      return reason
    for inner in _child_jaxprs(eqn, closed_cls, jaxpr_cls):
      reason = _incompatible_head_primitive(
          inner, mesh_axes, closed_cls, jaxpr_cls
      )
      if reason is not None:
        return reason
  return None


def _has_custom_derivative(
    sub_jaxpr: Any, closed_cls: type[Any], jaxpr_cls: type[Any]
) -> bool:
  """Whether `sub_jaxpr` calls a custom_vjp/custom_jvp function at any depth."""
  for eqn in sub_jaxpr.eqns:
    if eqn.primitive.name in _CUSTOM_DERIVATIVE_PRIMITIVES:
      return True
    if any(
        _has_custom_derivative(inner, closed_cls, jaxpr_cls)
        for inner in _child_jaxprs(eqn, closed_cls, jaxpr_cls)
    ):
      return True
  return False


def _eval_head_logits(
    graphdef: nnx.GraphDef,
    treedef: jax.tree_util.PyTreeDef,
    leaves: Sequence[Any],
    hs: jax.Array,
) -> jax.Array:
  model = cast(
      _LogitsHead, nnx.merge(graphdef, jax.tree.unflatten(treedef, leaves))
  )
  return model.compute_final_logits(hs)


def _eval_head_pullback(
    graphdef: nnx.GraphDef,
    treedef: jax.tree_util.PyTreeDef,
    diff_index: Sequence[int],
    leaves: Sequence[Any],
    hs: jax.Array,
    cot: jax.Array,
) -> tuple[jax.Array, Any]:
  """Pulls the head's logits back through `jax.vjp`, as the backward does.

  Differentiating replaces each custom_vjp/custom_jvp call by its fwd and bwd
  (or jvp) rule, so the traced Jaxpr holds the code the backward runs. Returning
  both `logits` and `pullback(cot)` keeps `logits` live against dead-code
  elimination while using an independent cotangent `cot`.

  Args:
    graphdef: Model graph definition for reconstructing the head module.
    treedef: PyTree structure of the model state leaves.
    diff_index: Indices into `leaves` differentiated via `jax.vjp`.
    leaves: Abstract parameter leaves of the model state.
    hs: Abstract chunked hidden states input.
    cot: Independent abstract logits cotangent matching `logits`.

  Returns:
    Tuple `(logits, grads)` from `jax.vjp` applied at `cot`.
  """

  def head(diff_leaves, hs_):
    merged = list(leaves)
    for i, x in zip(diff_index, diff_leaves):
      merged[i] = x
    return _eval_head_logits(graphdef, treedef, merged, hs_)

  logits, pullback = jax.vjp(head, [leaves[i] for i in diff_index], hs)
  return logits, pullback(cot)


def _analyze_head_pullback(
    graphdef: nnx.GraphDef,
    treedef: jax.tree_util.PyTreeDef,
    abstract_leaves: Sequence[jax.ShapeDtypeStruct],
    hidden_struct: jax.ShapeDtypeStruct,
    cot_struct: jax.ShapeDtypeStruct,
    leaf_uses: list[tuple[set[np.dtype], set[int], bool]],
    mesh_axes: frozenset[str],
    closed_cls: type[Any],
    jaxpr_cls: type[Any],
) -> str | None:
  """Traces the head's pullback, checking mesh ops and unioning `leaf_uses`."""
  diff_index = [
      i
      for i, (dtypes, passthrough, touched) in enumerate(leaf_uses)
      if (dtypes or passthrough or touched)
      and jnp.issubdtype(jnp.dtype(abstract_leaves[i].dtype), jnp.inexact)
  ]
  try:
    pullback_closed = jax.make_jaxpr(
        functools.partial(_eval_head_pullback, graphdef, treedef, diff_index)
    )(list(abstract_leaves), hidden_struct, cot_struct)
  except Exception as e:  # pylint: disable=broad-exception-caught
    return (
        "custom derivative rules whose pullback cannot be traced"
        f" ({type(e).__name__}: {e})"
    )
  pullback_jaxpr = pullback_closed.jaxpr
  if mesh_axes:
    incompatible = _incompatible_head_primitive(
        pullback_jaxpr, mesh_axes, closed_cls, jaxpr_cls
    )
    if incompatible is not None:
      return incompatible
  for i, var in enumerate(pullback_jaxpr.invars[: len(abstract_leaves)]):
    p_dtypes, p_passthrough, p_touched = _trace_var_uses(
        pullback_jaxpr, var, closed_cls, jaxpr_cls
    )
    dtypes, passthrough, touched = leaf_uses[i]
    leaf_uses[i] = (
        dtypes | p_dtypes,
        passthrough | p_passthrough,
        touched or p_touched,
    )
  return None


def _resolve_head_dtypes(
    abstract_leaves: Sequence[jax.ShapeDtypeStruct],
    leaf_uses: Sequence[tuple[set[np.dtype], set[int], bool]],
) -> dict[int, np.dtype]:
  """Maps each used leaf index to its safe gather dtype (narrowing if sound)."""
  out: dict[int, np.dtype] = {}
  for i, (dtypes, passthrough_outs, touched) in enumerate(leaf_uses):
    if not (dtypes or passthrough_outs or touched):
      continue
    own = jnp.dtype(abstract_leaves[i].dtype)
    only_dtype = next(iter(dtypes)) if len(dtypes) == 1 else own
    if (
        not passthrough_outs
        and jnp.issubdtype(only_dtype, jnp.floating)
        and only_dtype.itemsize < own.itemsize
    ):
      out[i] = only_dtype
    else:
      out[i] = own
  return out


def _analyze_head(
    graphdef: nnx.GraphDef,
    treedef: jax.tree_util.PyTreeDef,
    abstract_leaves: Sequence[jax.ShapeDtypeStruct],
    hidden_struct: jax.ShapeDtypeStruct,
    abstract_mesh: jax.sharding.AbstractMesh | None = None,
) -> tuple[dict[int, np.dtype], str | None]:
  """Traces `compute_final_logits` to find head leaves and manual-axis conflicts.

  When `abstract_mesh` is given and `jax.sharding.get_abstract_mesh().empty`
  (legacy `with mesh:` context), tracing runs under
  `jax.sharding.use_abstract_mesh(abstract_mesh)` so constraints gated on
  `get_abstract_mesh().empty` are visible during analysis just as they will be
  inside `jax.shard_map`. When the primal Jaxpr contains `custom_vjp_call` or
  `custom_jvp_call`, also traces the head's pullback via `jax.vjp` so `fwd`,
  `bwd`, and `jvp` rules are checked for incompatible mesh ops and parameter
  dtype reads; if any leaf is narrowed, the pullback is re-traced at the
  narrowed dtypes and all leaves revert to their own dtypes if that trace fails.
  Note: rules registered with `symbolic_zeros=True` may branch on the
  perturbation pattern; this analysis sees the primal and the all-perturbed
  pullback.

  Args:
    graphdef: Model graph definition for reconstructing the head module.
    treedef: PyTree structure of the model state leaves.
    abstract_leaves: Abstract parameter leaves of the model state.
    hidden_struct: Abstract shape/dtype of the chunked hidden states input.
    abstract_mesh: Optional ambient abstract mesh whose axes `jax.shard_map`
      will turn into `Manual` axes (and which is bound during analysis when
      `get_abstract_mesh()` is empty).

  Returns:
    Tuple `(head_dtypes, incompatible_reason)` where `head_dtypes` maps
    `{index into abstract_leaves: gather dtype}` and `incompatible_reason` is
    a human-readable string if the head emits an incompatible mesh op or
    untraceable custom derivative pullback.
  """
  mesh_ctx = (
      jax.sharding.use_abstract_mesh(abstract_mesh)
      if abstract_mesh is not None and jax.sharding.get_abstract_mesh().empty
      else contextlib.nullcontext()
  )
  mesh_axes = (
      frozenset(abstract_mesh.axis_names)
      if abstract_mesh is not None
      else frozenset()
  )
  with mesh_ctx:
    closed = jax.make_jaxpr(
        functools.partial(_eval_head_logits, graphdef, treedef)
    )(list(abstract_leaves), hidden_struct)
    closed_cls = type(closed)
    jaxpr = closed.jaxpr
    jaxpr_cls = type(jaxpr)

    if mesh_axes:
      incompatible = _incompatible_head_primitive(
          jaxpr, mesh_axes, closed_cls, jaxpr_cls
      )
      if incompatible is not None:
        return {}, incompatible

    leaf_uses = [
        _trace_var_uses(jaxpr, var, closed_cls, jaxpr_cls)
        for var in jaxpr.invars[: len(abstract_leaves)]
    ]

    if _has_custom_derivative(jaxpr, closed_cls, jaxpr_cls):
      out_aval = closed.out_avals[0]
      cot_struct = jax.ShapeDtypeStruct(out_aval.shape, out_aval.dtype)
      incompatible = _analyze_head_pullback(
          graphdef,
          treedef,
          abstract_leaves,
          hidden_struct,
          cot_struct,
          leaf_uses,
          mesh_axes,
          closed_cls,
          jaxpr_cls,
      )
      if incompatible is not None:
        return {}, incompatible
      head_dtypes = _resolve_head_dtypes(abstract_leaves, leaf_uses)
      own_dtypes = {i: jnp.dtype(abstract_leaves[i].dtype) for i in head_dtypes}
      if head_dtypes != own_dtypes:
        # The union only saw the rules traced at the parameters' own dtypes.
        # The backward runs them at the gather dtypes, so trace that too; if
        # the rules reject it, gather every parameter in its own dtype instead.
        narrowed_leaves = [
            jax.ShapeDtypeStruct(s.shape, head_dtypes.get(i, s.dtype))
            for i, s in enumerate(abstract_leaves)
        ]
        if (
            _analyze_head_pullback(
                graphdef,
                treedef,
                narrowed_leaves,
                hidden_struct,
                cot_struct,
                list(leaf_uses),
                mesh_axes,
                closed_cls,
                jaxpr_cls,
            )
            is not None
        ):
          head_dtypes = own_dtypes
      return head_dtypes, None

  return _resolve_head_dtypes(abstract_leaves, leaf_uses), None


@dataclasses.dataclass(frozen=True)
class _MeshLayout:
  """Validated multi-device mesh and local token-sharding geometry."""

  mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh
  batch_axes: tuple[str, ...]
  seq_axes: tuple[str, ...]
  gather_axes: tuple[str, ...]
  layout_source: Literal["logical-axis-rules", "mesh-order"]
  num_devices: int
  seq_shards: int
  local_batch: int
  local_len: int
  chunk: int


@dataclasses.dataclass(frozen=True)
class _ShardedHeadPlan:
  """Static sharding, head-parameter, and chunking plan for one trace."""

  layout: _MeshLayout
  temperature: float
  return_entropy: bool
  graphdef: nnx.GraphDef
  treedef: jax.tree_util.PyTreeDef
  unused_placeholders: tuple[_UnusedLeafPlaceholder, ...]
  head_index: tuple[int, ...]
  gather_dims: tuple[int, ...]
  gather_dtypes: tuple[np.dtype, ...]
  param_dtypes: tuple[np.dtype, ...]
  grad_shard_shapes: tuple[tuple[int, ...], ...]

  @property
  def num_out(self) -> int:
    return 2 if self.return_entropy else 1

  @property
  def is_temp_scaled(self) -> bool:
    return self.temperature != 0.0 and self.temperature != 1.0

  def scale_logits(self, x: jax.Array) -> jax.Array:
    """Divides logits (or their cotangent) by temperature when scaling."""
    return x / self.temperature if self.is_temp_scaled else x

  def compute_raw_logits(
      self, full_params: Sequence[jax.Array], hs: jax.Array
  ) -> jax.Array:
    """Rebuilds the model with head leaves populated and runs the head."""
    values: list[Any] = list(self.unused_placeholders)
    for i, x in zip(self.head_index, full_params):
      values[i] = x
    model = cast(
        _LogitsHead,
        nnx.merge(self.graphdef, jax.tree.unflatten(self.treedef, values)),
    )
    return model.compute_final_logits(hs)

  def chunk_logits(
      self, full_params: Sequence[jax.Array], hs: jax.Array
  ) -> jax.Array:
    """Computes temperature-scaled float32 logits for a chunk."""
    return self.scale_logits(
        self.compute_raw_logits(full_params, hs).astype(jnp.float32)
    )


def _resolve_mesh_layout(
    hidden_states: jax.Array,
    input_tokens: jax.Array,
    chunk_size: int,
) -> _MeshLayout | None:
  """Resolves active multi-device mesh and token partition, or returns None."""
  mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh = (
      jax.sharding.get_abstract_mesh()
  )
  if mesh.empty:
    # TODO(tunix-dev): Drop legacy thread_resources fallback once RLCluster and
    # TrainerWorker migrate from `with mesh:` to `jax.set_mesh(mesh)`.
    mesh = pxla.thread_resources.env.physical_mesh
  if mesh.empty:
    logging.debug(
        "[logps-head] using compute_chunked_logps: no mesh in context"
        " (jax.set_mesh or with mesh)"
    )
    return None
  gather_axes = tuple(a for a in mesh.axis_names if mesh.shape[a] > 1)
  if not gather_axes:
    logging.debug(
        "[logps-head] using compute_chunked_logps: single-device mesh %s",
        mesh.shape,
    )
    return None
  if any(t != jax.sharding.AxisType.Auto for t in mesh.axis_types):
    logging.info(
        "[logps-head] using compute_chunked_logps: mesh has non-Auto axes %s",
        mesh.axis_types,
    )
    return None
  if (
      hidden_states.ndim != 3
      or input_tokens.ndim != 2
      or hidden_states.shape[:2] != input_tokens.shape
      or hidden_states.shape[0] == 0
      or hidden_states.shape[1] == 0
  ):
    logging.info(
        "[logps-head] using compute_chunked_logps: incompatible shapes"
        " hidden_states=%s input_tokens=%s",
        hidden_states.shape,
        input_tokens.shape,
    )
    return None

  batch, seq_len, _ = hidden_states.shape
  partition = _token_partition(mesh, batch, seq_len)
  if partition is None:
    logging.info(
        "[logps-head] using compute_chunked_logps: no token layout for %dx%d"
        " on %s",
        batch,
        seq_len,
        mesh.shape,
    )
    return None
  batch_axes, seq_axes, layout_source = partition
  # `jax.lax.ppermute` numbers sequence shards in mesh order, so list `seq_axes`
  # in mesh order too (out-of-order rules reshard on entry instead of shifting
  # across the wrong shards).
  seq_axes = tuple(a for a in mesh.axis_names if a in seq_axes)
  num_devices = math.prod(mesh.shape[a] for a in gather_axes)
  seq_shards = math.prod(mesh.shape[a] for a in seq_axes)
  local_batch = batch // math.prod(mesh.shape[a] for a in batch_axes)
  local_len = seq_len // seq_shards
  return _MeshLayout(
      mesh=mesh,
      batch_axes=batch_axes,
      seq_axes=seq_axes,
      gather_axes=gather_axes,
      layout_source=layout_source,
      num_devices=num_devices,
      seq_shards=seq_shards,
      local_batch=local_batch,
      local_len=local_len,
      chunk=min(chunk_size, local_len),
  )


def _plan_head_parameters(
    model: nnx.Module,
    layout: _MeshLayout,
    hidden_struct: jax.ShapeDtypeStruct,
    temperature: float,
    return_entropy: bool,
) -> tuple[_ShardedHeadPlan, list[jax.Array]] | None:
  """Discovers divisible head parameters and constructs `_ShardedHeadPlan`."""
  graphdef, state = nnx.split(model)
  leaves, treedef = jax.tree.flatten(state)
  abstract = tuple(
      jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in leaves
  )
  head, incompatible = _analyze_head(
      graphdef,
      treedef,
      abstract,
      hidden_struct,
      abstract_mesh=layout.mesh.abstract_mesh,
  )
  if incompatible is not None:
    logging.info(
        "[logps-head] using compute_chunked_logps: compute_final_logits uses"
        " %s",
        incompatible,
    )
    return None
  if not head:
    logging.info(
        "[logps-head] using compute_chunked_logps: compute_final_logits reads"
        " no model state"
    )
    return None

  head_index = tuple(sorted(head))
  params = [leaves[i] for i in head_index]
  shapes = [abstract[i].shape for i in head_index]
  param_dtypes = tuple(abstract[i].dtype for i in head_index)
  gather_dtypes = tuple(head[i] for i in head_index)
  gather_dims: list[int] = []
  for shape in shapes:
    dim = next(
        (d for d, n in enumerate(shape) if n % layout.num_devices == 0), None
    )
    if dim is None:
      logging.info(
          "[logps-head] using compute_chunked_logps: head parameter %s not"
          " divisible by %d",
          shape,
          layout.num_devices,
      )
      return None
    gather_dims.append(dim)

  grad_shard_shapes = tuple(
      tuple(
          n // layout.num_devices if k == d else n for k, n in enumerate(shape)
      )
      for shape, d in zip(shapes, gather_dims)
  )
  placeholders = tuple(
      _UnusedLeafPlaceholder(s.shape, s.dtype) for s in abstract
  )
  plan = _ShardedHeadPlan(
      layout=layout,
      temperature=temperature,
      return_entropy=return_entropy,
      graphdef=graphdef,
      treedef=treedef,
      unused_placeholders=placeholders,
      head_index=head_index,
      gather_dims=tuple(gather_dims),
      gather_dtypes=gather_dtypes,
      param_dtypes=param_dtypes,
      grad_shard_shapes=grad_shard_shapes,
  )
  return plan, params


def _gather_params(
    plan: _ShardedHeadPlan, ps: Sequence[jax.Array]
) -> list[jax.Array]:
  return [
      jax.lax.all_gather(
          p.astype(dt), plan.layout.gather_axes, axis=dim, tiled=True
      )
      for p, dim, dt in zip(ps, plan.gather_dims, plan.gather_dtypes)
  ]


def _neighbour_shift(
    x: jax.Array, seq_axes: tuple[str, ...], seq_shards: int, step: int
) -> jax.Array:
  """Returns `x` from the sequence shard `step` places later; zeros past end."""
  if seq_shards == 1:
    return jnp.zeros_like(x)
  perm = [
      (i, i - step) for i in range(seq_shards) if 0 <= i - step < seq_shards
  ]
  return jax.lax.ppermute(x, seq_axes, perm)


def _scan_forward_step(
    plan: _ShardedHeadPlan,
    full: Sequence[jax.Array],
    h: jax.Array,
    t: jax.Array,
    with_stats: bool,
    bufs: tuple[jax.Array, ...],
    i: jax.Array,
) -> tuple[tuple[jax.Array, ...], None]:
  """Executes one chunk step of the fused forward scan."""
  chunk = plan.layout.chunk
  start = i * chunk
  hs = jax.lax.dynamic_slice_in_dim(h, start, chunk, axis=1)
  ids = jax.lax.dynamic_slice_in_dim(t, start, chunk, axis=1)
  logps, entropy, m, s = _head_logps_stats(
      plan.chunk_logits(full, hs), ids, plan.return_entropy
  )
  if plan.return_entropy:
    assert entropy is not None
    outs: tuple[jax.Array, ...] = (logps, entropy)
  else:
    outs = (logps,)
  if with_stats:
    outs = outs + (m, s)
  updated = tuple(
      jax.lax.dynamic_update_slice_in_dim(b, o, start, axis=1)
      for b, o in zip(bufs, outs)
  )
  return updated, None


def _scan_forward(
    plan: _ShardedHeadPlan,
    full: Sequence[jax.Array],
    h: jax.Array,
    t: jax.Array,
    *,
    with_stats: bool = False,
) -> tuple[jax.Array, ...]:
  """Runs the chunked fused forward scan over local sequence positions."""
  stat_shape = t.shape[:2]
  buf_shapes: list[tuple[int, ...]] = [t.shape]
  if plan.return_entropy:
    buf_shapes.append(stat_shape)
  if with_stats:
    buf_shapes.extend((stat_shape, stat_shape))
  bufs = tuple(jnp.zeros(shape, jnp.float32) for shape in buf_shapes)
  step_fn = functools.partial(_scan_forward_step, plan, full, h, t, with_stats)
  bufs, _ = jax.lax.scan(
      step_fn, bufs, jnp.arange(h.shape[1] // plan.layout.chunk)
  )
  return bufs


def _eval_with_active_params(
    fn: Callable[[list[jax.Array], jax.Array], Any],
    full: Sequence[jax.Array],
    active_idx: Sequence[int],
    active_vals: Sequence[jax.Array],
    hs: jax.Array,
) -> Any:
  merged = list(full)
  for idx, val in zip(active_idx, active_vals):
    merged[idx] = val
  return fn(merged, hs)


def _vjp_chunk(
    fn: Callable[[list[jax.Array], jax.Array], Any],
    full: Sequence[jax.Array],
    hs: jax.Array,
    h_perturbed: bool,
    active_idx: Sequence[int],
) -> tuple[Any, Callable[[Any], Any]]:
  """Builds a `jax.vjp` of `fn(full, hs)` only w.r.t. perturbed inputs."""
  active_primals = [full[i] for i in active_idx]
  if h_perturbed and active_idx:
    return jax.vjp(
        functools.partial(_eval_with_active_params, fn, full, active_idx),
        active_primals,
        hs,
    )
  if active_idx:
    return jax.vjp(
        functools.partial(
            _eval_with_active_params, fn, full, active_idx, hs=hs
        ),
        active_primals,
    )
  return jax.vjp(functools.partial(fn, list(full)), hs)


def _call_chunk_vjp(
    vjp: Callable[[Any], Any],
    cot: Any,
    h_perturbed: bool,
    active_idx: Sequence[int],
) -> tuple[Sequence[jax.Array], jax.Array | None]:
  """Invokes a `_vjp_chunk` backward callable and unpacks `(d_active, d_hs)`."""
  if h_perturbed and active_idx:
    return vjp(cot)
  if active_idx:
    return vjp(cot)[0], None
  return (), vjp(cot)[0]


def _autodiff_chunk_bwd(
    plan: _ShardedHeadPlan,
    full: Sequence[jax.Array],
    h: jax.Array,
    t: jax.Array,
    cts: tuple[Any, ...],
    use_logps: bool,
    use_entropy: bool,
    h_perturbed: bool,
    active_idx: Sequence[int],
    start: jax.Array,
) -> tuple[Sequence[jax.Array], jax.Array | None]:
  """Computes one backward chunk via autodiff when entropy is differentiated."""
  chunk = plan.layout.chunk
  hs = jax.lax.dynamic_slice_in_dim(h, start, chunk, axis=1)
  ids = jax.lax.dynamic_slice_in_dim(t, start, chunk, axis=1)
  cot = []
  if use_logps:
    cot.append(jax.lax.dynamic_slice_in_dim(cts[0], start, chunk, axis=1))
  if use_entropy:
    cot.append(jax.lax.dynamic_slice_in_dim(cts[1], start, chunk, axis=1))

  def outputs_fn(full_, hs_):
    logps, entropy, _, _ = _head_logps_stats(
        plan.chunk_logits(full_, hs_), ids, use_entropy
    )
    outs: list[jax.Array] = []
    if use_logps:
      outs.append(logps)
    if use_entropy:
      assert entropy is not None
      outs.append(entropy)
    return tuple(outs)

  _, vjp = _vjp_chunk(outputs_fn, full, hs, h_perturbed, active_idx)
  return _call_chunk_vjp(vjp, tuple(cot), h_perturbed, active_idx)


def _run_bwd_scan(
    plan: _ShardedHeadPlan,
    h: jax.Array,
    h_perturbed: bool,
    active_idx: Sequence[int],
    chunk_bwd: Callable[
        [jax.Array], tuple[Sequence[jax.Array], jax.Array | None]
    ],
) -> tuple[jax.Array | None, ...]:
  """Scans chunk backward steps with per-chunk float32 grad reduce-scatter."""
  chunk = plan.layout.chunk
  active_dims = tuple(plan.gather_dims[i] for i in active_idx)
  active_shard_shapes = tuple(plan.grad_shard_shapes[i] for i in active_idx)

  def step(carry, i):
    acc, dh = carry
    start = i * chunk
    d_active, d_hs = chunk_bwd(start)
    if active_dims:
      # The barrier prevents XLA's while-loop all-reduce code motion from
      # hoisting reduce-scatter out of the loop, which would re-introduce a
      # full-size float32 accumulator (and can trigger a RET_CHECK on TPU).
      acc = tuple(
          a
          + jax.lax.optimization_barrier(
              jax.lax.psum_scatter(
                  g.astype(jnp.float32),
                  plan.layout.gather_axes,
                  scatter_dimension=d,
                  tiled=True,
              )
          )
          for a, g, d in zip(acc, d_active, active_dims)
      )
    if h_perturbed:
      assert dh is not None and d_hs is not None
      dh = jax.lax.dynamic_update_slice_in_dim(
          dh, d_hs.astype(dh.dtype), start, axis=1
      )
    return (acc, dh), None

  acc_init = tuple(jnp.zeros(s, jnp.float32) for s in active_shard_shapes)
  dh_init = jnp.zeros_like(h) if h_perturbed else None
  (acc, dh), _ = jax.lax.scan(
      step, (acc_init, dh_init), jnp.arange(h.shape[1] // chunk)
  )
  d_params: list[jax.Array | None] = [None] * len(plan.head_index)
  for idx, a in zip(active_idx, acc):
    d_params[idx] = a.astype(plan.param_dtypes[idx])
  return (dh, None, *d_params)


def _zero_bwd_grads(
    plan: _ShardedHeadPlan,
    h_val: jax.Array,
    h_perturbed: bool,
    ps_perturbed: tuple[bool, ...],
) -> tuple[jax.Array | None, ...]:
  """Returns zero gradients matching each perturbed input's sharded shape."""
  dh_zero = jnp.zeros_like(h_val) if h_perturbed else None
  d_params = [
      jnp.zeros(s, dt) if (pf and jnp.issubdtype(dt, jnp.inexact)) else None
      for s, dt, pf in zip(
          plan.grad_shard_shapes, plan.param_dtypes, ps_perturbed
      )
  ]
  return (dh_zero, None, *d_params)


def _head_local_fwd(
    plan: _ShardedHeadPlan, h: Any, t: Any, *ps: Any
) -> tuple[tuple[jax.Array, ...], tuple[Any, ...]]:
  """Forward pass for custom_vjp: gathers head params once and saves stats."""
  # With symbolic_zeros=True inputs arrive as CustomVJPPrimal wrappers. Encode
  # static `.perturbed` flags as zero-leaf pytree tags (`None` = perturbed,
  # `()` = unperturbed) so backward skips frozen head leaves.
  perturbed_flags = (
      None if h.perturbed else (),
      tuple(None if p.perturbed else () for p in ps),
  )
  h_val, t_val = h.value, t.value
  full = _gather_params(plan, [p.value for p in ps])
  bufs = _scan_forward(plan, full, h_val, t_val, with_stats=True)
  return bufs[: plan.num_out], (
      h_val,
      t_val,
      tuple(full),
      perturbed_flags,
      bufs[plan.num_out :],
  )


def _head_local_bwd(
    plan: _ShardedHeadPlan, res: tuple[Any, ...], cts: tuple[Any, ...]
) -> tuple[jax.Array | None, ...]:
  """Backward pass for custom_vjp: fused logps cotangent or entropy autodiff."""
  h_val, t_val, full, perturbed_flags, stats = res
  h_flag, p_flags = perturbed_flags
  h_perturbed = h_flag is None
  ps_perturbed = tuple(f is None for f in p_flags)
  active_idx = tuple(
      i
      for i, pf in enumerate(ps_perturbed)
      if pf and jnp.issubdtype(plan.param_dtypes[i], jnp.inexact)
  )
  if not h_perturbed and not active_idx:
    return (None, None, *([None] * len(plan.head_index)))

  use_logps = not isinstance(cts[0], SymbolicZero)
  use_entropy = plan.return_entropy and not isinstance(cts[1], SymbolicZero)
  if not (use_logps or use_entropy):
    return _zero_bwd_grads(plan, h_val, h_perturbed, ps_perturbed)

  if use_logps and not use_entropy:
    m_all, s_all = stats
    d_logps = cts[0]
    chunk = plan.layout.chunk

    def fused_chunk_bwd(start):
      hs = jax.lax.dynamic_slice_in_dim(h_val, start, chunk, axis=1)
      ids = jax.lax.dynamic_slice_in_dim(t_val, start, chunk, axis=1)
      g = jax.lax.dynamic_slice_in_dim(d_logps, start, chunk, axis=1)
      m = jax.lax.dynamic_slice_in_dim(m_all, start, chunk, axis=1)
      s = jax.lax.dynamic_slice_in_dim(s_all, start, chunk, axis=1)
      raw, vjp = _vjp_chunk(
          plan.compute_raw_logits, full, hs, h_perturbed, active_idx
      )
      logits = plan.scale_logits(raw.astype(jnp.float32))
      d_logits = plan.scale_logits(_head_logps_cotangent(logits, ids, g, m, s))
      # Do not place an `optimization_barrier` on `d_logits`: on TPU (H=4096,
      # V=248320, bf16 table, chunk=1024), omitting the barrier still cuts temp
      # HBM by 1.89 GiB vs autodiff (6.65 GiB vs 8.54 GiB), whereas a barrier
      # lets XLA:TPU `Bfloat16Propagation` demote the materialized cotangent to
      # bf16, increasing bf16 gradient error vs an f32 reference by 1.5-2x.
      return _call_chunk_vjp(
          vjp, d_logits.astype(raw.dtype), h_perturbed, active_idx
      )

    return _run_bwd_scan(plan, h_val, h_perturbed, active_idx, fused_chunk_bwd)

  chunk_bwd = functools.partial(
      _autodiff_chunk_bwd,
      plan,
      full,
      h_val,
      t_val,
      cts,
      use_logps,
      use_entropy,
      h_perturbed,
      active_idx,
  )
  return _run_bwd_scan(plan, h_val, h_perturbed, active_idx, chunk_bwd)


def _local_shard_head(
    plan: _ShardedHeadPlan,
    head_local: Any,
    h: jax.Array,
    tok: jax.Array,
    *ps: jax.Array,
) -> tuple[jax.Array, ...]:
  """Per-shard body inside `jax.shard_map` with explicit ppermute shifts."""
  seq_axes = plan.layout.seq_axes
  seq_shards = plan.layout.seq_shards
  # Position t predicts token t + 1; a shard's last position predicts the next
  # shard's first token. The sequence's last position has no next token: its
  # target is id 0 and its score is dropped by the output shift below.
  t = jnp.concatenate(
      [tok[:, 1:], _neighbour_shift(tok[:, :1], seq_axes, seq_shards, 1)],
      axis=1,
  )
  pad = -h.shape[1] % plan.layout.chunk
  if pad:
    h = jnp.pad(h, ((0, 0), (0, pad), (0, 0)))
    t = jnp.pad(t, ((0, 0), (0, pad)) + ((0, 0),) * (t.ndim - 2))
  outs = [o[:, : o.shape[1] - pad] for o in head_local(h, t, *ps)]
  # Index j holds token j's log-prob (scored at position j - 1); index 0 is 0.
  return tuple(
      jnp.concatenate(
          [_neighbour_shift(o[:, -1:], seq_axes, seq_shards, -1), o[:, :-1]],
          axis=1,
      )
      for o in outs
  )


def maybe_compute_sharded_chunked_logps(
    model: nnx.Module,
    hidden_states: jax.Array,
    input_tokens: jax.Array,
    temperature: float,
    chunk_size: int | numbers.Integral,
    return_entropy: bool,
    topk_token_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None] | None:
  """Runs the sharded, fused chunked log-prob head for packed rows if eligible.

  Returns `None` (so the caller naturally falls back to `compute_chunked_logps`)
  when no multi-device Auto-axis mesh is active, no token partition exists for
  the batch/sequence shape, `compute_final_logits` (or any custom `fwd`/`bwd`/
  `jvp` rule it calls) reads no model state, fails to trace its pullback, or
  uses sharding constraints, `reshard`, explicit nested `jit`/`pjit` shardings,
  nested `shard_map`/`xmap`, or collectives over any mesh axis (including
  size-1 axes, since `shard_map` makes all mesh axes Manual), a head parameter
  has no dimension divisible by the device count, or execution is eager
  (non-traced, e.g. under `jax.disable_jit()`).

  Args:
    model: The merged model; must expose `compute_final_logits`.
    hidden_states: `[B, T, H]` model hidden states for every position.
    input_tokens: `[B, T]` token ids; position `t` is scored from `t - 1`.
    temperature: Sampling temperature the logits are divided by (0 or 1: none).
    chunk_size: Sequence positions per scan step on each device, capped at the
      device's local sequence length.
    return_entropy: Whether to also return the per-token entropy.
    topk_token_ids: Optional `[B, T, K]` token ids scored alongside
      `input_tokens`. When provided, returned log-probs have shape
      `[B, T, 1 + K]` with `input_tokens` in column 0.

  Returns:
    `None`, or `(per_token_logps, entropy)` for packed rows: per-token
    log-probs `[B, T]` whose index `j` scores `input_tokens[:, j]` from
    `hidden_states[:, j - 1]` (index 0 is 0), plus entropy `[B, T]` if
    `return_entropy` (or `None` otherwise).
  """
  if isinstance(chunk_size, bool) or not isinstance(
      chunk_size, numbers.Integral
  ):
    raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}.")
  chunk_size_int = int(chunk_size)
  if chunk_size_int <= 0:
    raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}.")

  if topk_token_ids is not None and (
      topk_token_ids.ndim != 3
      or topk_token_ids.shape[:2] != input_tokens.shape
  ):
    raise ValueError(
        f"topk_token_ids must have shape {(*input_tokens.shape, 'K')}, got"
        f" {topk_token_ids.shape}."
    )
  layout = _resolve_mesh_layout(hidden_states, input_tokens, chunk_size_int)
  if layout is None:
    return None
  # Trace with the global chunk shape `(B, chunk_size, H)` that
  # `compute_chunked_logps` passes so shape-dependent sharding checks inside the
  # head trace cleanly during analysis rather than raising before fallback.
  analysis_hidden = jax.ShapeDtypeStruct(
      (hidden_states.shape[0], chunk_size_int, hidden_states.shape[-1]),
      hidden_states.dtype,
  )
  built = _plan_head_parameters(
      model,
      layout,
      analysis_hidden,
      temperature,
      return_entropy,
  )
  if built is None:
    return None
  if not isinstance(hidden_states, jax.core.Tracer):
    logging.debug(
        "[logps-head] using compute_chunked_logps: eager (non-traced) execution"
    )
    return None
  plan, params = built
  logging.info(
      "[logps-head] sharded fused head: tokens batch=%s seq=%s (%s), %dx%d"
      " local tokens in %d steps of %d; gathers %s over %s; per-chunk float32"
      " grad reduce-scatter into shards %s",
      layout.batch_axes,
      layout.seq_axes,
      layout.layout_source,
      layout.local_batch,
      layout.local_len,
      -(-layout.local_len // layout.chunk),  # ceil(local_len / chunk)
      layout.chunk,
      [
          (plan.unused_placeholders[i].shape, str(d))
          for i, d in zip(plan.head_index, plan.gather_dtypes)
      ],
      layout.gather_axes,
      list(plan.grad_shard_shapes),
  )

  @jax.custom_vjp
  def head_local(h, t, *ps):
    return _scan_forward(plan, _gather_params(plan, ps), h, t)

  head_local.defvjp(
      functools.partial(_head_local_fwd, plan),
      functools.partial(_head_local_bwd, plan),
      symbolic_zeros=True,
  )

  P = jax.sharding.PartitionSpec  # pylint: disable=invalid-name
  token_spec = P(layout.batch_axes or None, layout.seq_axes or None)
  if topk_token_ids is not None:
    targets = jnp.concatenate(
        [input_tokens[..., None], topk_token_ids], axis=-1
    )
    target_spec = P(layout.batch_axes or None, layout.seq_axes or None, None)
  else:
    targets = input_tokens
    target_spec = token_spec
  in_specs = (
      P(layout.batch_axes or None, layout.seq_axes or None, None),
      target_spec,
      *[
          P(*[layout.gather_axes if k == d else None for k in range(len(s))])
          for s, d in zip(plan.grad_shard_shapes, plan.gather_dims)
      ],
  )
  out_specs = (target_spec, token_spec) if return_entropy else (target_spec,)
  # Zero non-finite hidden states, as compute_chunked_logps does.
  hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0.0)
  outs = jax.shard_map(
      functools.partial(_local_shard_head, plan, head_local),
      mesh=layout.mesh,
      in_specs=in_specs,
      out_specs=out_specs,
      # The scan carries start as jnp.zeros (uniform across devices), while each
      # chunk's outputs vary by device, so check_vma=True rejects the carry.
      # Unchecked is still exact because every nontrivial mesh axis appears in
      # every in_spec and out_spec.
      check_vma=False,
  )(hidden_states, targets, *params)
  return outs[0], (outs[1] if return_entropy else None)
