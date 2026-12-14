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
"""``canonicalize_fn``: runs a JAX function with its order-sensitive ops canonical.

Zero-TIM (zero training-inference mismatch) needs the trainer and the sampler,
two different programs, to round each token's log-prob alike.  XLA keeps the
rounding of elementwise ops (under ``--xla_allow_excess_precision=false``) but
picks per program how to reduce: in which order a contraction or a sum adds
its terms, across chips and within one, and whether a division becomes a
multiplication by a rounded reciprocal.

``canonicalize_fn(fn)`` walks ``for eqn in jaxpr.eqns`` in order, rebinding
every equation unless a rule in ``rules.RULES`` replaces it with its canonical
counterpart (``canon_dot_general``, ``canon_sum``, ``canon_div``, or recursive
canonicalization for higher-order ops).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import functools
import inspect
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
from jax.experimental import xla_metadata
from tunix.experimental.zero_tim_hijax import rules
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import sharding_utils


# ==============================================================================
# 1. Core 1-to-1 jaxpr evaluator (`_eval_eqn`, `_eval_jaxpr`)
# ==============================================================================


# Floating-point primitives whose result depends on an order or tiling XLA
# picks per program, and which have no canonical rule. Evaluating one as is
# would silently break bitwise parity, so `_eval_eqn` raises instead.
_ORDER_SENSITIVE = frozenset({
    'conv_general_dilated',
    'cumlogsumexp',
    'cumprod',
    'psum',
    'reduce_prod',
    'reduce_scatter',
    'reduce_scatter_start',
    'reduce_window',
    'reduce_window_sum',
    'scatter-add',
    'scatter-mul',
    'scatter_add',
    'scatter_mul',
    'unreduced_reduce_scatter',
})

# Opaque kernel primitives whose `jaxpr` param is device IR (e.g. Pallas
# Mosaic) rather than JAX HLO to be recursively canonicalized, and scatter
# primitives whose `update_jaxpr` is a fixed scalar combiner (order-sensitive
# float scatters are still rejected below via `_ORDER_SENSITIVE`).
_OPAQUE_SUBJAXPR_PRIMITIVES = frozenset({
    'core_map',
    'pallas_call',
    'scatter',
    'scatter-add',
    'scatter-max',
    'scatter-min',
    'scatter-mul',
})


def _has_subjaxpr(val: Any) -> bool:
  if hasattr(val, 'eqns') or hasattr(val, 'jaxpr'):
    return True
  if isinstance(val, (tuple, list)):
    return any(_has_subjaxpr(v) for v in val)
  return False


def _check_canonical(eqn: common.JaxprEqn) -> None:
  """Raises if ``eqn`` is an order-sensitive or unhandled higher-order op."""
  if eqn.primitive.name not in _OPAQUE_SUBJAXPR_PRIMITIVES and any(
      _has_subjaxpr(v) for v in eqn.params.values()
  ):
    raise NotImplementedError(
        f'Uncanonicalized higher-order op {eqn.primitive.name!r} carries a'
        ' sub-jaxpr and is not supported under Zero-TIM. Add a canonical rule'
        ' in `rules.py`.'
    )

  if eqn.primitive.name not in _ORDER_SENSITIVE:
    return

  inexact_dtypes = [
      getattr(v.aval, 'dtype', None)
      for v in eqn.outvars
      if jnp.issubdtype(getattr(v.aval, 'dtype', jnp.int32), jnp.inexact)
  ]
  if inexact_dtypes:
    raise NotImplementedError(
        f'Uncanonicalized order-sensitive op {eqn.primitive.name!r}'
        f' (out dtypes={inexact_dtypes}) is not supported under Zero-TIM'
        ' because XLA may choose different reduction orders between training'
        ' and inference. Add a canonical rule in `rules.py`.'
    )


def _eval_eqn(
    eqn: common.JaxprEqn,
    env: dict[common.Atom, common.TrackedVal],
) -> Sequence[common.TrackedVal]:
  """Evaluates ``eqn`` with ``env``, dispatching via ``rules.RULES``."""
  if eqn.primitive.name in rules.RULES:
    return rules.RULES[eqn.primitive.name](
        eqn.invars, eqn.outvars, env, eqn.params, _build_canonical_jaxpr
    )
  _check_canonical(eqn)

  invals = [env[v].val for v in eqn.invars]
  ans = eqn.primitive.bind(
      *invals, **eqn.primitive.get_bind_params(eqn.params)
  )
  if not eqn.primitive.multiple_results:
    ans = [ans]
  # Propagate trace-time spec through same-shape elementwise ops (e.g. `sub`,
  # `exp` in `log_softmax`) so downstream `canon_sum` keeps vocab TP sharding.
  # TODO(yatlas): Remove once `custom_partitioning` is supported on OSS libtpu.
  if len(ans) == 1:
    out_shape = getattr(ans[0], 'shape', None)
    for v in eqn.invars:
      tv = env[v]
      if tv.spec is not None and getattr(tv.val, 'shape', None) == out_shape:
        return [common.TrackedVal(ans[0], spec=tv.spec)]
  return [common.TrackedVal(val) for val in ans]


def _eval_jaxpr(
    jaxpr: common.Jaxpr,
    env: dict[common.Atom, common.TrackedVal],
) -> list[Any]:
  """Evaluates ``jaxpr`` 1-to-1, replacing order-sensitive ops via ``rules.RULES``."""
  for eqn in jaxpr.eqns:
    local_env = common.Env(
        (v, env[v]) for v in eqn.invars if isinstance(v, common.Var)
    )

    out_vals = _eval_eqn(eqn, local_env)
    for out_var, out_val in zip(eqn.outvars, out_vals):
      env[out_var] = out_val

  return [
      env[v].val if isinstance(v, common.Var) else v.val
      for v in jaxpr.outvars
  ]


def _build_canonical_jaxpr(
    jaxpr: common.Jaxpr,
    consts: Sequence[Any] = (),
    in_specs: Sequence[tuple[Any, ...] | None] | None = None,
) -> common.Jaxpr:
  """Builds a canonical ``ClosedJaxpr`` for ``jaxpr`` with ``consts``."""
  # TODO(yatlas): Remove `in_specs` once `jax.experimental.custom_partitioning`
  # is supported on OSS `libtpu`.
  specs = (
      tuple(in_specs)
      if in_specs is not None
      else (None,) * len(jaxpr.invars)
  )

  def traced(*args):
    local_env: dict[common.Atom, common.TrackedVal] = {
        var: common.TrackedVal(arg, spec=spec)
        for var, arg, spec in zip(jaxpr.invars, args, specs)
    }
    for const_var, const_val in zip(jaxpr.constvars, consts):
      local_env[const_var] = common.TrackedVal(
          const_val, spec=sharding_utils.spec_from_val(const_val)
      )
    return _eval_jaxpr(jaxpr, local_env)

  arg_avals = [v.aval for v in jaxpr.invars]
  return jax.make_jaxpr(traced)(*arg_avals)


def canonicalize_fn(
    fn: Callable[..., Any] | None = None,
    is_zero_tim: bool = False,
) -> Callable[..., Any]:
  """Decorator that runs ``fn`` with its order-sensitive ops canonical."""
  if fn is None:
    return functools.partial(canonicalize_fn, is_zero_tim=is_zero_tim)

  sig = inspect.signature(fn)

  @functools.wraps(fn)
  def wrapped(*args, **kwargs):
    bound = sig.bind_partial(*args, **kwargs)
    enabled = bound.arguments.get('is_zero_tim', is_zero_tim)
    if not enabled:
      return fn(*args, **kwargs)
    if jax.default_backend() != 'tpu':
      raise ValueError('Zero-TIM is only supported on TPU backends.')

    graphdef, state = nnx.split((args, kwargs))
    flat_args, tree_def = jax.tree.flatten(state)

    # Extract per-leaf PartitionSpecs from both concrete/aval shardings and
    # `nnx.Variable` metadata (`out_sharding` / `sharding`), which survives
    # inside `@jax.jit` in `AxisType.Auto` mode where tracer avals are
    # unconstrained.
    # TODO(yatlas): Remove once `jax.experimental.custom_partitioning` is
    # supported on OSS `libtpu`.
    in_specs: list[tuple[Any, ...] | None] = []
    for leaf in jax.tree.leaves(
        state, is_leaf=lambda x: isinstance(x, nnx.Variable)
    ):
      if isinstance(leaf, nnx.Variable):
        meta = leaf.get_metadata() if hasattr(leaf, 'get_metadata') else {}
        var_spec = meta.get('out_sharding') or meta.get('sharding')
        sub_leaves = jax.tree.leaves(leaf)
        for sub in sub_leaves:
          ndim = getattr(sub, 'ndim', 0)
          in_specs.append(
              sharding_utils.spec_from_val(sub)
              or sharding_utils.normalize_spec(var_spec, ndim)
          )
      else:
        in_specs.append(sharding_utils.spec_from_val(leaf))

    out_trees = []

    def flat_fun(*f_args):
      # Restore NNX modules and variables from flat args.
      restored_state = jax.tree.unflatten(tree_def, f_args)
      merged_args, merged_kwargs = nnx.merge(graphdef, restored_state)

      res = fn(*merged_args, **merged_kwargs)

      flat_res, out_tree = jax.tree.flatten(res)
      out_trees.append(out_tree)
      return flat_res

    jaxpr = jax.make_jaxpr(flat_fun)(*flat_args)

    with contextlib.ExitStack() as stack:
      # Note: `set_xla_metadata(allow_excess_precision=False)` is respected by
      # TPU LLO lowering, but XLA's earlier HLO `FloatNormalization` pass only
      # checks module-level `debug_options().xla_allow_excess_precision()`.
      # TODO(yatlas): Pass `compiler_options={'xla_allow_excess_precision':
      # False}` on the outer `jax.jit` (or explicitly promote bf16
      # nonlinearities in `rules.py`) for models that run bf16 nonlinearities.
      stack.enter_context(
          xla_metadata.set_xla_metadata(allow_excess_precision=False)
      )

      if common.active_mesh().empty:
        arg_avals = [
            jax.typeof(a)
            for a in flat_args
            if hasattr(a, 'sharding') or hasattr(a, 'aval')
        ]

        jaxpr_mesh = common.active_mesh(*arg_avals, jaxpr=jaxpr.jaxpr)
        if not jaxpr_mesh.empty:
          if isinstance(jaxpr_mesh, jax.sharding.Mesh):
            stack.enter_context(jax.set_mesh(jaxpr_mesh))
          else:
            stack.enter_context(jax.sharding.use_abstract_mesh(jaxpr_mesh))

      canon_jaxpr = _build_canonical_jaxpr(
          jaxpr.jaxpr, jaxpr.consts, in_specs=in_specs
      )

      outs = jax.core.eval_jaxpr(
          canon_jaxpr.jaxpr,
          canon_jaxpr.consts,
          *flat_args,
      )
    return jax.tree.unflatten(out_trees[0], outs)

  return wrapped
