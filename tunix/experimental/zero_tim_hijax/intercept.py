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
import typing
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
from jax.experimental import xla_metadata
from tunix.experimental.zero_tim_hijax import rules
from tunix.experimental.zero_tim_hijax.utils import common

# The jaxpr types: `jax.core.Atom` is `Var | Literal`, a jaxpr's operands.
# (`jax.extend.core`, which names them, is not visible to tunix.)
Var, Literal = typing.get_args(jax.core.Atom)
Atom = Any  # Var | Literal
Jaxpr = Any  # jax.extend.core.Jaxpr
JaxprEqn = Any  # jax.extend.core.JaxprEqn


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
    'reduce_window',
    'reduce_window_sum',
    'scatter-add',
    'scatter-mul',
    'scatter_add',
    'scatter_mul',
})


def _check_canonical(eqn: JaxprEqn) -> None:
  """Raises if ``eqn`` is an order-sensitive float op with no canonical rule."""
  float_dtypes = [
      getattr(v.aval, 'dtype', None)
      for v in eqn.outvars
      if jnp.issubdtype(getattr(v.aval, 'dtype', jnp.int32), jnp.floating)
  ]

  if float_dtypes:
    raise NotImplementedError(
        f'Uncanonicalized order-sensitive floating-point op'
        f' {eqn.primitive.name!r} (out dtypes={float_dtypes}) is not supported'
        ' under Zero-TIM because XLA may choose different reduction orders'
        ' between training and inference. Add a canonical rule in `rules.py`.'
    )

  if eqn.primitive.name in _ORDER_SENSITIVE:
    raise NotImplementedError(
        f'Uncanonicalized order-sensitive op {eqn.primitive.name!r} is not'
        ' supported under Zero-TIM because XLA may choose different reduction'
        ' orders between training and inference. Add a canonical rule in'
        ' `rules.py`.'
    )


def _eval_eqn(
    eqn: JaxprEqn,
    env: dict[Atom, common.TrackedVal],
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
  return [common.TrackedVal(val) for val in ans]


def _eval_jaxpr(
    jaxpr: Jaxpr,
    env: dict[Atom, common.TrackedVal],
) -> list[Any]:
  """Evaluates ``jaxpr`` 1-to-1, replacing order-sensitive ops via ``rules.RULES``."""
  for eqn in jaxpr.eqns:
    local_env = common.Env(
        (v, env[v]) for v in eqn.invars if isinstance(v, Var)
    )

    out_vals = _eval_eqn(eqn, local_env)
    for out_var, out_val in zip(eqn.outvars, out_vals):
      env[out_var] = out_val

  return [
      env[v].val if isinstance(v, Var) else v.val
      for v in jaxpr.outvars
  ]


def _build_canonical_jaxpr(
    jaxpr: Jaxpr,
    env: dict[Atom, common.TrackedVal],
) -> Jaxpr:
  """Builds a canonical ``ClosedJaxpr`` for ``jaxpr`` under ``env``."""

  def traced(*args):
    local_env = dict(env)
    for var, arg in zip(jaxpr.invars, args):
      local_env[var] = common.TrackedVal(arg)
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

    out_trees = []

    def flat_fun(*f_args):
      # Restore NNX modules and variables from flat args.
      restored_state = jax.tree.unflatten(tree_def, f_args)
      merged_args, merged_kwargs = nnx.merge(graphdef, restored_state)

      # Evaluate the function.
      res = fn(*merged_args, **merged_kwargs)

      # Flatten the result and save the tree structure.
      flat_res, out_tree = jax.tree.flatten(res)
      out_trees.append(out_tree)
      return flat_res

    # Trace, rebuild, and evaluate the jaxpr.
    closed_jaxpr = jax.make_jaxpr(flat_fun)(*flat_args)
    env: dict[Atom, common.TrackedVal] = {
        var: common.TrackedVal(val)
        for var, val in zip(closed_jaxpr.jaxpr.invars, flat_args)
    }
    for const_var, const_val in zip(
        closed_jaxpr.jaxpr.constvars, closed_jaxpr.consts
    ):
      env[const_var] = common.TrackedVal(const_val)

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
        jaxpr_mesh = common.active_mesh(jaxpr=closed_jaxpr.jaxpr)
        if not jaxpr_mesh.empty:
          stack.enter_context(jaxpr_mesh)
      canon_jaxpr = _build_canonical_jaxpr(closed_jaxpr.jaxpr, env)
      outs = jax.core.eval_jaxpr(
          canon_jaxpr.jaxpr,
          canon_jaxpr.consts,
          *flat_args,
      )
    return jax.tree.unflatten(out_trees[0], outs)

  return wrapped
