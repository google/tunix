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
"""Jaxpr interpreter rules (`RULES`) for Zero-TIM canonicalization.

1. **Higher-order JAX primitives (primitives with sub-jaxprs):**
   ``cond``, ``while``, ``scan``, ``jit``, ``eval_jaxpr`` /
   ``custom_jvp_call`` / ``custom_vjp_call``, and ``remat2``.
2. **Order-sensitive primitives:**
   ``dot_general``, ``ragged_dot_general``, ``reduce_sum``, ``cumsum``,
   and ``div``.
3. **Transpose-folding propagation rules:**
   ``convert_element_type``, ``transpose``, and ``reshape``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import types
from typing import Any

import jax
from jax import core
from jax import lax
from tunix.experimental.zero_tim_hijax import primitives
from tunix.experimental.zero_tim_hijax.utils import common

Atom = jax.core.Atom
Jaxpr = Any

_EvalJaxprFn = Callable[
    [
        Jaxpr,
        dict[Atom, common.TrackedVal],
    ],
    Any,
]
_Rule = Callable[
    [
        list[Any],
        list[Any],
        dict[Atom, common.TrackedVal],
        dict[str, Any],
        _EvalJaxprFn,
    ],
    Sequence[common.TrackedVal],
]
RULES: dict[str, _Rule] = {}


def _register_rule(*names: str) -> Callable[[_Rule], _Rule]:
  def register(fn: _Rule) -> _Rule:
    for name in names:
      RULES[name] = fn
    return fn

  return register


###############################################################################
#  1. Rules for Higher-Order JAX Primitives (primitives with sub-jaxprs).
#
#  1. Cond
#  2. While
#  3. Scan
#  4. Jit
#  5. Call / Custom JVP / Custom VJP
#  6. Remat (Checkpoint)
###############################################################################


def _eval_body(
    body: Any,
    operands: Sequence[common.TrackedVal],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Any:
  """Canonicalizes ``body`` (a ``ClosedJaxpr`` or ``Jaxpr``) with ``operands``."""
  sub_jaxpr = body.jaxpr if hasattr(body, 'jaxpr') else body
  sub_consts = body.consts if hasattr(body, 'consts') else ()

  body_env: dict[Atom, common.TrackedVal] = {
      v: common.TrackedVal(op.val) for v, op in zip(sub_jaxpr.invars, operands)
  }
  for c_var, c_val in zip(sub_jaxpr.constvars, sub_consts):
    body_env[c_var] = common.TrackedVal(c_val)

  return eval_jaxpr_fn(sub_jaxpr, body_env)


def _maybe_constrain(val: Any, shd: Any) -> Any:
  """Applies ``lax.with_sharding_constraint`` when ``shd`` is a sharding."""
  if isinstance(shd, jax.sharding.PartitionSpec):
    mesh = common.active_mesh(jax.typeof(val))
    if not mesh.empty:
      shd = jax.sharding.NamedSharding(mesh, shd)
  if isinstance(shd, jax.sharding.Sharding):
    return lax.with_sharding_constraint(val, shd)
  return val


@_register_rule('cond')
def _eval_cond(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Cond Closure:
  # lax.cond(
  #     pred: bool, true_body: A -> B, false_body: A -> B, operand: A
  # ) -> B
  del outvars

  # Branches are evaluated with the same operands as the parent jaxpr,
  # minus the predicate.
  operands = [env[v] for v in invars[1:]]
  new_branches = [
      _eval_body(branch, operands, eval_jaxpr_fn)
      for branch in params['branches']
  ]

  new_params = {**params, 'branches': tuple(new_branches)}
  invals = [env[v].val for v in invars]
  out_vals = lax.cond_p.bind(*invals, **new_params)

  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('while')
def _eval_while(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # While Closure:
  # lax.while_loop(
  #     cond_fun: (cond_consts, carry) -> bool,
  #     body_fun: (body_consts, carry) -> carry,
  #     init_val: carry,
  # ) -> carry
  # invars layout: [*cond_consts (nc), *body_consts (nb), *init_carry]
  del outvars

  n_cond_consts, n_body_consts = params['cond_nconsts'], params['body_nconsts']
  n_consts = n_cond_consts + n_body_consts

  cond_ops = [env[v] for v in invars[:n_cond_consts]] + invars[n_consts :]
  body_ops = [env[v] for v in invars[n_cond_consts:]]

  canon_cond = _eval_body(params['cond_jaxpr'], cond_ops, eval_jaxpr_fn)
  canon_body = _eval_body(params['body_jaxpr'], body_ops, eval_jaxpr_fn)

  new_params = {
      **params,
      'cond_jaxpr': canon_cond,
      'body_jaxpr': canon_body,
  }
  invals = [env[v].val for v in invars]
  out_vals = lax.while_p.bind(*invals, **new_params)

  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('scan')
def _eval_scan(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Scan Closure:
  # lax.scan(
  #     f: (consts, carry, xs_slice) -> (carry, ys_slice),
  #     init: carry,
  #     xs: [T, ...],
  # ) -> (carry, ys: [T, ...])
  # invars layout: [*consts, *init_carry, *xs]
  del outvars

  operands = [env[v] for v in invars]
  canon_body = _eval_body(params['jaxpr'], operands, eval_jaxpr_fn)
  new_params = {**params, 'jaxpr': canon_body}

  invals = [env[v].val for v in invars]
  out_vals = lax.scan_p.bind(*invals, **new_params)

  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('jit')
def _eval_jit(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Jit Closure:
  # jax.jit(
  #     fun: (*args) -> (*outs),
  #     in_shardings=..., out_shardings=...
  # )(*args) -> (*outs)
  del outvars

  sharded_in_vals = [
      common.TrackedVal(_maybe_constrain(env[v].val, in_shd))
      for v, in_shd in zip(invars, params['in_shardings'])
  ]
  canon_jaxpr = _eval_body(params['jaxpr'], sharded_in_vals, eval_jaxpr_fn)
  invals = [op.val for op in sharded_in_vals]

  out_vals = core.eval_jaxpr(canon_jaxpr.jaxpr, canon_jaxpr.consts, *invals)
  sharded_out_vals = [
      _maybe_constrain(val, out_shd)
      for val, out_shd in zip(out_vals, params['out_shardings'])
  ]

  return [common.TrackedVal(val) for val in sharded_out_vals]


@_register_rule('eval_jaxpr', 'custom_jvp_call')
def _eval_call(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Call / Custom JVP Closure:
  # call_jaxpr: (*args) -> (*outs)
  del outvars

  operands = [env[v] for v in invars]
  canon_jaxpr = _eval_body(params['call_jaxpr'], operands, eval_jaxpr_fn)
  invals = [op.val for op in operands]
  out_vals = core.eval_jaxpr(canon_jaxpr.jaxpr, canon_jaxpr.consts, *invals)

  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('custom_vjp_call')
def _eval_custom_vjp_call(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Canonicalize the primal and VJP forward passes while preserving the
  # custom_vjp backward rule (e.g. Qwix STE FP8 quantization, Tokamax VJPs).
  del outvars

  operands = [env[v] for v in invars]
  invals = [op.val for op in operands]
  canon_call_jaxpr = _eval_body(params['call_jaxpr'], operands, eval_jaxpr_fn)
  fwd_jaxpr_thunk = params['fwd_jaxpr_thunk']
  bwd = params['bwd']
  out_trees = params['out_trees']
  num_consts = params['num_consts']
  symbolic_zeros = params['symbolic_zeros']

  @jax.custom_vjp
  def wrapped(*args):
    return tuple(
        core.eval_jaxpr(canon_call_jaxpr.jaxpr, canon_call_jaxpr.consts, *args)
    )

  def fwd(*args):
    args_val = tuple(a.value if symbolic_zeros else a for a in args)
    primals = args_val[num_consts:]
    in_nonzeros = tuple(
        a.perturbed if symbolic_zeros else True for a in args[num_consts:]
    )
    fwd_jaxpr, fwd_consts = fwd_jaxpr_thunk.call_wrapped(*in_nonzeros)
    fwd_ops = [common.TrackedVal(p) for p in primals]
    canon_fwd = _eval_body(
        types.SimpleNamespace(jaxpr=fwd_jaxpr, consts=fwd_consts),
        fwd_ops,
        eval_jaxpr_fn,
    )

    all_outs = core.eval_jaxpr(canon_fwd.jaxpr, canon_fwd.consts, *primals)
    _, res_tree, fwds = out_trees()
    num_res_out = res_tree.num_leaves - sum(f is not None for f in fwds)
    res_iter = iter(all_outs[:num_res_out])
    primal_outs = all_outs[num_res_out:]
    full_res = tuple(
        primals[f] if f is not None else next(res_iter) for f in fwds
    )
    return tuple(primal_outs), full_res

  def bwd_fn(res, cts):
    bwd_out = bwd.call_wrapped(*res, *cts)
    cts_in = bwd_out[0] if isinstance(bwd_out, tuple) else bwd_out
    clean_cts = tuple(
        None if type(c).__name__ == 'Zero' else c for c in cts_in
    )
    return (None,) * num_consts + clean_cts

  wrapped.defvjp(fwd, bwd_fn, symbolic_zeros=symbolic_zeros)
  out_vals = wrapped(*invals)
  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('remat2')
def _eval_remat(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Remat / Checkpoint Closure:
  # jax.checkpoint(fun: (*args) -> (*outs), prevent_cse=..., policy=...)(*args)
  del outvars
  operands = [env[v] for v in invars]
  canon_body = _eval_body(params['jaxpr'], operands, eval_jaxpr_fn)
  prevent_cse = params['prevent_cse']
  checkpointed = jax.checkpoint(
      lambda *args: core.eval_jaxpr(
          canon_body.jaxpr, canon_body.consts, *args
      ),
      prevent_cse=(
          prevent_cse if isinstance(prevent_cse, bool) else any(prevent_cse)
      ),
      policy=params['policy'],
  )
  invals = [op.val for op in operands]
  out_vals = checkpointed(*invals)
  if not isinstance(out_vals, (tuple, list)):
    out_vals = [out_vals]
  return [common.TrackedVal(val) for val in out_vals]


###############################################################################
#  2. Rules for Order-Sensitive Primitives.
###############################################################################


@_register_rule('dot_general')
def _eval_dot(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del outvars, eval_jaxpr_fn
  lhs, rhs = invars
  # Read each operand through a transpose that produced it (e.g. `x @ w.T`),
  # so the canonical dot takes the weight in its stored layout and XLA drops
  # the transpose instead of copying the weight on every call.
  (lhs_c, rhs_c), (lhs_b, rhs_b) = params['dimension_numbers']
  lhs_sv, lhs_c, lhs_b = common.fold_transpose(env[lhs], lhs_c, lhs_b)
  rhs_sv, rhs_c, rhs_b = common.fold_transpose(env[rhs], rhs_c, rhs_b)
  params = {**params, 'dimension_numbers': ((lhs_c, rhs_c), (lhs_b, rhs_b))}
  out_val = primitives.canon_dot_general(lhs_sv.val, rhs_sv.val, **params)
  return [common.TrackedVal(out_val)]


@_register_rule('ragged_dot_general')
def _eval_ragged_dot(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Fold transpose on rhs and delegate to `canon_ragged_dot_general`.
  # Read `rhs` through a transpose that produced it so the grouped matmul takes
  # it as stored and XLA drops the transpose instead of copying it on every
  # call.
  del outvars, eval_jaxpr_fn
  lhs, rhs, group_sizes = invars
  dn = params['ragged_dot_dimension_numbers']
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dn.dot_dimension_numbers
  rhs_sv, rhs_c2, rhs_g = common.fold_transpose(
      env[rhs], rhs_c, dn.rhs_group_dimensions
  )
  if rhs_sv is not env[rhs] and not rhs_b:
    params = {
        **params,
        'ragged_dot_dimension_numbers': lax.RaggedDotDimensionNumbers(
            dot_dimension_numbers=((lhs_c, rhs_c2), (lhs_b, rhs_b)),
            lhs_ragged_dimensions=dn.lhs_ragged_dimensions,
            rhs_group_dimensions=rhs_g,
        ),
    }
  else:
    rhs_sv = env[rhs]
  out_val = primitives.canon_ragged_dot_general(
      env[lhs].val, rhs_sv.val, env[group_sizes].val, **params
  )
  return [common.TrackedVal(out_val)]


@_register_rule('reduce_sum')
def _eval_reduce_sum(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del outvars, eval_jaxpr_fn
  (x,) = invars
  out_val = primitives.canon_sum(env[x].val, **params)
  return [common.TrackedVal(out_val)]


@_register_rule('cumsum')
def _eval_cumsum(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del outvars, eval_jaxpr_fn
  (x,) = invars
  out_val = primitives.canon_cumsum(env[x].val, **params)
  return [common.TrackedVal(out_val)]


@_register_rule('div')
def _eval_div(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del outvars, params, eval_jaxpr_fn
  x, d = invars
  out_val = primitives.canon_div(env[x].val, env[d].val)
  return [common.TrackedVal(out_val)]


###############################################################################
#  3. Rules for Transpose-Folding Propagation.
###############################################################################


@_register_rule('convert_element_type')
def _eval_convert_element_type(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del outvars, eval_jaxpr_fn
  (src,) = invars
  out_val = lax.convert_element_type_p.bind(env[src].val, **params)
  # convert(transpose(t, perm)) == transpose(convert(t), perm).
  transpose_of = env[src].transpose_of
  if transpose_of is not None:
    t, perm = transpose_of
    t_val = lax.convert_element_type_p.bind(t.val, **params)
    transpose_of = (common.TrackedVal(t_val), perm)
  return [common.TrackedVal(out_val, transpose_of=transpose_of)]


@_register_rule('transpose')
def _eval_transpose(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del outvars, eval_jaxpr_fn
  (src,) = invars
  out_val = lax.transpose_p.bind(env[src].val, **params)
  return [
      common.TrackedVal(
          out_val,
          transpose_of=(env[src], tuple(params['permutation'])),
      )
  ]


@_register_rule('reshape')
def _eval_reshape(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del eval_jaxpr_fn
  (src,) = invars
  out_val = lax.reshape_p.bind(env[src].val, **params)
  transpose_of = (
      common.reshape_transpose_of(env[src], outvars[0].aval.shape)
      if params.get('dimensions') is None
      else None
  )
  return [common.TrackedVal(out_val, transpose_of=transpose_of)]
