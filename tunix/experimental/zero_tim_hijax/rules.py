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
   ``custom_jvp_call`` / ``custom_vjp_call``, ``remat2``, and ``shard_map``.
2. **Order-sensitive primitives:**
   ``dot_general``, ``ragged_dot_general``, ``reduce_sum``, ``cumsum``,
   and ``div``.
3. **Transpose-folding propagation rules:**
   ``convert_element_type``, ``transpose``, and ``reshape``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any

import jax
from jax import core
from jax import lax
from jax.interpreters import ad
from tunix.experimental.zero_tim_hijax import primitives
from tunix.experimental.zero_tim_hijax.utils import common
from tunix.experimental.zero_tim_hijax.utils import sharding_utils

Atom = common.Atom

_EvalJaxprFn = Callable[..., Any]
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


# TODO(yatlas): Use Shardy to handle sharding and remove custom propagation
# once `jax.experimental.custom_partitioning` is supported on OSS `libtpu`.


###############################################################################
#  1. Rules for Higher-Order JAX Primitives (primitives with sub-jaxprs).
#
#  1. Cond
#  2. While
#  3. Scan
#  4. Jit
#  5. Call / Custom JVP / Custom VJP
#  6. Remat (Checkpoint)
#  7. ShardMap
###############################################################################


def _eval_body(
    body: Any,
    eval_jaxpr_fn: _EvalJaxprFn,
    in_specs: Sequence[tuple[Any, ...] | None] | None = None,
) -> Any:
  """Canonicalizes ``body`` (a ``ClosedJaxpr``)."""
  return (
      eval_jaxpr_fn(body.jaxpr, body.consts, in_specs)
      if in_specs is not None
      else eval_jaxpr_fn(body.jaxpr, body.consts)
  )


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

  branch_specs = [env[v].spec for v in invars[1:]]
  new_branches = [
      _eval_body(branch, eval_jaxpr_fn, branch_specs)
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

  nc = params['cond_nconsts']
  cond_specs = [env[v].spec for v in (*invars[:nc], *invars[nc + params['body_nconsts']:])]
  body_specs = [env[v].spec for v in invars[nc:]]
  canon_cond = _eval_body(params['cond_jaxpr'], eval_jaxpr_fn, cond_specs)
  canon_body = _eval_body(params['body_jaxpr'], eval_jaxpr_fn, body_specs)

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

  body_invars = params['jaxpr'].jaxpr.invars
  in_specs = []
  for v, bv in zip(invars, body_invars):
    sp = env[v].spec
    if sp is not None and bv.aval.ndim == v.aval.ndim - 1:
      in_specs.append(sp[1:])
    else:
      in_specs.append(sp)
  canon_body = _eval_body(params['jaxpr'], eval_jaxpr_fn, in_specs)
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

  invals = [
      _maybe_constrain(env[v].val, in_shd)
      for v, in_shd in zip(invars, params['in_shardings'])
  ]
  in_specs = [
      sharding_utils.normalize_spec(in_shd, v.aval.ndim)
      if isinstance(in_shd, (jax.sharding.Sharding, jax.sharding.PartitionSpec))
      else env[v].spec
      for v, in_shd in zip(invars, params['in_shardings'])
  ]
  canon_jaxpr = _eval_body(params['jaxpr'], eval_jaxpr_fn, in_specs)

  out_vals = core.eval_jaxpr(canon_jaxpr.jaxpr, canon_jaxpr.consts, *invals)
  result = []
  for val, out_shd in zip(out_vals, params['out_shardings']):
    sval = _maybe_constrain(val, out_shd)
    explicit_out = isinstance(
        out_shd, (jax.sharding.Sharding, jax.sharding.PartitionSpec)
    )
    spec = sharding_utils.normalize_spec(out_shd, getattr(sval, 'ndim', 0))
    if spec is None and not explicit_out:
      out_shape = getattr(sval, 'shape', None)
      for v, sp in zip(invars, in_specs):
        if sp is not None and getattr(env[v].val, 'shape', None) == out_shape:
          spec = sp
          break
    result.append(common.TrackedVal(sval, spec=spec))
  return result


@_register_rule('eval_jaxpr')
def _eval_call(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Call Closure:
  # call_jaxpr: (*args) -> (*outs)
  del outvars

  in_specs = [env[v].spec for v in invars]
  canon_jaxpr = _eval_body(params['call_jaxpr'], eval_jaxpr_fn, in_specs)
  invals = [env[v].val for v in invars]
  out_vals = core.eval_jaxpr(canon_jaxpr.jaxpr, canon_jaxpr.consts, *invals)

  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('custom_jvp_call')
def _eval_custom_jvp_call(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Custom JVP Closure:
  # jax.custom_jvp(
  #     call_jaxpr: (*consts, *primals) -> (*outs),
  #     jvp: ((*primals), (*tangents)) -> ((*outs), (*out_tangents)),
  # )(*consts, *primals) -> (*outs)
  # Canonicalize the primal and JVP forward passes while preserving the
  # custom_jvp tangent rule (e.g. `jax.nn.relu`, `jax.nn.log1mexp`).
  del outvars

  invals = [env[v].val for v in invars]
  in_specs = [env[v].spec for v in invars]
  canon_call_jaxpr = _eval_body(params['call_jaxpr'], eval_jaxpr_fn, in_specs)
  jvp_jaxpr_fun = params['jvp_jaxpr_fun']
  num_consts = params['num_consts']

  @jax.custom_jvp
  def wrapped(*args):
    return tuple(
        core.eval_jaxpr(canon_call_jaxpr.jaxpr, canon_call_jaxpr.consts, *args)
    )

  def jvp_fn(primals, tangents):
    if any(
        not isinstance(t, jax.custom_derivatives.SymbolicZero)
        for t in tangents[:num_consts]
    ):
      raise ValueError(
          'Differentiation through closed-over custom_jvp constants is not'
          ' supported.'
      )
    p_args = primals[num_consts:]
    t_args = tangents[num_consts:]
    zeros = tuple(
        isinstance(t, jax.custom_derivatives.SymbolicZero) for t in t_args
    )
    jvp_jaxpr, jvp_consts, out_zeros = jvp_jaxpr_fun.call_wrapped(*zeros)
    nz_tangents = [t for t, z in zip(t_args, zeros) if not z]
    jvp_invals = (*p_args, *nz_tangents)
    jvp_specs = (*in_specs[num_consts:], *((None,) * len(nz_tangents)))
    canon_jvp = eval_jaxpr_fn(jvp_jaxpr, jvp_consts, in_specs=jvp_specs)
    out = core.eval_jaxpr(canon_jvp.jaxpr, canon_jvp.consts, *jvp_invals)
    n_out = len(out_zeros)
    out_primals = tuple(out[:n_out])
    nz_out_tangents = iter(out[n_out:])
    out_tangents = tuple(
        jax.custom_derivatives.SymbolicZero(jax.typeof(p).to_tangent_aval())
        if z
        else next(nz_out_tangents)
        for p, z in zip(out_primals, out_zeros)
    )
    return out_primals, out_tangents

  wrapped.defjvp(jvp_fn, symbolic_zeros=True)
  out_vals = wrapped(*invals)
  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('custom_vjp_call')
def _eval_custom_vjp_call(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # Custom VJP Closure:
  # jax.custom_vjp(
  #     call_jaxpr: (*consts, *primals) -> (*outs),
  #     fwd: (*primals) -> (*outs, *res),
  #     bwd: (*res, *cts) -> (*cts_in),
  # )(*consts, *primals) -> (*outs)
  # Canonicalize the primal and VJP forward passes while preserving the
  # custom_vjp backward rule (e.g. Qwix STE FP8 quantization, Tokamax VJPs).
  del outvars

  invals = [env[v].val for v in invars]
  in_specs = [env[v].spec for v in invars]
  num_consts = params['num_consts']
  symbolic_zeros = params['symbolic_zeros']

  canon_call_jaxpr = _eval_body(params['call_jaxpr'], eval_jaxpr_fn, in_specs)
  @jax.custom_vjp
  def wrapped(*args):
    return tuple(
        core.eval_jaxpr(canon_call_jaxpr.jaxpr, canon_call_jaxpr.consts, *args)
    )

  fwd_jaxpr_thunk = params['fwd_jaxpr_thunk']
  out_trees = params['out_trees']
  def fwd(*args):
    if any(a.perturbed for a in args[:num_consts]):
      raise ValueError(
          'Differentiating w.r.t. a closed-over value in `custom_vjp` is not'
          ' supported.'
      )
    primals = tuple(a.value for a in args[num_consts:])
    in_nonzeros = tuple(
        a.perturbed if symbolic_zeros else True for a in args[num_consts:]
    )
    fwd_jaxpr, fwd_consts = fwd_jaxpr_thunk.call_wrapped(*in_nonzeros)
    canon_fwd = eval_jaxpr_fn(
        fwd_jaxpr, fwd_consts, in_specs=in_specs[num_consts:]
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

  bwd = params['bwd']
  def bwd_fn(res, cts):
    if not symbolic_zeros:
      cts = tuple(
          ad.zeros_like_aval(c.aval)
          if isinstance(c, jax.custom_derivatives.SymbolicZero)
          else c
          for c in cts
      )
    bwd_out = bwd.call_wrapped(*res, *cts)
    cts_in = bwd_out[0] if isinstance(bwd_out, tuple) else bwd_out
    clean_cts = tuple(None if isinstance(c, ad.Zero) else c for c in cts_in)
    return (None,) * num_consts + clean_cts

  wrapped.defvjp(fwd, bwd_fn, symbolic_zeros=True)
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
  in_specs = [env[v].spec for v in invars]
  canon_body = eval_jaxpr_fn(params['jaxpr'], (), in_specs)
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
  invals = [env[v].val for v in invars]
  out_vals = checkpointed(*invals)
  if not isinstance(out_vals, (tuple, list)):
    out_vals = [out_vals]
  return [common.TrackedVal(val) for val in out_vals]


@_register_rule('shard_map')
def _eval_shard_map(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  # ShardMap Closure:
  # jax.shard_map(f, mesh=..., in_specs=..., out_specs=..., check_vma=...)(*xs)
  del outvars
  invals = [env[v].val for v in invars]

  def _body(*args):
    # Canonicalize inside `shard_map` so manual mesh axes are bound while
    # re-tracing the body (e.g. for `lax.axis_index`, `lax.all_gather`).
    canon_body = eval_jaxpr_fn(params['jaxpr'], ())
    return tuple(core.eval_jaxpr(canon_body.jaxpr, canon_body.consts, *args))

  out_vals = jax.shard_map(
      _body,
      mesh=params['mesh'],
      in_specs=params['in_specs'],
      out_specs=params['out_specs'],
      check_vma=params['check_vma'],
  )(*invals)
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

  (lhs_c, rhs_c), (lhs_b, rhs_b) = params['dimension_numbers']

  # Read each operand through a transpose that produced it (e.g. `x @ w.T`),
  # so the canonical dot takes the weight in its stored layout and XLA drops
  # the transpose instead of copying the weight on every call.
  lhs_sv, lhs_c, lhs_b = _fold_transpose(env[lhs], lhs_c, lhs_b)
  rhs_sv, rhs_c, rhs_b = _fold_transpose(env[rhs], rhs_c, rhs_b)

  params = {**params, 'dimension_numbers': ((lhs_c, rhs_c), (lhs_b, rhs_b))}
  out_val = primitives.canon_dot_general(
      lhs_sv.val,
      rhs_sv.val,
      lhs_spec=lhs_sv.spec,
      rhs_spec=rhs_sv.spec,
      **params,
  )

  out_spec = sharding_utils.dot_spec(
      lhs_sv.spec,
      lhs_sv.val.ndim,
      rhs_sv.spec,
      rhs_sv.val.ndim,
      ((lhs_c, rhs_c), (lhs_b, rhs_b)),
  )
  return [common.TrackedVal(out_val, spec=out_spec)]


@_register_rule('ragged_dot_general')
def _eval_ragged_dot(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del outvars, eval_jaxpr_fn
  lhs, rhs, group_sizes = invars
  dn = params['ragged_dot_dimension_numbers']
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dn.dot_dimension_numbers
  rhs_sv, rhs_c2, rhs_g = _fold_transpose(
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
  out_val = primitives.canon_sum(env[x].val, x_spec=env[x].spec, **params)
  in_spec = env[x].spec
  axes = params.get('axes')
  out_spec = None
  if in_spec is not None and axes is not None:
    reduced = set(common.normalize_axes(axes, env[x].val.ndim))
    kept = tuple(e for i, e in enumerate(in_spec) if i not in reduced)
    if any(e is not None for e in kept):
      out_spec = kept
  return [common.TrackedVal(out_val, spec=out_spec)]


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
  return [common.TrackedVal(out_val, spec=env[x].spec)]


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

  if env[x].spec is not None and env[x].val.shape == out_val.shape:
    spec = env[x].spec
  elif env[d].spec is not None and env[d].val.shape == out_val.shape:
    spec = env[d].spec
  else:
    spec = None

  return [common.TrackedVal(out_val, spec=spec)]


###############################################################################
#  3. Rules for Transpose-Folding and Sharding Propagation.
###############################################################################
@_register_rule('sharding_constraint')
def _eval_sharding_constraint(
    invars: list[Any],
    outvars: list[Any],
    env: dict[Atom, common.TrackedVal],
    params: dict[str, Any],
    eval_jaxpr_fn: _EvalJaxprFn,
) -> Sequence[common.TrackedVal]:
  del eval_jaxpr_fn

  (src,) = invars
  sharding = params['sharding']
  out_val = lax.with_sharding_constraint(env[src].val, sharding)
  spec = sharding_utils.normalize_spec(sharding, outvars[0].aval.ndim)
  if spec is None and not isinstance(
      sharding, (jax.sharding.Sharding, jax.sharding.PartitionSpec)
  ):
    spec = env[src].spec

  return [common.TrackedVal(out_val, spec=spec)]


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
    t_params = {**params, 'sharding': None} if 'sharding' in params else params
    t_val = lax.convert_element_type_p.bind(t.val, **t_params)
    transpose_of = (common.TrackedVal(t_val, spec=t.spec), perm)

  return [
      common.TrackedVal(out_val, transpose_of=transpose_of, spec=env[src].spec)
  ]


def _reshape_transpose_of(
    x: common.TrackedVal, out_shape: Sequence[int]
) -> tuple[common.TrackedVal, tuple[int, ...]] | None:
  """``x.transpose_of`` carried across ``reshape(x, out_shape)``, if it can be.

  If ``x`` is ``transpose(src, perm)`` and the reshape only merges runs of
  ``x``'s axes that are consecutive and in order in ``src`` (e.g. a model's
  ``transpose(w, (0, 3, 1, 2)).reshape(e, d, 2 * h)``), the result is
  ``transpose(reshape(src, ...), perm2)`` with the same runs merged in
  ``src`` (a free reshape). Returns that ``(reshaped src, perm2)``, else None.
  """
  if x.transpose_of is None:
    return None
  src, perm = x.transpose_of
  x_shape = tuple(jax.typeof(x.val).shape)
  out_shape = tuple(out_shape)
  # Group x's axes into runs, one per output axis (merges only).
  groups, i = [], 0
  for size in out_shape:
    run, prod = [], 1
    while i < len(x_shape) and (prod < size or not run):
      run.append(i)
      prod *= x_shape[i]
      i += 1
    if prod != size:
      return None
    groups.append(run)
  if i != len(x_shape):
    return None
  src_runs = [[perm[a] for a in run] for run in groups]
  if any(r != list(range(r[0], r[0] + len(r))) for r in src_runs):
    return None
  order = sorted(range(len(groups)), key=lambda j: src_runs[j][0])
  src_shape = tuple(jax.typeof(src.val).shape)
  new_src_shape = tuple(
      math.prod(src_shape[a] for a in src_runs[j]) for j in order
  )
  new_src = common.TrackedVal(
      lax.reshape(src.val, new_src_shape),
      spec=sharding_utils.reshape_spec(src.spec, src_shape, new_src_shape),
  )
  return new_src, tuple(order.index(j) for j in range(len(groups)))


def _fold_transpose(
    x: common.TrackedVal, contracting: Sequence[int], batch: Sequence[int]
) -> tuple[common.TrackedVal, tuple[int, ...], tuple[int, ...]]:
  """Reads a ``dot_general`` operand through the transpose that produced it.

  If ``x`` is ``transpose(src, perm)``, returns ``src`` with ``contracting``
  and ``batch`` mapped onto ``src``'s axes, provided the free axes keep their
  relative order (so ``dot_general``'s output layout is unchanged). Otherwise
  returns ``x`` and the axes unchanged.
  """
  contracting, batch = tuple(contracting), tuple(batch)
  if x.transpose_of is None:
    return x, contracting, batch
  src, perm = x.transpose_of
  # XLA TPU stores an array whose minor axis is not whole 128-lane tiles
  # minor-axis-first, which makes the transpose free and reading `src`
  # (Pallas takes row-major operands) a copy; keep the transpose then.
  src_aval = jax.typeof(src.val)
  if src_aval.ndim and src_aval.shape[-1] % 128:
    return x, contracting, batch
  free = [perm[d] for d in range(len(perm)) if d not in (*contracting, *batch)]
  if free != sorted(free):
    return x, contracting, batch
  return (
      src,
      tuple(perm[d] for d in contracting),
      tuple(perm[d] for d in batch),
  )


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
  perm = tuple(params['permutation'])
  out_val = lax.transpose_p.bind(env[src].val, **params)
  spec = sharding_utils.transpose_spec(env[src].spec, perm)

  return [
      common.TrackedVal(
          out_val,
          transpose_of=(env[src], perm),
          spec=spec,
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
  out_shape = outvars[0].aval.shape
  transpose_of = (
      _reshape_transpose_of(env[src], out_shape)
      if params['dimensions'] is None
      else None
  )

  src_spec = env[src].spec
  if params['dimensions'] is not None and src_spec is not None:
    src_spec = sharding_utils.transpose_spec(src_spec, params['dimensions'])
    src_shape = tuple(env[src].val.shape[d] for d in params['dimensions'])
  else:
    src_shape = env[src].val.shape

  spec = sharding_utils.reshape_spec(src_spec, src_shape, out_shape)

  return [common.TrackedVal(out_val, transpose_of=transpose_of, spec=spec)]
