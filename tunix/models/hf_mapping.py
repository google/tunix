# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Declarative PrimOp Weight Conversion Protocol, manifest generator, and JAX engine."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
import enum
import functools
import importlib
import itertools
from typing import Any, Final, Literal, TypeAlias, TypeVar

import jax
from jax import typing as jax_typing
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from tunix.weights import manifest as weight_manifest

# Re-export stdlib manifest schema and rendering helpers from the canonical
# `tunix.weights.manifest` module for backward compatibility.
SCHEMA_VERSION: Final[str] = weight_manifest.SCHEMA_VERSION
ShardingAxisSpec: TypeAlias = weight_manifest.ShardingAxisSpec
RULE_KEYS: Final[frozenset[str]] = weight_manifest.RULE_KEYS
VALID_OP_SIGNATURES: Final[frozenset[tuple[str, frozenset[str]]]] = (
    weight_manifest.VALID_OP_SIGNATURES
)
FLOATING_DTYPES: Final[frozenset[str]] = weight_manifest.FLOATING_DTYPES
SUPPORTED_DTYPES: Final[frozenset[str]] = weight_manifest.SUPPORTED_DTYPES

ConversionRuleDict = weight_manifest.ConversionRuleDict
WeightMappingManifest = weight_manifest.WeightMappingManifest
ModelTemplateRule = weight_manifest.ModelTemplateRule
ParamRule = weight_manifest.ParamRule
WeightMappingSpec = weight_manifest.WeightMappingSpec
RuleSpec: TypeAlias = weight_manifest.RuleSpec

validate_op = weight_manifest.validate_op
invert_op = weight_manifest.invert_op
validate_rule = weight_manifest.validate_rule
parse_manifest = weight_manifest.parse_manifest
invert_manifest = weight_manifest.invert_manifest
render_json_templates = weight_manifest.render_json_templates
active_source_keys = weight_manifest.active_source_keys
generate_manifest = weight_manifest.generate_manifest

_VariantT = TypeVar("_VariantT", bound=enum.Enum)


def resolve_hf_variant_from_keys(
    keys: Collection[str],
    affixes_by_variant: Mapping[_VariantT, Mapping[str, str]],
    *,
    anchor_suffix: str = "embed_tokens.weight",
) -> _VariantT:
  """Returns the unique variant whose `${lm}<anchor_suffix>` is in `keys`."""
  anchor_to_variant: dict[str, _VariantT] = {}
  for variant, affixes in affixes_by_variant.items():
    anchor = f"{affixes['lm']}{anchor_suffix}"
    if anchor in anchor_to_variant:
      raise ValueError(f"Duplicate HF variant anchor key: {anchor!r}")
    anchor_to_variant[anchor] = variant
  key_set = keys if isinstance(keys, (set, frozenset)) else set(keys)
  matched = [v for anchor, v in anchor_to_variant.items() if anchor in key_set]
  if len(matched) != 1:
    raise ValueError(
        "Checkpoint keys must match exactly one HF variant anchor in "
        f"{sorted(anchor_to_variant)}; matched {len(matched)}."
    )
  return matched[0]


def lora_mapping_from_manifest(
    to_hf_manifest: RuleSpec,
) -> tuple[dict[str, str], dict[str, tuple[int, ...]]]:
  """Derives linear `(module_to_hf_key, transpose_rules)` from `Model -> HF`."""
  spec = parse_manifest(to_hf_manifest)
  key_map: dict[str, str] = {}
  transpose_rules: dict[str, tuple[int, ...]] = {}
  for r in spec["rules"]:
    src, targets, ops = r["source_keys"], r["target_keys"], r["ops"]
    if len(src) != 1 or not str(src[0]).endswith((".w", ".kernel")):
      continue
    if len(targets) != 1 and ops[:1] != [{"unstack": {"axis": 0}}]:
      continue
    mod = str(src[0]).rsplit(".", 1)[0]
    m_keys = (
        [mod]
        if len(targets) == 1
        else [f"{mod}.{i}" for i in range(len(targets))]
    )
    key_map.update(zip(m_keys, map(str, targets), strict=True))
    is_head_2d = (
        len(ops) >= 2
        and "transpose" in ops[-2]
        and "reshape" in ops[-1]
        and len(ops[-1]["reshape"]["dst_shape"]) == 2
    )
    if {"transpose": {"axes": [1, 0]}} in ops or is_head_2d:
      transpose_rules.update(dict.fromkeys(map(str, targets), (1, 0)))
  return key_map, transpose_rules


_JAX_DTYPES: Final[Mapping[str, jax_typing.DTypeLike]] = {
    "float32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "float16": jnp.float16,
    "float8_e4m3fn": jnp.float8_e4m3fn,
    "float8_e5m2": jnp.float8_e5m2,
    "int32": jnp.int32,
    "int8": jnp.int8,
    "uint8": jnp.uint8,
}

_NP_DTYPES: Final[Mapping[str, Any]] = {
    "float32": np.float32,
    "bfloat16": ml_dtypes.bfloat16,
    "float16": np.float16,
    "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "int32": np.int32,
    "int8": np.int8,
    "uint8": np.uint8,
}

_NP_TO_CANONICAL_FLOAT_DTYPE: Final[Mapping[np.dtype[Any], str]] = {
    np.dtype(_NP_DTYPES[name]): name for name in FLOATING_DTYPES
}


def normalize_float_dtype(
    dtype: str | np.dtype[Any] | jax_typing.DTypeLike,
) -> str:
  """Validates and normalizes a floating dtype to its canonical manifest name."""
  if isinstance(dtype, str):
    cleaned = dtype.strip()
    if not cleaned:
      raise ValueError("Floating dtype must not be empty.")
    try:
      np_dt = np.dtype(jnp.dtype(cleaned))
    except (TypeError, ValueError) as exc:
      raise ValueError(f"Unsupported floating dtype {dtype!r}.") from exc
  else:
    try:
      np_dt = np.dtype(dtype)
    except (TypeError, ValueError) as exc:
      raise ValueError(f"Unsupported floating dtype {dtype!r}.") from exc
  canonical = _NP_TO_CANONICAL_FLOAT_DTYPE.get(np_dt)
  if canonical is None:
    raise ValueError(
        f"Unsupported floating dtype {dtype!r} ({np_dt}); expected one of"
        f" {sorted(FLOATING_DTYPES)}."
    )
  return canonical


def with_default_float_dtype(
    manifest: Mapping[str, Any] | None,
    dtype: str | np.dtype[Any] | jax_typing.DTypeLike | None,
) -> dict[str, Any] | None:
  """Returns a manifest copy with `default_float_dtype` set, or unchanged."""
  if dtype is None:
    return dict(manifest) if manifest is not None else None
  normalized = normalize_float_dtype(dtype)
  if manifest is None:
    return parse_manifest({"rules": [], "default_float_dtype": normalized})
  return parse_manifest({**manifest, "default_float_dtype": normalized})


def _cast_floating(t: Any, dst_dtype: str, *, use_numpy: bool) -> Any:
  """Casts `t` to `dst_dtype` if floating, avoiding copies when already cast."""
  if not jnp.issubdtype(t.dtype, jnp.floating):
    return t
  if use_numpy:
    target_np = _NP_DTYPES[dst_dtype]
    return (
        t
        if np.dtype(t.dtype) == np.dtype(target_np)
        else np.asarray(t, dtype=target_np)
    )
  target_jax = _JAX_DTYPES[dst_dtype]
  return (
      t
      if jnp.dtype(t.dtype) == jnp.dtype(target_jax)
      else jax.lax.convert_element_type(t, target_jax)
  )


def _slice_axis(
    t: Any, axis: int, start: int, stop: int, step: int = 1
) -> Any:
  """Slices `t` along `axis` (`jax.Array` or `np.ndarray` view)."""
  idx: list[slice] = [slice(None)] * t.ndim
  idx[axis] = slice(start, stop, step)
  return t[tuple(idx)]


_UNARY_OPS: Final[Mapping[str, tuple[Callable[..., Any], str]]] = {
    "reshape": (lambda xp, t, s: xp.reshape(t, s), "dst_shape"),
    "transpose": (lambda xp, t, a: xp.transpose(t, a), "axes"),
    "scale": (
        lambda xp, t, f: (t.astype(xp.float32) * float(f)).astype(t.dtype),
        "factor",
    ),
}


def _unrepeat_axis(xp: Any, t: Any, kw: Mapping[str, Any]) -> Any:
  """Slices repeated groups along `axis`, verifying group equality in NumPy."""
  axis, times = int(kw["axis"]), int(kw["times"])
  first = _slice_axis(t, axis, 0, t.shape[axis], times)
  if (
      xp is np
      and times > 1
      and not np.array_equal(
          t, np.repeat(first, times, axis=axis), equal_nan=True
      )
  ):
    raise ValueError(
        f"Non-identical repeated slices along axis={axis} (times={times})"
    )
  return first


_AXIS_OPS: Final[Mapping[str, Callable[[Any, Any, Mapping[str, Any]], Any]]] = {
    "repeat": lambda xp, t, kw: xp.repeat(
        t, int(kw["times"]), axis=int(kw["axis"])
    ),
    "unrepeat": _unrepeat_axis,
    "unpad": lambda _xp, t, kw: _slice_axis(
        t,
        int(kw["axis"]),
        int(kw["sizes"][0]),
        t.shape[int(kw["axis"])] - int(kw["sizes"][1]),
    ),
}

_RUNTIME_SHAPE_CHECKS: Final[
    Mapping[str, Callable[[Sequence[Any], Mapping[str, Any]], bool]]
] = {
    "unstack": lambda ts, _kw: len(ts) == 1,
    "reshape": (
        lambda ts, kw: [t.shape for t in ts]
        == [tuple(kw["src_shape"])] * len(ts)
    ),
    "concat": (
        lambda ts, kw: bool(ts)
        and [t.shape[int(kw["axis"])] for t in ts]
        == list(kw["sizes"]) * (len(ts) // len(kw["sizes"]))
    ),
    "split": (
        lambda ts, kw: [t.shape[int(kw["axis"])] for t in ts]
        == [sum(kw["sizes"])] * len(ts)
    ),
    "unpad": lambda ts, kw: all(
        t.shape[int(kw["axis"])] > sum(kw["sizes"]) for t in ts
    ),
    "unrepeat": lambda ts, kw: not any(
        t.shape[int(kw["axis"])] % int(kw["times"]) for t in ts
    ),
    "cast": lambda ts, kw: all(
        np.dtype(t.dtype) == np.dtype(_NP_DTYPES[str(kw["src_dtype"])])
        for t in ts
    ),
}


def _apply_primitive_op(
    tensors: Sequence[Any],
    op_name: str,
    kw: Mapping[str, Any],
    *,
    use_numpy: bool = False,
) -> list[Any]:
  """Executes one of the self-invertible PrimOp weight-conversion ops."""
  validate_op(op_name, kw)
  if op_name in _RUNTIME_SHAPE_CHECKS and not _RUNTIME_SHAPE_CHECKS[op_name](
      tensors, kw
  ):
    raise ValueError(
        f"Runtime shape mismatch for {op_name!r} with {dict(kw)}: "
        f"{[t.shape for t in tensors]}"
    )
  xp: Any = np if use_numpy else jnp
  if op_name == "stack":
    return [xp.stack(tensors, axis=int(kw["axis"]))]
  if op_name == "concat":
    step = len(kw["sizes"])
    return [
        xp.concatenate(tensors[i : i + step], axis=int(kw["axis"]))
        for i in range(0, len(tensors), step)
    ]
  if op_name == "cast":
    dst = str(kw["dst_dtype"])
    if use_numpy:
      return [np.asarray(t, dtype=_NP_DTYPES[dst]) for t in tensors]
    return [jax.lax.convert_element_type(t, _JAX_DTYPES[dst]) for t in tensors]
  if op_name in _UNARY_OPS:
    fn, key = _UNARY_OPS[op_name]
    return [fn(xp, t, kw[key]) for t in tensors]
  if op_name in _AXIS_OPS:
    axis_fn = _AXIS_OPS[op_name]
    return [axis_fn(xp, t, kw) for t in tensors]
  if op_name == "unstack":
    t = tensors[0]
    axis = int(kw["axis"])
    return [
        xp.squeeze(s, axis=axis) for s in xp.split(t, t.shape[axis], axis=axis)
    ]
  if op_name == "split":
    cuts = tuple(itertools.accumulate(kw["sizes"][:-1]))
    axis = int(kw["axis"])
    return list(
        itertools.chain.from_iterable(
            xp.split(t, cuts, axis=axis) for t in tensors
        )
    )
  out: list[Any] = []
  for t in tensors:
    pads: list[tuple[int, int]] = [(0, 0)] * t.ndim
    pads[int(kw["axis"])] = (int(kw["sizes"][0]), int(kw["sizes"][1]))
    out.append(xp.pad(t, pads))
  return out


def apply_primitive_op(
    tensors: list[jax.Array], op_name: str, kw: Mapping[str, Any]
) -> list[jax.Array]:
  """Executes one of the self-invertible PrimOp weight-conversion ops."""
  return _apply_primitive_op(tensors, op_name, kw, use_numpy=False)


def _apply_rule(
    rule: Mapping[str, Any],
    src_weights: Mapping[str, Any],
    mesh: jax.sharding.Mesh | None = None,
    *,
    use_numpy: bool = False,
) -> dict[str, Any]:
  """Executes a single weight-conversion rule on JAX or host NumPy."""
  validate_rule(rule)
  asarray = np.asarray if use_numpy else jnp.asarray
  tensors: list[Any] = [asarray(src_weights[k]) for k in rule["source_keys"]]
  for step in rule["ops"]:
    tensors = _apply_primitive_op(
        tensors, *next(iter(step.items())), use_numpy=use_numpy
    )
  sharding_spec = rule["sharding"] if "sharding" in rule else None
  if not use_numpy and mesh is not None and sharding_spec:
    pspec = jax.sharding.PartitionSpec(
        *(tuple(a) if isinstance(a, list) else a for a in sharding_spec)
    )
    sharding = jax.sharding.NamedSharding(mesh, pspec)
    tensors = [jax.lax.with_sharding_constraint(t, sharding) for t in tensors]
  return dict(zip(rule["target_keys"], tensors, strict=True))


def apply_rule(
    rule: Mapping[str, Any],
    src_weights: Mapping[str, Any],
    mesh: jax.sharding.Mesh | None = None,
) -> dict[str, jax.Array]:
  """Executes a single declarative weight-conversion rule over `src_weights`."""
  return _apply_rule(rule, src_weights, mesh=mesh, use_numpy=False)


def _execute_manifest(
    manifest: RuleSpec,
    src_weights: Mapping[str, Any],
    mesh: jax.sharding.Mesh | None = None,
    *,
    use_numpy: bool = False,
) -> dict[str, Any]:
  """Executes a declarative manifest on JAX or host NumPy."""
  spec = parse_manifest(manifest)
  dropped = set(spec["dropped_keys"])
  rules = spec["rules"]
  tied_dst = {dst for _, dst in spec["tied_keys"]}
  consumed = (
      set(itertools.chain.from_iterable(r["source_keys"] for r in rules))
      | dropped
      | tied_dst
  )
  asarray = np.asarray if use_numpy else jnp.asarray
  default_float_dtype: str | None = (
      spec["default_float_dtype"] if "default_float_dtype" in spec else None
  )
  out: dict[str, Any] = {}
  for k in src_weights.keys() - consumed:
    val = asarray(src_weights[k])
    if default_float_dtype is not None:
      val = _cast_floating(val, default_float_dtype, use_numpy=use_numpy)
    out[k] = val
  for rule in rules:
    if dropped.intersection((*rule["source_keys"], *rule["target_keys"])):
      continue
    rule_out = _apply_rule(rule, src_weights, mesh=mesh, use_numpy=use_numpy)
    if default_float_dtype is not None and not any(
        "cast" in step for step in rule["ops"]
    ):
      for k, v in rule_out.items():
        rule_out[k] = _cast_floating(
            v, default_float_dtype, use_numpy=use_numpy
        )
    out.update(rule_out)
  return out | {
      dst: out[src]
      for src, dst in spec["tied_keys"]
      if src in out and dst not in dropped
  }


def execute_manifest(
    manifest: RuleSpec,
    src_weights: Mapping[str, Any],
    mesh: jax.sharding.Mesh | None = None,
) -> dict[str, jax.Array]:
  """Executes a declarative PrimOp weight-conversion manifest."""
  return _execute_manifest(manifest, src_weights, mesh=mesh, use_numpy=False)


def to_hf_impl(
    src_spec: RuleSpec,
    src_weights: Mapping[str, Any],
) -> dict[str, jax.Array]:
  """Pure JAX-jittable kernel converting source weights into HF layout.

  Architectural role: `to_hf_impl` is the inner JAX transformation kernel
  designed to be traced and fused directly inside `jax.jit` or `jax.eval_shape`
  (e.g., Scenario 1 colocated weight sync:
  `jax.jit(lambda w: from_hf_impl(dst_spec, to_hf_impl(src_spec, w), mesh=m))`).
  Unlike the cross-process boundary entrypoint `to_hf`, callers of `to_hf_impl`
  within a JIT-compiled function pass pre-parsed manifest specs or static rule
  mappings alongside traced `jax.Array` pytrees.

  Args:
    src_spec: Declarative `Trainer -> HF` weight-mapping specification authored
      for the source model's layout (independent of the target sampler's
      `dst_spec`; a single-model implementation may also derive this from its
      `HF -> Model` manifest via `invert_manifest`).
    src_weights: Mapping of source parameter names to `jax.Array`s.

  Returns:
    Mapping of canonical HuggingFace parameter names to transformed
    `jax.Array`s.
  """
  spec = parse_manifest(src_spec)
  tied_dst = [dst for _, dst in spec["tied_keys"]]
  src_manifest = {
      **spec,
      "tied_keys": [],
      "dropped_keys": [*spec["dropped_keys"], *tied_dst],
  }
  return execute_manifest(src_manifest, src_weights, mesh=None)


def from_hf_impl(
    dst_spec: RuleSpec,
    hf_weights: Mapping[str, Any],
    mesh: jax.sharding.Mesh | None = None,
) -> dict[str, jax.Array]:
  """Pure JAX-jittable kernel converting HF weights into target layout.

  Architectural role: `from_hf_impl` is the inner JAX transformation and
  GSPMD sharding kernel designed to be traced and fused directly inside
  `jax.jit` or `jax.eval_shape` (e.g., Scenario 1 colocated weight sync:
  `jax.jit(lambda w: from_hf_impl(dst_spec, to_hf_impl(src_spec, w), mesh=m))`).
  Unlike the cross-process boundary entrypoint `from_hf`, `from_hf_impl` is the
  composable XLA kernel invoked inside JIT-compiled weight transfer pipelines.

  Args:
    dst_spec: Declarative `HF -> Target` weight-mapping specification for the
      target model layout.
    hf_weights: Mapping of canonical HuggingFace parameter names to
      `jax.Array`s.
    mesh: Optional target JAX device mesh for `with_sharding_constraint`.

  Returns:
    Mapping of target parameter names to transformed (and optionally sharded)
    `jax.Array`s.
  """
  return execute_manifest(dst_spec, hf_weights, mesh=mesh)


def to_hf(
    src_rule: str,
    src_weights: Mapping[str, Any],
) -> dict[str, jax.Array]:
  """Cross-process API boundary entrypoint converting weights into HF layout.

  Architectural role: `to_hf` is the public cross-process/RPC boundary
  entrypoint (Scenario 2 disaggregated weight sync and Scenario 3 checkpoint
  export). It accepts a raw serialized JSON manifest string (`src_rule: str`)
  across process boundaries, validates and deserializes the JSON payload via
  `WeightMappingSpec.from_json(src_rule)`, and delegates tensor execution to
  the pure JAX kernel `to_hf_impl`. Do not remove `to_hf_impl` or collapse the
  two layers.

  Args:
    src_rule: Raw serialized JSON string describing the source engine's `Trainer
      -> HF` weight-conversion rules (`src_rule_A`, independent of the target
      sampler's `dst_rule_B`).
    src_weights: Mapping of source parameter names to arrays.

  Returns:
    Mapping of canonical HuggingFace parameter names to `jax.Array`s.
  """
  parsed = WeightMappingSpec.from_json(src_rule)
  return to_hf_impl(parsed, src_weights)


def from_hf(
    dst_rule: str,
    hf_weights: Mapping[str, Any],
    mesh: jax.sharding.Mesh | None = None,
) -> dict[str, jax.Array]:
  """Cross-process API boundary entrypoint converting HF weights to target.

  Architectural role: `from_hf` is the public cross-process/RPC boundary
  entrypoint (Scenario 2 disaggregated weight sync and Scenario 3 checkpoint
  loading). It accepts a raw serialized JSON manifest string (`dst_rule: str`)
  across process boundaries, validates and deserializes the JSON payload via
  `WeightMappingSpec.from_json(dst_rule)`, and delegates tensor execution and
  sharding to the pure JAX kernel `from_hf_impl`. Do not remove `from_hf_impl`
  or collapse the two layers.

  Args:
    dst_rule: Raw serialized JSON string describing the target engine's `HF ->
      Sampler` weight-conversion rules (`dst_rule_B`, independent of the source
      trainer's `src_rule_A`).
    hf_weights: Mapping of canonical HuggingFace parameter names to arrays.
    mesh: Optional target JAX device mesh for sharding constraints.

  Returns:
    Mapping of target parameter names to `jax.Array`s.
  """
  parsed = WeightMappingSpec.from_json(dst_rule)
  return from_hf_impl(parsed, hf_weights, mesh=mesh)


def _step_streaming_rules(
    base_spec: Mapping[str, Any],
    remaining_rules: list[tuple[frozenset[str], Mapping[str, Any]]],
    rule_sources: AbstractSet[str],
    pending: dict[str, Any],
    tensors: Mapping[str, Any],
) -> dict[str, Any]:
  """Buffers rule sources in `pending` and executes ready rules on host NumPy."""
  pending.update({k: tensors[k] for k in tensors.keys() & rule_sources})
  ready_rules = [
      rule for src_set, rule in remaining_rules if src_set <= pending.keys()
  ]
  remaining_rules[:] = [
      (src_set, rule)
      for src_set, rule in remaining_rules
      if not (src_set <= pending.keys())
  ]
  ready_sources = set(
      itertools.chain.from_iterable(r["source_keys"] for r in ready_rules)
  )
  still_needed = set(
      itertools.chain.from_iterable(src_set for src_set, _ in remaining_rules)
  )
  step_inputs = {
      **{k: tensors[k] for k in tensors.keys() - rule_sources},
      **{k: pending[k] for k in ready_sources},
  }
  for k in ready_sources - still_needed:
    pending.pop(k, None)
  return _execute_manifest(
      {**base_spec, "rules": ready_rules}, step_inputs, use_numpy=True
  )


def make_streaming_executor(
    manifest: RuleSpec,
    pending: dict[str, Any] | None = None,
) -> Callable[[Mapping[str, Any]], dict[str, np.ndarray]]:
  """Returns a single-pass stateful host-NumPy executor per checkpoint load."""
  spec = parse_manifest(manifest)
  dropped = frozenset(spec["dropped_keys"])
  active_rules = [
      (frozenset(r["source_keys"]), r)
      for r in spec["rules"]
      if not dropped.intersection((*r["source_keys"], *r["target_keys"]))
  ]
  dropped_rule_sources = itertools.chain.from_iterable(
      r["source_keys"]
      for r in spec["rules"]
      if dropped.intersection((*r["source_keys"], *r["target_keys"]))
  )
  base_spec = {
      **spec,
      "dropped_keys": [*spec["dropped_keys"], *dropped_rule_sources],
  }
  rule_sources = frozenset(
      itertools.chain.from_iterable(src_set for src_set, _ in active_rules)
  )
  buf = {} if pending is None else pending
  return functools.partial(
      _step_streaming_rules, base_spec, active_rules, rule_sources, buf
  )


def apply_host_manifest(
    manifest: Mapping[str, Any],
    tensors: Mapping[str, np.ndarray],
    *,
    drop_tied_targets: bool,
    strict: bool = True,
) -> dict[str, np.ndarray]:
  """Executes a normalized `hf_mapping` manifest on host NumPy buffers."""
  effective: Mapping[str, Any] = manifest
  if drop_tied_targets and manifest["tied_keys"]:
    tied_dst = [dst for _, dst in manifest["tied_keys"]]
    effective = {
        **manifest,
        "tied_keys": [],
        "dropped_keys": [*manifest["dropped_keys"], *tied_dst],
    }
  if strict:
    missing = active_source_keys(effective) - tensors.keys()
    if missing:
      raise ValueError(
          f"Incomplete manifest rules; missing source keys: {sorted(missing)!r}"
      )
  pending: dict[str, Any] = {}
  out = make_streaming_executor(effective, pending=pending)(tensors)
  if pending:
    raise ValueError(
        "Incomplete manifest rules; unconsumed source keys:"
        f" {sorted(pending)!r}"
    )
  return out


_MODELS_MODULE_PREFIX: Final[str] = "tunix.models."


def _build_hf_manifest_for_model(
    # `Any` intentionally avoids pulling `flax.nnx` into leaf
    # `models:hf_mapping` and allows hook-bearing models without subclassing
    # `nnx.Module`.
    model: Any,
    direction: Literal["from", "to"],
) -> dict[str, Any]:
  """Builds the declarative HF manifest for an instantiated Tunix model."""
  hook = getattr(model, f"{direction}_hf_manifest", None)
  if callable(hook):
    return hook()

  module_name = type(model).__module__
  if not module_name.startswith(_MODELS_MODULE_PREFIX):
    raise NotImplementedError(
        f"Model {type(model).__name__} ({module_name}) does not expose"
        f" {direction}_hf_manifest() and is not under"
        f" {_MODELS_MODULE_PREFIX.rstrip('.')!r}."
    )
  family = module_name[len(_MODELS_MODULE_PREFIX) :].split(".", 1)[0]
  builder_name = f"build_{direction}_hf_manifest"
  candidates = tuple(
      f"{_MODELS_MODULE_PREFIX}{family}.{suffix}"
      for suffix in ("params_safetensors", "params")
  )

  params_module: Any = None
  builder: Callable[..., Any] | None = None
  imported_modules: list[str] = []
  last_import_error: ModuleNotFoundError | None = None
  for module_path in candidates:
    try:
      candidate_module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
      if exc.name is None or not (
          module_path == exc.name or module_path.startswith(f"{exc.name}.")
      ):
        raise
      last_import_error = exc
      continue
    candidate_builder = getattr(candidate_module, builder_name, None)
    if callable(candidate_builder):
      params_module = candidate_module
      builder = candidate_builder
      break
    imported_modules.append(module_path)

  if builder is None:
    if imported_modules:
      raise NotImplementedError(
          f"Imported {', '.join(imported_modules)} for model"
          f" {type(model).__name__}, but none expose {builder_name}."
      )
    raise NotImplementedError(
        f"Could not import {candidates[0]} or {candidates[1]} for model"
        f" {type(model).__name__}."
    ) from last_import_error

  if not hasattr(model, "config"):
    raise NotImplementedError(
        f"Model {type(model).__name__} has no `config` attribute for"
        f" {builder_name}."
    )
  if hasattr(params_module, "HfVariant"):
    return builder(model.config, hf_variant=getattr(model, "_hf_variant", None))
  return builder(model.config)


def build_from_hf_manifest_for_model(model: Any) -> dict[str, Any]:
  """Builds the declarative `HF -> Tunix` manifest for `model`."""
  return _build_hf_manifest_for_model(model, "from")


def build_to_hf_manifest_for_model(model: Any) -> dict[str, Any]:
  """Builds the declarative `Tunix -> HF` manifest for `model`."""
  return _build_hf_manifest_for_model(model, "to")
