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

"""Compiled HF-manifest weight converter for trainer-to-rollout weight sync."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from tunix.models import hf_mapping
from tunix.models import safetensors_loader
from tunix.rl.weight_sync import weight_utils


def _compile_hf_manifest_converter(
    to_hf_manifest: Mapping[str, Any],
    from_hf_manifest: str,
    param_dtypes: tuple[tuple[str, str], ...],
) -> Callable[[Any], weight_utils.OrderedWeights]:
  """Builds a jitted converter emitting destination `OrderedWeights`."""
  src = hf_mapping.parse_manifest(to_hf_manifest)
  dst = hf_mapping.parse_manifest(from_hf_manifest)
  resolved_dtypes = tuple(
      (key, jnp.dtype(dtype_name)) for key, dtype_name in param_dtypes
  )
  expected_keys = frozenset(key for key, _ in resolved_dtypes)

  @jax.jit
  def _convert_flat(
      weights: Mapping[str, jax.Array],
  ) -> weight_utils.OrderedWeights:
    raw_converted = hf_mapping.from_hf_impl(
        dst, hf_mapping.to_hf_impl(src, weights), mesh=None
    )
    converted: dict[str, jax.Array] = {}
    canon_to_raw: dict[str, str] = {}
    for raw_key, arr in raw_converted.items():
      key = weight_utils.param_key(raw_key)
      if not key:
        raise ValueError(
            f"Converted parameter key {raw_key!r} canonicalized to an empty"
            " key."
        )
      if key in converted:
        raise ValueError(
            f"Converted parameter keys {canon_to_raw[key]!r} and {raw_key!r}"
            f" collide on canonical key {key!r}."
        )
      canon_to_raw[key] = raw_key
      converted[key] = arr

    unknown = sorted(converted.keys() - expected_keys)
    if unknown:
      raise ValueError(
          "Converted weights have no destination counterpart:"
          f" {unknown[:5]!r} ({len(unknown)} total)."
      )
    missing = sorted(expected_keys - converted.keys())
    if missing:
      raise ValueError(
          "Converted weights are missing destination keys:"
          f" {missing[:5]!r} ({len(missing)} total)."
      )

    ordered_items: list[tuple[str, jax.Array]] = []
    for key, target_dtype in resolved_dtypes:
      arr = converted[key]
      if arr.dtype != target_dtype:
        if not (
            jnp.issubdtype(arr.dtype, jnp.floating)
            and jnp.issubdtype(target_dtype, jnp.floating)
        ):
          raise ValueError(
              f"Converted parameter {key!r} has non-floating dtype mismatch:"
              f" got {arr.dtype}, expected {target_dtype}."
          )
        arr = arr.astype(target_dtype)
      ordered_items.append((key, arr))
    return weight_utils.OrderedWeights(ordered_items)

  def _convert(state: Any) -> weight_utils.OrderedWeights:
    flat: dict[str, jax.Array] = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(
        state, is_leaf=lambda x: isinstance(x, nnx.Variable)
    ):
      arr = leaf.get_value() if isinstance(leaf, nnx.Variable) else leaf
      if not (hasattr(arr, "shape") and hasattr(arr, "dtype")):
        continue
      key = safetensors_loader.path_to_key(path)
      if not key:
        raise ValueError(
            f"Source parameter {jax.tree_util.keystr(path)!r} flattened to an"
            " empty key."
        )
      if key in flat:
        raise ValueError(f"Duplicate source parameter key: {key!r}.")
      flat[key] = arr
    return _convert_flat(flat)

  return _convert


class HFManifestConverter:
  """Caches a compiled `trainer -> HF -> rollout` weight converter."""

  def __init__(
      self,
      hf_manifest: str,
      param_dtypes: tuple[tuple[str, str], ...],
  ) -> None:
    self._hf_manifest = hf_manifest
    self._param_dtypes = param_dtypes
    self._compiled_fn: Callable[[Any], weight_utils.OrderedWeights] | None = (
        None
    )

  @property
  def hf_manifest(self) -> str:
    return self._hf_manifest

  @property
  def param_dtypes(self) -> tuple[tuple[str, str], ...]:
    return self._param_dtypes

  def matches(
      self,
      hf_manifest: str,
      param_dtypes: tuple[tuple[str, str], ...],
  ) -> bool:
    """Returns True if this converter already targets the given metadata."""
    return (
        self._hf_manifest == hf_manifest and self._param_dtypes == param_dtypes
    )

  def convert(self, model: Any, state: Any) -> weight_utils.OrderedWeights:
    """Converts `state` into destination-ordered, per-key cast weights."""
    if self._compiled_fn is None:
      to_hf_manifest = hf_mapping.build_to_hf_manifest_for_model(model)
      self._compiled_fn = _compile_hf_manifest_converter(
          to_hf_manifest,
          self._hf_manifest,
          self._param_dtypes,
      )
    return self._compiled_fn(state)
